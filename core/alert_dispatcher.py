"""Multi-channel alert dispatcher: screen toast, TTS, HA notify, and SQLite timeline."""
from __future__ import annotations

from datetime import datetime
import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)

_SEVERITY_RANK = {"info": 0, "warning": 1, "alert": 2}
_HA_THRESHOLD_RANK = {"info": 0, "warning": 1, "alert": 2}


def _parse_hhmm(value: Any) -> int | None:
    raw = str(value or "").strip()
    if ":" not in raw:
        return None
    parts = raw.split(":", 1)
    try:
        hh = int(parts[0])
        mm = int(parts[1])
    except (TypeError, ValueError):
        return None
    if hh < 0 or hh > 23 or mm < 0 or mm > 59:
        return None
    return hh * 60 + mm


def is_quiet_now(schedule_cfg: dict[str, Any], now_dt: datetime | None = None) -> bool:
    """Return True if `now_dt` falls inside configured quiet hours (supports midnight wrap)."""
    if not isinstance(schedule_cfg, dict):
        return False
    if not bool(schedule_cfg.get("quiet_hours_enabled", False)):
        return False
    start = _parse_hhmm(schedule_cfg.get("quiet_start", "23:00"))
    end = _parse_hhmm(schedule_cfg.get("quiet_end", "07:30"))
    if start is None or end is None or start == end:
        return False
    dt = now_dt or datetime.now()
    cur = dt.hour * 60 + dt.minute + dt.second / 60.0
    if start < end:
        return start <= cur < end
    # Cross-midnight window e.g. 23:00 -> 07:30
    return cur >= start or cur < end


def _result_ok(res: Any) -> bool:
    if res is None:
        return True
    if isinstance(res, dict):
        return bool(res.get("ok", True))
    return bool(res)


class AlertDispatcher:
    """Routes vision alerts to screen toast, speaker TTS, HA notification, and SQLite."""

    def __init__(
        self,
        state_store: Any,
        event_store: Any = None,
        tts_router: Any = None,
        ha_client: Any = None,
        cfg_getter: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.store = state_store
        self.event_store = event_store
        self.tts = tts_router
        self.ha = ha_client
        self.cfg_getter = cfg_getter

    def _cfg(self) -> dict[str, Any]:
        if callable(self.cfg_getter):
            try:
                cfg = self.cfg_getter()
                if isinstance(cfg, dict):
                    return cfg
            except Exception:
                pass
        return {}

    def dispatch(
        self,
        event_type: str,
        rule_id: str,
        severity: str,
        title: str,
        summary: str,
        speech: str = "",
        *,
        prompt_id: str = "",
        arming_mode: str = "home",
        vlm_used: bool = False,
        vlm_confirmed: bool = False,
        degraded: bool = False,
        detections: Any = None,
    ) -> dict[str, Any]:
        cfg = self._cfg()
        sev = str(severity or "info").strip().lower()
        if sev not in _SEVERITY_RANK:
            sev = "info"
        arming = str(arming_mode or "home").strip().lower()
        title_txt = str(title or event_type or "空间守护提醒")
        summary_txt = str(summary or "")
        speech_txt = str(speech or "").strip()

        schedule_cfg = cfg.get("vision", {}).get("schedule", {})
        quiet_now = is_quiet_now(schedule_cfg)
        suppress_speaker = bool(schedule_cfg.get("suppress_speaker_in_quiet", True)) if isinstance(schedule_cfg, dict) else True
        tts_suppressed = quiet_now and suppress_speaker

        channels: list[str] = []

        # 1. Screen toast (always visible in UI)
        if self.store is not None:
            try:
                self.store.push_alert(
                    title_txt,
                    summary_txt,
                    severity=sev,
                    source="vision" if event_type in ("rule_trigger", "qa", "change_digest", "periodic_digest") else "system",
                )
                channels.append("toast")
            except Exception:
                logger.exception("Failed to push screen toast")

        # 2. Speaker TTS (muted during quiet hours)
        if speech_txt and self.tts is not None and not tts_suppressed:
            try:
                priority = "alert" if sev in ("warning", "alert") else "normal"
                pid = str(prompt_id or "").strip()
                if pid:
                    try:
                        res = self.tts.speak(speech_txt, priority=priority, prompt_id=pid)
                    except TypeError:
                        res = self.tts.speak(speech_txt, priority=priority)
                else:
                    res = self.tts.speak(speech_txt, priority=priority)
                if _result_ok(res):
                    channels.append("tts")
            except Exception:
                logger.exception("Failed to dispatch TTS alert")

        # 3. Home Assistant mobile notification threshold gate
        alerts_cfg = cfg.get("alerts", {})
        threshold = str(alerts_cfg.get("ha_notify_min_severity", "warning") if isinstance(alerts_cfg, dict) else "warning").strip().lower()
        if (
            self.ha is not None
            and threshold in _HA_THRESHOLD_RANK
            and _SEVERITY_RANK.get(sev, 0) >= _HA_THRESHOLD_RANK[threshold]
        ):
            try:
                res = self.ha.send_notification(title_txt, summary_txt)
                if _result_ok(res):
                    channels.append("ha_notify")
            except Exception:
                logger.exception("Failed to dispatch HA notification")

        # 4. Persist text event into SQLite timeline (never images)
        event_id: int | None = None
        if self.event_store is not None:
            try:
                channels.append("sqlite")
                event_id = self.event_store.record_event(
                    event_type=event_type,
                    rule_id=rule_id,
                    arming_mode=arming,
                    severity=sev,
                    title=title_txt,
                    summary=summary_txt,
                    vlm_used=vlm_used,
                    vlm_confirmed=vlm_confirmed,
                    degraded=degraded,
                    detections=detections,
                    notified_channels=channels,
                )
            except Exception:
                logger.exception("Failed to persist vision event")
                if "sqlite" in channels:
                    channels.remove("sqlite")

        return {
            "ok": True,
            "event_id": event_id,
            "event_type": event_type,
            "rule_id": rule_id,
            "severity": sev,
            "arming_mode": arming,
            "quiet": quiet_now,
            "tts_suppressed": tts_suppressed,
            "notified_channels": list(channels),
        }
