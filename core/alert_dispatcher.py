"""Multi-channel alert dispatcher: screen toast, TTS, HA notify, and SQLite timeline."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import logging
import threading
import time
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


def _call_tts_speak(
    tts: Any,
    text: str,
    *,
    priority: str,
    prompt_id: str = "",
) -> Any:
    """Invoke tts.speak with optional prompt_id fallback for older mocks/clients."""
    pid = str(prompt_id or "").strip()
    if pid:
        try:
            return tts.speak(text, priority=priority, prompt_id=pid)
        except TypeError:
            return tts.speak(text, priority=priority)
    return tts.speak(text, priority=priority)


def _is_duplex_active(tts: Any) -> bool:
    """Strictly check whether duplex voice dialog is active (never coerce mocks via bool())."""
    fn = getattr(tts, "_duplex_active", None)
    if callable(fn):
        try:
            if fn() is True:
                return True
        except Exception:
            pass
    audio = getattr(tts, "audio", None)
    audio_fn = getattr(audio, "is_duplex_active", None)
    if callable(audio_fn):
        try:
            if audio_fn() is True:
                return True
        except Exception:
            pass
    return False


def _cancel_arbiter_playback(tts: Any, *, only_if_below: str | None = None) -> None:
    """Best-effort cancel active aplay playback through AudioArbiter."""
    audio = getattr(tts, "audio", None)
    arbiter = getattr(audio, "arbiter", None)
    cancel_fn = getattr(arbiter, "cancel_playback", None)
    if not callable(cancel_fn):
        return
    try:
        if only_if_below is None:
            cancel_fn()
        else:
            cancel_fn(only_if_below=only_if_below)
    except TypeError:
        try:
            cancel_fn()
        except Exception:
            pass
    except Exception:
        logger.debug("Failed cancelling AudioArbiter playback", exc_info=True)


@dataclass(frozen=True)
class _TTSJob:
    text: str
    priority: str
    prompt_id: str
    dedup_key: str


class AsyncTTSWorker:
    """Bounded single-worker background queue for non-blocking rule/alert TTS."""

    def __init__(
        self,
        tts_getter: Callable[[], Any],
        *,
        maxsize: int = 4,
        name: str = "pinea-alert-tts",
    ) -> None:
        self._tts_getter = tts_getter
        self._maxsize = max(1, int(maxsize))
        self._name = str(name or "pinea-alert-tts")
        self._cond = threading.Condition(threading.Lock())
        self._queue: list[_TTSJob] = []
        self._inflight_key: str | None = None
        self._inflight_priority = "normal"
        self._active = False
        self._closed = False
        self._thread: threading.Thread | None = None
        self._dropped_count = 0
        self._deduped_count = 0

    def reopen(self) -> None:
        """Allow enqueueing again after a prior stop() during restart."""
        with self._cond:
            self._closed = False

    def enqueue(
        self,
        text: str,
        *,
        priority: str = "normal",
        prompt_id: str = "",
    ) -> bool:
        txt = str(text or "").strip()
        pid = str(prompt_id or "").strip()
        prio = "alert" if str(priority or "").strip().lower() in ("warning", "alert", "urgent") else "normal"
        if not txt and not pid:
            return False
        tts = self._tts_getter()
        if tts is None:
            return False
        if prio != "alert" and _is_duplex_active(tts):
            return False

        text_digest = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
        dedup_key = f"{prio}:{pid}:{text_digest}" if pid else f"{prio}:{text_digest}"
        job = _TTSJob(text=txt, priority=prio, prompt_id=pid, dedup_key=dedup_key)
        should_preempt = False

        with self._cond:
            if self._closed:
                return False
            if self._inflight_key == dedup_key or any(j.dedup_key == dedup_key for j in self._queue):
                self._deduped_count += 1
                return False

            if len(self._queue) >= self._maxsize:
                drop_idx = next((i for i, j in enumerate(self._queue) if j.priority != "alert"), None)
                if prio == "alert":
                    self._queue.pop(drop_idx if drop_idx is not None else 0)
                    self._dropped_count += 1
                elif drop_idx is not None:
                    self._queue.pop(drop_idx)
                    self._dropped_count += 1
                else:
                    self._dropped_count += 1
                    return False

            if prio == "alert":
                insert_idx = next((i for i, j in enumerate(self._queue) if j.priority != "alert"), len(self._queue))
                self._queue.insert(insert_idx, job)
            else:
                self._queue.append(job)

            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name=self._name, daemon=True)
                self._thread.start()

            should_preempt = prio == "alert" and self._active and self._inflight_priority != "alert"
            self._cond.notify_all()

        if should_preempt:
            _cancel_arbiter_playback(tts, only_if_below="alert")
        return True

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if self._closed:
                    self._queue.clear()
                    self._cond.notify_all()
                    return
                job = self._queue.pop(0)
                self._active = True
                self._inflight_key = job.dedup_key
                self._inflight_priority = job.priority

            try:
                tts = self._tts_getter()
                if tts is not None:
                    _call_tts_speak(
                        tts,
                        job.text,
                        priority=job.priority,
                        prompt_id=job.prompt_id,
                    )
            except Exception:
                logger.exception("Failed to dispatch async TTS alert")
            finally:
                with self._cond:
                    self._active = False
                    self._inflight_key = None
                    self._inflight_priority = "normal"
                    self._cond.notify_all()

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Wait until queued and inflight TTS jobs complete or timeout expires."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while (self._queue or self._active) and not self._closed:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False
                self._cond.wait(timeout=rem)
            return not self._queue and not self._active

    def stop(self, timeout: float = 2.0) -> None:
        """Stop background worker cleanly, cancelling active playback only if one is running."""
        with self._cond:
            had_active = bool(self._active)
            self._closed = True
            self._queue.clear()
            thread = self._thread
            self._cond.notify_all()
        if had_active:
            _cancel_arbiter_playback(self._tts_getter())
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=max(0.0, float(timeout)))
        with self._cond:
            if self._thread is thread and (thread is None or not thread.is_alive()):
                self._thread = None

    def stats(self) -> dict[str, Any]:
        with self._cond:
            thread = self._thread
            return {
                "queued": len(self._queue),
                "active": bool(self._active),
                "dropped": self._dropped_count,
                "deduped": self._deduped_count,
                "thread_alive": bool(thread is not None and thread.is_alive()),
            }


class AlertDispatcher:
    """Routes vision alerts to screen toast, speaker TTS, HA notification, and SQLite."""

    def __init__(
        self,
        state_store: Any,
        event_store: Any = None,
        tts_router: Any = None,
        ha_client: Any = None,
        cfg_getter: Callable[[], dict[str, Any]] | None = None,
        *,
        async_tts: bool = False,
        tts_queue_maxsize: int = 4,
    ) -> None:
        self.store = state_store
        self.event_store = event_store
        self.tts = tts_router
        self.ha = ha_client
        self.cfg_getter = cfg_getter
        self.async_tts = bool(async_tts)
        self._tts_worker = AsyncTTSWorker(
            lambda: self.tts,
            maxsize=tts_queue_maxsize,
            name="pinea-alert-tts",
        )

    def wait_tts_idle(self, timeout: float = 5.0) -> bool:
        return self._tts_worker.wait_idle(timeout=timeout)

    def close(self, timeout: float = 2.0) -> None:
        self._tts_worker.stop(timeout=timeout)

    stop = close

    def tts_stats(self) -> dict[str, Any]:
        return self._tts_worker.stats()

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
        async_tts: bool | None = None,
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
        use_async = self.async_tts if async_tts is None else bool(async_tts)
        if speech_txt and self.tts is not None and not tts_suppressed:
            priority = "alert" if sev in ("warning", "alert") else "normal"
            pid = str(prompt_id or "").strip()
            if use_async:
                if self._tts_worker.enqueue(speech_txt, priority=priority, prompt_id=pid):
                    channels.append("tts")
            else:
                try:
                    res = _call_tts_speak(self.tts, speech_txt, priority=priority, prompt_id=pid)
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
