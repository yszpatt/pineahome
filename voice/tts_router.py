"""TTS and alert broadcast router (static WAV, VoxCPM2 SSE, tone, and HA speaker)."""
from __future__ import annotations

import logging
from pathlib import Path
import re
import threading
from typing import Any, Callable

from core.alert_dispatcher import is_quiet_now
from core.event_bus import EventBus
from core.state_store import StateStore
from ha.client import HomeAssistantClient
from voice.audio_mgr import AudioManager
from voice.voxcpm_client import VoxCPMClient, redact_secret_text

logger = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent.parent
VALID_PROMPT_ID_RE = re.compile(r"^[a-z0-9_]{1,48}$")
DEFAULT_PROMPT_TEXTS: dict[str, str] = {
    "welcome_home": "欢迎回家",
    "auto_leave": "已进入离家守护模式",
    "auto_leave_warning": "客厅无人，即将进入离家守护模式",
    "mode_guard_on": "已开启守护模式",
    "mode_guard_off": "已关闭守护模式",
    "pet_on_sofa": "检测到宠物上沙发，请注意哦",
    "leave_audit": "离家巡检发现有设备未关闭，请留意",
    "fall_guard": "注意，检测到可能跌倒，请问您还好吗",
}
VALID_GUARD_PROMPT_MODES = frozenset({"off", "static_wav", "voxcpm2", "ha_speaker"})


def _resolve_assets_dir(raw_dir: Any, base_dir: Path | str | None) -> Path:
    root = Path(base_dir) if base_dir is not None else APP_DIR
    text = str(raw_dir or "assets/audio").strip() or "assets/audio"
    path = Path(text)
    return path if path.is_absolute() else (root / path)


def _coerce_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("", "0", "false", "no", "off", "none", "null"):
            return False
        if low in ("1", "true", "yes", "on"):
            return True
    return default if val is None else bool(val)


class TTSRouter:
    """Routes speech prompts to subtitles, static WAVs, VoxCPM2 SSE, tone, or HA speaker."""

    def __init__(
        self,
        cfg: dict[str, Any],
        ha_client: HomeAssistantClient,
        audio_mgr: AudioManager,
        state_store: StateStore,
        event_bus: EventBus,
        *,
        base_dir: Path | str | None = None,
        voxcpm_client: Any = None,
        now_fn: Callable[[], Any] | None = None,
    ) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else APP_DIR
        self._injected_voxcpm = voxcpm_client is not None
        self.voxcpm_client: Any = voxcpm_client
        self._now_fn = now_fn
        self._lock = threading.Lock()

        self.ha = ha_client
        self.audio = audio_mgr
        self.store = state_store
        self.bus = event_bus

        self.speaker_entity = ""
        self.tts_service = "tts.cloud_say"
        self.prefer_ha_for_alerts = True
        self.local_speaker_enabled = True
        self.guard_prompt_mode = "static_wav"
        self.voxcpm_dynamic_fallback = True
        self.audio_assets_dir = _resolve_assets_dir("assets/audio", self.base_dir)
        self._schedule_cfg: dict[str, Any] = {}
        self._cfg: dict[str, Any] = {}
        self.apply_config(cfg)

    def apply_config(self, cfg: dict[str, Any]) -> None:
        """Hot-reload speaker entity, guard prompt policy, assets dir, and quiet schedule."""
        self._cfg = cfg if isinstance(cfg, dict) else {}
        v_cfg = self._cfg.get("voice", {}) if isinstance(self._cfg.get("voice"), dict) else {}
        self.speaker_entity = str(v_cfg.get("speaker_entity", "")).strip()
        self.tts_service = str(v_cfg.get("tts_service", "tts.cloud_say")).strip()
        self.prefer_ha_for_alerts = _coerce_bool(v_cfg.get("prefer_ha_speaker_for_alerts", True), True)
        self.local_speaker_enabled = _coerce_bool(v_cfg.get("local_speaker_enabled", True), True)
        mode = str(v_cfg.get("guard_prompt_mode", "static_wav") or "static_wav").strip().lower()
        self.guard_prompt_mode = mode if mode in VALID_GUARD_PROMPT_MODES else "static_wav"
        self.voxcpm_dynamic_fallback = _coerce_bool(v_cfg.get("voxcpm_dynamic_fallback", True), True)
        self.audio_assets_dir = _resolve_assets_dir(v_cfg.get("audio_assets_dir", "assets/audio"), self.base_dir)
        vis_cfg = self._cfg.get("vision", {}) if isinstance(self._cfg.get("vision"), dict) else {}
        sched = vis_cfg.get("schedule", {})
        self._schedule_cfg = dict(sched) if isinstance(sched, dict) else {}
        if self.voxcpm_client is not None and not self._injected_voxcpm:
            apply_fn = getattr(self.voxcpm_client, "apply_config", None)
            if callable(apply_fn):
                apply_fn(self._cfg)

    def _get_voxcpm(self) -> Any:
        with self._lock:
            if self.voxcpm_client is None and not self._injected_voxcpm:
                self.voxcpm_client = VoxCPMClient(self._cfg, base_dir=self.base_dir)
            return self.voxcpm_client

    def resolve_prompt_wav(self, prompt_id: str) -> Path | None:
        """Resolve a validated prompt_id to an existing WAV file inside audio_assets_dir."""
        pid = str(prompt_id or "").strip().lower()
        if not pid or not VALID_PROMPT_ID_RE.match(pid):
            return None
        try:
            assets_root = self.audio_assets_dir.resolve()
            candidate = (assets_root / f"{pid}.wav").resolve()
            if assets_root not in candidate.parents:
                return None
            return candidate if candidate.is_file() else None
        except OSError:
            return None

    def _duplex_active(self) -> bool:
        fn = getattr(self.audio, "is_duplex_active", None)
        if not callable(fn):
            return False
        try:
            return fn() is True
        except Exception:
            return False

    def _preempt_duplex(self) -> bool:
        fn = getattr(self.audio, "preempt_duplex", None)
        if not callable(fn):
            return False
        try:
            return bool(fn())
        except Exception:
            return False

    def speak(
        self,
        text: str,
        priority: str = "normal",
        *,
        prompt_id: str = "",
        allow_in_quiet: bool | None = None,
        use_ha_speaker: bool | None = None,
    ) -> dict[str, Any]:
        """Deliver speech feedback with static WAV, VoxCPM2 SSE, tone, and HA fallbacks."""
        pid = str(prompt_id or "").strip().lower()
        clean_text = (text or "").strip() or DEFAULT_PROMPT_TEXTS.get(pid, "")
        if not clean_text and not pid:
            return {"ok": False, "reason": "empty"}

        if clean_text:
            self.store.update_voice(reply=clean_text)

        now_dt = self._now_fn() if callable(self._now_fn) else None
        quiet_now = is_quiet_now(self._schedule_cfg, now_dt)
        suppress_quiet = bool(self._schedule_cfg.get("suppress_speaker_in_quiet", True))
        if quiet_now and suppress_quiet:
            if allow_in_quiet is False or (allow_in_quiet is None and priority != "alert"):
                return {
                    "ok": True,
                    "suppressed": True,
                    "reason": "quiet_hours",
                    "channel": "none",
                    "local_played": False,
                    "ha_speaker": False,
                    "prompt_id": pid,
                    "text": clean_text,
                }

        if self._duplex_active():
            if priority != "alert":
                return {
                    "ok": True,
                    "suppressed": True,
                    "reason": "duplex_active",
                    "channel": "none",
                    "local_played": False,
                    "ha_speaker": False,
                    "prompt_id": pid,
                    "text": clean_text,
                }
            self._preempt_duplex()

        preempt = priority == "alert"
        local_played = False
        channel = "none"

        if self.local_speaker_enabled and not (pid and self.guard_prompt_mode == "off"):
            # 1. Static pre-generated WAV (zero latency, works offline)
            if pid and self.guard_prompt_mode == "static_wav":
                wav_path = self.resolve_prompt_wav(pid)
                play_wav_file = getattr(self.audio, "play_wav_file", None)
                if wav_path is not None and callable(play_wav_file):
                    try:
                        if bool(play_wav_file(wav_path, priority=priority, preempt=preempt)):
                            local_played = True
                            channel = "static_wav"
                    except Exception as exc:
                        logger.debug("Static WAV playback failed (%s): %s", pid, exc)

            # 2. VoxCPM2 live in-memory SSE synthesis
            want_voxcpm = (
                not local_played
                and bool(clean_text)
                and (
                    (pid and self.guard_prompt_mode == "voxcpm2")
                    or (pid and self.guard_prompt_mode == "static_wav" and self.voxcpm_dynamic_fallback)
                    or (not pid and self.voxcpm_dynamic_fallback and self.guard_prompt_mode != "off")
                )
            )
            if want_voxcpm:
                client = self._get_voxcpm()
                play_wav_bytes = getattr(self.audio, "play_wav_bytes", None)
                if client is not None and getattr(client, "configured", False) and callable(play_wav_bytes):
                    try:
                        res = client.synthesize(clean_text)
                        if bool(play_wav_bytes(res.wav_bytes, priority=priority, preempt=preempt)):
                            local_played = True
                            channel = "voxcpm2"
                    except Exception as exc:
                        secret = str((self._cfg.get("ai") or {}).get("api_key", "") or "")
                        logger.warning(
                            "VoxCPM2 synthesis failed (%s); falling back",
                            redact_secret_text(exc, secret),
                        )

            # 3. Local synthesized tone fallback (never uses maix.audio.Player)
            if not local_played and self.guard_prompt_mode != "off":
                tone_kind = "alert" if priority == "alert" else "ok"
                try:
                    if bool(self.audio.play_tone(tone_kind)):
                        local_played = True
                        channel = "local_tone"
                except Exception as exc:
                    logger.debug("Local tone playback failed: %s", exc)

        ha_dispatched = False
        snap = self.store.snapshot()
        ha_ready = bool(self.speaker_entity and self.tts_service and snap.get("ha_connected"))
        if use_ha_speaker is False or not ha_ready:
            should_use_ha = False
        elif use_ha_speaker is True:
            should_use_ha = True
        elif pid and self.guard_prompt_mode == "ha_speaker":
            should_use_ha = True
        elif priority == "alert" and self.prefer_ha_for_alerts:
            should_use_ha = True
        elif not local_played and self.guard_prompt_mode == "ha_speaker":
            should_use_ha = True
        else:
            should_use_ha = False

        if should_use_ha and clean_text:
            domain, service = (
                self.tts_service.split(".", 1)
                if "." in self.tts_service
                else ("tts", self.tts_service)
            )
            res = self.ha.call_service(
                domain,
                service,
                {
                    "entity_id": self.speaker_entity,
                    "message": clean_text,
                },
            )
            ha_dispatched = bool(res.get("ok"))

        self.bus.publish(
            "voice.spoken",
            {
                "text": clean_text,
                "priority": priority,
                "prompt_id": pid,
                "channel": channel,
                "local_played": local_played,
                "ha_speaker": ha_dispatched,
            },
        )
        return {
            "ok": True,
            "ha_speaker": ha_dispatched,
            "local_played": local_played,
            "channel": channel,
            "prompt_id": pid,
            "text": clean_text,
        }
