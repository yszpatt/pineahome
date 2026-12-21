"""TTS and alert broadcast router (local feedback tone + HA living-room speaker)."""
import logging
from typing import Any

from core.event_bus import EventBus
from core.state_store import StateStore
from ha.client import HomeAssistantClient
from voice.audio_mgr import AudioManager

logger = logging.getLogger(__name__)


class TTSRouter:
    """Routes speech replies to screen subtitles, local tone, and HA living-room speaker."""

    def __init__(
        self,
        cfg: dict[str, Any],
        ha_client: HomeAssistantClient,
        audio_mgr: AudioManager,
        state_store: StateStore,
        event_bus: EventBus,
    ) -> None:
        v_cfg = cfg.get("voice", {})
        self.speaker_entity = str(v_cfg.get("speaker_entity", "")).strip()
        self.tts_service = str(v_cfg.get("tts_service", "tts.cloud_say")).strip()
        self.prefer_ha_for_alerts = bool(v_cfg.get("prefer_ha_speaker_for_alerts", True))

        self.ha = ha_client
        self.audio = audio_mgr
        self.store = state_store
        self.bus = event_bus

    def apply_config(self, cfg: dict[str, Any]) -> None:
        """Hot-reload speaker entity and TTS routing preferences."""
        v_cfg = cfg.get("voice", {})
        self.speaker_entity = str(v_cfg.get("speaker_entity", "")).strip()
        self.tts_service = str(v_cfg.get("tts_service", "tts.cloud_say")).strip()
        self.prefer_ha_for_alerts = bool(v_cfg.get("prefer_ha_speaker_for_alerts", True))

    def speak(self, text: str, priority: str = "normal") -> dict[str, Any]:
        """Deliver speech feedback cleanly even when HA or speaker is offline."""
        clean_text = (text or "").strip()
        if not clean_text:
            return {"ok": False, "reason": "empty"}

        self.store.update_voice(reply=clean_text)
        tone_kind = "alert" if priority == "alert" else "ok"
        self.audio.play_tone(tone_kind)

        ha_dispatched = False
        snap = self.store.snapshot()
        should_use_ha = (
            self.speaker_entity
            and self.tts_service
            and snap["ha_connected"]
            and (priority == "alert" and self.prefer_ha_for_alerts)
        )
        if should_use_ha:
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
            {"text": clean_text, "priority": priority, "ha_speaker": ha_dispatched},
        )
        return {"ok": True, "ha_speaker": ha_dispatched, "text": clean_text}
