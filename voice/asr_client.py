"""Hybrid ASR client combining LAN SenseVoice with on-device offline NPU KWS."""
import logging
import re
import time
from typing import Any

import requests

from voice.audio_mgr import pcm_bytes_to_wav_bytes
from voice.offline_asr import OfflineCommandASR

logger = logging.getLogger(__name__)

_SENSEVOICE_TAG_RE = re.compile(r"<\|[^|>]+\|>")
_HAS_WORD_CHAR_RE = re.compile(r"[^\W_]")


def clean_asr_transcript(raw_text: Any) -> str:
    """Strip SenseVoice control tags and drop punctuation-only noise results."""
    cleaned = _SENSEVOICE_TAG_RE.sub("", str(raw_text or "")).strip()
    if not cleaned or not _HAS_WORD_CHAR_RE.search(cleaned):
        return ""
    return cleaned


class SenseVoiceASRClient:
    """Transcribes 16kHz PCM audio via SenseVoice LAN server and/or local NPU KWS."""

    def __init__(
        self,
        cfg: dict[str, Any],
        session: requests.Session | None = None,
        offline_asr: OfflineCommandASR | None = None,
    ) -> None:
        v_cfg = cfg.get("voice", {})
        self.asr_url = str(v_cfg.get("asr_url", "http://192.168.9.57:9991/v1")).strip().rstrip("/")
        self.model = str(v_cfg.get("asr_model", "sensevoice")).strip()
        self.api_key = str(v_cfg.get("asr_api_key", "")).strip()
        self.asr_mode = str(v_cfg.get("asr_mode", "auto")).strip().lower()
        self.timeout_s = 15.0
        self.session = session or requests.Session()
        self.offline_asr = offline_asr or OfflineCommandASR(cfg)
        self.last_online: bool | None = None
        self.last_backend: str = ""

    def apply_config(self, cfg: dict[str, Any]) -> None:
        """Hot-reload LAN SenseVoice and offline KWS settings."""
        v_cfg = cfg.get("voice", {})
        self.asr_url = str(v_cfg.get("asr_url", "http://192.168.9.57:9991/v1")).strip().rstrip("/")
        self.model = str(v_cfg.get("asr_model", "sensevoice")).strip()
        self.api_key = str(v_cfg.get("asr_api_key", "")).strip()
        self.asr_mode = str(v_cfg.get("asr_mode", "auto")).strip().lower()
        self.offline_asr = OfflineCommandASR(cfg)
        self.last_online = None

    def _transcribe_lan(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        if not self.asr_url:
            raise RuntimeError("asr_url is empty")
        wav_bytes = pcm_bytes_to_wav_bytes(pcm_bytes, sample_rate=sample_rate)
        url = f"{self.asr_url}/audio/transcriptions"
        headers: dict[str, str] = {"Connection": "close"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = {"model": self.model, "response_format": "json"}

        last_exc: Exception | None = None
        for attempt in range(2):
            files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
            try:
                resp = self.session.post(
                    url,
                    headers=headers,
                    files=files,
                    data=data,
                    timeout=self.timeout_s,
                )
                status = getattr(resp, "status_code", 200)
                if isinstance(status, int) and status >= 500 and attempt == 0:
                    logger.warning("SenseVoice ASR HTTP %s (%s); retrying once", status, url)
                    time.sleep(0.2)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                self.last_online = True
                self.last_backend = "lan_sensevoice"
                return clean_asr_transcript(payload.get("text"))
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_exc = exc
                if attempt == 0:
                    logger.warning("SenseVoice ASR transient error (%s): %s; retrying once", url, exc)
                    time.sleep(0.2)
                    continue
            except Exception as exc:
                last_exc = exc
                break

        logger.warning("SenseVoice ASR failed (%s): %s", url, last_exc)
        self.last_online = False
        assert last_exc is not None
        raise last_exc

    def _run_offline(self, pcm_bytes: bytes, sample_rate: int) -> str:
        text = self.offline_asr.transcribe_pcm(pcm_bytes, sample_rate=sample_rate)
        self.last_backend = "offline_kws" if text else ""
        return text

    def transcribe_pcm(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        # Minimum ~0.2s at 16kHz 16-bit mono = 6400 bytes
        if not pcm_bytes or len(pcm_bytes) < 6400:
            self.last_backend = ""
            return ""

        mode = self.asr_mode
        if mode == "offline":
            return self._run_offline(pcm_bytes, sample_rate) if self.offline_asr.available else ""

        if mode == "offline_first":
            if self.offline_asr.available:
                text = self._run_offline(pcm_bytes, sample_rate)
                if text:
                    return text
            if self.asr_url:
                try:
                    return self._transcribe_lan(pcm_bytes, sample_rate=sample_rate)
                except Exception:
                    pass
            self.last_backend = ""
            return ""

        if mode == "lan":
            return self._transcribe_lan(pcm_bytes, sample_rate=sample_rate)

        # Default "auto": LAN SenseVoice first, automatic fallback to offline NPU KWS
        if self.asr_url:
            try:
                return self._transcribe_lan(pcm_bytes, sample_rate=sample_rate)
            except Exception:
                if self.offline_asr.available:
                    logger.info("Falling back to offline NPU KWS after LAN ASR failure")
                    return self._run_offline(pcm_bytes, sample_rate)
                raise
        if self.offline_asr.available:
            return self._run_offline(pcm_bytes, sample_rate)
        raise RuntimeError("No ASR backend configured")
