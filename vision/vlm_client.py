"""L2 cloud/LAN MiniCPM-V/o multimodal verification client with daily budget control."""
import base64
from dataclasses import dataclass, field
from datetime import date
import json
import logging
import re
import threading
from typing import Any

import requests

from core.modelbest_auth import load_modelbest_signer, post_chat_completions

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VLMDecision:
    confirmed: bool
    summary: str
    speech: str = ""
    actions: list[dict[str, Any]] = field(default_factory=list)
    degraded: bool = False
    reason: str = ""


def _parse_json_payload(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    return {}


class VLMClient:
    """OpenAI-compatible multimodal client for MiniCPM-V / MiniCPM-o keyframe checks."""

    def __init__(
        self,
        cfg: dict[str, Any],
        session: requests.Session | None = None,
        device_signer: Any = None,
    ) -> None:
        ai_cfg = cfg.get("ai", {})
        self.api_base = str(ai_cfg.get("api_base", "")).strip().rstrip("/")
        self.api_key = str(ai_cfg.get("api_key", "")).strip()
        self.auth_mode = str(ai_cfg.get("auth_mode", "")).strip()
        self.model = str(ai_cfg.get("model", "MiniCPM-V-4.7-35B-A3B")).strip()
        self.timeout_s = max(2.0, float(ai_cfg.get("timeout_s", 12.0)))
        self.daily_budget = max(0, int(ai_cfg.get("daily_vlm_budget", 100)))

        self.device_signer = device_signer
        if self.device_signer is None and not self.api_key and self.auth_mode == "modelbest_devsig":
            self.device_signer = load_modelbest_signer()

        self.session = session or requests.Session()
        self._lock = threading.Lock()
        self._budget_date = date.today().isoformat()
        self._calls_today = 0
        self.last_degraded = False

    def apply_config(self, cfg: dict[str, Any]) -> None:
        """Hot-reload VLM endpoint, model, credentials, and daily budget."""
        ai_cfg = cfg.get("ai", {})
        self.api_base = str(ai_cfg.get("api_base", "")).strip().rstrip("/")
        self.api_key = str(ai_cfg.get("api_key", "")).strip()
        self.auth_mode = str(ai_cfg.get("auth_mode", "")).strip()
        self.model = str(ai_cfg.get("model", "MiniCPM-V-4.7-35B-A3B")).strip()
        self.timeout_s = max(2.0, float(ai_cfg.get("timeout_s", 12.0)))
        self.daily_budget = max(0, int(ai_cfg.get("daily_vlm_budget", 100)))
        if self.api_key:
            self.device_signer = None
        elif self.auth_mode == "modelbest_devsig":
            if self.device_signer is None:
                self.device_signer = load_modelbest_signer()
        else:
            self.device_signer = None
        self.last_degraded = False

    @property
    def configured(self) -> bool:
        return bool(self.api_base and (self.api_key or self.device_signer is not None))

    def calls_today(self) -> int:
        with self._lock:
            today = date.today().isoformat()
            if today != self._budget_date:
                self._budget_date = today
                self._calls_today = 0
            return self._calls_today

    def _consume_budget(self) -> bool:
        with self._lock:
            today = date.today().isoformat()
            if today != self._budget_date:
                self._budget_date = today
                self._calls_today = 0
            if self._calls_today >= self.daily_budget:
                return False
            self._calls_today += 1
            return True

    def verify_frame(
        self,
        jpeg_bytes: bytes | None,
        prompt: str,
        context: dict[str, Any] | None = None,
        fallback_speech: str = "",
    ) -> VLMDecision:
        """Analyze one keyframe via VLM; degrade cleanly when offline or over budget."""
        if not self.configured:
            self.last_degraded = True
            return VLMDecision(
                confirmed=False,
                summary="未配置云端 VLM，保持 L1 局域网规则模式",
                speech=fallback_speech,
                degraded=True,
                reason="unconfigured",
            )

        if not jpeg_bytes:
            return VLMDecision(
                confirmed=False,
                summary="无法获取关键帧图像",
                speech="",
                degraded=True,
                reason="empty_frame",
            )

        if not self._consume_budget():
            self.last_degraded = True
            return VLMDecision(
                confirmed=False,
                summary="今日 VLM 复核额度已达上限",
                speech=fallback_speech,
                degraded=True,
                reason="budget_exhausted",
            )

        b64_img = base64.b64encode(jpeg_bytes).decode("ascii")
        ctx_text = f"\n当前家居状态上下文: {json.dumps(context, ensure_ascii=False)}" if context else ""
        content = [
            {"type": "text", "text": f"{prompt}{ctx_text}"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
        ]

        try:
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": "你是客厅智能家居空间理解助手。请严格返回 JSON: {\"confirmed\": bool, \"summary\": string, \"speech\": string, \"actions\": []}",
                    },
                    {"role": "user", "content": content},
                ],
                "temperature": 0.2,
                "max_tokens": 300,
            }
            resp = post_chat_completions(
                self.session,
                api_base=self.api_base,
                payload=payload,
                timeout_s=self.timeout_s,
                api_key=self.api_key,
                device_signer=self.device_signer,
            )
            data = resp.json()
            msg_text = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            parsed = _parse_json_payload(msg_text)
            self.last_degraded = False
            return VLMDecision(
                confirmed=bool(parsed.get("confirmed", False)),
                summary=str(parsed.get("summary") or msg_text[:120] or "已完成画面复核"),
                speech=str(parsed.get("speech") or fallback_speech),
                actions=list(parsed.get("actions") or []),
                degraded=False,
            )
        except Exception as exc:
            logger.warning("VLM verification failed (%s); degrading cleanly", exc)
            self.last_degraded = True
            return VLMDecision(
                confirmed=False,
                summary=f"云端 VLM 复核超时或不可达（已降级）",
                speech=fallback_speech,
                degraded=True,
                reason=str(exc),
            )
