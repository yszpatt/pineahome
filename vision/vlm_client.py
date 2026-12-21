"""L2 cloud/LAN MiniCPM-V/o multimodal verification client with daily budget control."""
import base64
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date
import ipaddress
import json
import logging
import re
import threading
from typing import Any
from urllib.parse import urlparse

import requests

from core.modelbest_auth import load_modelbest_signer, post_chat_completions

logger = logging.getLogger(__name__)

_IPV4_LOCAL_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
)
_IPV6_LOCAL_NETWORKS = (
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)
_QA_TASK_TYPES = frozenset({"qa", "ask", "manual", "manual_review"})
_GUARD_TASK_TYPES = frozenset({"alert_verify", "guard"})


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


def is_lan_endpoint(api_base: str) -> bool:
    """Return True when `api_base` targets localhost or a private/LAN address."""
    raw = str(api_base or "").strip()
    if not raw:
        return False
    host = ""
    if "://" in raw:
        try:
            host = (urlparse(raw).hostname or "").strip().lower()
        except ValueError:
            return False
    else:
        candidate = raw.strip("[]").strip().lower()
        try:
            ipaddress.ip_address(candidate)
            host = candidate
        except ValueError:
            try:
                host = (urlparse("http://" + raw).hostname or "").strip().lower()
            except ValueError:
                return False
    if not host:
        return False
    if host == "localhost" or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if isinstance(ip, ipaddress.IPv4Address):
        if any(ip in net for net in _IPV4_LOCAL_NETWORKS):
            return True
        return bool(ip.is_loopback or ip.is_link_local)
    if isinstance(ip, ipaddress.IPv6Address):
        if any(ip in net for net in _IPV6_LOCAL_NETWORKS):
            return True
        return bool(ip.is_loopback or ip.is_link_local)
    return False


def is_cloud_upload_allowed(
    api_base: str,
    cfg: dict[str, Any],
    arming_mode: str,
    task_type: str,
) -> tuple[bool, str]:
    """Decide whether camera pixels may be uploaded for this task under privacy policy.

    Returns ``(allowed, reason)``. LAN/private endpoints never leave the local
    network and are always allowed; cloud endpoints follow the configured policy,
    with per-arming-mode overrides when ``cloud_upload_policy == "by_mode"``.
    """
    if is_lan_endpoint(api_base):
        return True, "lan_local"

    vision_cfg = cfg.get("vision", {}) if isinstance(cfg, dict) else {}
    privacy = vision_cfg.get("privacy", {}) if isinstance(vision_cfg, dict) else {}
    if not isinstance(privacy, dict):
        privacy = {}
    base_policy = str(privacy.get("cloud_upload_policy", "by_mode") or "by_mode").strip().lower()
    if base_policy == "by_mode":
        mode_map = privacy.get("mode_upload_policy")
        if not isinstance(mode_map, dict):
            mode_map = {}
        mode_key = str(arming_mode or "home").strip().lower()
        policy = str(mode_map.get(mode_key, "guard_and_ask") or "guard_and_ask").strip().lower()
        if policy == "by_mode":
            policy = "guard_and_ask"
    else:
        policy = base_policy

    task = str(task_type or "alert_verify").strip().lower()
    is_qa = task in _QA_TASK_TYPES
    is_guard = task in _GUARD_TASK_TYPES

    if policy == "off":
        return False, "policy_off"
    if policy == "ask_only":
        if is_qa:
            return True, "allowed_ask_only"
        return False, "ask_only_blocks_background"
    if policy == "guard_and_ask":
        if is_qa or is_guard:
            return True, "allowed_guard_and_ask"
        return False, "guard_policy_blocks_proactive"
    return False, f"unknown_policy:{policy}"


def _load_capabilities(ai_cfg: dict[str, Any]) -> dict[str, Any]:
    caps = ai_cfg.get("capabilities") if isinstance(ai_cfg, dict) else None
    if not isinstance(caps, dict):
        caps = {}
    temp = caps.get("temperature", 0.2)
    if temp is None or (isinstance(temp, str) and temp.strip() == ""):
        temp_val: float | None = None
    else:
        try:
            temp_val = float(temp)
        except (TypeError, ValueError):
            temp_val = 0.2
    max_tokens_field = str(caps.get("max_tokens_field", "max_tokens") or "max_tokens").strip()
    if max_tokens_field not in ("max_tokens", "max_completion_tokens"):
        max_tokens_field = "max_tokens"
    json_mode = str(caps.get("json_mode", "prompt") or "prompt").strip().lower()
    if json_mode not in ("prompt", "json_object"):
        json_mode = "prompt"
    return {
        "multi_image": bool(caps.get("multi_image", True)),
        "max_frames": max(1, int(caps.get("max_frames", 3) or 3)),
        "json_mode": json_mode,
        "max_tokens": max(1, int(caps.get("max_tokens", 350) or 350)),
        "max_tokens_field": max_tokens_field,
        "temperature": temp_val,
    }


class VLMClient:
    """OpenAI-compatible multimodal client for MiniCPM-V / MiniCPM-o keyframe checks."""

    def __init__(
        self,
        cfg: dict[str, Any],
        session: requests.Session | None = None,
        device_signer: Any = None,
        *,
        realtime_connect_fn: Any = None,
        privacy_check: Any = None,
    ) -> None:
        ai_cfg = cfg.get("ai", {}) if isinstance(cfg, dict) else {}
        self._cfg_lock = threading.Lock()
        self._cfg: dict[str, Any] = deepcopy(cfg) if isinstance(cfg, dict) else {}
        self.api_base = str(ai_cfg.get("api_base", "")).strip().rstrip("/")
        self.realtime_url = str(ai_cfg.get("realtime_url", "")).strip()
        self.protocol = str(ai_cfg.get("protocol", "o5_realtime") or "o5_realtime").strip().lower()
        self.api_key = str(ai_cfg.get("api_key", "")).strip()
        self.auth_mode = str(ai_cfg.get("auth_mode", "")).strip()
        self.model = str(ai_cfg.get("model", "minicpm-o5-realtime")).strip()
        self.timeout_s = max(2.0, float(ai_cfg.get("timeout_s", 12.0)))
        self.daily_budget = max(0, int(ai_cfg.get("daily_vlm_budget", 100)))
        self.budget_reserve_pct = max(0, min(90, int(ai_cfg.get("budget_reserve_pct", 20) or 0)))
        self.capabilities = _load_capabilities(ai_cfg)
        self.realtime_connect_fn = realtime_connect_fn
        self.privacy_check = privacy_check

        self.device_signer = device_signer
        if self.device_signer is None and not self.api_key and self.auth_mode == "modelbest_devsig":
            self.device_signer = load_modelbest_signer()

        self.session = session or requests.Session()
        self._lock = threading.Lock()
        self._budget_date = date.today().isoformat()
        self._calls_today = 0
        self.last_degraded = False

    def apply_config(self, cfg: dict[str, Any]) -> None:
        """Hot-reload VLM endpoint, model, credentials, capabilities, and daily budget."""
        with self._cfg_lock:
            self._cfg = deepcopy(cfg) if isinstance(cfg, dict) else {}
            ai_cfg = cfg.get("ai", {}) if isinstance(cfg, dict) else {}
            self.api_base = str(ai_cfg.get("api_base", "")).strip().rstrip("/")
            self.realtime_url = str(ai_cfg.get("realtime_url", "")).strip()
            self.protocol = str(ai_cfg.get("protocol", "o5_realtime") or "o5_realtime").strip().lower()
            self.api_key = str(ai_cfg.get("api_key", "")).strip()
            self.auth_mode = str(ai_cfg.get("auth_mode", "")).strip()
            self.model = str(ai_cfg.get("model", "minicpm-o5-realtime")).strip()
            self.timeout_s = max(2.0, float(ai_cfg.get("timeout_s", 12.0)))
            self.daily_budget = max(0, int(ai_cfg.get("daily_vlm_budget", 100)))
            self.budget_reserve_pct = max(0, min(90, int(ai_cfg.get("budget_reserve_pct", 20) or 0)))
            self.capabilities = _load_capabilities(ai_cfg)
            if self.api_key:
                self.device_signer = None
            elif self.auth_mode == "modelbest_devsig":
                if self.device_signer is None:
                    self.device_signer = load_modelbest_signer()
            else:
                self.device_signer = None
            self.last_degraded = False

    @property
    def policy_url(self) -> str:
        if self.protocol == "o5_realtime":
            return self.realtime_url or self.api_base
        return self.api_base

    @property
    def configured(self) -> bool:
        endpoint = self.policy_url
        return bool(endpoint and (self.api_key or self.device_signer is not None))

    def calls_today(self) -> int:
        with self._lock:
            today = date.today().isoformat()
            if today != self._budget_date:
                self._budget_date = today
                self._calls_today = 0
            return self._calls_today

    def budget_remaining(self) -> int:
        return max(0, self.daily_budget - self.calls_today())

    def try_consume_budget(self, priority: int = 0) -> bool:
        """Atomically consume one VLM call from today's budget if allowed."""
        return self._consume_budget(priority)

    def refund_budget(self, n: int = 1) -> None:
        """Return unused budget units (e.g. after a failed o5 WS connect)."""
        with self._lock:
            today = date.today().isoformat()
            if today != self._budget_date:
                return
            self._calls_today = max(0, self._calls_today - max(0, int(n)))

    def _consume_budget(self, priority: int = 1) -> bool:
        with self._lock:
            today = date.today().isoformat()
            if today != self._budget_date:
                self._budget_date = today
                self._calls_today = 0
            if self._calls_today >= self.daily_budget:
                return False
            # Reserve the tail percentage of daily budget for P0/P1 tasks.
            if int(priority) >= 2 and self.budget_reserve_pct > 0:
                low_limit = (self.daily_budget * (100 - self.budget_reserve_pct)) // 100
                if self._calls_today >= low_limit:
                    return False
            self._calls_today += 1
            return True

    def analyze_scene(
        self,
        frames: list[tuple[str, bytes]],
        prompt: str,
        context: dict[str, Any] | None = None,
        *,
        task_type: str = "alert_verify",
        priority: int = 1,
        arming_mode: str = "home",
        fallback_speech: str = "",
    ) -> VLMDecision:
        """Analyze one or more keyframes via VLM with capabilities and budget control."""
        if not self.configured:
            self.last_degraded = True
            return VLMDecision(
                confirmed=False,
                summary="未配置云端 VLM，保持 L1 局域网规则模式",
                speech=fallback_speech,
                degraded=True,
                reason="unconfigured",
            )

        with self._cfg_lock:
            cfg_snapshot = self._cfg
            api_base = self.api_base
            protocol = self.protocol
            realtime_url = self.realtime_url
        policy_url = (realtime_url or api_base) if protocol == "o5_realtime" else api_base
        allowed, policy_reason = is_cloud_upload_allowed(
            policy_url, cfg_snapshot, arming_mode, task_type
        )
        if not allowed:
            self.last_degraded = True
            return VLMDecision(
                confirmed=False,
                summary=f"出网策略已禁止上传画面（{policy_reason}），保持本地规则处理",
                speech=fallback_speech,
                degraded=True,
                reason=policy_reason,
            )

        clean_frames: list[tuple[str, bytes]] = []
        for item in frames or []:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            tag, data = item[0], item[1]
            if isinstance(data, (bytes, bytearray)) and len(data) > 0:
                clean_frames.append((str(tag), bytes(data)))
        if not clean_frames:
            return VLMDecision(
                confirmed=False,
                summary="无法获取关键帧图像",
                speech="",
                degraded=True,
                reason="empty_frame",
            )

        if self.privacy_check is not None:
            try:
                if bool(self.privacy_check()):
                    self.last_degraded = True
                    return VLMDecision(
                        confirmed=False,
                        summary="隐私模式已开启，禁止上传画面",
                        speech=fallback_speech,
                        degraded=True,
                        reason="privacy_mode",
                    )
            except Exception:
                self.last_degraded = True
                return VLMDecision(
                    confirmed=False,
                    summary="隐私状态检查失败，已禁止上传画面",
                    speech=fallback_speech,
                    degraded=True,
                    reason="privacy_check_failed",
                )

        caps = self.capabilities
        if not caps.get("multi_image", True):
            clean_frames = clean_frames[-1:]
        max_frames = max(1, int(caps.get("max_frames", 3)))
        clean_frames = clean_frames[-max_frames:]

        if not self._consume_budget(priority):
            self.last_degraded = True
            return VLMDecision(
                confirmed=False,
                summary="今日 VLM 复核额度已达上限",
                speech=fallback_speech,
                degraded=True,
                reason="budget_exhausted",
            )

        ctx_text = f"\n当前家居状态上下文: {json.dumps(context, ensure_ascii=False)}" if context else ""
        if protocol == "o5_realtime":
            return self._analyze_scene_o5(
                cfg_snapshot=cfg_snapshot,
                clean_frames=clean_frames,
                prompt=prompt,
                ctx_text=ctx_text,
                context=context,
                fallback_speech=fallback_speech,
            )

        content: list[dict[str, Any]] = [{"type": "text", "text": f"{prompt}{ctx_text}"}]
        for _tag, jpeg_bytes in clean_frames:
            b64_img = base64.b64encode(jpeg_bytes).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                }
            )

        try:
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": "你是客厅智能家居空间理解助手。请严格返回 JSON: {\"confirmed\": bool, \"summary\": string, \"speech\": string, \"actions\": []}",
                    },
                    {"role": "user", "content": content},
                ],
            }
            if caps.get("json_mode") == "json_object":
                payload["response_format"] = {"type": "json_object"}
            max_tokens_field = str(caps.get("max_tokens_field", "max_tokens"))
            payload[max_tokens_field] = max(1, int(caps.get("max_tokens", 350)))
            temp = caps.get("temperature")
            if temp is not None:
                payload["temperature"] = float(temp)

            resp = post_chat_completions(
                self.session,
                api_base=api_base,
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
                summary="云端 VLM 复核超时或不可达（已降级）",
                speech=fallback_speech,
                degraded=True,
                reason=str(exc),
            )

    def _analyze_scene_o5(
        self,
        *,
        cfg_snapshot: dict[str, Any],
        clean_frames: list[tuple[str, bytes]],
        prompt: str,
        ctx_text: str,
        context: dict[str, Any] | None,
        fallback_speech: str,
    ) -> VLMDecision:
        """Run a short generate_audio=false o5 realtime session for L2 JSON verification."""
        if self.privacy_check is not None:
            try:
                if bool(self.privacy_check()):
                    self.last_degraded = True
                    return VLMDecision(
                        confirmed=False,
                        summary="隐私模式已开启，禁止上传画面",
                        speech=fallback_speech,
                        degraded=True,
                        reason="privacy_mode",
                    )
            except Exception:
                self.last_degraded = True
                return VLMDecision(
                    confirmed=False,
                    summary="隐私状态检查失败，已禁止上传画面",
                    speech=fallback_speech,
                    degraded=True,
                    reason="privacy_check_failed",
                )
        client_cls = globals().get("O5OneShotVisionClient")
        if client_cls is None:
            from voice.o5_realtime_session import O5OneShotVisionClient as client_cls

        ai_cfg = cfg_snapshot.get("ai", {}) if isinstance(cfg_snapshot, dict) else {}
        rt = ai_cfg.get("realtime") if isinstance(ai_cfg, dict) else {}
        pv = str((rt or {}).get("protocol_version", "5") or "5")
        client = client_cls(
            cfg_snapshot,
            device_signer=self.device_signer,
            connect_fn=self.realtime_connect_fn,
            privacy_guard=self.privacy_check,
            model=self.model,
            realtime_url=self.realtime_url or None,
            api_key=self.api_key,
            auth_mode=self.auth_mode,
            protocol_version=pv,
        )
        frames = [jpeg for _tag, jpeg in clean_frames]
        try:
            res = client.run(
                f"{prompt}{ctx_text}",
                frames,
                context=context,
                timeout_s=self.timeout_s,
            )
            msg_text = str(res.get("text", "") or "")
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
            logger.warning("o5 Vision verification failed (%s); degrading cleanly", exc)
            self.last_degraded = True
            return VLMDecision(
                confirmed=False,
                summary="云端 VLM 复核超时或不可达（已降级）",
                speech=fallback_speech,
                degraded=True,
                reason=str(exc),
            )

    def verify_frame(
        self,
        jpeg_bytes: bytes | None,
        prompt: str,
        context: dict[str, Any] | None = None,
        fallback_speech: str = "",
        *,
        arming_mode: str = "home",
        task_type: str = "alert_verify",
        priority: int = 1,
    ) -> VLMDecision:
        """Backward-compatible single-frame wrapper around `analyze_scene()`."""
        frames = [("frame", jpeg_bytes)] if jpeg_bytes else []
        return self.analyze_scene(
            frames,
            prompt,
            context,
            task_type=task_type,
            priority=priority,
            arming_mode=arming_mode,
            fallback_speech=fallback_speech,
        )


def __getattr__(name: str) -> Any:
    if name == "O5OneShotVisionClient":
        from voice.o5_realtime_session import O5OneShotVisionClient

        return O5OneShotVisionClient
    raise AttributeError(name)
