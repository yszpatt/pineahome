"""Two-tier voice intent agent: deterministic offline Chinese rules + LLM/VLM tool calling."""
from dataclasses import dataclass, field
import json
import logging
import re
from typing import Any

import requests

from core.modelbest_auth import load_modelbest_signer, post_chat_completions
from core.state_store import StateStore
from ha.tools import HAToolExecutor, TOOL_SCHEMAS
from vision.vlm_client import is_cloud_upload_allowed

logger = logging.getLogger(__name__)

VISUAL_KEYWORDS = ("看", "画面", "沙发上", "宠物", "猫", "狗", "窗户", "门口", "有人", "客厅里")


@dataclass
class IntentResult:
    handled: bool
    reply: str
    mode: str = "rule"  # rule | llm | error
    actions: list[dict[str, Any]] = field(default_factory=list)
    needs_confirmation: bool = False


class VoiceIntentAgent:
    """Resolves Chinese voice commands locally first, then falls back to multimodal LLM."""

    def __init__(
        self,
        cfg: dict[str, Any],
        ha_tools: HAToolExecutor,
        state_store: StateStore,
        vision_pipeline: Any = None,
        session: requests.Session | None = None,
        device_signer: Any = None,
        event_store: Any = None,
        vlm_client: Any = None,
        ws_connect: Any = None,
        scene_trigger: Any = None,
    ) -> None:
        self.cfg = cfg
        self.tools = ha_tools
        self.scene_trigger = scene_trigger
        self.store = state_store
        self.vision = vision_pipeline
        self.event_store = event_store
        self.vlm_client = vlm_client
        self.session = session or requests.Session()
        self._ws_connect = ws_connect
        if self._ws_connect is None and vlm_client is not None:
            self._ws_connect = getattr(vlm_client, "realtime_connect_fn", None)
        self._last_o5_error = ""

        ai_cfg = cfg.get("ai", {})
        self.protocol = str(
            ai_cfg.get("protocol", "o5_realtime") or "o5_realtime"
        ).strip().lower()
        self.realtime_url = str(ai_cfg.get("realtime_url", "") or "").strip()
        self.api_base = str(ai_cfg.get("api_base", "")).strip().rstrip("/")
        self.api_key = str(ai_cfg.get("api_key", "")).strip()
        self.auth_mode = str(ai_cfg.get("auth_mode", "")).strip()
        self.model = str(ai_cfg.get("model", "MiniCPM-V-4.7-35B-A3B")).strip()
        self.fallback_http_model = str(
            ai_cfg.get("fallback_http_model", "MiniCPM-V-4.7-35B-A3B") or ""
        ).strip()
        self.timeout_s = max(2.0, float(ai_cfg.get("timeout_s", 12.0)))

        self.device_signer = device_signer
        if self.device_signer is None and not self.api_key and self.auth_mode == "modelbest_devsig":
            self.device_signer = load_modelbest_signer()

        self._device_aliases = self._build_device_aliases()
        self._scene_aliases = self._build_scene_aliases()

    def apply_config(self, cfg: dict[str, Any]) -> None:
        """Hot-reload AI credentials, model, and device/scene voice aliases."""
        self.cfg = cfg
        ai_cfg = cfg.get("ai", {})
        self.protocol = str(
            ai_cfg.get("protocol", "o5_realtime") or "o5_realtime"
        ).strip().lower()
        self.realtime_url = str(ai_cfg.get("realtime_url", "") or "").strip()
        self.api_base = str(ai_cfg.get("api_base", "")).strip().rstrip("/")
        self.api_key = str(ai_cfg.get("api_key", "")).strip()
        self.auth_mode = str(ai_cfg.get("auth_mode", "")).strip()
        self.model = str(ai_cfg.get("model", "MiniCPM-V-4.7-35B-A3B")).strip()
        self.fallback_http_model = str(
            ai_cfg.get("fallback_http_model", "MiniCPM-V-4.7-35B-A3B") or ""
        ).strip()
        self.timeout_s = max(2.0, float(ai_cfg.get("timeout_s", 12.0)))
        if self.api_key:
            self.device_signer = None
        elif self.auth_mode == "modelbest_devsig":
            if self.device_signer is None:
                self.device_signer = load_modelbest_signer()
        else:
            self.device_signer = None
        self._device_aliases = self._build_device_aliases()
        self._scene_aliases = self._build_scene_aliases()

    def set_ws_connect(self, connect_fn: Any) -> None:
        self._ws_connect = connect_fn

    def _resolve_ws_connect(self) -> Any:
        if self._ws_connect is not None:
            return self._ws_connect
        if self.vlm_client is not None:
            fn = getattr(self.vlm_client, "realtime_connect_fn", None)
            if fn is not None:
                self._ws_connect = fn
                return fn
        return None

    def _safe_http_model(self) -> str:
        """Return a chat-completions model id; never send a realtime model to HTTP."""
        cand = self.fallback_http_model if self.protocol == "o5_realtime" else self.model
        text = str(cand or "").strip()
        low = text.lower()
        leaf = low.rsplit("/", 1)[-1]
        blocked_exact = ("minicpm-o-5.5", "minicpm-o-5.0", "minicpm-o5-realtime")
        if (
            not text
            or not leaf
            or low in blocked_exact
            or leaf in blocked_exact
            or low.startswith("minicpm-o-5.")
            or leaf.startswith("minicpm-o-5.")
            or low.endswith("-realtime")
            or leaf.endswith("-realtime")
        ):
            return ""
        return text

    @property
    def llm_configured(self) -> bool:
        endpoint_ok = bool((self.realtime_url or self.api_base) if self.protocol == "o5_realtime" else self.api_base)
        return bool(endpoint_ok and (self.api_key or self.device_signer is not None))

    def _build_device_aliases(self) -> list[tuple[str, dict[str, Any]]]:
        pairs: list[tuple[str, dict[str, Any]]] = []
        for room in self.cfg.get("rooms", []):
            room_name = str(room.get("name", ""))
            for dev in room.get("devices", []):
                info = dict(dev)
                info["room_name"] = room_name
                names = [str(dev.get("name", ""))] + [str(a) for a in dev.get("aliases", [])]
                for alias in names:
                    a = alias.strip()
                    if a:
                        pairs.append((a, info))
        pairs.sort(key=lambda x: len(x[0]), reverse=True)
        return pairs

    def _build_scene_aliases(self) -> list[tuple[str, dict[str, Any]]]:
        pairs: list[tuple[str, dict[str, Any]]] = []
        for sc in self.cfg.get("scenes", []):
            names = [str(sc.get("name", ""))] + [str(a) for a in sc.get("aliases", [])]
            for alias in names:
                a = alias.strip()
                if a:
                    pairs.append((a, dict(sc)))
        pairs.sort(key=lambda x: len(x[0]), reverse=True)
        return pairs

    def handle_text(self, text: str) -> IntentResult:
        query = (text or "").strip()
        if not query:
            return IntentResult(handled=False, reply="没有听清，请再说一次", mode="rule")

        # Tier 1: Deterministic fast Chinese rule parser (works completely offline from internet)
        rule_res = self._try_rule_intent(query)
        if rule_res is not None:
            return rule_res

        # Tier 2: Multimodal LLM with HA Tool Calling
        if self.llm_configured:
            return self._run_llm_intent(query)

        return IntentResult(
            handled=False,
            reply=f"暂未匹配到指令“{query}”，可在系统配置中接入 MiniCPM API 处理复杂语义。",
            mode="rule",
        )

    def _try_rule_intent(self, text: str) -> IntentResult | None:
        # 1. Privacy mode
        if "隐私" in text:
            if any(w in text for w in ("关闭", "退出", "取消", "恢复")):
                self.tools.execute("device_set_privacy_mode", {"enabled": False})
                return IntentResult(handled=True, reply="已关闭隐私模式，恢复客厅感知", mode="rule")
            if any(w in text for w in ("打开", "开启", "进入")):
                self.tools.execute("device_set_privacy_mode", {"enabled": True})
                return IntentResult(handled=True, reply="已开启硬件级隐私模式，摄像头已关闭", mode="rule")

        # 2. Fill light
        if "补光灯" in text:
            if any(w in text for w in ("关", "灭")):
                self.tools.execute("device_set_fill_light", {"duty": 0})
                return IntentResult(handled=True, reply="已关闭正面补光灯", mode="rule")
            pct_match = re.search(r"(\d{1,3})\s*%?", text)
            duty = int(pct_match.group(1)) if pct_match else 60
            duty = max(10, min(100, duty))
            self.tools.execute("device_set_fill_light", {"duty": duty})
            return IntentResult(handled=True, reply=f"已将补光灯亮度调至 {duty}%", mode="rule")

        # 3. All lights batch control
        if any(p in text for p in ("所有灯", "全部灯", "全屋灯", "全关灯")):
            turn_on = any(w in text for w in ("打开", "开启", "全开")) and "全关" not in text
            lights = [
                dev["entity_id"]
                for room in self.cfg.get("rooms", [])
                for dev in room.get("devices", [])
                if dev.get("type") == "light"
            ]
            for eid in lights:
                self.tools.execute("ha_control_light", {"entity_id": eid, "on": turn_on})
            verb = "打开" if turn_on else "关闭"
            return IntentResult(handled=True, reply=f"已{verb}全部 {len(lights)} 盏灯", mode="rule")

        # 4. Scenes
        for alias, sc in self._scene_aliases:
            if alias in text:
                if callable(self.scene_trigger):
                    res = self.scene_trigger(sc["id"], "voice")
                else:
                    res = self.tools.execute("ha_trigger_scene", {"scene_id": sc["id"], "source": "voice"})
                if res.get("ok"):
                    if res.get("warnings") and res.get("message"):
                        return IntentResult(handled=True, reply=str(res["message"]), mode="rule")
                    return IntentResult(handled=True, reply=f"已为您切换到{sc['name']}", mode="rule")
                return IntentResult(
                    handled=True,
                    reply=f"触发{sc['name']}失败：{res.get('message') or res.get('error')}",
                    mode="rule",
                )

        # 5. Individual configured devices
        for alias, dev in self._device_aliases:
            if alias not in text:
                continue
            eid = str(dev["entity_id"])
            dtype = str(dev.get("type", ""))
            dname = str(dev.get("name", alias))

            if dtype == "light":
                pct_m = re.search(r"(\d{1,3})\s*%", text)
                verb_text = text.replace(alias, "")
                if any(w in verb_text for w in ("关", "灭")) and "开" not in verb_text:
                    res = self.tools.execute("ha_control_light", {"entity_id": eid, "on": False})
                    reply = f"已关闭{dname}" if res.get("ok") else f"关闭{dname}失败：{res.get('error')}"
                    return IntentResult(handled=True, reply=reply, mode="rule")
                if pct_m:
                    brightness = int(pct_m.group(1))
                elif any(w in verb_text for w in ("调暗", "暗一点", "暗些", "柔和", "夜灯")):
                    brightness = 25
                elif any(w in verb_text for w in ("调亮", "亮一点", "亮些", "最亮", "明亮")):
                    brightness = 100
                elif any(w in verb_text for w in ("一半", "适中", "舒适")):
                    brightness = 60
                else:
                    brightness = None
                res = self.tools.execute(
                    "ha_control_light",
                    {"entity_id": eid, "on": True, "brightness_pct": brightness},
                )
                suffix = f"并调至 {brightness}%" if brightness else ""
                reply = f"已打开{dname}{suffix}" if res.get("ok") else f"操作{dname}失败：{res.get('error')}"
                return IntentResult(handled=True, reply=reply, mode="rule")

            if dtype == "climate":
                if any(w in text for w in ("关", "停")) and "打开" not in text:
                    res = self.tools.execute("ha_control_climate", {"entity_id": eid, "hvac_mode": "off"})
                    reply = f"已关闭{dname}" if res.get("ok") else f"关闭{dname}失败：{res.get('error')}"
                    return IntentResult(handled=True, reply=reply, mode="rule")

                temp_m = re.search(r"(\d{2}(?:\.\d)?)\s*[度℃]?", text)
                temp = float(temp_m.group(1)) if temp_m else None
                mode = None
                if "制冷" in text:
                    mode = "cool"
                elif "制热" in text:
                    mode = "heat"
                elif "除湿" in text:
                    mode = "dry"
                elif "自动" in text:
                    mode = "auto"
                res = self.tools.execute(
                    "ha_control_climate",
                    {"entity_id": eid, "hvac_mode": mode, "temperature": temp},
                )
                detail = f"设为 {temp:g}℃" if temp is not None else "已开启"
                reply = f"{dname}{detail}" if res.get("ok") else f"调节{dname}失败：{res.get('error')}"
                return IntentResult(handled=True, reply=reply, mode="rule")

            if dtype == "cover":
                if any(w in text for w in ("停", "暂停")):
                    action, verb = "stop", "已暂停"
                elif any(w in text for w in ("关", "拉上", "合上")):
                    action, verb = "close", "正在关闭"
                else:
                    action, verb = "open", "正在打开"
                res = self.tools.execute("ha_control_cover", {"entity_id": eid, "action": action})
                reply = f"{verb}{dname}" if res.get("ok") else f"控制{dname}失败：{res.get('error')}"
                return IntentResult(handled=True, reply=reply, mode="rule")

            if dtype == "lock":
                if any(w in text for w in ("开", "解锁")):
                    res = self.tools.execute(
                        "ha_call_service",
                        {"domain": "lock", "service": "unlock", "entity_id": eid},
                    )
                    if res.get("status") == "needs_confirmation":
                        return IntentResult(
                            handled=True,
                            reply="门锁解锁属于高危操作，请在屏幕弹窗点击确认。",
                            mode="rule",
                            needs_confirmation=True,
                        )
                    return IntentResult(handled=True, reply=f"已解锁{dname}", mode="rule")
                res = self.tools.execute(
                    "ha_call_service",
                    {"domain": "lock", "service": "lock", "entity_id": eid},
                )
                return IntentResult(
                    handled=True,
                    reply=f"已上锁{dname}" if res.get("ok") else f"锁门失败：{res.get('error')}",
                    mode="rule",
                )

            if dtype == "switch":
                verb_text = text.replace(alias, "")
                svc = (
                    "turn_off"
                    if (any(w in verb_text for w in ("关", "停")) and "开" not in verb_text)
                    else "turn_on"
                )
                res = self.tools.execute(
                    "ha_call_service",
                    {"domain": "switch", "service": svc, "entity_id": eid},
                )
                verb = "关闭" if svc == "turn_off" else "打开"
                return IntentResult(
                    handled=True,
                    reply=f"已{verb}{dname}" if res.get("ok") else f"操作{dname}失败：{res.get('error')}",
                    mode="rule",
                )

        return None

    def _run_llm_intent(self, query: str) -> IntentResult:
        import base64

        snap = self.store.snapshot()
        rooms_ctx = [
            {
                "room": r["name"],
                "devices": [
                    {
                        "name": d["name"],
                        "entity_id": d["entity_id"],
                        "type": d["type"],
                        "state": (snap["entities"].get(d["entity_id"]) or {}).get("state", "unknown"),
                    }
                    for d in r.get("devices", [])
                ],
            }
            for r in self.cfg.get("rooms", [])
        ]
        scenes_ctx = [{"id": s["id"], "name": s["name"]} for s in self.cfg.get("scenes", [])]

        user_content: Any = query
        frames: list[bytes] = []
        arming_mode = str(
            (snap.get("vision_status") or {}).get("arming_mode")
            or (self.cfg.get("vision", {}).get("monitor", {}) or {}).get("arming_mode", "home")
            or "home"
        ).strip().lower()
        image_policy_note = ""
        if (
            self.vision is not None
            and not snap["privacy_mode"]
            and any(k in query for k in VISUAL_KEYWORDS)
        ):
            policy_url = (
                getattr(self.vlm_client, "policy_url", "")
                if self.vlm_client is not None
                else ""
            ) or self.api_base
            allowed, block_reason = is_cloud_upload_allowed(
                policy_url, self.cfg, arming_mode, "qa"
            )
            budget_ok = True
            if allowed and self.vlm_client is not None:
                try:
                    consumer = getattr(self.vlm_client, "try_consume_budget", None)
                    if callable(consumer):
                        budget_ok = bool(consumer(priority=0))
                    else:
                        budget_ok = bool(self.vlm_client._consume_budget(priority=0))
                except Exception:
                    # Fail-closed: any budget check error forbids attaching camera pixels.
                    budget_ok = False
            if not allowed or not budget_ok:
                image_policy_note = (
                    "\n当前出网策略或预算限制已禁止上传摄像头图像，请仅依据文字状态与近期事件回答，不要猜测画面。"
                )
            else:
                jpeg = self.vision.capture_jpeg_bytes()
                if jpeg:
                    jpeg_bytes = bytes(jpeg)
                    frames.append(jpeg_bytes)
                    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
                    user_content = [
                        {"type": "text", "text": query},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ]

        timeline_lines: list[str] = []
        if self.event_store is not None:
            try:
                timeline_lines = self.event_store.recent_text_timeline(limit=6, max_age_s=1800.0)
            except Exception:
                timeline_lines = []
        timeline_text = ""
        if timeline_lines:
            timeline_text = "\n近期视觉事件时间线:\n" + "\n".join(timeline_lines)

        system_text = (
            "你是客厅桌面智能家居中控助手 PineaHome。请优先通过工具调用控制设备或查询状态，"
            "并用简洁友好的中文回复（不超过40字）。\n"
            f"房间与设备列表: {json.dumps(rooms_ctx, ensure_ascii=False)}\n"
            f"可用场景: {json.dumps(scenes_ctx, ensure_ascii=False)}"
            f"{timeline_text}{image_policy_note}"
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_content},
        ]

        executed_actions: list[dict[str, Any]] = []
        if self.protocol == "o5_realtime":
            o5_res = self._run_o5_short_intent(query, frames, system_text)
            if o5_res is not None:
                return o5_res
            http_model = self._safe_http_model()
            if not self.api_base or not (self.api_key or self.device_signer is not None) or not http_model:
                logger.warning(
                    "o5 short QA failed and HTTP fallback is unavailable (api_base=%s fallback_http_model=%r)",
                    bool(self.api_base),
                    http_model,
                )
                return IntentResult(
                    handled=False,
                    reply="云端对话暂时不可用：o5 实时问答失败，且未配置可用的兼容 HTTP 回退模型 (ai.fallback_http_model)",
                    mode="error",
                    actions=executed_actions,
                )
        else:
            http_model = self._safe_http_model()
            if not http_model:
                return IntentResult(
                    handled=False,
                    reply="云端对话暂时不可用：当前模型不能用于 /chat/completions，请配置兼容 HTTP 模型",
                    mode="error",
                    actions=executed_actions,
                )
        ai_cfg = self.cfg.get("ai", {}) if isinstance(self.cfg, dict) else {}
        caps = ai_cfg.get("capabilities") if isinstance(ai_cfg, dict) else {}
        if not isinstance(caps, dict):
            caps = {}
        cap_max_tokens = max(1, int(caps.get("max_tokens", 350) or 350))
        cap_tokens_field = str(caps.get("max_tokens_field", "max_tokens") or "max_tokens").strip()
        if cap_tokens_field not in ("max_tokens", "max_completion_tokens"):
            cap_tokens_field = "max_tokens"
        cap_temp_raw = caps.get("temperature", 0.2)
        if cap_temp_raw is None or (isinstance(cap_temp_raw, str) and cap_temp_raw.strip() == ""):
            cap_temperature: float | None = None
        else:
            try:
                cap_temperature = float(cap_temp_raw)
            except (TypeError, ValueError):
                cap_temperature = 0.2

        try:
            for _ in range(3):
                payload: dict[str, Any] = {
                    "model": http_model,
                    "messages": messages,
                    "tools": TOOL_SCHEMAS,
                }
                payload[cap_tokens_field] = cap_max_tokens
                if cap_temperature is not None:
                    payload["temperature"] = cap_temperature
                resp = post_chat_completions(
                    self.session,
                    api_base=self.api_base,
                    payload=payload,
                    timeout_s=self.timeout_s,
                    api_key=self.api_key,
                    device_signer=self.device_signer,
                )
                msg = resp.json().get("choices", [{}])[0].get("message", {})
                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    reply = str(msg.get("content") or "已处理完成").strip()
                    return IntentResult(handled=True, reply=reply, mode="llm", actions=executed_actions)

                messages.append(msg)
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    tname = str(fn.get("name", ""))
                    raw_args = fn.get("arguments", "{}")
                    try:
                        targs = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except ValueError:
                        targs = {}
                    res = self.tools.execute(tname, targs)
                    executed_actions.append({"tool": tname, "args": targs, "result": res})
                    if res.get("status") == "needs_confirmation":
                        return IntentResult(
                            handled=True,
                            reply=str(res.get("message") or "请在屏幕确认高危操作"),
                            mode="llm",
                            actions=executed_actions,
                            needs_confirmation=True,
                        )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", tname),
                            "content": json.dumps(res, ensure_ascii=False),
                        }
                    )

            return IntentResult(
                handled=True,
                reply="已为您执行相关操作",
                mode="llm",
                actions=executed_actions,
            )
        except Exception as exc:
            logger.warning("LLM intent error: %s", exc)
            return IntentResult(
                handled=False,
                reply=f"云端对话暂时不可用：{exc}",
                mode="error",
                actions=executed_actions,
            )

    def _run_o5_short_intent(
        self,
        query: str,
        frames: list[bytes],
        system_prompt: str,
    ) -> IntentResult | None:
        """Run a short generate_audio=false o5 WS session for voice/vision QA."""
        try:
            from voice.o5_realtime_session import O5OneShotVisionClient

            def _privacy_guard() -> bool:
                try:
                    return bool(self.store.snapshot().get("privacy_mode", False))
                except Exception:
                    return True

            client = O5OneShotVisionClient(
                self.cfg,
                device_signer=self.device_signer,
                connect_fn=self._resolve_ws_connect(),
                privacy_guard=_privacy_guard,
            )
            res = client.run(
                query,
                frames,
                system_prompt=system_prompt,
                timeout_s=self.timeout_s,
                generate_audio=False,
            )
            text = str(res.get("text", "") or "").strip()
            if not text:
                raise RuntimeError("o5 短会话未返回文本")
            return IntentResult(handled=True, reply=text, mode="llm")
        except Exception as exc:
            self._last_o5_error = str(exc)
            logger.warning("o5 short QA failed (%s)", exc)
            return None
