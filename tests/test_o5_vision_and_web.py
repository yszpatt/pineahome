"""Tests for o5 config, one-shot vision VLM, diagnostics probe, and Web tab-ai APIs."""
from __future__ import annotations

import base64
from copy import deepcopy
import json
from pathlib import Path
import stat
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    APP_DIR,
    deep_merge,
    get_secret_status,
    load_config,
    sanitize_config_for_api,
    save_local_config,
    validate_config,
)
from core.state_store import StateStore
from main import PineaHomeController
from vision.vlm_client import VLMClient
from web.diagnostics import probe_o5_realtime
from web.server import WebAdminServer


class MockWS:
    def __init__(self, responder=None) -> None:
        self.sent: list[dict] = []
        self.incoming: list = []
        self.responder = responder
        self.closed = False
        self.close_count = 0

    async def send(self, raw) -> None:
        data = json.loads(raw) if isinstance(raw, str) else raw
        self.sent.append(data)
        if self.responder is not None:
            res = self.responder(self, data)
            if hasattr(res, "__await__"):
                await res

    async def recv(self):
        if self.incoming:
            item = self.incoming.pop(0)
            if isinstance(item, Exception):
                raise item
            return item if isinstance(item, str) else json.dumps(item)
        import asyncio

        await asyncio.sleep(60)
        return json.dumps({"type": "session.closed"})

    async def close(self) -> None:
        self.closed = True
        self.close_count += 1

    def of_type(self, kind: str) -> list[dict]:
        return [m for m in self.sent if m.get("type") == kind]


class MockConnector:
    def __init__(self, ws_factory) -> None:
        self.ws_factory = ws_factory
        self.ws_list: list[MockWS] = []
        self.calls: list[tuple[str, dict]] = []

    async def __call__(self, url: str, **kwargs):
        self.calls.append((url, dict(kwargs)))
        ws = self.ws_factory(len(self.ws_list))
        self.ws_list.append(ws)
        return ws


def _ready_responder(ws: MockWS, data: dict) -> None:
    if data.get("type") == "session.init":
        ws.incoming.append(
            json.dumps({"type": "session.created", "session_id": "sess-test"})
        )


def _vision_responder(text: str):
    def _resp(ws: MockWS, data: dict) -> None:
        kind = data.get("type")
        if kind == "session.init":
            ws.incoming.append(
                json.dumps({"type": "session.created", "session_id": "sess-v"})
            )
        elif kind == "input.append":
            ws.incoming.append(
                {"type": "response.output.delta", "kind": "text", "text": text}
            )
            ws.incoming.append({"type": "response.output.delta", "kind": "listen"})

    return _resp


def _http_call(
    url: str,
    method: str = "GET",
    body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    raw_body = json.dumps(body).encode("utf-8") if body is not None else None
    req = Request(url, data=raw_body, method=method)
    provided = headers or {}
    has_ctype = any(k.lower() == "content-type" for k in provided)
    if raw_body is not None and not has_ctype:
        req.add_header("Content-Type", "application/json")
    for k, v in provided.items():
        req.add_header(k, v)
    try:
        with urlopen(req, timeout=5) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except HTTPError as err:
        try:
            return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()
        finally:
            err.close()


def _o5_cfg(extra: dict | None = None) -> dict:
    cfg = load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False)
    cfg = deep_merge(
        cfg,
        {
            "ai": {
                "protocol": "o5_realtime",
                "api_key": "sk-test-o5-key",
                "model": "MiniCPM-o-5.0",
                "realtime_url": "wss://api.modelbest.cn/v1/realtime",
                "timeout_s": 4.0,
                "daily_vlm_budget": 20,
                "realtime": {
                    "enabled": True,
                    "protocol_version": "5",
                    "omni_mode": "video",
                    "enable_video": True,
                    "video_jpeg_quality": 60,
                },
            },
            "vision": {"privacy": {"cloud_upload_policy": "by_mode"}},
        },
    )
    if extra:
        cfg = deep_merge(cfg, extra)
    return cfg


class O5ConfigTests(unittest.TestCase):
    def test_o5_defaults_and_validation_rules(self) -> None:
        cfg = load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False)
        ai = cfg["ai"]
        self.assertEqual(ai["protocol"], "o5_realtime")
        self.assertEqual(ai["model"], "MiniCPM-o-5.5")
        self.assertEqual(ai["realtime_url"], "wss://api.modelbest.cn/v1/realtime")
        rt = ai["realtime"]
        self.assertTrue(rt["enabled"])
        self.assertEqual(rt["mode"], "full_duplex")
        self.assertEqual(rt["omni_mode"], "video")
        self.assertEqual(rt["protocol_version"], "5")
        self.assertEqual(rt["audio_output_format"], "auto")
        self.assertEqual(rt["voice"], "builtin:zh-female-calm.wav")
        self.assertEqual(cfg["voice"]["tts_ref_audio"], "builtin:zh-female-calm.wav")
        self.assertEqual(rt["echo_mode"], "auto")
        self.assertEqual(rt["output_volume"], 0.65)
        self.assertFalse(rt["mic_gate_while_playing"])
        self.assertEqual(rt["gate_tail_ms"], 200)
        self.assertEqual(rt["idle_timeout_s"], 25)
        self.assertEqual(rt["max_session_s"], 180)
        self.assertTrue(rt["enable_video"])
        self.assertEqual(rt["video_jpeg_quality"], 60)
        self.assertTrue(rt["fallback_to_legacy_voice"])

        bad_overrides = [
            {"ai": {"protocol": "legacy"}},
            {"ai": {"realtime": {"mode": "audio_only"}}},
            {"ai": {"realtime": {"omni_mode": "3d"}}},
            {"ai": {"realtime": {"input_mode": "simplex"}}},
            {"ai": {"realtime": {"protocol_version": "9"}}},
            {"ai": {"realtime": {"echo_mode": "magic"}}},
            {"ai": {"realtime": {"output_volume": -0.1}}},
            {"ai": {"realtime": {"output_volume": 101}}},
            {"ai": {"realtime": {"idle_timeout_s": 0}}},
            {"ai": {"realtime": {"max_session_s": -1}}},
            {"ai": {"realtime": {"video_jpeg_quality": 29}}},
            {"ai": {"realtime": {"video_jpeg_quality": 86}}},
        ]
        for override in bad_overrides:
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    validate_config(deep_merge(cfg, override))

        ok = deep_merge(
            cfg,
            {
                "ai": {
                    "protocol": "o5_realtime",
                    "realtime": {
                        "omni_mode": "audio",
                        "input_mode": "full_duplex",
                        "protocol_version": "4",
                        "echo_mode": "half_duplex",
                        "output_volume": 0.5,
                        "idle_timeout_s": 10,
                        "max_session_s": 60,
                        "video_jpeg_quality": 45,
                        "fallback_to_legacy_voice": False,
                    },
                }
            },
        )
        validate_config(ok)

    def test_save_local_config_realtime_diff_secret_and_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_text = (APP_DIR / "config.yaml").read_text(encoding="utf-8")
            (root / "config.yaml").write_text(base_text, encoding="utf-8")
            cfg = load_config(root, picoclaw_dir=None, modelbest_dir=None)
            secret = "sk-o5-super-secret-123"
            cfg["ai"]["api_key"] = secret
            cfg["ai"]["realtime"]["echo_mode"] = "subband"
            cfg["ai"]["realtime"]["output_volume"] = 55
            cfg["ai"]["realtime"]["idle_timeout_s"] = 30
            cfg["ai"]["realtime"]["max_session_s"] = 120
            cfg["ai"]["realtime"]["video_jpeg_quality"] = 55
            cfg["ai"]["realtime"]["fallback_to_legacy_voice"] = False
            eff, warnings = save_local_config(root, cfg, picoclaw_dir=None, modelbest_dir=None)
            self.assertIsInstance(warnings, list)
            self.assertEqual(eff["ai"]["api_key"], secret)
            self.assertEqual(eff["ai"]["realtime"]["echo_mode"], "subband")
            self.assertAlmostEqual(eff["ai"]["realtime"]["output_volume"], 0.55)
            self.assertEqual(eff["ai"]["realtime"]["idle_timeout_s"], 30)
            self.assertFalse(eff["ai"]["realtime"]["fallback_to_legacy_voice"])
            local_path = root / "config.local.yaml"
            self.assertEqual(stat.S_IMODE(local_path.stat().st_mode), 0o600)
            self.assertEqual((root / "config.yaml").read_text(encoding="utf-8"), base_text)
            local_yaml = yaml.safe_load(local_path.read_text(encoding="utf-8"))
            self.assertEqual(local_yaml["ai"]["realtime"]["echo_mode"], "subband")
            self.assertNotIn("realtime_url", local_yaml["ai"])  # equal to base default -> omitted
            self.assertNotIn("protocol", local_yaml["ai"])  # equal to base default -> omitted
            reloaded = load_config(root, picoclaw_dir=None, modelbest_dir=None)
            self.assertEqual(reloaded["ai"]["realtime"]["video_jpeg_quality"], 55)
            self.assertEqual(reloaded["ai"]["realtime"]["max_session_s"], 120)
            sanitized = sanitize_config_for_api(reloaded)
            self.assertEqual(sanitized["ai"]["api_key"], "")
            self.assertNotIn(secret, json.dumps(sanitized))
            self.assertTrue(get_secret_status(reloaded)["ai.api_key"]["configured"])
            self.assertNotIn(secret, json.dumps(get_secret_status(reloaded)))

            # Invalid realtime config rejected without overwriting saved file
            before = local_path.read_text(encoding="utf-8")
            bad = deepcopy(reloaded)
            bad["ai"]["realtime"]["echo_mode"] = "bogus"
            with self.assertRaises(ValueError):
                save_local_config(root, bad, picoclaw_dir=None, modelbest_dir=None)
            self.assertEqual(local_path.read_text(encoding="utf-8"), before)


class O5VisionClientTests(unittest.TestCase):
    def test_o5_realtime_short_session_generate_audio_false_and_json_decision(self) -> None:
        cfg = _o5_cfg()
        ws = MockWS(
            _vision_responder(
                '{"confirmed": true, "summary": "猫咪在沙发", "speech": "请把猫抱下来"}'
            )
        )
        conn = MockConnector(lambda _i: ws)
        vlm = VLMClient(cfg, realtime_connect_fn=conn)
        dec = vlm.verify_frame(
            b"\xff\xd8frame-bytes\xff\xd9",
            "请判断沙发是否有猫",
            task_type="qa",
            fallback_speech="本地提示",
        )
        self.assertFalse(dec.degraded)
        self.assertTrue(dec.confirmed)
        self.assertEqual(dec.summary, "猫咪在沙发")
        self.assertEqual(dec.speech, "请把猫抱下来")
        self.assertEqual(vlm.calls_today(), 1)
        self.assertEqual(len(conn.calls), 1)
        url, kwargs = conn.calls[0]
        self.assertIn("model=MiniCPM-o-5.0", url)
        headers = kwargs.get("additional_headers") or kwargs.get("headers") or {}
        self.assertEqual(headers.get("Authorization"), "Bearer sk-test-o5-key")
        init = ws.of_type("session.init")[0]["payload"]
        self.assertFalse(init["config"]["generate_audio"])
        self.assertFalse(init["generate_audio"])
        self.assertEqual(init["protocolVersion"], "5")
        self.assertEqual(init["omniMode"], "video")
        input_msg = ws.of_type("input.append")[0]["input"]
        self.assertEqual(
            base64.b64decode(input_msg["video_frames"][0]),
            b"\xff\xd8frame-bytes\xff\xd9",
        )
        self.assertEqual(len(base64.b64decode(input_msg["audio"])), 64000)
        closes = ws.of_type("session.close")
        self.assertEqual(len(closes), 1)
        self.assertEqual(closes[0]["reason"], "vision_done")
        self.assertTrue(ws.closed)

    def test_o5_privacy_policy_and_budget_guards_skip_connect(self) -> None:
        cfg = _o5_cfg()
        conn = MockConnector(lambda _i: MockWS(_ready_responder))
        vlm = VLMClient(cfg, realtime_connect_fn=conn, privacy_check=lambda: True)
        dec = vlm.verify_frame(b"\xff\xd8x\xff\xd9", "check", task_type="qa")
        self.assertTrue(dec.degraded)
        self.assertEqual(dec.reason, "privacy_mode")
        self.assertEqual(conn.calls, [])
        self.assertEqual(vlm.calls_today(), 0)

        conn2 = MockConnector(lambda _i: MockWS(_ready_responder))
        vlm2 = VLMClient(
            cfg,
            realtime_connect_fn=conn2,
            privacy_check=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        dec2 = vlm2.verify_frame(b"\xff\xd8x\xff\xd9", "check", task_type="qa")
        self.assertTrue(dec2.degraded)
        self.assertEqual(dec2.reason, "privacy_check_failed")
        self.assertEqual(conn2.calls, [])
        self.assertEqual(vlm2.calls_today(), 0)

        cfg_off = _o5_cfg({"vision": {"privacy": {"cloud_upload_policy": "off"}}})
        conn3 = MockConnector(lambda _i: MockWS(_ready_responder))
        vlm3 = VLMClient(cfg_off, realtime_connect_fn=conn3)
        dec3 = vlm3.verify_frame(b"\xff\xd8x\xff\xd9", "check", task_type="qa")
        self.assertTrue(dec3.degraded)
        self.assertEqual(dec3.reason, "policy_off")
        self.assertEqual(conn3.calls, [])
        self.assertEqual(vlm3.calls_today(), 0)

    def test_o5_vlm_degrades_on_connect_error_and_uses_device_signer(self) -> None:
        cfg = _o5_cfg()

        async def failing_connect(url, **kwargs):
            raise ConnectionError("dns failed")

        vlm = VLMClient(cfg, realtime_connect_fn=failing_connect)
        dec = vlm.analyze_scene([("f", b"\xff\xd8x\xff\xd9")], "check", task_type="qa")
        self.assertTrue(dec.degraded)
        self.assertEqual(dec.summary, "云端 VLM 复核超时或不可达（已降级）")
        self.assertEqual(vlm.calls_today(), 1)

        cfg_sig = _o5_cfg({"ai": {"api_key": "", "auth_mode": "modelbest_devsig"}})
        signer = MagicMock()
        signer.sign_ws_handshake.return_value = {
            "Signature-Input": 'maix=("@method" "@query")',
            "Signature": "maix=:sig:",
        }
        ws = MockWS(_vision_responder('{"confirmed": false, "summary": "无人"}'))
        conn = MockConnector(lambda _i: ws)
        vlm2 = VLMClient(cfg_sig, device_signer=signer, realtime_connect_fn=conn)
        self.assertTrue(vlm2.configured)
        dec2 = vlm2.verify_frame(b"\xff\xd8x\xff\xd9", "check", task_type="qa")
        self.assertFalse(dec2.degraded)
        self.assertEqual(dec2.summary, "无人")
        signer.sign_ws_handshake.assert_called_once()
        signed_url_arg = signer.sign_ws_handshake.call_args[0][0]
        self.assertTrue(signed_url_arg.startswith("wss://"))
        headers = conn.calls[0][1].get("additional_headers") or {}
        self.assertEqual(headers.get("Signature"), "maix=:sig:")
        self.assertNotIn("Authorization", headers)

    def test_vlm_config_apply_switches_protocol_and_url(self) -> None:
        cfg = _o5_cfg({"ai": {"protocol": "chat_completions"}})
        vlm = VLMClient(cfg)
        self.assertEqual(vlm.protocol, "chat_completions")
        vlm.apply_config(
            _o5_cfg(
                {
                    "ai": {
                        "protocol": "o5_realtime",
                        "realtime_url": "wss://gw.example.com/v1/realtime",
                    }
                }
            )
        )
        self.assertEqual(vlm.protocol, "o5_realtime")
        self.assertEqual(vlm.realtime_url, "wss://gw.example.com/v1/realtime")


class O5DiagnosticsTests(unittest.TestCase):
    def test_probe_handshake_only_closes_immediately_and_no_secret(self) -> None:
        ws = MockWS(_ready_responder)
        conn = MockConnector(lambda _i: ws)
        secret = "sk-probe-secret-999"
        res = probe_o5_realtime(
            realtime_url="wss://api.modelbest.cn/v1/realtime",
            model="MiniCPM-o-5.0",
            api_key=secret,
            timeout_s=2.0,
            connect_fn=conn,
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["auth_mode"], "bearer")
        self.assertEqual(res["protocol_version"], "5")
        self.assertGreaterEqual(res["latency_ms"], 0.0)
        self.assertTrue(res["session_created"])
        self.assertEqual(res["session_id"], "sess-test")
        self.assertNotIn(secret, json.dumps(res))
        url, kwargs = conn.calls[0]
        self.assertIn("model=MiniCPM-o-5.0", url)
        self.assertEqual(
            (kwargs.get("additional_headers") or kwargs.get("headers") or {}).get("Authorization"),
            f"Bearer {secret}",
        )
        init = ws.of_type("session.init")[0]["payload"]
        self.assertFalse(init["config"]["generate_audio"])
        self.assertEqual(ws.of_type("input.append"), [])
        self.assertEqual(ws.of_type("session.close")[0]["reason"], "probe_done")
        self.assertTrue(ws.closed)

    def test_probe_vision_sends_32x32_jpeg_and_reads_reply(self) -> None:
        ws = MockWS(_vision_responder('{"ok": true}'))
        conn = MockConnector(lambda _i: ws)
        res = probe_o5_realtime(
            realtime_url="wss://api.modelbest.cn/v1/realtime",
            api_key="sk-secret",
            probe_vision=True,
            timeout_s=2.0,
            connect_fn=conn,
        )
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["vision_probe"])
        self.assertGreater(res["probe_image_bytes"], 100)
        self.assertEqual(res["reply"], '{"ok": true}')
        init = ws.of_type("session.init")[0]["payload"]
        self.assertFalse(init["config"]["generate_audio"])
        self.assertEqual(init["omniMode"], "video")
        inp = ws.of_type("input.append")[0]["input"]
        jpeg = base64.b64decode(inp["video_frames"][0])
        self.assertTrue(jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9"))
        self.assertEqual(ws.of_type("session.close")[0]["reason"], "probe_done")

    def test_probe_unauthorized_redacts_key_and_unconfigured(self) -> None:
        secret = "sk-should-never-leak"

        class AuthErr(Exception):
            status_code = 401

        async def unauthorized(url, **kwargs):
            raise AuthErr(f"401 invalid_api_key for {secret}")

        res = probe_o5_realtime(
            realtime_url="wss://api.modelbest.cn/v1/realtime",
            api_key=secret,
            timeout_s=2.0,
            connect_fn=unauthorized,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_code"], "unauthorized")
        self.assertIn("API Key", res["error"])
        self.assertNotIn(secret, json.dumps(res))

        conn = MockConnector(lambda _i: MockWS(_ready_responder))
        with patch("web.diagnostics.load_modelbest_signer", return_value=None):
            res2 = probe_o5_realtime(
                realtime_url="wss://api.modelbest.cn/v1/realtime",
                api_key="",
                timeout_s=2.0,
                connect_fn=conn,
            )
        self.assertFalse(res2["ok"])
        self.assertEqual(res2["error_code"], "unconfigured")
        self.assertEqual(conn.calls, [])


class O5WebAdminTests(unittest.TestCase):
    def _make_controller_root(self, tmp: str, auth_token: str = "admin-o5-pass") -> Path:
        root = Path(tmp)
        base_text = (APP_DIR / "config.yaml").read_text(encoding="utf-8")
        (root / "config.yaml").write_text(base_text, encoding="utf-8")
        local = {
            "home_assistant": {"token": "ha-local-secret-555"},
            "web": {"auth_token": auth_token},
            "ai": {
                "protocol": "o5_realtime",
                "api_key": "sk-web-o5-secret-777",
                "realtime_url": "wss://api.modelbest.cn/v1/realtime",
                "realtime": {
                    "enabled": True,
                    "echo_mode": "auto",
                    "output_volume": 0.65,
                    "idle_timeout_s": 25,
                    "max_session_s": 180,
                },
            },
        }
        local_path = root / "config.local.yaml"
        local_path.write_text(yaml.safe_dump(local), encoding="utf-8")
        local_path.chmod(0o600)
        return root

    def test_web_realtime_probe_vision_route_csrf_save_and_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._make_controller_root(tmp)
            cfg = load_config(root, picoclaw_dir=None, modelbest_dir=None)
            ctrl = PineaHomeController(cfg, base_dir=root)
            conn = MockConnector(lambda _i: MockWS(_ready_responder))
            srv = WebAdminServer(
                ctrl,
                base_dir=root,
                host="127.0.0.1",
                port=0,
                picoclaw_dir=None,
                modelbest_dir=None,
                realtime_connect_fn=conn,
            )
            port = srv.start()
            base = f"http://127.0.0.1:{port}"
            auth = {"X-Pinea-Token": "admin-o5-pass"}
            try:
                # Unauthenticated probe blocked by existing web.auth_token gate.
                st_unauth, _, _ = _http_call(
                    f"{base}/api/test/realtime", method="POST", body={}
                )
                self.assertEqual(st_unauth, 401)

                # Cross-origin and non-JSON write rejected by existing CSRF middleware.
                st_origin, _, _ = _http_call(
                    f"{base}/api/test/realtime",
                    method="POST",
                    body={},
                    headers={**auth, "Origin": "http://evil.example"},
                )
                self.assertEqual(st_origin, 403)
                st_ctype, _, _ = _http_call(
                    f"{base}/api/test/realtime",
                    method="POST",
                    body={},
                    headers={**auth, "Content-Type": "text/plain"},
                )
                self.assertEqual(st_ctype, 415)

                # /api/test/realtime performs WS handshake-only probe with draft secret.
                st_rt, _, raw_rt = _http_call(
                    f"{base}/api/test/realtime",
                    method="POST",
                    body={},
                    headers=auth,
                )
                self.assertEqual(st_rt, 200)
                rt_json = json.loads(raw_rt.decode("utf-8"))
                self.assertTrue(rt_json["ok"], rt_json)
                self.assertEqual(rt_json["auth_mode"], "bearer")
                self.assertEqual(rt_json["protocol_version"], "5")
                self.assertNotIn("sk-web-o5-secret-777", raw_rt.decode("utf-8"))
                self.assertNotIn("ha-local-secret-555", raw_rt.decode("utf-8"))
                init = conn.ws_list[0].of_type("session.init")[0]["payload"]
                self.assertFalse(init["config"]["generate_audio"])
                self.assertEqual(
                    conn.ws_list[0].of_type("session.close")[0]["reason"], "probe_done"
                )

                # /api/test/llm probe_vision=true routes to o5 short vision session.
                conn.ws_factory = lambda _i: MockWS(_vision_responder('{"ok": true}'))
                st_v, _, raw_v = _http_call(
                    f"{base}/api/test/llm",
                    method="POST",
                    body={"probe_vision": True},
                    headers=auth,
                )
                self.assertEqual(st_v, 200)
                v_json = json.loads(raw_v.decode("utf-8"))
                self.assertTrue(v_json["ok"], v_json)
                self.assertTrue(v_json["vision_probe"])
                self.assertEqual(v_json["reply"], '{"ok": true}')
                self.assertNotIn("sk-web-o5-secret-777", raw_v.decode("utf-8"))
                ws_v = conn.ws_list[-1]
                init_v = ws_v.of_type("session.init")[0]["payload"]
                self.assertFalse(init_v["config"]["generate_audio"])
                self.assertTrue(ws_v.of_type("input.append")[0]["input"]["video_frames"])
                self.assertEqual(ws_v.of_type("session.close")[0]["reason"], "probe_done")

                # /api/status exposes protocol/realtime metadata without secrets
                st_status, _, raw_status = _http_call(
                    f"{base}/api/status", headers=auth
                )
                self.assertEqual(st_status, 200)
                status_json = json.loads(raw_status.decode("utf-8"))
                self.assertEqual(status_json["ai"]["protocol"], "o5_realtime")
                self.assertEqual(status_json["ai"]["model"], "MiniCPM-o-5.5")
                self.assertEqual(
                    status_json["ai"]["realtime_url"],
                    "wss://api.modelbest.cn/v1/realtime",
                )
                self.assertEqual(status_json["ai"]["realtime_state"], "idle")
                self.assertNotIn("sk-web-o5-secret-777", raw_status.decode("utf-8"))

                # Config API reads masked realtime config and saves diff hot-reload.
                st_cfg, _, raw_cfg = _http_call(f"{base}/api/config", headers=auth)
                self.assertEqual(st_cfg, 200)
                self.assertNotIn("sk-web-o5-secret-777", raw_cfg.decode("utf-8"))
                self.assertNotIn("ha-local-secret-555", raw_cfg.decode("utf-8"))
                edited = json.loads(raw_cfg.decode("utf-8"))["config"]
                self.assertEqual(edited["ai"]["protocol"], "o5_realtime")
                self.assertEqual(edited["ai"]["realtime"]["echo_mode"], "auto")
                edited["ai"]["realtime"]["echo_mode"] = "subband"
                edited["ai"]["realtime"]["output_volume"] = 0.5
                edited["ai"]["realtime"]["idle_timeout_s"] = 30
                edited["ai"]["realtime"]["max_session_s"] = 90
                edited["ai"]["realtime"]["video_jpeg_quality"] = 55
                edited["ai"]["realtime"]["enable_video"] = False
                base_before = (root / "config.yaml").read_text(encoding="utf-8")
                st_save, _, raw_save = _http_call(
                    f"{base}/api/config",
                    method="POST",
                    body={"config": edited},
                    headers=auth,
                )
                self.assertEqual(st_save, 200)
                save_json = json.loads(raw_save.decode("utf-8"))
                self.assertTrue(save_json["ok"])
                self.assertNotIn("sk-web-o5-secret-777", raw_save.decode("utf-8"))
                self.assertEqual((root / "config.yaml").read_text(encoding="utf-8"), base_before)
                self.assertEqual(ctrl.cfg["ai"]["realtime"]["echo_mode"], "subband")
                self.assertEqual(ctrl.cfg["ai"]["realtime"]["idle_timeout_s"], 30)
                self.assertEqual(ctrl.cfg["ai"]["realtime"]["max_session_s"], 90)
                self.assertEqual(ctrl.cfg["ai"]["realtime"]["video_jpeg_quality"], 55)
                self.assertFalse(ctrl.cfg["ai"]["realtime"]["enable_video"])
                self.assertEqual(ctrl.vlm.protocol, "o5_realtime")
                self.assertEqual(ctrl.vlm.api_key, "sk-web-o5-secret-777")
                reloaded = load_config(root, picoclaw_dir=None, modelbest_dir=None)
                self.assertEqual(reloaded["ai"]["realtime"]["echo_mode"], "subband")
                self.assertEqual(reloaded["ai"]["api_key"], "sk-web-o5-secret-777")

                # Static app.js includes o5 presets, controls, and diagnostic buttons.
                st_js, _, js_raw = _http_call(f"{base}/static/app.js")
                self.assertEqual(st_js, 200)
                js_text = js_raw.decode("utf-8")
                for token in (
                    "MiniCPM-o-5.5",
                    "o5_realtime",
                    "chat_completions",
                    "ai-protocol",
                    "ai-realtime-url",
                    "ai-rt-enabled",
                    "ai-rt-omni-mode",
                    "ai-rt-proto-ver",
                    "ai-rt-audio-fmt",
                    "ai-rt-echo-mode",
                    "ai-rt-output-vol",
                    "ai-rt-mic-gate",
                    "ai-rt-idle-timeout",
                    "ai-rt-max-session",
                    "ai-rt-enable-video",
                    "ai-rt-jpeg-quality",
                    "ai-rt-fallback",
                    "v-local-speaker",
                    "v-speaker-gain",
                    "v-guard-prompt-mode",
                    "v-tts-ref-audio",
                    "v-voxcpm-fallback",
                    "v-audio-assets-dir",
                    "v-duplex-route",
                    "v-duplex-play-rate",
                    "tts-test-static",
                    "tts-test-voxcpm-probe",
                    "测试 o5 握手",
                    "测试视觉输入",
                    "probe_vision",
                    "ai-test-realtime-btn",
                ):
                    self.assertIn(token, js_text, f"app.js missing {token}")
            finally:
                srv.stop()
                ctrl.close()

    def test_no_blocking_maix_player_and_zero_image_disk_writes(self) -> None:
        source = (
            (APP_DIR / "voice" / "duplex_audio.py").read_text(encoding="utf-8")
            + "\n"
            + (APP_DIR / "voice" / "o5_realtime_session.py").read_text(encoding="utf-8")
            + "\n"
            + (APP_DIR / "voice" / "audio_mgr.py").read_text(encoding="utf-8")
        )
        self.assertNotIn("audio.Player", source)
        self.assertNotIn("Player(", source)
        for path in (
            "core/o5_protocol.py",
            "voice/o5_realtime_session.py",
            "vision/vlm_client.py",
            "voice/voxcpm_client.py",
        ):
            text = (APP_DIR / path).read_text(encoding="utf-8")
            self.assertNotIn(".save(", text)
            self.assertNotIn("write_bytes", text)
            self.assertNotIn('open(', text)


if __name__ == "__main__":
    unittest.main()
