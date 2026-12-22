"""Regression tests for the real-device walkthrough bugs and blind-review P1/P2 fixes."""
from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
import stat
import struct
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from config import APP_DIR, deep_merge, load_config, validate_config
from core.event_bus import EventBus
from core.modelbest_auth import ModelBestDeviceSigner
from core.o5_protocol import O5ProtocolCodec, SILENT_UNIT_16K, SILENT_UNIT_16K_F32, open_o5_ws
from core.state_store import StateStore
from ha.client import HomeAssistantClient
from ha.tools import HAToolExecutor
from main import PineaHomeController
from vision.vlm_client import VLMClient
from voice.duplex_audio import HwRefCaptureBackend, SubbandAplayBackend
from voice.intent_agent import VoiceIntentAgent
from voice.o5_realtime_session import O5OneShotVisionClient, O5RealtimeSession
from web.diagnostics import _redact_error_text, probe_o5_realtime
from web.server import WebAdminServer


def _wait_until(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


class MockWS:
    def __init__(self, responder=None) -> None:
        self.sent: list[dict] = []
        self.incoming: list = []
        self.responder = responder
        self.closed = False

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
        await asyncio.sleep(60)
        return json.dumps({"type": "session.closed"})

    async def close(self) -> None:
        self.closed = True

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
            json.dumps({"type": "session.created", "session_id": "sess-r"})
        )


def _answer_responder(text: str):
    def _resp(ws: MockWS, data: dict) -> None:
        kind = data.get("type")
        if kind == "session.init":
            ws.incoming.append(
                json.dumps({"type": "session.created", "session_id": "sess-answer"})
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
    if raw_body is not None and not any(k.lower() == "content-type" for k in provided):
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


def _base_cfg(extra: dict | None = None) -> dict:
    cfg = load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False)
    cfg = deep_merge(
        cfg,
        {
            "ai": {
                "protocol": "o5_realtime",
                "api_key": "sk-regression-key",
                "model": "MiniCPM-o-5.0",
                "realtime_url": "wss://api.modelbest.cn/v1/realtime",
                "timeout_s": 3.0,
                "daily_vlm_budget": 20,
                "realtime": {
                    "enabled": True,
                    "protocol_version": "5",
                    "omni_mode": "video",
                    "enable_video": True,
                    "idle_timeout_s": 0.3,
                    "max_session_s": 5.0,
                    "allow_barge_in": True,
                },
            },
            "vision": {"privacy": {"cloud_upload_policy": "by_mode"}},
        },
    )
    if extra:
        cfg = deep_merge(cfg, extra)
    return cfg


class ModeAndAuthRegressionTests(unittest.TestCase):
    def test_mode_default_and_legacy_omni_mapping(self) -> None:
        cfg = load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False)
        self.assertEqual(cfg["ai"]["realtime"]["mode"], "full_duplex")
        ok = deep_merge(cfg, {"ai": {"realtime": {"mode": "omni"}}})
        validate_config(ok)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.yaml").write_text(
                (APP_DIR / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8"
            )
            (root / "config.local.yaml").write_text(
                yaml.safe_dump({"ai": {"realtime": {"mode": "omni"}}}), encoding="utf-8"
            )
            loaded = load_config(root, picoclaw_dir=None, modelbest_dir=None)
            self.assertEqual(loaded["ai"]["realtime"]["mode"], "full_duplex")
        with self.assertRaises(ValueError):
            validate_config(deep_merge(cfg, {"ai": {"realtime": {"mode": "audio_only"}}}))

        codec = O5ProtocolCodec("5")
        init_default = codec.build_session_init("sys")
        self.assertEqual(init_default["payload"]["mode"], "full_duplex")
        init_legacy = codec.build_session_init("sys", mode="omni")
        self.assertEqual(init_legacy["payload"]["mode"], "full_duplex")
        init_video = codec.build_session_init("sys", mode="video")
        self.assertEqual(init_video["payload"]["mode"], "full_duplex")

    def test_sign_query_empty_query_is_empty_string(self) -> None:
        class _FakeDevSig:
            def __init__(self) -> None:
                self.calls: list[dict] = []

            def build(self, device_key, method, url, **kwargs):
                self.calls.append({"method": method, "url": url, **kwargs})
                from types import SimpleNamespace

                return SimpleNamespace(url=url, body=b"", headers={})

        fake = _FakeDevSig()
        signer = ModelBestDeviceSigner("sk-dev", "dk", fake)
        signer.sign_ws_handshake("wss://api.modelbest.cn/v1/realtime")
        self.assertEqual(fake.calls[-1]["sign_query"], "")
        signer.sign_ws_handshake("wss://api.modelbest.cn/v1/realtime?model=MiniCPM-o-5.0")
        self.assertEqual(fake.calls[-1]["sign_query"], "?model=MiniCPM-o-5.0")

    def test_open_o5_ws_does_not_swallow_internal_typeerror(self) -> None:
        calls = {"n": 0}

        async def broken(url, **kwargs):
            calls["n"] += 1
            raise TypeError("internal bug not signature mismatch")

        async def enter() -> None:
            async with open_o5_ws(
                "wss://example.com/v1/realtime",
                {"Authorization": "Bearer sk-secret"},
                connect_fn=broken,
            ):
                pass

        with self.assertRaises(TypeError) as ctx:
            asyncio.run(enter())
        self.assertIn("internal bug", str(ctx.exception))
        self.assertEqual(calls["n"], 1)

    def test_volume_validation_message_matches_upper_bound(self) -> None:
        cfg = load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False)
        for key in ("input_volume", "output_volume"):
            with self.subTest(key=key):
                with self.assertRaises(ValueError) as ctx:
                    validate_config(deep_merge(cfg, {"ai": {"realtime": {key: 101}}}))
                self.assertIn("between 0 and 100", str(ctx.exception))


class VisionAskRoutingRegressionTests(unittest.TestCase):
    def test_vision_ask_uses_o5_short_ws_not_http_chat_completions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.yaml").write_text(
                (APP_DIR / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8"
            )
            cfg = load_config(root, picoclaw_dir=None, modelbest_dir=None)
            cfg = deep_merge(
                cfg,
                {
                    "ai": {
                        "protocol": "o5_realtime",
                        "api_key": "sk-local-o5",
                        "model": "MiniCPM-o-5.0",
                        "realtime_url": "wss://api.modelbest.cn/v1/realtime",
                        "timeout_s": 3.0,
                        "realtime": {"enabled": True, "enable_video": True},
                    },
                    "web": {"auth_token": ""},
                    "vision": {"privacy": {"cloud_upload_policy": "by_mode"}},
                },
            )
            ctrl = PineaHomeController(cfg, base_dir=root)
            ctrl.vision.capture_jpeg_bytes = MagicMock(return_value=b"\xff\xd8frame\xff\xd9")
            ctrl.agent.session = MagicMock()
            ws = MockWS(_answer_responder("客厅沙发上有猫在趴着"))
            conn = MockConnector(lambda _i: ws)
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
            try:
                st, _, raw = _http_call(
                    f"{base}/api/vision/ask",
                    method="POST",
                    body={"question": "沙发上有猫吗"},
                )
                self.assertEqual(st, 200)
                data = json.loads(raw.decode("utf-8"))
                self.assertTrue(data["ok"])
                self.assertEqual(data["reply"], "客厅沙发上有猫在趴着")
                self.assertEqual(data["protocol"], "o5_realtime")
                self.assertEqual(data["cloud_route"], "o5_realtime_ws")
                ctrl.agent.session.post.assert_not_called()
                self.assertEqual(len(conn.calls), 1)
                url, _kwargs = conn.calls[0]
                self.assertIn("model=MiniCPM-o-5.0", url)
                init = ws.of_type("session.init")[0]["payload"]
                self.assertEqual(init["mode"], "full_duplex")
                self.assertFalse(init["config"]["generate_audio"])
                inp = ws.of_type("input.append")[0]["input"]
                self.assertTrue(inp.get("video_frames"))
                self.assertEqual(ws.of_type("session.close")[0]["reason"], "vision_done")
                self.assertTrue(ws.closed)

                # Pure text question also routes through o5 WS (audio omni, no frames).
                ws2 = MockWS(_answer_responder("今天适合开窗通风"))
                conn.ws_factory = lambda _i: ws2
                st2, _, raw2 = _http_call(
                    f"{base}/api/vision/ask",
                    method="POST",
                    body={"question": "今天客厅有什么建议吗"},
                )
                self.assertEqual(st2, 200)
                data2 = json.loads(raw2.decode("utf-8"))
                self.assertEqual(data2["reply"], "今天适合开窗通风")
                ctrl.agent.session.post.assert_not_called()
                init2 = ws2.of_type("session.init")[0]["payload"]
                self.assertEqual(init2["mode"], "full_duplex")
                self.assertEqual(init2["omniMode"], "audio")
                self.assertFalse(ws2.of_type("input.append")[0]["input"].get("video_frames"))
            finally:
                srv.stop()
                ctrl.close()

    def test_agent_o5_failure_falls_back_only_to_safe_http_model(self) -> None:
        cfg = _base_cfg(
            {
                "ai": {
                    "fallback_http_model": "MiniCPM-V-4.7-35B-A3B",
                    "api_base": "https://api.example.com/v1",
                }
            }
        )
        async def fail_connect(url, **kwargs):
            raise ConnectionError("ws down")

        store = StateStore(cfg)
        bus = EventBus()
        ha_sess = MagicMock()
        ha = HomeAssistantClient(cfg, bus, store, session=ha_sess)
        tools = HAToolExecutor(ha, store, cfg, bus)
        http_sess = MagicMock()
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status.return_value = None
        resp.json.return_value = {"choices": [{"message": {"content": "HTTP 回退回复"}}]}
        http_sess.post.return_value = resp
        agent = VoiceIntentAgent(
            cfg, tools, store, session=http_sess, ws_connect=fail_connect
        )
        res = agent.handle_text("客厅里有什么建议")
        self.assertTrue(res.handled)
        self.assertEqual(res.reply, "HTTP 回退回复")
        payload = http_sess.post.call_args[1]["json"]
        self.assertEqual(payload["model"], "MiniCPM-V-4.7-35B-A3B")
        self.assertNotEqual(payload["model"], "MiniCPM-o-5.0")

        # Empty fallback_http_model degrades gracefully without any HTTP call.
        cfg_no_fb = _base_cfg(
            {
                "ai": {
                    "fallback_http_model": "",
                    "api_base": "https://api.example.com/v1",
                }
            }
        )
        http_sess2 = MagicMock()
        agent2 = VoiceIntentAgent(
            cfg_no_fb, tools, StateStore(cfg_no_fb), session=http_sess2, ws_connect=fail_connect
        )
        res2 = agent2.handle_text("客厅里有什么建议")
        self.assertFalse(res2.handled)
        self.assertEqual(res2.mode, "error")
        self.assertIn("fallback_http_model", res2.reply)
        http_sess2.post.assert_not_called()

        # Even in chat_completions mode, a realtime model id is never sent over HTTP.
        cfg_bad = deep_merge(
            cfg,
            {"ai": {"protocol": "chat_completions", "model": "minicpm-o5-realtime"}},
        )
        http_sess3 = MagicMock()
        agent3 = VoiceIntentAgent(
            cfg_bad, tools, StateStore(cfg_bad), session=http_sess3, ws_connect=fail_connect
        )
        res3 = agent3.handle_text("客厅里有什么建议")
        self.assertFalse(res3.handled)
        self.assertEqual(res3.mode, "error")
        http_sess3.post.assert_not_called()

    def test_safe_http_model_blocks_o5_realtime_ids(self) -> None:
        for model_id in (
            "MiniCPM-o-5.5",
            "minicpm-o-5.5",
            "modelbest/MiniCPM-o-5.5",
            "models/minicpm-o-5.0",
            "MiniCPM-o-5.0",
            "minicpm-o-5.0",
            "minicpm-o5-realtime",
            "MINICPM-O5-REALTIME",
            "MiniCPM-o-4.5-Realtime",
        ):
            with self.subTest(model_id=model_id):
                cfg = _base_cfg(
                    {"ai": {"protocol": "chat_completions", "model": model_id}}
                )
                agent = VoiceIntentAgent(
                    cfg, MagicMock(), StateStore(cfg), session=MagicMock()
                )
                self.assertEqual(agent._safe_http_model(), "")

        cfg_ok = _base_cfg(
            {
                "ai": {
                    "protocol": "chat_completions",
                    "model": "MiniCPM-V-4.7-35B-A3B",
                }
            }
        )
        agent_ok = VoiceIntentAgent(
            cfg_ok, MagicMock(), StateStore(cfg_ok), session=MagicMock()
        )
        self.assertEqual(agent_ok._safe_http_model(), "MiniCPM-V-4.7-35B-A3B")
        cfg_ok_pref = _base_cfg(
            {
                "ai": {
                    "protocol": "chat_completions",
                    "model": "modelbest/MiniCPM-V-4.7-35B-A3B",
                }
            }
        )
        agent_ok_pref = VoiceIntentAgent(
            cfg_ok_pref, MagicMock(), StateStore(cfg_ok_pref), session=MagicMock()
        )
        self.assertEqual(agent_ok_pref._safe_http_model(), "modelbest/MiniCPM-V-4.7-35B-A3B")


class DuplexAudioRegressionTests(unittest.TestCase):
    def _make_script(self, root: Path, name: str, body: str) -> Path:
        path = root / name
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)
        return path

    def test_hwref_write_nonblocking_queue_and_play_rate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out.bin"
            script = self._make_script(
                root,
                "hwref_capture.py",
                "#!/usr/bin/env python3\n"
                "import struct, sys, time, pathlib\n"
                "time.sleep(0.25)\n"
                f"data = sys.stdin.buffer.read(5 + 4800)\n"
                f"pathlib.Path({str(out)!r}).write_bytes(data)\n",
            )
            backend = HwRefCaptureBackend(script, route=3, play_rate=48000)
            self.assertTrue(backend.available)
            self.assertTrue(backend.open())
            try:
                self.assertIn("--route", backend.last_cmd)
                self.assertEqual(backend.last_cmd[backend.last_cmd.index("--route") + 1], "3")
                self.assertIn("--play-rate", backend.last_cmd)
                self.assertEqual(backend.last_cmd[backend.last_cmd.index("--play-rate") + 1], "48000")
                payload = b"\x11\x22" * 2400  # 4800 bytes @ 24kHz stdin rate (= 0.1s)
                t0 = time.monotonic()
                before = backend._play_until
                backend.write(payload)
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 0.15)
                self.assertTrue(_wait_until(lambda: out.is_file() and out.stat().st_size == 4805, timeout=2.0))
                raw = out.read_bytes()
                self.assertEqual(raw[:5], b"P" + (4800).to_bytes(4, "little"))
                self.assertEqual(raw[5:], payload)
                # o5-hwref-capture always accepts 24kHz PCM16 on stdin and resamples internally to --play-rate.
                dur = backend._play_until - max(before, t0)
                self.assertAlmostEqual(dur, 4800 / float(24000 * 2), delta=0.03)
            finally:
                backend.close()

    def test_hwref_broken_pipe_resets_proc(self) -> None:
        backend = HwRefCaptureBackend(Path("/bin/true"))
        events = {"terminated": False, "waited": False, "closed": False}

        class FakeStdin:
            def write(self, _data):
                raise BrokenPipeError("EPIPE")

            def flush(self):
                pass

            def close(self):
                events["closed"] = True

        class FakeProc:
            stdin = FakeStdin()

            def poll(self):
                return None

            def terminate(self):
                events["terminated"] = True

            def kill(self):
                pass

            def wait(self, timeout=None):
                events["waited"] = True
                return 0

        backend._proc = FakeProc()
        backend._write_chunk(b"abc")
        self.assertIsNone(backend._proc)
        self.assertTrue(events["terminated"])
        self.assertTrue(events["waited"])
        self.assertTrue(events["closed"])

    def test_hwref_and_subband_spawned_children_are_reaped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sleeper = self._make_script(
                root,
                "sleeper.py",
                "#!/usr/bin/env python3\nimport time\ntime.sleep(60)\n",
            )
            hw = HwRefCaptureBackend(sleeper)
            self.assertTrue(hw.open())
            proc = hw._proc
            self.assertIsNotNone(proc)
            hw.close()
            self.assertIsNotNone(proc.returncode)
            self.assertIsNone(hw._proc)
            self.assertIsNone(hw._write_thread)

            class FakeRecorder:
                def record(self, _n):
                    return b""

                def finish(self):
                    pass

            sub = SubbandAplayBackend(
                echo_mode="subband",
                aplay_binary=str(sleeper),
                recorder_factory=lambda: FakeRecorder(),
            )
            self.assertTrue(sub.open())
            proc2 = sub._proc
            self.assertIsNotNone(proc2)
            sub.flush()
            self.assertIsNotNone(proc2.returncode)
            self.assertIsNone(sub._proc)
            sub.write(b"\x00" * 960)
            proc3 = sub._proc
            self.assertIsNotNone(proc3)
            sub.close()
            self.assertIsNotNone(proc3.returncode)


class RealtimeSessionReviewTests(unittest.TestCase):
    def test_speaking_stalled_falls_back_to_listening_then_idle_timeout(self) -> None:
        from tests.test_o5_realtime_session import (
            MockAudio,
            MockConnector as SessionConnector,
            MockWS as SessionWS,
            _make_cfg,
            _ready_responder as session_ready,
        )

        cfg = _make_cfg(idle_timeout_s=0.3, max_session_s=5.0)
        ws = SessionWS(session_ready)
        audio = MockAudio()
        states: list[str] = []
        sess = O5RealtimeSession(
            cfg,
            store=StateStore(cfg),
            ws_connect=SessionConnector(ws),
            audio_pipeline=audio,
            manage_wake=False,
            on_state=states.append,
        )
        sess.start()
        try:
            self.assertTrue(_wait_until(lambda: sess.units_sent >= 1))
            ws.push({"type": "state", "state": "speaking"})
            self.assertTrue(_wait_until(lambda: sess.state == "speaking"))
            started = time.monotonic()
            self.assertTrue(_wait_until(lambda: not sess.is_running, timeout=2.5))
            self.assertLess(time.monotonic() - started, 2.5)
            self.assertEqual(sess.outcome, "idle")
            self.assertIn("listening", states)
            self.assertEqual(ws.of_type("session.close")[0]["reason"], "idle_timeout")
        finally:
            sess.stop("test_cleanup")

    def test_tool_call_timeout_and_receiver_not_blocked(self) -> None:
        from tests.test_o5_realtime_session import (
            MockAudio,
            MockConnector as SessionConnector,
            MockWS as SessionWS,
            _make_cfg,
            _ready_responder as session_ready,
        )

        cfg = _make_cfg(idle_timeout_s=5.0, max_session_s=5.0)
        ws = SessionWS(session_ready)
        reply_times: list[float] = []

        class SlowTools:
            def __init__(self) -> None:
                self.calls = 0

            def execute(self, name, args):
                self.calls += 1
                time.sleep(0.5)
                return {"ok": True, "tool": name}

        tools = SlowTools()
        sess = O5RealtimeSession(
            cfg,
            store=StateStore(cfg),
            tools=tools,
            ws_connect=SessionConnector(ws),
            audio_pipeline=MockAudio(),
            manage_wake=False,
            on_reply=lambda _text: reply_times.append(time.monotonic()),
        )
        sess.start()
        try:
            self.assertTrue(_wait_until(lambda: sess.units_sent >= 1))
            t0 = time.monotonic()
            ws.push(
                {
                    "type": "tool_call",
                    "tool_call_id": "t-slow",
                    "name": "ha_get_states",
                    "arguments": "{}",
                }
            )
            time.sleep(0.03)
            ws.push(
                {"type": "response.output.delta", "kind": "text", "text": "仍在执行"}
            )
            self.assertTrue(_wait_until(lambda: sess.reply_text == "仍在执行", timeout=0.5))
            self.assertTrue(reply_times)
            self.assertLess(reply_times[0] - t0, 0.25)
            with patch("voice.o5_realtime_session.TOOL_CALL_TIMEOUT_S", 0.15):
                # Push again under the patched timeout to measure timeout enforcement.
                ws.push(
                    {
                        "type": "tool_call",
                        "tool_call_id": "t-timeout",
                        "name": "ha_get_states",
                        "arguments": "{}",
                    }
                )
                self.assertTrue(
                    _wait_until(
                        lambda: any(
                            m.get("tool_call_id") == "t-timeout"
                            for m in ws.of_type("input.tool_result.done")
                        ),
                        timeout=1.0,
                    )
                )
            msg = [
                m
                for m in ws.of_type("input.tool_result.done")
                if m.get("tool_call_id") == "t-timeout"
            ][0]
            res = json.loads(msg["content"])
            self.assertFalse(res["ok"])
            self.assertEqual(res["error"], "tool_timeout")
        finally:
            sess.stop("test_cleanup")

    def test_connect_failure_refunds_precharged_budget(self) -> None:
        from tests.test_o5_realtime_session import MockAudio, _make_cfg

        cfg = _make_cfg()

        async def fail_connect(url, **kwargs):
            raise ConnectionError("ws unreachable")

        vlm = MagicMock()
        vlm.try_consume_budget.return_value = True
        sess = O5RealtimeSession(
            cfg,
            store=StateStore(cfg),
            vlm_client=vlm,
            ws_connect=fail_connect,
            audio_pipeline=MockAudio(),
            manage_wake=False,
        )
        res = sess.run()
        self.assertEqual(res["outcome"], "failed")
        vlm.try_consume_budget.assert_called_once()
        vlm.refund_budget.assert_called_once()

        # Real VLMClient refund helper keeps calls_today balanced.
        vlm_real = VLMClient(cfg)
        self.assertTrue(vlm_real.try_consume_budget(0))
        self.assertEqual(vlm_real.calls_today(), 1)
        vlm_real.refund_budget()
        self.assertEqual(vlm_real.calls_today(), 0)

    def test_session_init_mode_is_full_duplex_even_with_legacy_omni_cfg(self) -> None:
        from tests.test_o5_realtime_session import (
            MockAudio,
            MockConnector as SessionConnector,
            MockWS as SessionWS,
            _make_cfg,
            _ready_responder as session_ready,
        )

        cfg = _make_cfg(idle_timeout_s=0.25, mode="omni")
        ws = SessionWS(session_ready)
        sess = O5RealtimeSession(
            cfg,
            store=StateStore(cfg),
            ws_connect=SessionConnector(ws),
            audio_pipeline=MockAudio(),
            manage_wake=False,
        )
        sess.run()
        init = ws.of_type("session.init")[0]["payload"]
        self.assertEqual(init["mode"], "full_duplex")


class ShortSessionTruncationRegressionTests(unittest.TestCase):
    def _make_session_ws(self):
        from tests.test_o5_realtime_session import (
            MockConnector as SessionConnector,
            MockWS as SessionWS,
        )

        ws = SessionWS()
        conn = SessionConnector(ws)
        return ws, conn

    def test_oneshot_waits_across_text_pause_and_honors_done(self) -> None:
        for finish_mode in ("done_flag", "done_event", "chunk_done_then_delta"):
            with self.subTest(finish_mode=finish_mode):
                ws, conn = self._make_session_ws()
                started = {"v": False}

                def responder(w, data) -> None:
                    kind = data.get("type")
                    if kind == "session.init":
                        w.push({"type": "session.created", "session_id": "sess-pause"})
                    elif kind == "input.append" and not started["v"]:
                        started["v"] = True
                        loop = asyncio.get_running_loop()
                        w.push({"type": "response.output.delta", "kind": "text", "text": "客厅里现在能看到"})
                        if finish_mode == "done_flag":
                            loop.call_later(
                                0.6,
                                w.push,
                                {
                                    "type": "response.output.delta",
                                    "kind": "text",
                                    "text": "电脑屏幕和书桌。",
                                    "done": True,
                                },
                            )
                        elif finish_mode == "done_event":
                            loop.call_later(
                                0.6,
                                w.push,
                                {
                                    "type": "response.output.delta",
                                    "kind": "text",
                                    "text": "电脑屏幕和书桌。",
                                },
                            )
                            loop.call_later(0.65, w.push, {"type": "response.done"})
                        else:
                            # Real llama.cpp-omni: DoneEvent carries the per-unit text
                            # chunk and must not end a multi-unit reply early.
                            w.push(
                                {
                                    "type": "response.done",
                                    "text": "客厅里现在能看到",
                                    "reason": "turn_end",
                                }
                            )
                            loop.call_later(
                                0.2,
                                w.push,
                                {
                                    "type": "response.output.delta",
                                    "kind": "text",
                                    "text": "电脑屏幕和书桌。",
                                },
                            )
                            loop.call_later(0.22, w.push, {"type": "response.done", "text": ""})

                ws.responder = responder
                client = O5OneShotVisionClient(
                    _base_cfg({"ai": {"timeout_s": 4.0}}),
                    connect_fn=conn,
                )
                t0 = time.monotonic()
                res = client.run(
                    "客厅里现在能看到什么？",
                    [b"\xff\xd8frame\xff\xd9"],
                    timeout_s=4.0,
                    generate_audio=False,
                )
                elapsed = time.monotonic() - t0
                self.assertEqual(res["text"], "客厅里现在能看到电脑屏幕和书桌。")
                if finish_mode != "chunk_done_then_delta":
                    self.assertGreaterEqual(elapsed, 0.55)
                self.assertLess(elapsed, 2.5)

    def test_oneshot_ignores_early_listen_when_text_empty(self) -> None:
        ws, conn = self._make_session_ws()
        started = {"v": False}

        def responder(w, data) -> None:
            kind = data.get("type")
            if kind == "session.init":
                w.push({"type": "session.created", "session_id": "sess-listen"})
            elif kind == "input.append" and not started["v"]:
                started["v"] = True
                loop = asyncio.get_running_loop()
                w.push({"type": "response.output.delta", "kind": "listen"})
                loop.call_later(
                    0.2,
                    w.push,
                    {"type": "response.output.delta", "kind": "text", "text": "听到你的问题了"},
                )
                loop.call_later(
                    0.25,
                    w.push,
                    {"type": "response.output.delta", "kind": "listen"},
                )

        ws.responder = responder
        client = O5OneShotVisionClient(
            _base_cfg({"ai": {"timeout_s": 4.0}}),
            connect_fn=conn,
        )
        res = client.run("客厅里现在能看到什么？", timeout_s=4.0, generate_audio=False)
        self.assertEqual(res["text"], "听到你的问题了")

    def test_oneshot_sends_silent_tick_every_second_without_video(self) -> None:
        ws, conn = self._make_session_ws()
        started = {"v": False}

        def responder(w, data) -> None:
            kind = data.get("type")
            if kind == "session.init":
                w.push({"type": "session.created", "session_id": "sess-tick"})
            elif kind == "input.append" and not started["v"]:
                started["v"] = True
                loop = asyncio.get_running_loop()
                w.push({"type": "response.output.delta", "kind": "text", "text": "正在组织回复"})
                loop.call_later(1.25, w.push, {"type": "response.done"})

        ws.responder = responder
        client = O5OneShotVisionClient(
            _base_cfg({"ai": {"timeout_s": 4.0}}),
            connect_fn=conn,
        )
        t0 = time.monotonic()
        res = client.run(
            "客厅里现在能看到什么？",
            [b"\xff\xd8frame\xff\xd9"],
            timeout_s=4.0,
            generate_audio=False,
        )
        elapsed = time.monotonic() - t0
        self.assertEqual(res["text"], "正在组织回复")
        self.assertGreaterEqual(elapsed, 1.0)
        appends = ws.of_type("input.append")
        self.assertGreaterEqual(len(appends), 2)
        self.assertTrue(appends[0]["input"].get("video_frames"))
        tick_input = appends[1]["input"]
        self.assertNotIn("video_frames", tick_input)
        self.assertEqual(base64.b64decode(tick_input["audio"]), SILENT_UNIT_16K_F32)
        self.assertEqual(base64.b64decode(tick_input["audio"]), b"\x00" * 64000)

    def test_probe_vision_receives_multi_delta_across_pause_and_ticks(self) -> None:
        ws, conn = self._make_session_ws()
        started = {"v": False}

        def responder(w, data) -> None:
            kind = data.get("type")
            if kind == "session.init":
                w.push({"type": "session.created", "session_id": "sess-probe-pause"})
            elif kind == "input.append" and not started["v"]:
                started["v"] = True
                loop = asyncio.get_running_loop()
                w.push({"type": "response.output.delta", "kind": "text", "text": "画面里能看到电脑屏幕，"})
                loop.call_later(
                    0.6,
                    w.push,
                    {"type": "response.output.delta", "kind": "text", "text": "一张书桌"},
                )
                loop.call_later(
                    1.15,
                    w.push,
                    {
                        "type": "response.output.delta",
                        "kind": "text",
                        "text": "和一台台灯。",
                        "done": True,
                    },
                )

        ws.responder = responder
        res = probe_o5_realtime(
            realtime_url="wss://api.modelbest.cn/v1/realtime",
            api_key="sk-short-session-key",
            probe_vision=True,
            timeout_s=4.0,
            connect_fn=conn,
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual(
            res["reply"], "画面里能看到电脑屏幕，一张书桌和一台台灯。"
        )
        appends = ws.of_type("input.append")
        self.assertGreaterEqual(len(appends), 2)
        tick_input = appends[1]["input"]
        self.assertNotIn("video_frames", tick_input)
        self.assertEqual(base64.b64decode(tick_input["audio"]), SILENT_UNIT_16K_F32)

    def test_oneshot_survives_empty_early_done_event_before_text(self) -> None:
        ws, conn = self._make_session_ws()
        started = {"v": False}

        def responder(w, data) -> None:
            kind = data.get("type")
            if kind == "session.init":
                w.push({"type": "session.created", "session_id": "sess-early-done"})
            elif kind == "input.append" and not started["v"]:
                started["v"] = True
                loop = asyncio.get_running_loop()
                # Empty DoneEvent before any TextDeltaEvent must not end the turn prematurely.
                w.push({"type": "response.done", "text": ""})
                loop.call_later(
                    0.35,
                    w.push,
                    {"type": "response.output.delta", "kind": "text", "text": "已收到你的问题", "done": True},
                )

        ws.responder = responder
        client = O5OneShotVisionClient(
            _base_cfg({"ai": {"timeout_s": 4.0}}),
            connect_fn=conn,
        )
        res = client.run("你好", timeout_s=4.0, generate_audio=False)
        self.assertEqual(res["text"], "已收到你的问题")



class DegradedResetAndDiagnosticsRegressionTests(unittest.TestCase):
    def test_start_voice_and_realtime_branch_reset_degraded_status(self) -> None:
        cfg = _base_cfg()
        ctrl = PineaHomeController(cfg)
        try:
            ctrl.store.update_voice(
                open=False, mode="legacy", phase="idle", status="degraded", degraded=True
            )
            seen: dict = {}

            def fake_flow() -> None:
                seen.update(ctrl.store.snapshot()["voice_status"])
                with ctrl._voice_lock:
                    ctrl._voice_running = False

            ctrl._run_voice_flow = fake_flow  # type: ignore[assignment]
            ctrl.start_voice_session()
            self.assertTrue(_wait_until(lambda: bool(seen)))
            self.assertEqual(seen.get("status", "missing"), "")
            self.assertFalse(bool(seen.get("degraded")))
            self.assertEqual(seen.get("mode"), "realtime")

            class FakeSession:
                outcome = "completed"
                was_ready = True
                last_error = ""
                state = "idle"
                is_running = False

                def start(self):
                    return self

                def join(self, timeout=None):
                    return True

                def stop(self, reason="user_stop"):
                    return None

            ctrl.store.update_voice(status="degraded", degraded=True, mode="legacy")
            ctrl._create_realtime_session = lambda: FakeSession()
            outcome = ctrl._run_o5_realtime_branch()
            self.assertEqual(outcome, "completed")
            snap = ctrl.store.snapshot()["voice_status"]
            self.assertEqual(snap.get("status", ""), "")
            self.assertFalse(bool(snap.get("degraded")))
        finally:
            ctrl.close()

    def test_probe_vision_error_event_returns_ok_false_and_redacts(self) -> None:
        secret = "sk-probe-error-secret"
        ws = MockWS()
        conn = MockConnector(lambda _i: ws)

        def responder(ws_obj: MockWS, data: dict) -> None:
            kind = data.get("type")
            if kind == "session.init":
                ws_obj.incoming.append(
                    json.dumps({"type": "session.created", "session_id": "sess-e"})
                )
            elif kind == "input.append":
                ws_obj.incoming.append(
                    {
                        "type": "error",
                        "error": {
                            "code": "upstream_failed",
                            "message": (
                                f"backend rejected Bearer {secret} sk-leaked-999 "
                                "Signature=maix:abc123"
                            ),
                        },
                    }
                )

        ws.responder = responder
        res = probe_o5_realtime(
            realtime_url="wss://api.modelbest.cn/v1/realtime",
            api_key=secret,
            probe_vision=True,
            timeout_s=2.0,
            connect_fn=conn,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_code"], "upstream_failed")
        dumped = json.dumps(res)
        self.assertNotIn(secret, dumped)
        self.assertNotIn("sk-leaked-999", dumped)
        self.assertNotIn("maix:abc123", dumped)
        self.assertTrue(ws.closed)

    def test_redact_error_text_masks_bearer_sk_and_signature(self) -> None:
        raw = (
            "Authorization: Bearer abc.def.ghi sk-live-123456 "
            'Signature=maix:deadbeef Signature-Input=maix=("@method")'
        )
        redacted = _redact_error_text(raw)
        self.assertNotIn("abc.def.ghi", redacted)
        self.assertNotIn("sk-live-123456", redacted)
        self.assertNotIn("maix:deadbeef", redacted)
        self.assertNotIn('("@method")', redacted)
        self.assertIn("Bearer ***", redacted)
        self.assertIn("sk-***", redacted)
        self.assertIn("Signature=***", redacted)

    def test_probe_timeout_s_invalid_returns_400(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.yaml").write_text(
                (APP_DIR / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8"
            )
            srv = WebAdminServer(
                controller=None,
                base_dir=root,
                host="127.0.0.1",
                port=0,
                picoclaw_dir=None,
                modelbest_dir=None,
            )
            port = srv.start()
            base = f"http://127.0.0.1:{port}"
            try:
                for path in ("/api/test/realtime", "/api/test/llm"):
                    st, _, raw = _http_call(
                        f"{base}{path}",
                        method="POST",
                        body={"timeout_s": "not-a-number"},
                    )
                    self.assertEqual(st, 400, raw)
                    data = json.loads(raw.decode("utf-8"))
                    self.assertFalse(data["ok"])
            finally:
                srv.stop()


if __name__ == "__main__":
    unittest.main()
