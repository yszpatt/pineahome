"""Host-side Mock-WS / Mock-audio tests for the o5 realtime session and fallback."""
from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
import struct
import sys
import threading
import time
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import APP_DIR, deep_merge, load_config
from core.event_bus import EventBus
from core.state_store import StateStore
from ha.client import HomeAssistantClient
from ha.tools import HAToolExecutor
from main import PineaHomeController
from voice.o5_realtime_session import O5RealtimeSession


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
        self.incoming: asyncio.Queue = asyncio.Queue()
        self.responder = responder
        self.closed = False
        self.close_count = 0
        self.loop: asyncio.AbstractEventLoop | None = None

    async def send(self, raw) -> None:
        data = json.loads(raw) if isinstance(raw, str) else raw
        self.sent.append(data)
        if self.responder is not None:
            res = self.responder(self, data)
            if asyncio.iscoroutine(res):
                await res

    async def recv(self):
        return await self.incoming.get()

    async def close(self) -> None:
        self.closed = True
        self.close_count += 1

    def push(self, obj) -> None:
        payload = obj if isinstance(obj, str) else json.dumps(obj)
        loop = self.loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(self.incoming.put_nowait, payload)
        else:
            self.incoming.put_nowait(payload)

    def types(self) -> list[str]:
        return [m.get("type") for m in self.sent]

    def of_type(self, kind: str) -> list[dict]:
        return [m for m in self.sent if m.get("type") == kind]


class MockConnector:
    def __init__(self, ws: MockWS) -> None:
        self.ws = ws
        self.calls: list[tuple[str, dict]] = []

    async def __call__(self, url: str, **kwargs):
        self.ws.loop = asyncio.get_running_loop()
        self.calls.append((url, dict(kwargs)))
        return self.ws


def _ready_responder(ws: MockWS, data: dict) -> None:
    if data.get("type") == "session.init":
        ws.incoming.put_nowait(
            json.dumps({"type": "session.created", "session_id": "sess-test"})
        )


class MockAudio:
    def __init__(self, unit: bytes = b"") -> None:
        self.unit = unit
        self.opened = False
        self.closed = False
        self.closed_count = 0
        self.flushed = 0
        self.writes: list[bytes] = []
        self.playing = False
        self.mic_db = -60.0
        self.read_calls = 0

    def open(self) -> bool:
        self.opened = True
        return True

    def close(self) -> None:
        self.closed = True
        self.closed_count += 1

    def read_unit_16k(self) -> bytes:
        self.read_calls += 1
        return self.unit

    def write_pcm_24k(self, pcm: bytes) -> None:
        self.writes.append(bytes(pcm))

    def flush_output(self) -> None:
        self.flushed += 1
        self.playing = False

    def is_playing(self) -> bool:
        return self.playing


class FakeWake:
    def __init__(self) -> None:
        self.pause_calls = 0
        self.resume_calls = 0

    def pause(self, wait_timeout_s: float = 2.5) -> bool:
        self.pause_calls += 1
        return True

    def resume(self) -> None:
        self.resume_calls += 1


class FakeVision:
    def __init__(self, jpeg: bytes | None = b"\xff\xd8masked\xff\xd9", raises: bool = False) -> None:
        self.jpeg = jpeg
        self.raises = raises
        self.calls: list[dict] = []
        self._privacy_epoch = 0

    def _current_privacy_epoch(self) -> int:
        return self._privacy_epoch

    def capture_sanitized_jpeg(self, max_width=512, quality=60, apply_masks=True):
        self.calls.append(
            {"max_width": max_width, "quality": quality, "apply_masks": apply_masks}
        )
        if self.raises:
            raise RuntimeError("mask draw failed")
        return self.jpeg


def _make_cfg(**rt_overrides) -> dict:
    cfg = load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False)
    rt = {
        "enabled": True,
        "omni_mode": "video",
        "input_mode": "fc_duplex",
        "protocol_version": "5",
        "enable_video": True,
        "video_jpeg_quality": 60,
        "idle_timeout_s": 0.25,
        "max_session_s": 5.0,
        "allow_barge_in": True,
        "fallback_to_legacy_voice": True,
    }
    rt.update(rt_overrides)
    return deep_merge(
        cfg,
        {
            "ai": {
                "protocol": "o5_realtime",
                "api_key": "sk-test-key",
                "model": "MiniCPM-o-5.0",
                "realtime_url": "wss://api.modelbest.cn/v1/realtime",
                "realtime": rt,
            },
            "vision": {"privacy": {"cloud_upload_policy": "by_mode"}},
        },
    )


class O5RealtimeSessionTests(unittest.TestCase):
    def test_session_init_silent_unit_subtitles_audio_and_idle_close(self) -> None:
        cfg = _make_cfg(idle_timeout_s=0.35)
        store = StateStore(cfg)
        ws = MockWS(_ready_responder)
        conn = MockConnector(ws)
        audio = MockAudio()
        sess = O5RealtimeSession(
            cfg,
            store=store,
            ws_connect=conn,
            audio_pipeline=audio,
            manage_wake=False,
        )
        sess.start()
        self.assertTrue(_wait_until(lambda: sess.units_sent >= 1))
        self.assertEqual(ws.types()[0], "session.init")
        self.assertEqual(ws.types()[1], "input.append")
        url, kwargs = conn.calls[0]
        self.assertIn("model=MiniCPM-o-5.0", url)
        headers = kwargs.get("additional_headers") or kwargs.get("headers") or {}
        self.assertEqual(headers.get("Authorization"), "Bearer sk-test-key")
        self.assertNotIn("Signature", headers)
        init = ws.of_type("session.init")[0]["payload"]
        self.assertTrue(init["config"]["generate_audio"])
        self.assertEqual(init["config"]["input_mode"], "fc_duplex")
        self.assertEqual(init["protocolVersion"], "5")
        self.assertEqual(len(init["tools"]), 8)

        first = ws.of_type("input.append")[0]["input"]
        self.assertEqual(first["sample_rate"], 16000)
        self.assertEqual(len(base64.b64decode(first["audio"])), 64000)
        self.assertEqual(base64.b64decode(first["audio"]), b"\x00" * 64000)
        self.assertEqual(first["max_slice_nums"], 1)

        ws.push({"type": "response.output.delta", "kind": "text", "text": "已打开"})
        ws.push({"type": "response.output.delta", "kind": "text", "text": "客厅灯"})
        pcm = struct.pack("<8h", *([1000] * 8))
        ws.push(
            {
                "type": "response.output.delta",
                "kind": "audio",
                "audio": base64.b64encode(pcm).decode(),
            }
        )
        ws.push({"type": "response.output.delta", "kind": "listen"})
        self.assertTrue(_wait_until(lambda: len(audio.writes) >= 1))
        self.assertEqual(len(audio.writes[0]), len(pcm))
        self.assertTrue(sess.join(timeout=3.5))
        self.assertEqual(sess.outcome, "idle")
        self.assertEqual(sess.reply_text, "已打开客厅灯")
        self.assertTrue(audio.closed)
        self.assertGreaterEqual(audio.flushed, 1)
        closes = ws.of_type("session.close")
        self.assertEqual(len(closes), 1)
        self.assertEqual(closes[0]["reason"], "idle_timeout")
        self.assertTrue(ws.closed)
        self.assertEqual(store.snapshot()["voice_status"]["open"], False)
        self.assertEqual(sess.units_sent, 1)

    def test_video_frame_uses_masked_jpeg_and_fails_closed(self) -> None:
        cfg = _make_cfg(idle_timeout_s=0.25)
        store = StateStore(cfg)
        vision = FakeVision()
        ws = MockWS(_ready_responder)
        conn = MockConnector(ws)
        sess = O5RealtimeSession(
            cfg,
            store=store,
            vision_pipeline=vision,
            ws_connect=conn,
            audio_pipeline=MockAudio(),
            manage_wake=False,
        )
        sess.run()
        self.assertEqual(len(vision.calls), 1)
        self.assertEqual(
            vision.calls[0], {"max_width": 512, "quality": 60, "apply_masks": True}
        )
        self.assertEqual(sess.frames_sent, 1)
        first = ws.of_type("input.append")[0]["input"]
        self.assertEqual(base64.b64decode(first["video_frames"][0]), b"\xff\xd8masked\xff\xd9")

        # capture returns None (e.g. mask failure) -> fail-closed pure audio, no frames sent
        cfg2 = _make_cfg(idle_timeout_s=0.2)
        ws2 = MockWS(_ready_responder)
        sess2 = O5RealtimeSession(
            cfg2,
            store=StateStore(cfg2),
            vision_pipeline=FakeVision(jpeg=None),
            ws_connect=MockConnector(ws2),
            audio_pipeline=MockAudio(),
            manage_wake=False,
        )
        sess2.run()
        self.assertEqual(sess2.frames_sent, 0)
        for msg in ws2.of_type("input.append"):
            self.assertNotIn("video_frames", msg["input"])

        # capture raises -> still no frame
        ws3 = MockWS(_ready_responder)
        sess3 = O5RealtimeSession(
            cfg2,
            store=StateStore(cfg2),
            vision_pipeline=FakeVision(raises=True),
            ws_connect=MockConnector(ws3),
            audio_pipeline=MockAudio(),
            manage_wake=False,
        )
        sess3.run()
        self.assertEqual(sess3.frames_sent, 0)
        for msg in ws3.of_type("input.append"):
            self.assertNotIn("video_frames", msg["input"])

        # privacy mode already active at start -> no frame upload
        store4 = StateStore(cfg2)
        store4.set_privacy_mode(True)
        ws4 = MockWS(_ready_responder)
        sess4 = O5RealtimeSession(
            cfg2,
            store=store4,
            vision_pipeline=FakeVision(),
            ws_connect=MockConnector(ws4),
            audio_pipeline=MockAudio(),
            manage_wake=False,
        )
        sess4.run()
        self.assertEqual(sess4.frames_sent, 0)
        for msg in ws4.of_type("input.append"):
            self.assertNotIn("video_frames", msg["input"])

    def test_privacy_transition_stops_stream_and_flushes_audio(self) -> None:
        cfg = _make_cfg(idle_timeout_s=5.0, max_session_s=5.0)
        store = StateStore(cfg)
        vision = FakeVision()
        ws = MockWS(_ready_responder)
        audio = MockAudio()
        sess = O5RealtimeSession(
            cfg,
            store=store,
            vision_pipeline=vision,
            ws_connect=MockConnector(ws),
            audio_pipeline=audio,
            manage_wake=False,
        )
        sess.start()
        self.assertTrue(_wait_until(lambda: sess.units_sent >= 1))
        self.assertEqual(sess.frames_sent, 1)
        started = time.monotonic()
        store.set_privacy_mode(True)
        self.assertTrue(_wait_until(lambda: not sess.is_running, timeout=2.0))
        self.assertLess(time.monotonic() - started, 1.5)
        self.assertEqual(sess.outcome, "privacy")
        self.assertGreaterEqual(audio.flushed, 1)
        self.assertTrue(audio.closed)
        self.assertTrue(ws.closed)
        self.assertEqual(sess.frames_sent, 1)
        closes = ws.of_type("session.close")
        self.assertEqual(len(closes), 1)
        self.assertEqual(closes[0]["reason"], "privacy")
        snap = store.snapshot()["voice_status"]
        self.assertFalse(snap["open"])

    def test_barge_in_flushes_output_and_forces_listen(self) -> None:
        cfg = _make_cfg(idle_timeout_s=3.0, max_session_s=5.0, allow_barge_in=True)
        ws = MockWS(_ready_responder)
        audio = MockAudio()
        sess = O5RealtimeSession(
            cfg,
            store=StateStore(cfg),
            ws_connect=MockConnector(ws),
            audio_pipeline=audio,
            manage_wake=False,
            unit_interval_s=0.05,
        )
        sess.start()
        self.assertTrue(_wait_until(lambda: sess.units_sent >= 1))
        audio.playing = True
        audio.mic_db = -10.0
        self.assertTrue(_wait_until(lambda: audio.flushed >= 1))
        self.assertTrue(
            _wait_until(
                lambda: any(
                    msg["input"].get("force_listen") for msg in ws.of_type("input.append")
                ),
                timeout=1.5,
            )
        )
        sess.stop("user_stop")
        self.assertTrue(_wait_until(lambda: not sess.is_running))

    def test_max_session_limit_closes_session(self) -> None:
        cfg = _make_cfg(idle_timeout_s=5.0, max_session_s=0.25)
        ws = MockWS(_ready_responder)
        sess = O5RealtimeSession(
            cfg,
            store=StateStore(cfg),
            ws_connect=MockConnector(ws),
            audio_pipeline=MockAudio(),
            manage_wake=False,
        )
        started = time.monotonic()
        sess.run()
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertEqual(sess.outcome, "max_session")
        closes = ws.of_type("session.close")
        self.assertEqual(len(closes), 1)
        self.assertEqual(closes[0]["reason"], "max_session")

    def test_tool_call_protected_entities_and_high_risk_confirmation(self) -> None:
        cfg = _make_cfg(idle_timeout_s=5.0, max_session_s=5.0)
        cfg = deep_merge(
            cfg,
            {
                "home_assistant": {
                    "url": "http://192.168.9.28:8123",
                    "token": "ha-tok",
                    "protected_entities": ["*cuco_cn_845634950_v3*"],
                }
            },
        )
        store = StateStore(cfg)
        bus = EventBus()
        ha_sess = MagicMock()
        ha = HomeAssistantClient(cfg, bus, store, session=ha_sess)
        tools = HAToolExecutor(ha, store, cfg, bus)
        ws = MockWS(_ready_responder)
        sess = O5RealtimeSession(
            cfg,
            store=store,
            tools=tools,
            ws_connect=MockConnector(ws),
            audio_pipeline=MockAudio(),
            manage_wake=False,
        )
        sess.start()
        self.assertTrue(_wait_until(lambda: sess.units_sent >= 1))
        ws.push(
            {
                "type": "tool_call",
                "tool_call_id": "t-protected",
                "name": "ha_call_service",
                "arguments": json.dumps(
                    {
                        "domain": "switch",
                        "service": "turn_on",
                        "entity_id": "switch.cuco_cn_845634950_v3_on_p_2_1",
                    }
                ),
            }
        )
        self.assertTrue(
            _wait_until(
                lambda: any(
                    m.get("tool_call_id") == "t-protected"
                    for m in ws.of_type("input.tool_result.done")
                )
            )
        )
        ha_sess.post.assert_not_called()
        res1 = json.loads(ws.of_type("input.tool_result.done")[0]["content"])
        self.assertEqual(res1.get("error"), "protected_entity")
        self.assertFalse(res1.get("ok"))

        ws.push(
            {
                "type": "tool_call",
                "tool_call_id": "t-lock",
                "name": "ha_call_service",
                "arguments": json.dumps(
                    {
                        "domain": "lock",
                        "service": "unlock",
                        "entity_id": "lock.front_door_lock",
                    }
                ),
            }
        )
        self.assertTrue(
            _wait_until(
                lambda: any(
                    m.get("tool_call_id") == "t-lock"
                    for m in ws.of_type("input.tool_result.done")
                )
            )
        )
        pending = store.get_pending_confirm()
        self.assertIsNotNone(pending)
        self.assertIn("确认", pending["title"])
        lock_msg = [
            m for m in ws.of_type("input.tool_result.done") if m.get("tool_call_id") == "t-lock"
        ][0]
        res2 = json.loads(lock_msg["content"])
        self.assertEqual(res2.get("status"), "needs_confirmation")
        sess.stop("user_stop")
        self.assertTrue(_wait_until(lambda: not sess.is_running))

    def test_multi_turn_resets_previous_reply_after_listen_and_ignores_empty_delta(self) -> None:
        cfg = _make_cfg(idle_timeout_s=3.0, max_session_s=5.0)
        store = StateStore(cfg)
        ws = MockWS(_ready_responder)
        audio = MockAudio()
        replies: list[str] = []
        sess = O5RealtimeSession(
            cfg,
            store=store,
            ws_connect=MockConnector(ws),
            audio_pipeline=audio,
            on_reply=lambda text: replies.append(text),
            manage_wake=False,
        )
        sess.start()
        self.assertTrue(_wait_until(lambda: sess.was_ready))
        # Initial listen before turn 1
        ws.push({"type": "response.output.delta", "kind": "listen"})
        # Turn 1: empty delta ignored, two text deltas + per-unit done concatenate properly
        ws.push({"type": "response.output.delta", "kind": "text", "text": ""})
        ws.push({"type": "response.output.delta", "kind": "text", "text": "你好，"})
        ws.push({"type": "response.done", "text": ""})
        ws.push({"type": "response.output.delta", "kind": "text", "text": "我是助手。"})
        self.assertTrue(_wait_until(lambda: sess.reply_text == "你好，我是助手。"))
        # Turn end: listen keeps previous text visible until next turn produces output
        ws.push({"type": "response.output.delta", "kind": "listen"})
        self.assertTrue(_wait_until(lambda: sess.state == "listening"))
        self.assertEqual(sess.reply_text, "你好，我是助手。")
        # Empty text delta in turn 2 must NOT clear or flip back to speaking
        ws.push({"type": "response.output.delta", "kind": "text", "text": ""})
        time.sleep(0.05)
        self.assertEqual(sess.reply_text, "你好，我是助手。")
        self.assertEqual(sess.state, "listening")
        # Turn 2 first non-empty text replaces turn 1 completely
        ws.push({"type": "response.output.delta", "kind": "text", "text": "今天晴天。"})
        self.assertTrue(_wait_until(lambda: sess.reply_text == "今天晴天。"))
        self.assertEqual(store.snapshot()["voice_status"]["reply"], "今天晴天。")
        # Turn 2 -> Listen -> Turn 3 audio arriving before text clears old reply immediately
        ws.push({"type": "response.output.delta", "kind": "listen"})
        self.assertTrue(_wait_until(lambda: sess.state == "listening"))
        pcm = struct.pack("<8h", *([500] * 8))
        ws.push({"type": "response.output.delta", "kind": "audio", "audio": base64.b64encode(pcm).decode()})
        self.assertTrue(_wait_until(lambda: len(audio.writes) >= 1 and sess.reply_text == ""))
        self.assertEqual(store.snapshot()["voice_status"]["reply"], "")
        ws.push({"type": "response.output.delta", "kind": "text", "text": "第三轮回复"})
        self.assertTrue(_wait_until(lambda: sess.reply_text == "第三轮回复"))
        # Barge-in clears reply immediately
        audio.playing = True
        audio.mic_db = -10.0
        self.assertTrue(_wait_until(lambda: sess.reply_text == "" and store.snapshot()["voice_status"]["reply"] == ""))
        sess.stop("user_stop")
        self.assertTrue(_wait_until(lambda: not sess.is_running))

    def test_connect_failure_resumes_wake_and_budget_fail_closed(self) -> None:
        cfg = _make_cfg()
        wake = FakeWake()
        called = {"connect": 0}

        async def fail_connect(url, **kwargs):
            called["connect"] += 1
            raise RuntimeError("network unreachable")

        sess = O5RealtimeSession(
            cfg,
            store=StateStore(cfg),
            wake_listener=wake,
            ws_connect=fail_connect,
            audio_pipeline=MockAudio(),
        )
        res = sess.run()
        self.assertEqual(res["outcome"], "failed")
        self.assertEqual(called["connect"], 1)
        self.assertEqual(wake.pause_calls, 1)
        self.assertEqual(wake.resume_calls, 1)
        self.assertIn("network unreachable", sess.last_error)

        # Budget guard returning False fails closed before connecting.
        wake2 = FakeWake()
        called2 = {"connect": 0}

        async def should_not_connect(url, **kwargs):
            called2["connect"] += 1
            return MockWS(_ready_responder)

        vlm = MagicMock()
        vlm.try_consume_budget.return_value = False
        sess2 = O5RealtimeSession(
            cfg,
            store=StateStore(cfg),
            wake_listener=wake2,
            vlm_client=vlm,
            ws_connect=should_not_connect,
            audio_pipeline=MockAudio(),
        )
        res2 = sess2.run()
        self.assertEqual(res2["outcome"], "failed")
        self.assertEqual(res2["error_code"], "budget_exhausted")
        self.assertEqual(called2["connect"], 0)
        self.assertEqual(wake2.resume_calls, 1)

        # Budget check raising an exception is fail-closed too.
        wake3 = FakeWake()
        vlm3 = MagicMock()
        vlm3.try_consume_budget.side_effect = RuntimeError("budget db locked")
        sess3 = O5RealtimeSession(
            cfg,
            store=StateStore(cfg),
            wake_listener=wake3,
            vlm_client=vlm3,
            ws_connect=should_not_connect,
            audio_pipeline=MockAudio(),
        )
        res3 = sess3.run()
        self.assertEqual(res3["outcome"], "failed")
        self.assertEqual(res3["error_code"], "budget_exhausted")
        self.assertEqual(called2["connect"], 0)
        self.assertEqual(wake3.resume_calls, 1)

    def test_failure_keeps_modal_open_sends_tts_ref_and_pushes_mic_db(self) -> None:
        cfg = _make_cfg(idle_timeout_s=0.35)
        store_fail = StateStore(cfg)
        store_fail.update_voice(open=True, phase="connecting")

        async def fail_connect(url, **kwargs):
            raise RuntimeError("connect boom")

        sess_fail = O5RealtimeSession(
            cfg,
            store=store_fail,
            ws_connect=fail_connect,
            audio_pipeline=MockAudio(),
            manage_wake=False,
        )
        res = sess_fail.run()
        self.assertEqual(res["outcome"], "failed")
        vs_fail = store_fail.snapshot()["voice_status"]
        self.assertTrue(vs_fail["open"])
        self.assertEqual(vs_fail["phase"], "error")

        # Ready session sends structured tts_prompt_audio object and wires audio.on_mic_level.
        store_ok = StateStore(cfg)
        ws = MockWS(_ready_responder)
        audio = MockAudio()
        audio.on_mic_level = None
        sess_ok = O5RealtimeSession(
            cfg,
            store=store_ok,
            ws_connect=MockConnector(ws),
            audio_pipeline=audio,
            manage_wake=False,
            base_dir=APP_DIR,
        )
        sess_ok.start()
        self.assertTrue(_wait_until(lambda: sess_ok.was_ready))
        init = ws.of_type("session.init")[0]["payload"]
        self.assertIsInstance(init.get("tts_prompt_audio"), dict)
        self.assertEqual(init["tts_prompt_audio"]["source"], "base64")
        self.assertEqual(init["tts_prompt_audio"]["format"], "wav")
        self.assertEqual(init["config"]["tts_prompt_audio"], init["tts_prompt_audio"])
        self.assertIsNotNone(audio.on_mic_level)
        audio.on_mic_level(-22.4)
        self.assertAlmostEqual(store_ok.snapshot()["voice_status"]["mic_db"], -22.4, places=1)
        sess_ok.stop("user_stop")
        self.assertTrue(_wait_until(lambda: not sess_ok.is_running))

    def test_hwref_framing_flush_and_force_dac_unmute(self) -> None:
        from types import SimpleNamespace
        from voice.audio_mgr import AudioManager
        from voice.duplex_audio import (
            HWREF_FLUSH_FRAME,
            HwRefCaptureBackend,
            encode_hwref_play_frames,
        )

        # Play frame encoding: splits >4800B chunks, trims odd byte, exact '<BI' header.
        framed = encode_hwref_play_frames(b"\x01\x02" * 2500 + b"\x99")
        self.assertEqual(framed[:5], b"P" + (4800).to_bytes(4, "little"))
        self.assertEqual(framed[4805:4810], b"P" + (200).to_bytes(4, "little"))
        self.assertEqual(len(framed), 5 + 4800 + 5 + 200)

        # flush() sends 5-byte 'F' control frame without killing a healthy helper.
        written = bytearray()

        class FakeStdin:
            def write(self, data: bytes) -> None:
                written.extend(data)

            def flush(self) -> None:
                pass

            def close(self) -> None:
                pass

        hw = HwRefCaptureBackend(Path("/bin/true"))
        hw.open = MagicMock(side_effect=AssertionError("flush must not respawn live hwref"))
        hw._proc = SimpleNamespace(stdin=FakeStdin(), poll=lambda: None)
        hw._ever_opened = True
        hw.flush()
        self.assertEqual(bytes(written), HWREF_FLUSH_FRAME)
        hw.open.assert_not_called()

        # ensure_speaker_ready(force=True) re-runs amixer even when gain is cached.
        calls: list[list[str]] = []

        def fake_amixer(cmd, **_kwargs):
            calls.append(list(cmd))
            return SimpleNamespace(returncode=0)

        mgr = AudioManager(
            {"voice": {"local_speaker_enabled": True, "local_speaker_gain": 20}},
            amixer_runner=fake_amixer,
        )
        self.assertTrue(mgr.ensure_speaker_ready())
        self.assertEqual(len(calls), 3)
        self.assertTrue(mgr.ensure_speaker_ready())
        self.assertEqual(len(calls), 3)
        self.assertTrue(mgr.ensure_speaker_ready(force=True))
        self.assertEqual(len(calls), 6)
        self.assertEqual(calls[-1], ["amixer", "-q", "sset", "DAC MUTE", "off"])

    def test_committed_action_fallback_and_tool_bool_coercion(self) -> None:
        from ha.tools import _coerce_bool_param
        from voice.o5_realtime_session import _default_system_prompt, _parse_committed_device_action

        # Strict bool coercion prevents "false" string from turning lights ON.
        self.assertFalse(_coerce_bool_param("false"))
        self.assertFalse(_coerce_bool_param("0"))
        self.assertFalse(_coerce_bool_param("off"))
        self.assertFalse(_coerce_bool_param(False))
        self.assertTrue(_coerce_bool_param("true"))
        self.assertTrue(_coerce_bool_param(True))

        cfg = _make_cfg()
        cfg = deep_merge(
            cfg,
            {
                "rooms": [
                    {
                        "id": "living_room",
                        "name": "客厅",
                        "devices": [
                            {
                                "entity_id": "light.philips_cn_53515531_bulb_s_2_light",
                                "name": "沙发灯",
                                "type": "light",
                                "aliases": ["沙发灯", "客厅灯", "主灯"],
                            },
                            {
                                "entity_id": "lock.front_door_lock",
                                "name": "门锁",
                                "type": "lock",
                                "aliases": ["门锁"],
                            },
                        ],
                    }
                ]
            },
        )
        # System prompt includes aliases so model knows "客厅灯"/"主灯".
        prompt = _default_system_prompt(cfg)
        self.assertIn("客厅灯", prompt)
        self.assertIn("主灯", prompt)

        # Positive commitment parses correctly.
        self.assertEqual(
            _parse_committed_device_action("好的，这就为您关闭沙发灯。", cfg),
            ("ha_control_light", {"entity_id": "light.philips_cn_53515531_bulb_s_2_light", "on": False}),
        )
        self.assertEqual(
            _parse_committed_device_action("好的，已为您打开客厅灯。", cfg),
            ("ha_control_light", {"entity_id": "light.philips_cn_53515531_bulb_s_2_light", "on": True}),
        )
        # Negations and high-risk locks must NOT fire via fallback.
        self.assertIsNone(_parse_committed_device_action("好的，不关闭沙发灯。", cfg))
        self.assertIsNone(_parse_committed_device_action("好的，这就为您打开门锁。", cfg))
        self.assertIsNone(_parse_committed_device_action("今天天气很不错。", cfg))

        # End-to-end session: ListenEvent triggers fallback ONLY when no native tool_call ran.
        store = StateStore(cfg)
        tools = MagicMock()
        tools.execute.return_value = {"ok": True}
        ws = MockWS(_ready_responder)
        sess = O5RealtimeSession(
            cfg,
            store=store,
            tools=tools,
            ws_connect=MockConnector(ws),
            audio_pipeline=MockAudio(),
            manage_wake=False,
        )
        sess.start()
        self.assertTrue(_wait_until(lambda: sess.was_ready))
        ws.push({"type": "response.output.delta", "kind": "text", "text": "好的，这就为您关闭沙发灯。"})
        ws.push({"type": "response.output.delta", "kind": "listen"})
        self.assertTrue(_wait_until(lambda: tools.execute.called, timeout=1.5))
        tools.execute.assert_called_once_with(
            "ha_control_light",
            {"entity_id": "light.philips_cn_53515531_bulb_s_2_light", "on": False},
        )
        sess.stop("user_stop")
        self.assertTrue(_wait_until(lambda: not sess.is_running))

    def test_state_store_vision_loop_flags_and_dirty_throttling(self) -> None:
        cfg = _make_cfg()
        store = StateStore(cfg)
        store.set_active_tab(0)
        store.consume_dirty()
        # High-frequency jitter on non-vision tab must NOT mark UI dirty.
        store.update_vision(fps=4.2, motion_score=0.02, mean_luma=0.51)
        self.assertFalse(store.consume_dirty())
        # Semantic state change DOES mark UI dirty.
        store.update_vision(person_present=True)
        self.assertTrue(store.consume_dirty())
        # O(1) vision loop flags reflect state accurately.
        store.update_health({"throttled": True})
        store.update_voice(open=True)
        self.assertEqual(store.vision_loop_flags(), (False, True, True, True))


class ControllerVoiceFallbackTests(unittest.TestCase):
    class _FakeRealtimeSession:
        def __init__(self, outcome: str, was_ready: bool, error: str = "") -> None:
            self.outcome = outcome
            self.was_ready = was_ready
            self.last_error = error
            self.state = "idle"
            self.is_running = False
            self.stop_calls = 0

        def start(self):
            return self

        def join(self, timeout=None):
            return True

        def stop(self, reason="user_stop"):
            self.stop_calls += 1

    def test_o5_failure_falls_back_to_legacy_voice_and_resumes_wake(self) -> None:
        cfg = _make_cfg(fallback_to_legacy_voice=True)
        ctrl = PineaHomeController(cfg)
        wake = FakeWake()
        ctrl.wake_listener = wake
        audio = MagicMock()
        audio.play_tone.return_value = True
        audio.record_utterance.return_value = b""
        ctrl.audio = audio
        ctrl._create_realtime_session = lambda: self._FakeRealtimeSession(
            "failed", False, "HTTP 401 unauthorized"
        )
        ctrl._voice_cancel.clear()
        ctrl._run_voice_flow()
        self.assertGreaterEqual(wake.pause_calls, 1)
        self.assertGreaterEqual(wake.resume_calls, 1)
        audio.play_tone.assert_called_once_with("start")
        audio.record_utterance.assert_called_once()
        snap = ctrl.store.snapshot()["voice_status"]
        self.assertTrue(snap.get("open"))
        self.assertTrue(snap.get("degraded"))
        self.assertEqual(snap.get("mode"), "legacy")
        self.assertEqual(snap.get("phase"), "error")
        self.assertFalse(ctrl._voice_running)
        ctrl.close()

    def test_o5_success_does_not_start_legacy_recording(self) -> None:
        cfg = _make_cfg(fallback_to_legacy_voice=True)
        ctrl = PineaHomeController(cfg)
        wake = FakeWake()
        ctrl.wake_listener = wake
        audio = MagicMock()
        audio.record_utterance.return_value = b""
        ctrl.audio = audio
        ctrl._create_realtime_session = lambda: self._FakeRealtimeSession(
            "completed", True
        )
        ctrl._voice_cancel.clear()
        ctrl._run_voice_flow()
        self.assertGreaterEqual(wake.resume_calls, 1)
        audio.play_tone.assert_not_called()
        audio.record_utterance.assert_not_called()
        self.assertFalse(ctrl._voice_running)
        ctrl.close()

    def test_o5_failure_without_fallback_sets_error(self) -> None:
        cfg = _make_cfg(fallback_to_legacy_voice=False)
        ctrl = PineaHomeController(cfg)
        wake = FakeWake()
        ctrl.wake_listener = wake
        audio = MagicMock()
        ctrl.audio = audio
        ctrl._create_realtime_session = lambda: self._FakeRealtimeSession(
            "failed", False, "auth denied"
        )
        ctrl._voice_cancel.clear()
        ctrl._run_voice_flow()
        audio.play_tone.assert_not_called()
        snap = ctrl.store.snapshot()["voice_status"]
        self.assertTrue(snap.get("open"))
        self.assertEqual(snap.get("phase"), "error")
        self.assertIn("auth denied", snap.get("error", ""))
        self.assertGreaterEqual(wake.resume_calls, 1)
        ctrl.close()


if __name__ == "__main__":
    unittest.main()
