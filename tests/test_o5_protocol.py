"""Host-side tests for o5 realtime WS handshake signing and pure-stdlib codec."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import struct
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.modelbest_auth import (
    ModelBestDeviceSigner,
    build_realtime_headers,
    build_realtime_ws_url,
    post_chat_completions,
)
from core.o5_protocol import (
    AudioDeltaEvent,
    ClosedEvent,
    DEFAULT_MODEL,
    DEFAULT_VOICE,
    DoneEvent,
    ErrorEvent,
    ListenEvent,
    O5ProtocolCodec,
    PLACEHOLDER_JPEG_BYTES,
    QueuedEvent,
    QueueDoneEvent,
    ReadyEvent,
    SILENT_UNIT_16K,
    SILENT_UNIT_16K_F32,
    SpeakEvent,
    StateEvent,
    TextDeltaEvent,
    ToolCallEvent,
    UNIT_BYTES_16K_F32,
    UNIT_BYTES_16K_PCM16,
    float32_to_pcm16,
    pad_audio_unit_16k,
    pcm16_to_float32,
    resample_pcm16,
)


class _FakeDevSig:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def build(self, device_key, method, url, **kwargs):
        self.calls.append(
            {"device_key": device_key, "method": method, "url": url, **kwargs}
        )
        return SimpleNamespace(
            url=url,
            body=b"",
            headers={
                "Authorization": "Bearer sk-device-credential",
                "Signature-Input": 'maix=("@method" "@query");created=123',
                "Signature": "maix=:abcdef:",
            },
        )


class O5HandshakeAuthTests(unittest.TestCase):
    def test_ws_handshake_signs_wss_as_https_get_with_query(self) -> None:
        fake = _FakeDevSig()
        signer = ModelBestDeviceSigner(
            api_key="sk-device-credential",
            device_key="dk-1",
            devsig_mod=fake,
            account="acct",
        )
        headers = signer.sign_ws_handshake(
            "wss://api.modelbest.cn/v1/realtime?model=MiniCPM-o-5.0"
        )
        self.assertEqual(headers["Authorization"], "Bearer sk-device-credential")
        self.assertIn("Signature-Input", headers)
        self.assertEqual(len(fake.calls), 1)
        call = fake.calls[0]
        self.assertEqual(call["device_key"], "dk-1")
        self.assertEqual(call["method"], "GET")
        self.assertEqual(
            call["url"],
            "https://api.modelbest.cn/v1/realtime?model=MiniCPM-o-5.0",
        )
        self.assertEqual(call["sign_query"], "?model=MiniCPM-o-5.0")
        self.assertNotIn("payload", call)

    def test_ws_handshake_rejects_bad_scheme_and_maps_ws_http(self) -> None:
        fake = _FakeDevSig()
        signer = ModelBestDeviceSigner("k", "dk", fake)
        signer.sign_ws_handshake("ws://127.0.0.1:9000/v1/realtime?model=x")
        self.assertEqual(fake.calls[-1]["url"], "http://127.0.0.1:9000/v1/realtime?model=x")
        with self.assertRaises(ValueError):
            signer.sign_ws_handshake("ftp://example.com/x")

    def test_bearer_key_only_never_attaches_devsig(self) -> None:
        fake = _FakeDevSig()
        signer = ModelBestDeviceSigner("sk-device", "dk", fake)
        headers = build_realtime_headers(
            "wss://api.modelbest.cn/v1/realtime?model=MiniCPM-o-5.0",
            api_key="sk-user-personal-key",
            device_signer=signer,
        )
        self.assertEqual(headers, {"Authorization": "Bearer sk-user-personal-key"})
        self.assertNotIn("Signature", headers)
        self.assertEqual(fake.calls, [])

    def test_no_key_uses_device_signer(self) -> None:
        fake = _FakeDevSig()
        signer = ModelBestDeviceSigner("sk-device", "dk", fake)
        headers = build_realtime_headers(
            "wss://api.modelbest.cn/v1/realtime?model=MiniCPM-o-5.0",
            api_key="",
            device_signer=signer,
        )
        self.assertIn("Signature", headers)
        self.assertEqual(len(fake.calls), 1)

    def test_build_realtime_ws_url_sets_model_and_preserves_query(self) -> None:
        url = build_realtime_ws_url(
            "wss://api.modelbest.cn/v1/realtime?foo=bar",
            model="MiniCPM-o-5.5",
        )
        self.assertIn("model=MiniCPM-o-5.5", url)
        self.assertIn("foo=bar", url)
        url2 = build_realtime_ws_url(
            "wss://api.modelbest.cn/v1/realtime?model=old-model",
            model="MiniCPM-o-5.5",
        )
        self.assertEqual(url2.count("model="), 1)
        self.assertIn("model=MiniCPM-o-5.5", url2)
        self.assertEqual(DEFAULT_MODEL, "MiniCPM-o-5.5")
        self.assertEqual(
            build_realtime_ws_url("wss://api.modelbest.cn/v1/realtime"),
            "wss://api.modelbest.cn/v1/realtime?model=MiniCPM-o-5.5",
        )
        with self.assertRaises(ValueError):
            build_realtime_ws_url("http://api.modelbest.cn/v1/realtime", model="m")

    def test_http_post_signing_still_works(self) -> None:
        fake = _FakeDevSig()
        signer = ModelBestDeviceSigner("sk-device", "dk", fake)

        class Sess:
            def __init__(self) -> None:
                self.calls = []

            def post(self, url, **kwargs):
                self.calls.append((url, kwargs))
                resp = SimpleNamespace(status_code=200, raise_for_status=lambda: None)
                return resp

        sess = Sess()
        post_chat_completions(
            sess,
            "https://api.modelbest.cn/v1",
            {"model": "m", "messages": []},
            5.0,
            api_key="",
            device_signer=signer,
        )
        self.assertEqual(fake.calls[0]["method"], "POST")
        self.assertEqual(fake.calls[0]["url"], "https://api.modelbest.cn/v1/chat/completions")
        self.assertEqual(sess.calls[0][1]["headers"]["Connection"], "close")


class O5CodecTests(unittest.TestCase):
    def test_v5_session_init_and_v4_compat(self) -> None:
        codec = O5ProtocolCodec("5")
        msg = codec.build_session_init(
            "你是助手",
            tools=[{"type": "function", "function": {"name": "ha_get_states"}}],
            generate_audio=False,
            mode="omni",
            omni_mode="video",
            input_mode="fc_duplex",
            voice=DEFAULT_VOICE,
        )
        self.assertEqual(msg["type"], "session.init")
        p = msg["payload"]
        self.assertEqual(p["system_prompt"], "你是助手")
        self.assertEqual(p["mode"], "full_duplex")
        self.assertEqual(p["omniMode"], "video")
        self.assertEqual(p["voice"], DEFAULT_VOICE)
        self.assertEqual(DEFAULT_VOICE, "builtin:zh-female-calm.wav")
        self.assertNotIn("tts_prompt_audio", p)
        self.assertNotIn("tts_prompt_audio", p["config"])
        self.assertEqual(p["protocolVersion"], "5")
        self.assertFalse(p["generate_audio"])
        self.assertFalse(p["config"]["generate_audio"])
        self.assertEqual(p["config"]["input_mode"], "fc_duplex")
        self.assertEqual(len(p["tools"]), 1)

        fake_wav = b"RIFF\x24\x00\x00\x00WAVEfmt "
        msg_ref = codec.build_session_init(
            "hi",
            generate_audio=True,
            voice=DEFAULT_VOICE,
            tts_prompt_audio_wav=fake_wav,
        )
        expected_obj = {
            "source": "base64",
            "format": "wav",
            "data": base64.b64encode(fake_wav).decode("ascii"),
        }
        self.assertEqual(msg_ref["payload"]["tts_prompt_audio"], expected_obj)
        self.assertEqual(msg_ref["payload"]["config"]["tts_prompt_audio"], expected_obj)

        codec4 = O5ProtocolCodec("4")
        msg4 = codec4.build_session_init("hi", generate_audio=True, protocol_version="4")
        self.assertEqual(msg4["payload"]["protocolVersion"], "4")
        self.assertEqual(msg4["payload"]["mode"], "full_duplex")

    def test_input_append_silent_unit_and_frames(self) -> None:
        import math

        codec = O5ProtocolCodec("5")
        silent = codec.build_input_append(b"", None)
        self.assertEqual(silent["type"], "input.append")
        inp = silent["input"]
        self.assertEqual(inp["sample_rate"], 16000)
        self.assertEqual(inp["max_slice_nums"], 1)
        decoded = base64.b64decode(inp["audio"])
        self.assertEqual(len(decoded), UNIT_BYTES_16K_F32)
        self.assertEqual(decoded, SILENT_UNIT_16K_F32)
        self.assertEqual(inp["audio_base64"], inp["audio"])
        self.assertNotIn("video_frames", inp)

        # Negative PCM16 samples (-1..-128) must encode to finite float32 (never NaN/Inf).
        neg_pcm = struct.pack("<128h", *range(-128, 0))
        neg_msg = codec.build_input_append(neg_pcm, None)
        neg_f32 = base64.b64decode(neg_msg["input"]["audio"])
        self.assertEqual(len(neg_f32), 128 * 4)
        neg_vals = struct.unpack("<128f", neg_f32)
        self.assertTrue(all(math.isfinite(v) and -1.0 <= v <= 1.0 for v in neg_vals))

        # Explicit pcm16 wire format remains available for backward compatibility.
        raw_pcm = b"\x01\x02" * 16000
        pcm_msg = codec.build_input_append(raw_pcm, None, input_format="pcm16")
        self.assertEqual(base64.b64decode(pcm_msg["input"]["audio"]), raw_pcm)

        jpeg = b"\xff\xd8masked-frame\xff\xd9"
        with_frame = codec.build_input_append(
            raw_pcm,
            [jpeg],
            force_listen=True,
        )
        i2 = with_frame["input"]
        self.assertEqual(len(base64.b64decode(i2["audio"])), UNIT_BYTES_16K_F32)
        self.assertEqual(base64.b64decode(i2["video_frames"][0]), jpeg)
        self.assertTrue(i2["force_listen"])
        self.assertEqual(i2["max_slice_nums"], 1)

    def test_pad_helper_truncates_long_audio_to_one_unit(self) -> None:
        unit = pad_audio_unit_16k(b"\x01" * 40000)
        self.assertEqual(len(unit), 32000)
        self.assertEqual(unit, b"\x01" * 32000)

    def test_tool_result_and_session_close(self) -> None:
        codec = O5ProtocolCodec("5")
        done = codec.build_tool_result_done("call_1", '{"ok": true}')
        self.assertEqual(done["type"], "input.tool_result.done")
        self.assertEqual(done["tool_call_id"], "call_1")
        self.assertEqual(done["content"], '{"ok": true}')
        delta = codec.build_tool_result_delta("call_1", "part")
        self.assertEqual(delta["type"], "input.tool_result.delta")
        self.assertEqual(delta["tool_call_id"], "call_1")
        self.assertEqual(delta["content"], "part")
        close = codec.build_session_close("idle_timeout")
        self.assertEqual(close, {"type": "session.close", "reason": "idle_timeout"})
        self.assertEqual(codec.state, "closing")
        self.assertEqual(codec.encode_message({"a": 1}), '{"a":1}')

    def test_pcm_helpers(self) -> None:
        self.assertEqual(len(pad_audio_unit_16k(b"\x01\x02")), 32000)
        self.assertTrue(pad_audio_unit_16k(b"").startswith(b"\x00\x00"))
        self.assertEqual(SILENT_UNIT_16K, b"\x00" * 32000)
        pcm = struct.pack("<4h", 0, 16384, -16384, 32767)
        f32 = pcm16_to_float32(pcm)
        self.assertEqual(len(f32), 16)
        back = float32_to_pcm16(f32)
        vals = struct.unpack("<4h", back)
        self.assertAlmostEqual(vals[1], 16384, delta=2)
        self.assertAlmostEqual(vals[2], -16384, delta=2)
        rs = resample_pcm16(pcm, 16000, 24000)
        self.assertEqual(len(rs), 12)

    def test_pcm16_to_float32_without_numpy_fallback_matches(self) -> None:
        pcm = struct.pack("<4h", 0, 16384, -16384, 32767)
        expected = pcm16_to_float32(pcm)
        with patch.dict(sys.modules, {"numpy": None}):
            fallback = pcm16_to_float32(pcm)
        self.assertEqual(len(fallback), 16)
        self.assertEqual(fallback, expected)
        vals = struct.unpack("<4f", fallback)
        self.assertAlmostEqual(vals[0], 0.0)
        self.assertAlmostEqual(vals[1], 0.5)
        self.assertAlmostEqual(vals[2], -0.5)
        self.assertAlmostEqual(vals[3], 32767.0 / 32768.0, places=6)

    def test_parse_queue_created_text_audio_states_tool_error_close(self) -> None:
        codec = O5ProtocolCodec("5")
        self.assertEqual(codec.state, "waiting")
        ev = codec.parse_server_event(json.dumps({"type": "session.queued", "position": 3}))
        self.assertIsInstance(ev, QueuedEvent)
        self.assertEqual(ev.position, 3)
        self.assertIsInstance(
            codec.parse_server_event({"type": "session.queue_update", "position": 1}),
            QueuedEvent,
        )
        self.assertIsInstance(
            codec.parse_server_event({"type": "session.queue_done"}),
            QueueDoneEvent,
        )
        ready = codec.parse_server_event(
            {"type": "session.created", "session_id": "sess-1", "protocolVersion": "5"}
        )
        self.assertIsInstance(ready, ReadyEvent)
        self.assertEqual(ready.session_id, "sess-1")
        self.assertEqual(codec.state, "ready")
        self.assertTrue(codec.ready)

        txt = codec.parse_server_event(
            {"type": "response.output.delta", "kind": "text", "text": "你好"}
        )
        self.assertIsInstance(txt, TextDeltaEvent)
        self.assertEqual(txt.text, "你好")
        txt2 = codec.parse_server_event(
            {"type": "response.audio_transcript.delta", "delta": "世界"}
        )
        self.assertIsInstance(txt2, TextDeltaEvent)
        self.assertEqual(txt2.text, "世界")

        pcm16 = struct.pack("<8h", *range(8))
        aud = codec.parse_server_event(
            {
                "type": "response.output.delta",
                "kind": "audio",
                "audio": base64.b64encode(pcm16).decode(),
            }
        )
        self.assertIsInstance(aud, AudioDeltaEvent)
        self.assertEqual(aud.pcm16, pcm16)
        self.assertEqual(aud.sample_rate, 24000)

        listen = codec.parse_server_event(
            {"type": "response.output.delta", "kind": "listen"}
        )
        self.assertIsInstance(listen, ListenEvent)
        speak = codec.parse_server_event(
            {"type": "response.output.delta", "kind": "speak"}
        )
        self.assertIsInstance(speak, SpeakEvent)
        state_ev = codec.parse_server_event(
            {"type": "session.state", "state": "listening"}
        )
        self.assertIsInstance(state_ev, ListenEvent)
        self.assertIsInstance(codec.parse_server_event({"type": "response.done"}), DoneEvent)

        tc = codec.parse_server_event(
            {
                "type": "tool_call",
                "tool_call_id": "call-9",
                "name": "ha_control_light",
                "arguments": json.dumps({"entity_id": "light.living_room_main"}),
            }
        )
        self.assertIsInstance(tc, ToolCallEvent)
        self.assertEqual(tc.tool_call_id, "call-9")
        self.assertEqual(tc.name, "ha_control_light")
        self.assertEqual(tc.arguments["entity_id"], "light.living_room_main")

        err = codec.parse_server_event(
            {"type": "error", "error": {"code": "rate_limit", "message": "slow down"}}
        )
        self.assertIsInstance(err, ErrorEvent)
        self.assertEqual(err.code, "rate_limit")
        self.assertEqual(codec.state, "closed")

        codec2 = O5ProtocolCodec("5")
        closed = codec2.parse_server_event({"type": "session.closed", "reason": "bye"})
        self.assertIsInstance(closed, ClosedEvent)
        self.assertEqual(closed.reason, "bye")
        self.assertEqual(codec2.state, "closed")

    def test_v4_float32_audio_delta(self) -> None:
        codec = O5ProtocolCodec("4")
        f32 = struct.pack("<4f", 0.0, 0.5, -0.5, 0.0)
        ev = codec.parse_server_event(
            {
                "type": "response.output.delta",
                "kind": "audio",
                "audio": base64.b64encode(f32).decode(),
            }
        )
        self.assertIsInstance(ev, AudioDeltaEvent)
        self.assertEqual(ev.source_format, "f32le")
        vals = struct.unpack("<4h", ev.pcm16)
        self.assertEqual(vals[0], 0)
        self.assertAlmostEqual(vals[1], 16384, delta=2)
        self.assertAlmostEqual(vals[2], -16384, delta=2)

    def test_v5_auto_detects_96000b_f32le_including_quiet_waveform_and_silence(self) -> None:
        import math

        codec = O5ProtocolCodec("5", audio_output_format="auto")
        # 24000 samples (1s @ 24kHz) quiet 440Hz sine wave mimicking real MiniCPM-o-5.5 output (max=0.0009).
        samples = [0.0009 * math.sin(2.0 * math.pi * 440.0 * i / 24000.0) for i in range(24000)]
        raw_f32 = struct.pack(f"<{len(samples)}f", *samples)
        self.assertEqual(len(raw_f32), 96000)
        ev = codec.parse_server_event(
            {
                "type": "response.output.delta",
                "kind": "audio",
                "audio": base64.b64encode(raw_f32).decode(),
            }
        )
        self.assertIsInstance(ev, AudioDeltaEvent)
        self.assertEqual(ev.source_format, "f32le")
        self.assertEqual(len(ev.pcm16), 48000)
        pcm_vals = struct.unpack("<24000h", ev.pcm16)
        self.assertLess(max(abs(v) for v in pcm_vals), 40)

        # 96000B of zeros in v5 auto should decode as 1s 48000B PCM16 silence (not 2s slow silence).
        ev_zero = codec.parse_server_event(
            {
                "type": "response.output.delta",
                "kind": "audio",
                "audio": base64.b64encode(b"\x00" * 96000).decode(),
            }
        )
        self.assertIsInstance(ev_zero, AudioDeltaEvent)
        self.assertEqual(ev_zero.source_format, "f32le")
        self.assertEqual(len(ev_zero.pcm16), 48000)

        # Smooth 48000B PCM16 sine wave on a fresh auto codec must remain decoded as pcm16.
        pcm_sine = struct.pack(
            "<24000h",
            *(int(12000 * math.sin(2.0 * math.pi * 440.0 * i / 24000.0)) for i in range(24000)),
        )
        codec_pcm_auto = O5ProtocolCodec("5", audio_output_format="auto")
        ev_pcm = codec_pcm_auto.parse_server_event(
            {
                "type": "response.output.delta",
                "kind": "audio",
                "audio": base64.b64encode(pcm_sine).decode(),
            }
        )
        self.assertIsInstance(ev_pcm, AudioDeltaEvent)
        self.assertEqual(ev_pcm.source_format, "pcm16")
        self.assertEqual(ev_pcm.pcm16, pcm_sine)

    def test_audio_explicit_format_clamping_and_boundaries(self) -> None:
        # Event-explicit format overrides codec audio_output_format.
        codec_f32 = O5ProtocolCodec("5", audio_output_format="f32le")
        pcm16 = struct.pack("<4h", 0, 1000, -1000, 2000)
        ev_override = codec_f32.parse_server_event(
            {
                "type": "response.output.delta",
                "kind": "audio",
                "format": "pcm16",
                "audio": base64.b64encode(pcm16).decode(),
            }
        )
        self.assertIsInstance(ev_override, AudioDeltaEvent)
        self.assertEqual(ev_override.source_format, "pcm16")
        self.assertEqual(ev_override.pcm16, pcm16)

        # Clamping out-of-range floats, NaN, and Inf prevents wrap/overflow clipping.
        raw_extreme = struct.pack("<4f", 2.5, -3.0, float("nan"), float("inf"))
        ev_clamp = codec_f32.parse_server_event(
            {
                "type": "response.output.delta",
                "kind": "audio",
                "format": "f32le",
                "audio": base64.b64encode(raw_extreme).decode(),
            }
        )
        self.assertIsInstance(ev_clamp, AudioDeltaEvent)
        self.assertEqual(struct.unpack("<4h", ev_clamp.pcm16), (32767, -32768, 0, 0))

        # Codec audio_output_format="pcm16" skips auto-detect.
        codec_pcm = O5ProtocolCodec("5", audio_output_format="pcm16")
        ev_forced = codec_pcm.parse_server_event(
            {
                "type": "response.output.delta",
                "kind": "audio",
                "audio": base64.b64encode(raw_extreme).decode(),
            }
        )
        self.assertIsInstance(ev_forced, AudioDeltaEvent)
        self.assertEqual(ev_forced.source_format, "pcm16")
        self.assertEqual(ev_forced.pcm16, raw_extreme)

        # Odd-length PCM16 and non-multiple-of-4 float32 yield invalid_audio ErrorEvent.
        err_odd = codec_pcm.parse_server_event(
            {
                "type": "response.output.delta",
                "kind": "audio",
                "audio": base64.b64encode(b"\x01\x02\x03").decode(),
            }
        )
        self.assertIsInstance(err_odd, ErrorEvent)
        self.assertEqual(err_odd.code, "invalid_audio")

        err_f32_len = codec_f32.parse_server_event(
            {
                "type": "response.output.delta",
                "kind": "audio",
                "format": "f32le",
                "audio": base64.b64encode(b"\x01\x02").decode(),
            }
        )
        self.assertIsInstance(err_f32_len, ErrorEvent)
        self.assertEqual(err_f32_len.code, "invalid_audio")

    def test_single_nan_sticky_silence_0x3c00_and_stateful_upsample(self) -> None:
        import math
        from core.o5_protocol import upsample_2x_pcm16

        # Single NaN inside a 24kHz f32le waveform must still decode as f32le with NaN -> 0.
        codec = O5ProtocolCodec("5", audio_output_format="auto")
        samples = [0.05 * math.sin(2.0 * math.pi * 440.0 * i / 24000.0) for i in range(1200)]
        samples[100] = float("nan")
        raw_nan = struct.pack(f"<{len(samples)}f", *samples)
        ev_nan = codec.parse_server_event(
            {"type": "response.output.delta", "kind": "audio", "audio": base64.b64encode(raw_nan).decode()}
        )
        self.assertIsInstance(ev_nan, AudioDeltaEvent)
        self.assertEqual(ev_nan.source_format, "f32le")
        pcm_nan = struct.unpack(f"<{len(samples)}h", ev_nan.pcm16)
        self.assertEqual(pcm_nan[100], 0)
        self.assertGreater(max(abs(v) for v in pcm_nan), 500)

        # Sticky format: subsequent 4800B all-zero silence frame stays f32le -> 2400B PCM16.
        ev_sil = codec.parse_server_event(
            {"type": "response.output.delta", "kind": "audio", "audio": base64.b64encode(b"\x00" * 4800).decode()}
        )
        self.assertIsInstance(ev_sil, AudioDeltaEvent)
        self.assertEqual(ev_sil.source_format, "f32le")
        self.assertEqual(len(ev_sil.pcm16), 2400)

        # codec.reset() clears sticky latch.
        codec.reset()
        self.assertEqual(codec._detected_audio_format, "")

        # 0x3C00 constant/smooth PCM16 (4800B and 96000B) must NOT be misclassified as f32le.
        for nbytes in (4800, 96000):
            raw_3c00 = struct.pack(f"<{nbytes // 2}h", *([0x3C00] * (nbytes // 2)))
            codec_3c = O5ProtocolCodec("5", audio_output_format="auto")
            ev_3c = codec_3c.parse_server_event(
                {"type": "response.output.delta", "kind": "audio", "audio": base64.b64encode(raw_3c00).decode()}
            )
            self.assertIsInstance(ev_3c, AudioDeltaEvent)
            self.assertEqual(ev_3c.source_format, "pcm16")
            self.assertEqual(ev_3c.pcm16, raw_3c00)

        # Stateful 2x upsampling preserves smooth midpoint across chunk boundaries.
        c1 = struct.pack("<2h", 100, 200)
        c2 = struct.pack("<2h", 400, 600)
        up1, state1 = upsample_2x_pcm16(c1, prev_sample=None)
        up2, state2 = upsample_2x_pcm16(c2, prev_sample=state1)
        self.assertEqual(struct.unpack("<4h", up1), (100, 100, 150, 200))
        self.assertEqual(struct.unpack("<4h", up2), (300, 400, 500, 600))
        self.assertEqual(state2, 600)

    def test_placeholder_jpeg_is_valid_marker_bytes(self) -> None:
        self.assertTrue(PLACEHOLDER_JPEG_BYTES.startswith(b"\xff\xd8"))
        self.assertTrue(PLACEHOLDER_JPEG_BYTES.endswith(b"\xff\xd9"))


if __name__ == "__main__":
    unittest.main()
