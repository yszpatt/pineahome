"""Comprehensive unit tests for VoxCPM2, AudioManager/Arbiter, TTSRouter, duplex fallback, and Web TTS API."""
from __future__ import annotations

import base64
from datetime import datetime
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import APP_DIR, deep_merge, load_config
from core.event_bus import EventBus
from core.state_store import StateStore
from ha.client import HomeAssistantClient
from main import PineaHomeController
from voice.audio_mgr import (
    AudioArbiter,
    AudioManager,
    compute_rms_db,
    ensure_dac_playback_ready,
    synthesize_tone_pcm,
)
from voice.duplex_audio import DuplexAudioPipeline, HwRefCaptureBackend, SubbandAplayBackend
from voice.o5_realtime_session import O5RealtimeSession
from voice.tts_router import DEFAULT_PROMPT_TEXTS, TTSRouter
from voice.voxcpm_client import (
    VoxCPMClient,
    VoxCPMError,
    build_wav_bytes,
    fix_wav_header,
    parse_wav_bytes,
)
from web.server import WebAdminServer


def _make_streaming_wav(pcm: bytes, sample_rate: int = 48000, channels: int = 1) -> bytes:
    """Build a streaming WAV with 0xFFFFFFFF RIFF and data chunk sizes like VoxCPM2 emits."""
    frame_size = channels * 2
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        0xFFFFFFFF,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sample_rate,
        sample_rate * frame_size,
        frame_size,
        16,
        b"data",
        0xFFFFFFFF,
    )
    return header + pcm


def _make_reordered_wav(pcm: bytes, sample_rate: int = 24000) -> bytes:
    junk = struct.pack("<4sI", b"JUNK", 4) + b"\x00\x00\x00\x00"
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
    list_c = struct.pack("<4sI", b"LIST", 3) + b"abc\x00"  # odd size -> padded
    data = struct.pack("<4sI", b"data", len(pcm)) + pcm
    body = b"WAVE" + junk + fmt + list_c + data
    return struct.pack("<4sI", b"RIFF", len(body)) + body


def _sse_lines(wav_bytes: bytes, chunk_size: int = 2048) -> list[bytes]:
    lines: list[bytes] = []
    for off in range(0, len(wav_bytes), chunk_size):
        b64 = base64.b64encode(wav_bytes[off : off + chunk_size]).decode("ascii")
        lines.append(
            ("data: " + json.dumps({"type": "speech.audio.delta", "audio": b64}) + "\n").encode("utf-8")
        )
    lines.append(
        (
            "data: "
            + json.dumps(
                {
                    "type": "speech.audio.done",
                    "usage": {"input_tokens": 3, "output_tokens": 10, "total_tokens": 13},
                }
            )
            + "\n"
        ).encode("utf-8")
    )
    return lines


class _FakeSSEResp:
    def __init__(self, lines: list[bytes], status_code: int = 200, content_type: str = "text/event-stream", content: bytes = b"") -> None:
        self._lines = lines
        self.status_code = status_code
        self.status = status_code
        self.headers = {"Content-Type": content_type}
        self.content = content
        self._read_done = False
        self.text = ""

    def iter_lines(self):
        return iter(self._lines)

    def read(self, _n: int = -1) -> bytes:
        if self._read_done:
            return b""
        self._read_done = True
        return self.content

    def close(self) -> None:
        pass

    def __iter__(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def _http_call(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, bytes]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urlopen(req, timeout=5) as resp:
            return resp.status, resp.read()
    except HTTPError as err:
        try:
            return err.code, err.read()
        finally:
            err.close()


class VoxCPMClientTests(unittest.TestCase):
    def test_wav_sanitizer_handles_streaming_0xffffffff_and_chunk_order(self) -> None:
        pcm = synthesize_tone_pcm(440.0, duration_s=0.1, sample_rate=48000)
        stream_wav = _make_streaming_wav(pcm, sample_rate=48000)
        self.assertEqual(struct.unpack_from("<I", stream_wav, 40)[0], 0xFFFFFFFF)
        fixed = fix_wav_header(stream_wav)
        self.assertEqual(struct.unpack_from("<I", fixed, 4)[0], 36 + len(pcm))
        self.assertEqual(struct.unpack_from("<I", fixed, 40)[0], len(pcm))
        out_pcm, sr, ch, sw = parse_wav_bytes(fixed)
        self.assertEqual((out_pcm, sr, ch, sw), (pcm, 48000, 1, 2))

        reordered = _make_reordered_wav(pcm[:4800], sample_rate=24000)
        r_pcm, r_sr, r_ch, r_sw = parse_wav_bytes(reordered)
        self.assertEqual((r_pcm, r_sr, r_ch, r_sw), (pcm[:4800], 24000, 1, 2))

    def test_sse_synthesis_with_bearer_and_devsig_and_redaction(self) -> None:
        pcm = synthesize_tone_pcm(523.0, duration_s=0.12, sample_rate=48000)
        stream_wav = _make_streaming_wav(pcm, sample_rate=48000)
        sess = MagicMock()
        sess.post.return_value = _FakeSSEResp(_sse_lines(stream_wav))

        cfg = {"ai": {"api_base": "https://api.modelbest.cn/v1", "api_key": "sk-secret-vox-123"}}
        client = VoxCPMClient(cfg, session=sess)
        res = client.synthesize("你好，欢迎回家", target_sample_rate=24000)
        self.assertEqual(res.sample_rate, 24000)
        self.assertEqual(struct.unpack_from("<I", res.wav_bytes, 40)[0], len(res.pcm_bytes))
        self.assertNotEqual(struct.unpack_from("<I", res.wav_bytes, 4)[0], 0xFFFFFFFF)
        self.assertEqual(res.usage.get("total_tokens"), 13)
        self.assertGreater(res.first_chunk_ms, 0.0)
        self.assertFalse(sess.post.call_args.kwargs["allow_redirects"])
        self.assertEqual(
            sess.post.call_args.args[0],
            "https://api.modelbest.cn/v1/audio/speech",
        )

        # Direct audio/wav response path with devsig signer
        signer = MagicMock()
        signer.sign_post.return_value = (
            "https://api.modelbest.cn/v1/audio/speech",
            b"{}",
            {"Authorization": "Bearer sk-device-hidden", "Signature": "maix=:sig:"},
        )
        sess2 = MagicMock()
        sess2.post.return_value = _FakeSSEResp(
            [], content_type="audio/wav", content=build_wav_bytes(pcm, 48000)
        )
        client_sig = VoxCPMClient({"ai": {"auth_mode": "modelbest_devsig"}}, device_signer=signer, session=sess2)
        res_sig = client_sig.synthesize("欢迎回家")
        signer.sign_post.assert_called_once()
        self.assertEqual(res_sig.sample_rate, 48000)

        # Error redaction strips secrets and signatures
        sess_err = MagicMock()
        err_resp = _FakeSSEResp([], status_code=401)
        err_resp.text = "Authorization Bearer sk-secret-vox-123 Signature=abc123"
        sess_err.post.return_value = err_resp
        client_err = VoxCPMClient(cfg, session=sess_err)
        with self.assertRaises(VoxCPMError) as ctx:
            client_err.synthesize("测试")
        self.assertNotIn("sk-secret-vox-123", str(ctx.exception))
        self.assertNotIn("abc123", str(ctx.exception))

    def test_sse_deadline_line_length_and_streaming_audio_cap(self) -> None:
        from unittest.mock import patch
        from voice.voxcpm_client import MAX_OUTPUT_AUDIO_BYTES, MAX_SSE_LINE_BYTES

        cfg = {"ai": {"api_base": "https://api.modelbest.cn/v1", "api_key": "sk-test-lim"}}

        # Oversized SSE line rejected before JSON parsing.
        sess_long = MagicMock()
        sess_long.post.return_value = _FakeSSEResp([b"data: " + b"A" * (MAX_SSE_LINE_BYTES + 10)])
        with self.assertRaises(VoxCPMError) as ctx_long:
            VoxCPMClient(cfg, session=sess_long).synthesize("测试")
        self.assertEqual(ctx_long.exception.code, "line_too_long")

        # Total deadline enforced across slow SSE chunks.
        class _SlowResp(_FakeSSEResp):
            def iter_lines(self, chunk_size=16384):
                yield b": keepalive\n"
                time.sleep(0.05)
                yield b": keepalive\n"

        sess_slow = MagicMock()
        sess_slow.post.return_value = _SlowResp([])
        mono_vals = iter([100.0, 100.0, 105.0, 105.0])
        with patch("voice.voxcpm_client.time.monotonic", side_effect=lambda: next(mono_vals)):
            with self.assertRaises(VoxCPMError) as ctx_to:
                VoxCPMClient(cfg, session=sess_slow, timeout_s=1.0).synthesize("测试")
        self.assertEqual(ctx_to.exception.code, "timeout")

        # Streaming audio/ response uses iter_content and never touches .content.
        class _StreamingAudioResp:
            status_code = 200
            headers = {"Content-Type": "audio/wav"}
            text = ""

            @property
            def content(self):
                raise AssertionError(".content must not be accessed when iter_content exists")

            def iter_content(self, chunk_size=16384):
                for _ in range((MAX_OUTPUT_AUDIO_BYTES // 1024 // 1024) + 2):
                    yield b"\x00" * (1024 * 1024)

            def close(self):
                pass

        sess_big = MagicMock()
        sess_big.post.return_value = _StreamingAudioResp()
        with self.assertRaises(VoxCPMError) as ctx_big:
            VoxCPMClient(cfg, session=sess_big).synthesize("测试")
        self.assertEqual(ctx_big.exception.code, "output_too_large")


class AudioManagerAndArbiterTests(unittest.TestCase):
    def test_dac_mixer_clamps_gain_and_sets_gain_before_unmute(self) -> None:
        calls: list[list[str]] = []

        def fake_run(cmd, **_kwargs):
            calls.append(list(cmd))
            return SimpleNamespace(returncode=0)

        res = ensure_dac_playback_ready(120, runner=fake_run)
        self.assertTrue(res["ok"])
        self.assertEqual(res["gain"], 90)
        self.assertTrue(res["unmuted"])
        self.assertEqual(calls[0][-2:], ["TX LEFT DIG GAIN", "90"])
        self.assertEqual(calls[1][-2:], ["TX RIGHT DIG GAIN", "90"])
        self.assertEqual(calls[2][-2:], ["DAC MUTE", "off"])

    def test_aplay_pipe_drains_cleanly_and_missing_aplay_degrades(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_file = root / "played.pcm"
            args_file = root / "args.json"
            fake_aplay = root / "fake_aplay.py"
            fake_aplay.write_text(
                "#!/usr/bin/env python3\n"
                "import json, pathlib, sys, time\n"
                f"pathlib.Path({str(args_file)!r}).write_text(json.dumps(sys.argv[1:]))\n"
                "data = sys.stdin.buffer.read()\n"
                "time.sleep(0.05)\n"
                f"pathlib.Path({str(out_file)!r}).write_bytes(data)\n",
                encoding="utf-8",
            )
            fake_aplay.chmod(0o755)
            mixer_calls: list[list[str]] = []
            cfg = {"voice": {"local_speaker_enabled": True, "local_speaker_gain": 42}}
            mgr = AudioManager(
                cfg,
                aplay_binary=str(fake_aplay),
                amixer_runner=lambda cmd, **_: (mixer_calls.append(list(cmd)), SimpleNamespace(returncode=0))[1],
            )
            pcm = synthesize_tone_pcm(660.0, duration_s=0.1, sample_rate=16000)
            self.assertTrue(mgr.play_tone("ok"))
            self.assertTrue(mgr.play_pcm(pcm, sample_rate=16000, channels=1))
            self.assertEqual(out_file.read_bytes(), pcm)
            self.assertIn("plughw:0,1", json.loads(args_file.read_text()))
            # amixer only runs once while gain is unchanged
            self.assertEqual(len(mixer_calls), 3)

            # Graceful degradation when aplay is absent
            mgr_missing = AudioManager(cfg, aplay_binary="")
            self.assertFalse(mgr_missing.play_tone("ok"))

    def test_arbiter_duplex_suppression_and_alert_preemption(self) -> None:
        arb = AudioArbiter()
        preempted = threading.Event()

        # acquire_duplex must return False and NOT flip _duplex_active when playback lock is held.
        ok_hold, ev_hold = arb.request_playback(priority="normal", preempt=False)
        self.assertTrue(ok_hold)
        arb._active_proc = None  # simulate uninterruptible lock holder
        self.assertFalse(arb.acquire_duplex(on_preempt=preempted.set, wait_timeout_s=0.05))
        self.assertFalse(arb.is_duplex_active())
        arb.finish_playback(ev_hold)

        # Normal priority with preempt=True still MUST NOT preempt active duplex.
        def _on_preempt():
            preempted.set()
            arb.release_duplex()

        self.assertTrue(arb.acquire_duplex(on_preempt=_on_preempt))
        self.assertTrue(arb.is_duplex_active())
        ok_norm, ev_norm = arb.request_playback(priority="normal", preempt=True)
        self.assertFalse(ok_norm)
        self.assertIsNone(ev_norm)
        self.assertFalse(preempted.is_set())

        # Alert preempts duplex and waits until release_duplex() fires.
        ok_alert, ev_alert = arb.request_playback(priority="alert", preempt=True, duplex_wait_timeout_s=0.5)
        self.assertTrue(ok_alert)
        self.assertTrue(preempted.is_set())
        self.assertFalse(arb.is_duplex_active())
        arb.finish_playback(ev_alert)

        # Alert times out cleanly if duplex fails to release.
        self.assertTrue(arb.acquire_duplex(on_preempt=lambda: None))
        ok_to, ev_to = arb.request_playback(priority="alert", preempt=True, duplex_wait_timeout_s=0.05)
        self.assertFalse(ok_to)
        self.assertIsNone(ev_to)
        arb.release_duplex()

        # Lower-priority active playback is cancelled by urgent alert preemption.
        ok1, ev1 = arb.request_playback(priority="normal", preempt=False)
        self.assertTrue(ok1)

        done_evt = threading.Event()
        def _worker():
            time.sleep(0.05)
            arb.finish_playback(ev1)
            done_evt.set()

        threading.Thread(target=_worker, daemon=True).start()
        ok2, ev2 = arb.request_playback(priority="alert", preempt=True)
        self.assertTrue(ok2)
        self.assertTrue(ev1.is_set())
        self.assertTrue(done_evt.wait(1.0))
        arb.finish_playback(ev2)

        # AudioManager.busy is lock-backed property.
        mgr = AudioManager({})
        mgr.busy = True
        self.assertTrue(mgr.busy)
        mgr.busy = False
        self.assertFalse(mgr.busy)


class TTSRouterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base_cfg = deep_merge(
            load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False),
            {
                "home_assistant": {"token": "tok"},
                "vision": {"schedule": {"quiet_hours_enabled": True, "quiet_start": "23:00", "quiet_end": "07:30", "suppress_speaker_in_quiet": True}},
            },
        )
        self.bus = EventBus()
        self.store = StateStore(self.base_cfg)
        self.store.set_ha_connection(True, "ws", "")
        self.ha_sess = MagicMock()
        self.ha_sess.post.return_value = SimpleNamespace(status_code=200, text="{}", json=lambda: [], raise_for_status=lambda: None)
        self.ha = HomeAssistantClient(self.base_cfg, self.bus, self.store, session=self.ha_sess)
        self.audio = MagicMock()
        self.audio.is_duplex_active.return_value = False
        self.audio.play_wav_file.return_value = True
        self.audio.play_wav_bytes.return_value = True
        self.audio.play_tone.return_value = True

    def test_static_wav_hits_locally_without_ha_speaker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_dir = root / "assets" / "audio"
            wav_dir.mkdir(parents=True)
            (wav_dir / "welcome_home.wav").write_bytes(build_wav_bytes(b"\x01\x00" * 1600, 16000))
            vox = MagicMock(configured=True)
            router = TTSRouter(
                self.base_cfg,
                self.ha,
                self.audio,
                self.store,
                self.bus,
                base_dir=root,
                voxcpm_client=vox,
                now_fn=lambda: datetime(2026, 12, 22, 14, 0),
            )
            res = router.speak("欢迎回家", priority="normal", prompt_id="welcome_home")
            self.assertTrue(res["ok"])
            self.assertEqual(res["channel"], "static_wav")
            self.assertTrue(res["local_played"])
            self.assertFalse(res["ha_speaker"])
            self.ha_sess.post.assert_not_called()
            vox.synthesize.assert_not_called()
            self.assertIsNone(router.resolve_prompt_wav("../secret"))

    def test_quiet_hours_and_duplex_suppression_vs_alert_preempt(self) -> None:
        router = TTSRouter(
            self.base_cfg,
            self.ha,
            self.audio,
            self.store,
            self.bus,
            voxcpm_client=MagicMock(configured=False),
            now_fn=lambda: datetime(2026, 12, 22, 23, 30),
        )
        res_quiet = router.speak("欢迎回家", priority="normal", prompt_id="welcome_home")
        self.assertTrue(res_quiet["suppressed"])
        self.assertEqual(res_quiet["reason"], "quiet_hours")
        self.audio.play_wav_file.assert_not_called()

        # Daytime duplex suppresses normal prompts, urgent alerts preempt duplex.
        router_day = TTSRouter(
            self.base_cfg,
            self.ha,
            self.audio,
            self.store,
            self.bus,
            voxcpm_client=MagicMock(configured=False),
            now_fn=lambda: datetime(2026, 12, 22, 15, 0),
        )
        self.audio.is_duplex_active.return_value = True
        res_dup = router_day.speak("欢迎回家", priority="normal", prompt_id="welcome_home")
        self.assertTrue(res_dup["suppressed"])
        self.assertEqual(res_dup["reason"], "duplex_active")
        router_day.speak("注意跌倒", priority="alert", prompt_id="fall_guard")
        self.audio.preempt_duplex.assert_called_once()

    def test_voxcpm2_dynamic_synthesis_and_failure_fallback(self) -> None:
        pcm = synthesize_tone_pcm(440.0, duration_s=0.1, sample_rate=48000)
        vox = MagicMock(configured=True)
        vox.synthesize.return_value = SimpleNamespace(wav_bytes=build_wav_bytes(pcm, 48000))
        router = TTSRouter(
            deep_merge(self.base_cfg, {"voice": {"guard_prompt_mode": "voxcpm2"}}),
            self.ha,
            self.audio,
            self.store,
            self.bus,
            voxcpm_client=vox,
            now_fn=lambda: datetime(2026, 12, 22, 12, 0),
        )
        res = router.speak("动态播报内容", priority="normal")
        self.assertEqual(res["channel"], "voxcpm2")
        self.audio.play_wav_bytes.assert_called_once()

        # Failure falls back to local tone cleanly.
        vox.synthesize.side_effect = VoxCPMError("offline", code="request_failed")
        res_fb = router.speak("回退测试", priority="normal")
        self.assertEqual(res_fb["channel"], "local_tone")
        self.audio.play_tone.assert_called_once_with("ok")


class DuplexAndSessionTests(unittest.TestCase):
    def test_hwref_upsample_option_and_runtime_crash_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_bin = root / "in.pcm"
            script = root / "hwref_crash.py"
            script.write_text(
                "#!/usr/bin/env python3\n"
                "import sys, pathlib\n"
                "data = sys.stdin.buffer.read(9610)\n"
                f"pathlib.Path({str(out_bin)!r}).write_bytes(data)\n"
                "sys.stderr.write('hwref: AX_AI_GetFrame(0, 0, &frame, 500) failed (0x80200220)\\n')\n"
                "sys.stderr.flush()\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            script.chmod(0o755)
            hw = HwRefCaptureBackend(
                script,
                route=3,
                play_rate=48000,
                upsample_stdin_to_play_rate=True,
            )
            self.assertTrue(hw.open())
            hw.write(b"\x10\x00" * 2400)  # 4800B @ 24kHz -> 9600B @ 48kHz
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not hw.has_exited_abnormally():
                time.sleep(0.02)
            self.assertTrue(hw.has_exited_abnormally())
            self.assertIn("AX_AI_GetFrame", hw.last_error)
            # 9600B upsampled PCM framed as two 4800B 'P' packets (5B header + 4800B each = 9610B)
            raw_framed = out_bin.read_bytes()
            self.assertEqual(len(raw_framed), 9610)
            hdr = b"P" + (4800).to_bytes(4, "little")
            self.assertEqual(raw_framed[:5], hdr)
            self.assertEqual(raw_framed[4805:4810], hdr)
            hw.close()

            # DuplexAudioPipeline auto-falls back when owned HwRefCaptureBackend exits abnormally.
            script_runtime = root / "hwref_runtime_crash.py"
            script_runtime.write_text(
                "#!/usr/bin/env python3\n"
                "import sys, time\n"
                "time.sleep(0.15)\n"
                "sys.stderr.write('hwref: AX_AI_GetFrame(0, 0, &frame, 500) failed (0x80200220)\\n')\n"
                "sys.stderr.flush()\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            script_runtime.chmod(0o755)
            cfg = deep_merge(
                load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False),
                {"voice": {"duplex": {"hwref_binary": str(script_runtime)}}},
            )
            audio_mgr = MagicMock()
            wake = MagicMock()
            wake._mic_released = threading.Event()
            pipe = DuplexAudioPipeline(cfg, audio_mgr=audio_mgr, wake_listener=wake)
            pipe.open()
            wake.pause.assert_called_once()
            audio_mgr.acquire_duplex.assert_called_once()
            audio_mgr.ensure_speaker_ready.assert_called_once_with(force=True)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not pipe._backend.has_exited_abnormally():
                time.sleep(0.02)
            self.assertTrue(pipe._backend.has_exited_abnormally())
            pipe.write_pcm_24k(b"\x00" * 960)
            self.assertTrue(pipe.fallback_triggered)
            self.assertIsInstance(pipe._backend, SubbandAplayBackend)
            pipe.close()
            audio_mgr.release_duplex.assert_called_once()

    def test_o5_session_retries_once_on_transient_connection_closed_and_redacts_secret(self) -> None:
        from tests.test_o5_realtime_session import MockAudio, MockWS, _make_cfg, _ready_responder

        class ConnectionClosedError(Exception):
            pass

        attempts = {"n": 0}
        signer = MagicMock()
        signer.sign_ws_handshake.side_effect = [
            {"Signature": "sig-1"},
            {"Signature": "sig-2"},
        ]

        async def flaky_connect(url, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise ConnectionClosedError("no close frame Bearer sk-secret-999")
            return MockWS(_ready_responder)

        cfg = _make_cfg()
        cfg["ai"]["api_key"] = ""
        cfg["ai"]["auth_mode"] = "modelbest_devsig"
        cfg["ai"]["realtime"]["audio_output_format"] = "f32le"
        sess = O5RealtimeSession(
            cfg,
            store=StateStore(cfg),
            device_signer=signer,
            ws_connect=flaky_connect,
            audio_pipeline=MockAudio(),
            manage_wake=False,
        )
        sess.start()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not sess.was_ready:
            time.sleep(0.02)
        sess.stop("user_stop")
        sess.join(timeout=2.0)
        self.assertEqual(attempts["n"], 2)
        self.assertEqual(signer.sign_ws_handshake.call_count, 2)
        self.assertTrue(sess.was_ready)
        self.assertEqual(sess.codec.audio_output_format, "f32le")

        # Non-retryable 401 fails once and redacts key
        attempts2 = {"n": 0}
        async def auth_fail(url, **kwargs):
            attempts2["n"] += 1
            raise ConnectionClosedError("401 unauthorized Bearer sk-top-secret-42")

        cfg_auth = _make_cfg()
        cfg_auth["ai"]["api_key"] = "sk-top-secret-42"
        sess2 = O5RealtimeSession(
            cfg_auth,
            store=StateStore(cfg_auth),
            ws_connect=auth_fail,
            audio_pipeline=MockAudio(),
            manage_wake=False,
        )
        sess2.run()
        self.assertEqual(attempts2["n"], 1)
        self.assertNotIn("sk-top-secret-42", sess2.last_error)


class ControllerAndWebTTSTests(unittest.TestCase):
    def test_arming_toggle_announces_guard_on_off_and_skips_vision_auto_leave(self) -> None:
        cfg = deep_merge(
            load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False),
            {"vision": {"storage": {"db_path": ":memory:"}}},
        )
        ctrl = PineaHomeController(cfg)
        ctrl.tts = MagicMock()
        try:
            ctrl.set_arming_mode("away", source="manual", announce=True)
            ctrl.tts.speak.assert_called_with("已开启守护模式", priority="normal", prompt_id="mode_guard_on")
            ctrl.set_arming_mode("home", source="manual", announce=True)
            ctrl.tts.speak.assert_called_with("已关闭守护模式", priority="normal", prompt_id="mode_guard_off")
            ctrl.tts.reset_mock()
            ctrl._services_started = True
            ctrl.set_arming_mode("away", source="vision:auto_leave")
            ctrl.tts.speak.assert_not_called()
        finally:
            ctrl.close()

    def test_web_test_tts_static_wav_and_voxcpm2_probe_and_config_hot_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_text = (APP_DIR / "config.yaml").read_text(encoding="utf-8")
            (root / "config.yaml").write_text(base_text, encoding="utf-8")
            wav_dir = root / "assets" / "audio"
            wav_dir.mkdir(parents=True)
            pcm = synthesize_tone_pcm(440.0, duration_s=0.1, sample_rate=48000)
            wav_bytes = build_wav_bytes(pcm, 48000)
            (wav_dir / "welcome_home.wav").write_bytes(wav_bytes)

            cfg = deep_merge(
                load_config(root, picoclaw_dir=None, modelbest_dir=None),
                {"ai": {"api_key": "sk-web-tts-secret-555"}},
            )
            ctrl = PineaHomeController(cfg, base_dir=root)
            ctrl.audio.play_wav_file = MagicMock(return_value=True)
            ctrl.audio.play_wav_bytes = MagicMock(return_value=True)
            diag_sess = MagicMock()
            diag_sess.post.return_value = _FakeSSEResp(_sse_lines(_make_streaming_wav(pcm, 48000)))
            srv = WebAdminServer(
                ctrl,
                base_dir=root,
                host="127.0.0.1",
                port=0,
                picoclaw_dir=None,
                modelbest_dir=None,
                diag_session=diag_sess,
            )
            port = srv.start()
            base = f"http://127.0.0.1:{port}"
            try:
                st_bad, _ = _http_call(
                    f"{base}/api/test/tts",
                    method="POST",
                    body={"mode": "static_wav", "prompt_id": "../config"},
                )
                self.assertEqual(st_bad, 400)

                st_ok, raw_ok = _http_call(
                    f"{base}/api/test/tts",
                    method="POST",
                    body={"mode": "static_wav", "prompt_id": "welcome_home"},
                )
                self.assertEqual(st_ok, 200)
                self.assertTrue(json.loads(raw_ok)["played"])
                ctrl.audio.play_wav_file.assert_called_once()

                st_vp, raw_vp = _http_call(
                    f"{base}/api/test/tts",
                    method="POST",
                    body={"mode": "voxcpm2_probe", "play": False, "message": "测试合成"},
                )
                self.assertEqual(st_vp, 200)
                vp = json.loads(raw_vp)
                self.assertTrue(vp["ok"])
                self.assertFalse(vp["played"])
                self.assertEqual(vp["sample_rate"], 48000)
                self.assertNotIn("sk-web-tts-secret-555", raw_vp.decode("utf-8"))

                st_vpp, raw_vpp = _http_call(
                    f"{base}/api/test/tts",
                    method="POST",
                    body={"mode": "voxcpm2_probe", "play": True, "message": "测试播报"},
                )
                self.assertEqual(st_vpp, 200)
                self.assertTrue(json.loads(raw_vpp)["played"])
                ctrl.audio.play_wav_bytes.assert_called_once()

                st_over, _ = _http_call(
                    f"{base}/api/test/tts",
                    method="POST",
                    body={"mode": "voxcpm2_probe", "play": False, "message": "字" * 201},
                )
                self.assertEqual(st_over, 400)
            finally:
                srv.stop()
                ctrl.close()

    def test_hwref_no_auto_restart_concurrent_fallback_and_stateful_upsample(self) -> None:
        from unittest.mock import patch

        # P1 #2: crashed proc must set crashed=True and NEVER auto-restart via open() in write()/_write_chunk().
        hw = HwRefCaptureBackend(Path("/bin/true"))
        hw._ever_opened = True
        hw.open = MagicMock(side_effect=AssertionError("must not auto-reopen crashed hwref"))
        dead_proc = MagicMock()
        dead_proc.poll.return_value = 1
        dead_proc.stdin = MagicMock()
        hw._proc = dead_proc
        hw.write(b"\x01\x00" * 100)
        self.assertTrue(hw.crashed)
        self.assertEqual(hw.exit_code, 1)
        hw._write_chunk(b"\x01\x00" * 100)
        hw.open.assert_not_called()

        # P2 #1: stateful 24k->48k upsample continuous across consecutive write() calls.
        hw_up = HwRefCaptureBackend(Path("/bin/true"), play_rate=48000, upsample_stdin_to_play_rate=True)
        hw_up._ever_opened = True
        live_proc = MagicMock()
        live_proc.poll.return_value = None
        hw_up._proc = live_proc
        hw_up._write_thread = MagicMock()
        hw_up._write_thread.is_alive.return_value = True
        hw_up.write(struct.pack("<2h", 100, 200))
        hw_up.write(struct.pack("<2h", 400, 600))
        q1 = hw_up._write_q.get_nowait()
        q2 = hw_up._write_q.get_nowait()
        self.assertEqual(struct.unpack("<4h", q1), (100, 100, 150, 200))
        self.assertEqual(struct.unpack("<4h", q2), (300, 400, 500, 600))

        # P1 #3: concurrent _fallback_to_subband calls only instantiate SubbandAplayBackend once.
        pipe = DuplexAudioPipeline({"ai": {"realtime": {"echo_mode": "auto"}}})
        pipe._opened = True
        failed = MagicMock()
        pipe._backend = failed
        created = {"count": 0}
        created_lock = threading.Lock()

        class _SlowSubband:
            def __init__(self, **_kwargs):
                time.sleep(0.05)
                with created_lock:
                    created["count"] += 1

            def open(self):
                return True

            def close(self):
                pass

        with patch("voice.duplex_audio.SubbandAplayBackend", _SlowSubband):
            t1 = threading.Thread(target=lambda: pipe._fallback_to_subband("runtime_exit", failed))
            t2 = threading.Thread(target=lambda: pipe._fallback_to_subband("runtime_exit", failed))
            t1.start()
            t2.start()
            t1.join(timeout=2.0)
            t2.join(timeout=2.0)
        self.assertEqual(created["count"], 1)
        self.assertTrue(pipe.fallback_triggered)
        failed.close.assert_called_once()

    def test_legacy_voice_resets_degraded_and_o5_retry_avoids_error_flash(self) -> None:
        from tests.test_o5_realtime_session import MockAudio, MockWS, _make_cfg, _ready_responder

        # P2 #4: switching to _realtime_enabled()==False resets degraded/status.
        cfg_leg = deep_merge(
            load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False),
            {
                "ai": {"protocol": "o5_realtime", "realtime": {"enabled": False}},
                "vision": {"storage": {"db_path": ":memory:"}},
            },
        )
        ctrl = PineaHomeController(cfg_leg)
        try:
            ctrl.store.update_voice(degraded=True, status="degraded", mode="legacy")
            ctrl.wake_listener = MagicMock()
            ctrl.audio = MagicMock()
            ctrl.audio.play_tone.return_value = True
            ctrl.audio.record_utterance.return_value = b""
            ctrl._run_voice_flow()
            vs = ctrl.store.snapshot()["voice_status"]
            self.assertFalse(vs.get("degraded"))
            self.assertEqual(vs.get("status"), "")
        finally:
            ctrl.close()

        # P2 #5: first handshake timeout retries without flashing phase="error" in StateStore.
        phases: list[str] = []
        cfg_rt = _make_cfg()
        store = StateStore(cfg_rt)
        orig_update = store.update_voice

        def _spy_update(**kwargs):
            if "phase" in kwargs:
                phases.append(str(kwargs["phase"]))
            return orig_update(**kwargs)

        store.update_voice = _spy_update
        calls = {"n": 0}

        async def _flaky_ws(url, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return MockWS(lambda _ws, _msg: None)  # never sends session.created -> timeout
            return MockWS(_ready_responder)

        sess = O5RealtimeSession(
            cfg_rt,
            store=store,
            ws_connect=_flaky_ws,
            audio_pipeline=MockAudio(),
            manage_wake=False,
            connect_timeout_s=0.15,
        )
        sess._connect_timeout_s = 0.15
        sess.start()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not sess.was_ready:
            time.sleep(0.02)
        sess.stop("user_stop")
        sess.join(timeout=2.0)
        self.assertEqual(calls["n"], 2)
        self.assertTrue(sess.was_ready)
        self.assertNotIn("error", phases)


class StaticPromptAssetsTests(unittest.TestCase):
    def test_generated_assets_audio_wavs_are_valid_canonical_pcm16(self) -> None:
        audio_dir = APP_DIR / "assets" / "audio"
        self.assertTrue(audio_dir.is_dir(), "assets/audio directory missing")
        total_bytes = 0
        for pid in DEFAULT_PROMPT_TEXTS:
            path = audio_dir / f"{pid}.wav"
            self.assertTrue(path.is_file(), f"missing prompt wav: {path.name}")
            raw = path.read_bytes()
            total_bytes += len(raw)
            self.assertGreaterEqual(len(raw), 44)
            self.assertEqual(raw[:4], b"RIFF")
            self.assertEqual(raw[8:12], b"WAVE")
            riff_sz = struct.unpack_from("<I", raw, 4)[0]
            data_sz = struct.unpack_from("<I", raw, 40)[0]
            self.assertNotEqual(riff_sz, 0xFFFFFFFF, f"{path.name} has streaming RIFF size")
            self.assertNotEqual(data_sz, 0xFFFFFFFF, f"{path.name} has streaming data size")
            pcm, sr, ch, sw = parse_wav_bytes(raw)
            self.assertIn(sr, (16000, 24000, 48000))
            self.assertEqual(ch, 1)
            self.assertEqual(sw, 2)
            dur = len(pcm) / float(sr * ch * sw)
            self.assertGreaterEqual(dur, 0.3, path.name)
            self.assertLessEqual(dur, 10.0, path.name)
            self.assertGreater(compute_rms_db(pcm), -24.0, path.name)
            samples = struct.unpack(f"<{len(pcm) // 2}h", pcm)
            peak = max(abs(x) for x in samples) / 32768.0
            self.assertLessEqual(peak, 0.80, f"{path.name} peak too high: {peak:.3f}")
        self.assertLessEqual(total_bytes, 3 * 1024 * 1024)


class VoiceRefAndDiagnosticsRegressionTests(unittest.TestCase):
    def test_voice_ref_resolution_caching_and_helpers(self) -> None:
        from voice.voice_ref import (
            DEFAULT_VOICE_REF,
            build_o5_tts_prompt_audio,
            build_voxcpm_ref_audio_uri,
            load_reference_wav_bytes,
            resolve_reference_wav_path,
        )

        self.assertEqual(DEFAULT_VOICE_REF, "builtin:zh-female-calm.wav")
        path = resolve_reference_wav_path(DEFAULT_VOICE_REF, base_dir=APP_DIR)
        self.assertIsNotNone(path)
        assert path is not None
        self.assertEqual(path.name, "zh-female-calm.wav")
        self.assertIsNone(resolve_reference_wav_path("none", base_dir=APP_DIR))
        self.assertIsNone(resolve_reference_wav_path("builtin:../secret.wav", base_dir=APP_DIR))

        b1 = load_reference_wav_bytes(DEFAULT_VOICE_REF, base_dir=APP_DIR)
        b2 = load_reference_wav_bytes(DEFAULT_VOICE_REF, base_dir=APP_DIR)
        self.assertIsNotNone(b1)
        assert b1 is not None
        self.assertIs(b1, b2)
        obj = build_o5_tts_prompt_audio(b1)
        self.assertEqual(obj["source"], "base64")
        self.assertEqual(obj["format"], "wav")
        self.assertTrue(build_voxcpm_ref_audio_uri(b1).startswith("data:audio/wav;base64,"))
        self.assertIsNone(build_o5_tts_prompt_audio(b"not-a-wav"))
        self.assertIsNone(build_voxcpm_ref_audio_uri(b"not-a-wav"))

    def test_voice_ref_rejects_traversal_absolute_nonwav_and_symlink_escape(self) -> None:
        from voice.voice_ref import resolve_reference_wav_path, validate_voice_ref_spec

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            voice_dir = root / "assets" / "voice"
            voice_dir.mkdir(parents=True)
            ok_wav = voice_dir / "ok.wav"
            ok_wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
            secret = root / "secret.wav"
            secret.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
            outside = root / "outside.wav"
            outside.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
            note = voice_dir / "note.txt"
            note.write_text("not a wav", encoding="utf-8")
            escape_link = voice_dir / "escape.wav"
            escape_link.symlink_to(outside)

            self.assertEqual(
                resolve_reference_wav_path("assets/voice/ok.wav", base_dir=root),
                ok_wav.resolve(),
            )
            validate_voice_ref_spec("assets/voice/ok.wav", base_dir=root)
            validate_voice_ref_spec(str(ok_wav), base_dir=root)

            rejected_specs = (
                "../secret.wav",
                "assets/voice/../../secret.wav",
                str(outside),
                "assets/voice/note.txt",
                str(note),
                "builtin:../secret.wav",
                "builtin:note.txt",
                "assets/voice/escape.wav",
            )
            for spec in rejected_specs:
                with self.subTest(spec=spec):
                    self.assertIsNone(resolve_reference_wav_path(spec, base_dir=root))
                    with self.assertRaises(ValueError):
                        validate_voice_ref_spec(spec, base_dir=root)

    def test_voice_ref_unknown_builtin_logs_warning_and_falls_back(self) -> None:
        from voice.voice_ref import resolve_reference_wav_path

        with self.assertLogs("voice.voice_ref", level="WARNING") as logs:
            resolved = resolve_reference_wav_path("builtin:missing-voice.wav", base_dir=APP_DIR)
        self.assertIsNotNone(resolved)
        assert resolved is not None
        self.assertEqual(resolved.name, "zh-female-calm.wav")
        self.assertTrue(any("Unknown builtin voice" in line for line in logs.output))

    def test_voxcpm_wrap_socket_failure_closes_raw_socket(self) -> None:
        import voice.voxcpm_client as vox_mod

        class _FakeConn:
            def __init__(self) -> None:
                self.sock = None

            def request(self, *args, **kwargs):
                raise ConnectionError("request failed after TLS setup error")

            def close(self) -> None:
                pass

        raw_sock = MagicMock()
        ctx = MagicMock()
        ctx.wrap_socket.side_effect = OSError("tls handshake failed")
        client = VoxCPMClient({"ai": {"api_key": "sk-test-wrap"}}, api_key="sk-test-wrap")
        with (
            patch.object(
                vox_mod.socket,
                "getaddrinfo",
                return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
            ),
            patch.object(vox_mod.socket, "create_connection", return_value=raw_sock),
            patch.object(vox_mod.ssl, "create_default_context", return_value=ctx),
            patch.object(vox_mod.http.client, "HTTPSConnection", return_value=_FakeConn()),
        ):
            with self.assertRaises(ConnectionError):
                client._post_with_http_client(
                    "https://api.modelbest.cn/v1/audio/speech",
                    b"{}",
                    {},
                    2.0,
                    time.monotonic(),
                )
        raw_sock.close.assert_called_once()

    def test_voxcpm_timeout_error_is_not_retried(self) -> None:
        client = VoxCPMClient({"ai": {"api_key": "sk-test-timeout"}}, api_key="sk-test-timeout")
        client._post_with_http_client = MagicMock(side_effect=TimeoutError("timed out"))
        with self.assertRaises(VoxCPMError) as ctx:
            client.synthesize("超时测试", reference_wav=b"")
        self.assertEqual(ctx.exception.code, "timeout")
        self.assertEqual(client._post_with_http_client.call_count, 1)

    def test_legacy_vad_ignores_barge_in_and_detects_short_phrase_in_quiet_room(self) -> None:
        from voice.audio_mgr import LegacyVADTracker

        vad = LegacyVADTracker(
            silence_threshold_db=-42.0,
            silence_stop_s=1.2,
            start_ts=0.0,
        )
        # First frame at barge-in level must not poison the noise floor or threshold.
        self.assertFalse(vad.update(-15.0, 0.0))
        self.assertEqual(vad.floor_samples, [])
        self.assertEqual(vad.current_threshold_db(), -42.0)

        # -39.7 dB ambient noise raises threshold only moderatingly (not to -26 dB).
        for idx in range(4):
            self.assertFalse(vad.update(-39.7, 0.1 * idx))
        self.assertAlmostEqual(vad.current_threshold_db(), -35.2, places=1)
        self.assertLessEqual(vad.current_threshold_db(), -34.0)

        # A quiet short utterance slightly above the floor still triggers speech.
        for ts in (0.5, 0.6, 0.7):
            self.assertFalse(vad.update(-33.0, ts))
        self.assertTrue(vad.speech_seen)
        self.assertLessEqual(vad.eff_threshold_db, -34.0)

        ended = False
        for ts in (0.9, 1.2, 1.5, 1.8, 2.0):
            ended = vad.update(-39.7, ts) or ended
        self.assertTrue(ended)

    def test_clean_asr_transcript_keeps_punctuated_short_phrase(self) -> None:
        from voice.asr_client import clean_asr_transcript

        self.assertEqual(clean_asr_transcript("好的，打开客厅灯！"), "好的，打开客厅灯！")
        self.assertEqual(clean_asr_transcript("嗯。"), "嗯。")
        self.assertEqual(clean_asr_transcript("，。！？"), "")

    def test_voxcpm_attaches_default_ref_audio_and_allows_opt_out(self) -> None:
        pcm = synthesize_tone_pcm(440.0, duration_s=0.1, sample_rate=48000)
        stream_wav = _make_streaming_wav(pcm, sample_rate=48000)
        sess = MagicMock()
        sess.post.return_value = _FakeSSEResp(_sse_lines(stream_wav))
        cfg = {"ai": {"api_base": "https://api.modelbest.cn/v1", "api_key": "sk-test-ref"}}
        client = VoxCPMClient(cfg, session=sess, base_dir=APP_DIR)
        client.synthesize("测试默认音色")
        body_with_ref = json.loads(sess.post.call_args.kwargs["data"].decode("utf-8"))
        self.assertIn("ref_audio", body_with_ref)
        self.assertTrue(body_with_ref["ref_audio"].startswith("data:audio/wav;base64,"))

        sess.post.return_value = _FakeSSEResp(_sse_lines(stream_wav))
        client.synthesize("关闭参考音色", reference_wav=b"")
        body_no_ref = json.loads(sess.post.call_args.kwargs["data"].decode("utf-8"))
        self.assertNotIn("ref_audio", body_no_ref)

    def test_clean_asr_transcript_filters_tags_and_punctuation_noise(self) -> None:
        from voice.asr_client import clean_asr_transcript

        self.assertEqual(clean_asr_transcript("。"), "")
        self.assertEqual(clean_asr_transcript("  ...？！ "), "")
        self.assertEqual(clean_asr_transcript("<|zh|><|NEUTRAL|><|Speech|>。"), "")
        self.assertEqual(clean_asr_transcript("<|zh|><|HAPPY|>打开客厅灯"), "打开客厅灯")

    def test_voice_overlay_distinguishes_service_error_from_unrecognized(self) -> None:
        from tests.test_ui_layout import MockCanvas
        from ui.overlays.voice_overlay import render_voice_overlay
        from ui.theme import AssetCache, HitMap

        canvas = MockCanvas()
        hm = HitMap()
        assets = AssetCache(loader=lambda p: p.name)

        render_voice_overlay(
            canvas,
            {"voice_status": {"open": True, "mode": "realtime", "phase": "error", "error": "连接超时"}},
            hm,
            assets,
        )
        texts_rt = [op[3] for op in canvas.ops if op[0] == "str"]
        self.assertIn("对话连接异常", texts_rt)

        canvas.ops.clear()
        hm.clear()
        render_voice_overlay(
            canvas,
            {"voice_status": {"open": True, "mode": "legacy", "phase": "error", "error": "未能听清您说的内容"}},
            hm,
            assets,
        )
        texts_rec = [op[3] for op in canvas.ops if op[0] == "str"]
        self.assertIn("未能听清", texts_rec)

        canvas.ops.clear()
        hm.clear()
        render_voice_overlay(
            canvas,
            {"voice_status": {"open": True, "mode": "legacy", "phase": "error", "error": "语音处理失败: network down"}},
            hm,
            assets,
        )
        texts_svc = [op[3] for op in canvas.ops if op[0] == "str"]
        self.assertIn("语音服务异常", texts_svc)

        canvas.ops.clear()
        hm.clear()
        render_voice_overlay(
            canvas,
            {
                "voice_status": {
                    "open": True,
                    "mode": "realtime",
                    "phase": "error",
                    "error": "econnreset by peer",
                }
            },
            hm,
            assets,
        )
        texts_rt_en = [op[3] for op in canvas.ops if op[0] == "str"]
        self.assertIn("对话连接异常", texts_rt_en)
        self.assertNotIn("未能听清", texts_rt_en)

    def test_normalize_prompt_pcm16_balances_quiet_and_caps_loud(self) -> None:
        from scripts.gen_prompt_wavs import normalize_prompt_pcm16

        quiet = synthesize_tone_pcm(440.0, duration_s=0.5, volume=0.05, sample_rate=16000)
        q_norm, q_rms, q_peak = normalize_prompt_pcm16(quiet, 16000, target_rms_db=-18.0, max_peak_db=-2.0)
        self.assertGreater(q_rms, compute_rms_db(quiet))
        self.assertLessEqual(q_peak, 0.80)
        self.assertGreater(len(q_norm), 0)

        loud = synthesize_tone_pcm(440.0, duration_s=0.5, volume=0.98, sample_rate=16000)
        _l_norm, _l_rms, l_peak = normalize_prompt_pcm16(loud, 16000, target_rms_db=-18.0, max_peak_db=-2.0)
        self.assertLessEqual(l_peak, 0.80)


if __name__ == "__main__":
    unittest.main()
