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
from unittest.mock import MagicMock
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
        self.text = ""

    def iter_lines(self):
        return iter(self._lines)

    def read(self, _n: int = -1) -> bytes:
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
        arb.acquire_duplex(on_preempt=preempted.set)
        self.assertTrue(arb.is_duplex_active())
        ok_norm, ev_norm = arb.request_playback(priority="normal", preempt=False)
        self.assertFalse(ok_norm)
        self.assertIsNone(ev_norm)

        ok_alert, ev_alert = arb.request_playback(priority="alert", preempt=True)
        self.assertTrue(ok_alert)
        self.assertTrue(preempted.is_set())
        arb.finish_playback(ev_alert)
        arb.release_duplex()
        self.assertFalse(arb.is_duplex_active())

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
                "data = sys.stdin.buffer.read(9600)\n"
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
            self.assertEqual(out_bin.stat().st_size, 9600)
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
            audio_mgr.ensure_speaker_ready.assert_called_once()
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
            finally:
                srv.stop()
                ctrl.close()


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
            self.assertGreater(compute_rms_db(pcm), -45.0, path.name)
        self.assertLessEqual(total_bytes, 3 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
