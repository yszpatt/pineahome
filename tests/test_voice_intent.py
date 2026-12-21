"""Tests for audio encoding, SenseVoice ASR client, TTS router, and intent agent."""
import io
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import MagicMock
import wave

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import APP_DIR, deep_merge, load_config
from core.event_bus import EventBus
from core.state_store import StateStore
from ha.client import HomeAssistantClient
from ha.tools import HAToolExecutor
from voice.asr_client import SenseVoiceASRClient
from voice.audio_mgr import AudioManager, compute_rms_db, pcm_bytes_to_wav_bytes, synthesize_tone_pcm
from voice.intent_agent import VoiceIntentAgent
from voice.offline_asr import OfflineCommandASR, WakeWordListener, parse_worker_events, parse_worker_line
from voice.tts_router import TTSRouter
from vision.event_store import VisionEventStore


def _ok_resp(payload):
    r = MagicMock()
    r.status_code = 200
    r.text = "{}"
    r.json.return_value = payload
    r.raise_for_status.return_value = None
    return r


class VoiceAndIntentTests(unittest.TestCase):
    def setUp(self) -> None:
        base = load_config(APP_DIR, include_local=False)
        self.cfg = deep_merge(base, {"home_assistant": {"token": "tok"}})
        self.bus = EventBus()
        self.store = StateStore(self.cfg)
        self.ha_sess = MagicMock()
        self.ha_sess.post.return_value = _ok_resp([])
        self.ha = HomeAssistantClient(self.cfg, self.bus, self.store, session=self.ha_sess)
        self.tools = HAToolExecutor(self.ha, self.store, self.cfg, self.bus)
        self.agent = VoiceIntentAgent(self.cfg, self.tools, self.store)

    def test_wav_encoding_and_rms_db(self) -> None:
        pcm = synthesize_tone_pcm(440.0, duration_s=0.25, volume=0.5)
        wav_bytes = pcm_bytes_to_wav_bytes(pcm, sample_rate=16000)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 16000)
            self.assertEqual(wf.getnframes(), 4000)
        db = compute_rms_db(pcm)
        self.assertGreater(db, -15.0)
        self.assertEqual(compute_rms_db(b"\x00" * 1000), -60.0)

    def test_sensevoice_asr_client(self) -> None:
        sess = MagicMock()
        sess.post.return_value = _ok_resp({"text": "打开客厅灯"})
        client = SenseVoiceASRClient(self.cfg, session=sess)
        pcm = b"\x01\x00" * 4000  # 8000 bytes >= 6400
        text = client.transcribe_pcm(pcm)
        self.assertEqual(text, "打开客厅灯")
        self.assertEqual(sess.post.call_args[0][0], "http://192.168.9.57:9991/v1/audio/transcriptions")

    def test_offline_chinese_rule_intents(self) -> None:
        r1 = self.agent.handle_text("把客厅灯打开调到80%")
        self.assertTrue(r1.handled)
        self.assertIn("80%", r1.reply)
        self.assertEqual(self.ha_sess.post.call_args[1]["json"]["brightness_pct"], 80)

        r2 = self.agent.handle_text("客厅空调调到24度制冷")
        self.assertTrue(r2.handled)
        self.assertIn("24", r2.reply)

        r3 = self.agent.handle_text("启动观影模式")
        self.assertTrue(r3.handled)
        self.assertIn("观影模式", r3.reply)

        r4 = self.agent.handle_text("开启隐私模式")
        self.assertTrue(r4.handled)
        self.assertTrue(self.store.snapshot()["privacy_mode"])

        r5 = self.agent.handle_text("解锁门锁")
        self.assertTrue(r5.handled)
        self.assertTrue(r5.needs_confirmation)
        self.assertIsNotNone(self.store.get_pending_confirm())

    def test_tts_router_forwards_alerts_when_ha_online(self) -> None:
        self.store.set_ha_connection(True, "ws", "")
        audio_mgr = AudioManager(self.cfg)
        audio_mgr.play_tone = MagicMock(return_value=True)
        tts = TTSRouter(self.cfg, self.ha, audio_mgr, self.store, self.bus)

        res = tts.speak("检测到宠物上沙发", priority="alert")
        self.assertTrue(res["ok"])
        self.assertTrue(res["ha_speaker"])
        self.assertEqual(
            self.ha_sess.post.call_args[0][0],
            "http://192.168.9.28:8123/api/services/tts/cloud_say",
        )

    def test_offline_command_asr_matching_and_guards(self) -> None:
        short_pcm = b"\x01\x00" * 100
        asr = OfflineCommandASR(self.cfg, runner=lambda pcm, tbl, gate: [0.9] * len(tbl))
        self.assertEqual(asr.transcribe_pcm(short_pcm), "")

        pcm = b"\x01\x00" * 5000
        def hit_second(_pcm, tbl, _gate):
            probs = [0.02] * len(tbl)
            probs[1] = 0.88
            return probs

        asr_hit = OfflineCommandASR(self.cfg, runner=hit_second)
        self.assertEqual(asr_hit.transcribe_pcm(pcm), "关闭沙发灯")
        self.assertIsNotNone(asr_hit.last_match)
        self.assertAlmostEqual(asr_hit.last_match[1], 0.88)

        asr_low = OfflineCommandASR(self.cfg, runner=lambda _p, tbl, _g: [0.15] * len(tbl))
        self.assertEqual(asr_low.transcribe_pcm(pcm), "")
        self.assertIsNone(asr_low.last_match)

    def test_hybrid_asr_routing_modes(self) -> None:
        pcm = b"\x01\x00" * 5000

        # Mode: offline
        sess_off = MagicMock()
        off_hit = OfflineCommandASR(self.cfg, runner=lambda _p, tbl, _g: [0.91] + [0.0] * (len(tbl) - 1))
        cfg_off = deep_merge(self.cfg, {"voice": {"asr_mode": "offline"}})
        c_off = SenseVoiceASRClient(cfg_off, session=sess_off, offline_asr=off_hit)
        self.assertEqual(c_off.transcribe_pcm(pcm), "打开沙发灯")
        self.assertEqual(c_off.last_backend, "offline_kws")
        sess_off.post.assert_not_called()

        # Mode: offline_first (hit avoids LAN; miss falls back to LAN)
        cfg_of = deep_merge(self.cfg, {"voice": {"asr_mode": "offline_first"}})
        sess_of = MagicMock()
        sess_of.post.return_value = _ok_resp({"text": "明天天气如何"})
        c_of_hit = SenseVoiceASRClient(cfg_of, session=sess_of, offline_asr=off_hit)
        self.assertEqual(c_of_hit.transcribe_pcm(pcm), "打开沙发灯")
        sess_of.post.assert_not_called()

        off_miss = OfflineCommandASR(self.cfg, runner=lambda _p, tbl, _g: [0.05] * len(tbl))
        c_of_miss = SenseVoiceASRClient(cfg_of, session=sess_of, offline_asr=off_miss)
        self.assertEqual(c_of_miss.transcribe_pcm(pcm), "明天天气如何")
        self.assertEqual(c_of_miss.last_backend, "lan_sensevoice")
        sess_of.post.assert_called_once()

        # Mode: auto (LAN error falls back to offline KWS)
        cfg_auto = deep_merge(self.cfg, {"voice": {"asr_mode": "auto"}})
        sess_err = MagicMock()
        sess_err.post.side_effect = RuntimeError("LAN unreachable")
        c_auto = SenseVoiceASRClient(cfg_auto, session=sess_err, offline_asr=off_hit)
        self.assertEqual(c_auto.transcribe_pcm(pcm), "打开沙发灯")
        self.assertEqual(c_auto.last_backend, "offline_kws")

    def test_verb_collision_fix_for_switch_and_gateway_names(self) -> None:
        real_rooms_cfg = deep_merge(
            self.cfg,
            {
                "rooms": [
                    {
                        "id": "living_room",
                        "name": "客厅",
                        "devices": [
                            {
                                "entity_id": "light.philips_sofa",
                                "name": "沙发灯",
                                "type": "light",
                                "aliases": ["沙发灯"],
                            },
                            {
                                "entity_id": "light.lumi_gw",
                                "name": "网关灯",
                                "type": "light",
                                "aliases": ["网关灯"],
                            },
                            {
                                "entity_id": "switch.cuco_mosq",
                                "name": "蚊香开关",
                                "type": "switch",
                                "aliases": ["蚊香", "蚊香开关"],
                            },
                        ],
                    }
                ]
            },
        )
        agent = VoiceIntentAgent(real_rooms_cfg, self.tools, self.store)

        agent.handle_text("打开蚊香开关")
        self.assertIn("/api/services/switch/turn_on", self.ha_sess.post.call_args[0][0])

        agent.handle_text("关闭蚊香开关")
        self.assertIn("/api/services/switch/turn_off", self.ha_sess.post.call_args[0][0])

        agent.handle_text("打开网关灯")
        self.assertIn("/api/services/light/turn_on", self.ha_sess.post.call_args[0][0])

        agent.handle_text("关闭网关灯")
        self.assertIn("/api/services/light/turn_off", self.ha_sess.post.call_args[0][0])

        agent.handle_text("打开沙发灯25%")
        self.assertIn("/api/services/light/turn_on", self.ha_sess.post.call_args[0][0])
        self.assertEqual(self.ha_sess.post.call_args[1]["json"]["brightness_pct"], 25)

    def test_wake_word_listener_lifecycle_and_handoff(self) -> None:
        woke = threading.Event()
        wake_hits: list[tuple[str, float]] = []
        closed = threading.Event()
        created_count = 0

        class MockWakeEngine:
            def __init__(self, _path, kw_tbl, _gates, cb):
                nonlocal created_count
                created_count += 1
                self._kw_tbl = kw_tbl
                self._cb = cb
                self._step = 0

            def run_step(self) -> int:
                self._step += 1
                if created_count == 1 and self._step == 1:
                    self._cb([0.82] + [0.01] * (len(self._kw_tbl) - 1), len(self._kw_tbl))
                else:
                    threading.Event().wait(0.02)
                return 1

            def close(self) -> None:
                closed.set()

        cfg_wake = deep_merge(self.cfg, {"voice": {"wake_word": {"enabled": True, "threshold": 0.35, "cooldown_s": 0.1}}})
        listener = WakeWordListener(
            cfg_wake,
            on_wake=lambda w, s: (wake_hits.append((w, s)), woke.set()),
            engine_factory=MockWakeEngine,
        )
        self.assertTrue(listener.start())
        self.assertTrue(woke.wait(timeout=1.5))
        self.assertEqual(wake_hits[0][0], "你好松果")
        self.assertTrue(listener.pause(wait_timeout_s=1.5))
        self.assertTrue(closed.is_set())

        closed.clear()
        listener.resume()
        threading.Event().wait(0.08)
        listener.stop()
        self.assertTrue(closed.is_set())

    def test_worker_protocol_parser_and_subprocess_wake_cleanup(self) -> None:
        noisy = "\n".join(
            [
                "-- [I] [Maix Comm Protocol] listening on uart4",
                "kws log 2.048s, len 24",
                "PINEA_KWS_JSON:not-json",
                'PINEA_KWS_JSON:{"event": "ready"}',
                'PINEA_KWS_JSON:{"event": "wake", "word": "小果小果", "score": 0.91}',
            ]
        )
        self.assertIsNone(parse_worker_line("kws log 2.048s"))
        self.assertIsNone(parse_worker_line("PINEA_KWS_JSON:{bad"))
        evs = parse_worker_events(noisy)
        self.assertEqual(len(evs), 2)
        self.assertEqual(evs[1]["word"], "小果小果")

        # Subprocess worker mode: emits ready -> wake, cleans up cleanly on stop/pause
        woke = threading.Event()
        hits: list[tuple[str, float]] = []
        wake_script = (
            "import signal, sys, time\n"
            "stop = False\n"
            "signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__('stop', True))\n"
            "print('-- [I] maix log noise', flush=True)\n"
            "print('PINEA_KWS_JSON:{\"event\": \"ready\"}', flush=True)\n"
            "time.sleep(0.05)\n"
            "if not stop:\n"
            "    print('PINEA_KWS_JSON:{\"event\": \"wake\", \"word\": \"小果小果\", \"score\": 0.91}', flush=True)\n"
        )
        cfg_sub = deep_merge(self.cfg, {"voice": {"wake_word": {"enabled": True, "threshold": 0.35, "cooldown_s": 0.1}}})
        sub_listener = WakeWordListener(
            cfg_sub,
            on_wake=lambda w, s: (hits.append((w, s)), woke.set()),
            worker_cmd=[sys.executable, "-u", "-c", wake_script],
        )
        self.assertTrue(sub_listener.start())
        self.assertTrue(woke.wait(timeout=2.5))
        self.assertEqual(hits[0][0], "小果小果")
        self.assertTrue(sub_listener.pause(wait_timeout_s=2.0))
        sub_listener.stop()
        self.assertIsNone(sub_listener._active_proc)

    def test_lan_asr_retries_once_without_offline_fallback(self) -> None:
        pcm = b"\x01\x00" * 5000
        cfg_lan = deep_merge(self.cfg, {"voice": {"asr_mode": "lan"}})
        sess = MagicMock()
        sess.post.side_effect = [
            requests.ConnectionError("RemoteDisconnected"),
            _ok_resp({"text": "打开沙发灯"}),
        ]
        should_not_run = OfflineCommandASR(
            cfg_lan,
            runner=lambda *_a: (_ for _ in ()).throw(AssertionError("offline ASR must not run in lan mode")),
        )
        client = SenseVoiceASRClient(cfg_lan, session=sess, offline_asr=should_not_run)
        text = client.transcribe_pcm(pcm)
        self.assertEqual(text, "打开沙发灯")
        self.assertEqual(client.last_backend, "lan_sensevoice")
        self.assertEqual(sess.post.call_count, 2)
        self.assertEqual(sess.post.call_args[1]["headers"].get("Connection"), "close")

    def test_natural_dimming_and_sofa_visual_keyword_fix(self) -> None:
        sofa_cfg = deep_merge(
            self.cfg,
            {
                "ai": {"protocol": "chat_completions", "model": "MiniCPM-V-4.7-35B-A3B", "api_base": "https://api.example.com/v1", "api_key": "k-test"},
                "rooms": [
                    {
                        "id": "living_room",
                        "name": "客厅",
                        "devices": [
                            {"entity_id": "light.sofa", "name": "沙发灯", "type": "light", "aliases": ["沙发灯"]}
                        ],
                    }
                ],
            },
        )
        vision_mock = MagicMock()
        vision_mock.capture_jpeg_bytes.return_value = b"\xff\xd8jpeg"
        llm_sess = MagicMock()
        llm_sess.post.return_value = _ok_resp({"choices": [{"message": {"content": "好的"}}]})
        agent = VoiceIntentAgent(sofa_cfg, self.tools, self.store, vision_pipeline=vision_mock, session=llm_sess)

        agent.handle_text("把沙发灯调暗一点")
        self.assertEqual(self.ha_sess.post.call_args[1]["json"]["brightness_pct"], 25)

        agent.handle_text("把沙发灯调亮")
        self.assertEqual(self.ha_sess.post.call_args[1]["json"]["brightness_pct"], 100)

        # Unmatched query containing "沙发" without "沙发上" must NOT attach a camera photo
        agent.handle_text("客厅那个灯怎么还不亮")
        vision_mock.capture_jpeg_bytes.assert_not_called()

        agent.handle_text("房间里的沙发真舒服")
        vision_mock.capture_jpeg_bytes.assert_not_called()

        agent.handle_text("沙发上有猫吗")
        vision_mock.capture_jpeg_bytes.assert_called_once()

    def test_cloud_upload_policy_off_never_attaches_camera_jpeg(self) -> None:
        cfg_off = deep_merge(
            self.cfg,
            {
                "ai": {"protocol": "chat_completions", "model": "MiniCPM-V-4.7-35B-A3B", "api_base": "https://api.example.com/v1", "api_key": "k-test"},
                "vision": {"privacy": {"cloud_upload_policy": "off"}},
            },
        )
        vision_mock = MagicMock()
        vision_mock.capture_jpeg_bytes.return_value = b"\xff\xd8jpeg"
        llm_sess = MagicMock()
        llm_sess.post.return_value = _ok_resp({"choices": [{"message": {"content": "看不到画面，仅依据状态"}}]})
        agent = VoiceIntentAgent(cfg_off, self.tools, self.store, vision_pipeline=vision_mock, session=llm_sess)

        res = agent.handle_text("沙发上有猫吗")
        self.assertTrue(res.handled)
        vision_mock.capture_jpeg_bytes.assert_not_called()
        payload = llm_sess.post.call_args[1]["json"]
        user_content = payload["messages"][1]["content"]
        self.assertEqual(user_content, "沙发上有猫吗")
        self.assertNotIn("image_url", str(payload))

    def test_visual_qa_consumes_budget_fail_closed_and_follows_capabilities(self) -> None:
        cfg_llm = deep_merge(
            self.cfg,
            {
                "ai": {
                    "protocol": "chat_completions",
                    "model": "MiniCPM-V-4.7-35B-A3B",
                    "api_base": "https://api.example.com/v1",
                    "api_key": "k-test",
                    "capabilities": {
                        "max_tokens": 123,
                        "max_tokens_field": "max_completion_tokens",
                        "temperature": None,
                    },
                }
            },
        )
        vision_mock = MagicMock()
        vision_mock.capture_jpeg_bytes.return_value = b"\xff\xd8jpeg"
        llm_sess = MagicMock()
        llm_sess.post.return_value = _ok_resp({"choices": [{"message": {"content": "看到猫"}}]})
        vlm_client = MagicMock()
        vlm_client.try_consume_budget.return_value = True
        agent = VoiceIntentAgent(
            cfg_llm,
            self.tools,
            self.store,
            vision_pipeline=vision_mock,
            session=llm_sess,
            vlm_client=vlm_client,
        )
        agent.handle_text("沙发上有猫吗")
        vlm_client.try_consume_budget.assert_called_once_with(priority=0)
        vision_mock.capture_jpeg_bytes.assert_called_once()
        payload = llm_sess.post.call_args[1]["json"]
        self.assertEqual(payload["max_completion_tokens"], 123)
        self.assertNotIn("max_tokens", payload)
        self.assertNotIn("temperature", payload)
        user_content = payload["messages"][1]["content"]
        self.assertIsInstance(user_content, list)
        self.assertTrue(any(part.get("type") == "image_url" for part in user_content))

        # Budget check exception must fail closed and never attach camera pixels.
        vision_mock_err = MagicMock()
        vision_mock_err.capture_jpeg_bytes.return_value = b"\xff\xd8jpeg"
        llm_sess_err = MagicMock()
        llm_sess_err.post.return_value = _ok_resp({"choices": [{"message": {"content": "仅文字回答"}}]})
        vlm_err = MagicMock()
        vlm_err.try_consume_budget.side_effect = RuntimeError("budget store down")
        agent_err = VoiceIntentAgent(
            cfg_llm,
            self.tools,
            self.store,
            vision_pipeline=vision_mock_err,
            session=llm_sess_err,
            vlm_client=vlm_err,
        )
        agent_err.handle_text("沙发上有猫吗")
        vision_mock_err.capture_jpeg_bytes.assert_not_called()
        payload_err = llm_sess_err.post.call_args[1]["json"]
        self.assertEqual(payload_err["messages"][1]["content"], "沙发上有猫吗")
        self.assertNotIn("image_url", str(payload_err))

        # Budget exhausted (False) also blocks attaching image.
        vision_mock_no = MagicMock()
        vision_mock_no.capture_jpeg_bytes.return_value = b"\xff\xd8jpeg"
        llm_sess_no = MagicMock()
        llm_sess_no.post.return_value = _ok_resp({"choices": [{"message": {"content": "额度不足"}}]})
        vlm_no = MagicMock()
        vlm_no.try_consume_budget.return_value = False
        agent_no = VoiceIntentAgent(
            cfg_llm,
            self.tools,
            self.store,
            vision_pipeline=vision_mock_no,
            session=llm_sess_no,
            vlm_client=vlm_no,
        )
        agent_no.handle_text("沙发上有猫吗")
        vision_mock_no.capture_jpeg_bytes.assert_not_called()
        self.assertNotIn("image_url", str(llm_sess_no.post.call_args[1]["json"]))

    def test_recent_event_timeline_injected_into_llm_system_prompt(self) -> None:
        cfg_llm = deep_merge(
            self.cfg,
            {"ai": {"protocol": "chat_completions", "model": "MiniCPM-V-4.7-35B-A3B", "api_base": "https://api.example.com/v1", "api_key": "k-test"}},
        )
        event_store = VisionEventStore(":memory:")
        event_store.record_event(
            "rule_trigger", "pet_on_sofa", "warning", "宠物上沙发提醒", "检测到猫停留在沙发"
        )
        vision_mock = MagicMock()
        vision_mock.capture_jpeg_bytes.return_value = None
        llm_sess = MagicMock()
        llm_sess.post.return_value = _ok_resp({"choices": [{"message": {"content": "刚才有宠物上沙发"}}]})
        agent = VoiceIntentAgent(
            cfg_llm,
            self.tools,
            self.store,
            vision_pipeline=vision_mock,
            session=llm_sess,
            event_store=event_store,
        )
        try:
            res = agent.handle_text("客厅里刚才有什么情况")
            self.assertTrue(res.handled)
            system_prompt = llm_sess.post.call_args[1]["json"]["messages"][0]["content"]
            self.assertIn("近期视觉事件时间线", system_prompt)
            self.assertIn("宠物上沙发提醒", system_prompt)
            self.assertIn("检测到猫停留在沙发", system_prompt)
        finally:
            event_store.close()


if __name__ == "__main__":
    unittest.main()
