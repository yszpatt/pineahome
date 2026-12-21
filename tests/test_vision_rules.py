"""Tests for L1 spatial perception rules, leave-home audit, and L2 VLM client."""
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import APP_DIR, deep_merge, load_config
from vision.rules import Detection, SpatialRuleEngine, audit_leave_home
from vision.vlm_client import VLMClient


class VisionRulesAndVLMTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config(APP_DIR, include_local=False)

    def test_welcome_home_triggers_after_absence_and_respects_cooldown(self) -> None:
        engine = SpatialRuleEngine(self.cfg)
        # No person at t=0 starts absence timer
        self.assertEqual(engine.evaluate([], now=0.0), [])
        # Still absent at t=100 -> no trigger
        self.assertEqual(engine.evaluate([], now=100.0), [])
        # Person arrives at t=190 (>= 180s absence) -> welcome_home fires
        trigs = engine.evaluate([Detection("person", 0.9, (0.1, 0.2, 0.3, 0.9))], now=190.0)
        self.assertEqual([t.rule_id for t in trigs], ["welcome_home"])
        self.assertEqual(trigs[0].scene_id, "scene.home_welcome")

        # Brief absence + return inside cooldown (300s) must not re-fire
        engine.evaluate([], now=195.0)
        trigs2 = engine.evaluate([Detection("person", 0.9, (0.1, 0.2, 0.3, 0.9))], now=400.0)
        self.assertEqual(trigs2, [])

    def test_pet_on_sofa_requires_sustained_dwell(self) -> None:
        engine = SpatialRuleEngine(self.cfg)
        sofa_pet = [Detection("cat", 0.85, (0.35, 0.55, 0.55, 0.78))]
        # First frame starts dwell
        self.assertEqual(engine.evaluate(sofa_pet, now=10.0), [])
        # 1.0s < 1.5s dwell -> no trigger
        self.assertEqual(engine.evaluate(sofa_pet, now=11.0), [])
        # 1.6s >= 1.5s -> triggers pet_on_sofa
        trigs = engine.evaluate(sofa_pet, now=11.6)
        self.assertEqual([t.rule_id for t in trigs], ["pet_on_sofa"])
        self.assertTrue(trigs[0].require_vlm)

    def test_fall_guard_disabled_by_default_and_works_when_enabled(self) -> None:
        engine = SpatialRuleEngine(self.cfg)
        wide_low = [Detection("person", 0.88, (0.2, 0.65, 0.7, 0.90))]  # w=0.5, h=0.25 -> ar=2.0
        self.assertEqual(engine.evaluate(wide_low, now=1.0), [])
        self.assertEqual(engine.evaluate(wide_low, now=5.0), [])

        engine.set_rule_enabled("fall_guard", True)
        self.assertEqual(engine.evaluate(wide_low, now=10.0), [])
        trigs = engine.evaluate(wide_low, now=13.0)
        self.assertEqual([t.rule_id for t in trigs], ["fall_guard"])

    def test_audit_leave_home_detects_forgotten_devices(self) -> None:
        entities = {
            "light.living_room_main": {
                "entity_id": "light.living_room_main",
                "state": "on",
                "attributes": {"friendly_name": "客厅主灯"},
            },
            "light.entryway_light": {
                "entity_id": "light.entryway_light",
                "state": "off",
                "attributes": {"friendly_name": "玄关灯"},
            },
            "binary_sensor.living_room_window": {
                "entity_id": "binary_sensor.living_room_window",
                "state": "on",
                "attributes": {"friendly_name": "客厅窗户"},
            },
        }
        forgotten = audit_leave_home(entities, self.cfg)
        self.assertEqual(len(forgotten), 2)
        names = {x["name"] for x in forgotten}
        self.assertEqual(names, {"客厅主灯", "客厅窗户"})

    def test_vlm_client_budget_and_json_parsing(self) -> None:
        # Unconfigured degrades cleanly
        vlm_unconf = VLMClient(self.cfg)
        dec_off = vlm_unconf.verify_frame(b"fakejpeg", "check", fallback_speech="本地提示")
        self.assertTrue(dec_off.degraded)
        self.assertEqual(dec_off.speech, "本地提示")

        ai_cfg = deep_merge(
            self.cfg,
            {"ai": {"api_base": "http://192.168.9.10:8000/v1", "api_key": "k", "daily_vlm_budget": 1}},
        )
        sess = MagicMock()
        resp = MagicMock()
        resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '```json\n{"confirmed": true, "summary": "猫咪在抓沙发", "speech": "请勿抓沙发"}\n```'
                    }
                }
            ]
        }
        resp.raise_for_status.return_value = None
        sess.post.return_value = resp

        vlm = VLMClient(ai_cfg, session=sess)
        dec1 = vlm.verify_frame(b"jpegdata", "check")
        self.assertFalse(dec1.degraded)
        self.assertTrue(dec1.confirmed)
        self.assertEqual(dec1.summary, "猫咪在抓沙发")
        self.assertEqual(vlm.calls_today(), 1)

        # Second call exceeds daily_vlm_budget=1
        dec2 = vlm.verify_frame(b"jpegdata", "check", fallback_speech="预算不足")
        self.assertTrue(dec2.degraded)
        self.assertEqual(dec2.reason, "budget_exhausted")

    def test_vlm_client_uses_device_signer_when_bound(self) -> None:
        ai_cfg = deep_merge(
            self.cfg,
            {"ai": {"api_base": "https://api.modelbest.cn/v1", "auth_mode": "modelbest_devsig"}},
        )
        signer = MagicMock()
        signer.sign_post.return_value = (
            "https://api.modelbest.cn/v1/chat/completions",
            b'{"signed":true}',
            {"Authorization": "Bearer sk-device-x", "Signature": "maix=:abc:"},
        )
        sess = MagicMock()
        resp = MagicMock()
        resp.json.return_value = {
            "choices": [{"message": {"content": '{"confirmed": false, "summary": "无人", "speech": ""}'}}]
        }
        resp.raise_for_status.return_value = None
        sess.post.return_value = resp

        vlm = VLMClient(ai_cfg, session=sess, device_signer=signer)
        self.assertTrue(vlm.configured)
        dec = vlm.verify_frame(b"jpegdata", "check")
        self.assertFalse(dec.degraded)
        self.assertEqual(dec.summary, "无人")
        signer.sign_post.assert_called_once()
        _, kwargs = sess.post.call_args
        self.assertEqual(kwargs["data"], b'{"signed":true}')
        self.assertFalse(kwargs["allow_redirects"])
        self.assertEqual(kwargs["headers"]["Signature"], "maix=:abc:")


if __name__ == "__main__":
    unittest.main()
