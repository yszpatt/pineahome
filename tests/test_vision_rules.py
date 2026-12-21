"""Tests for L1 spatial perception rules, leave-home audit, and L2 VLM client."""
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import APP_DIR, deep_merge, load_config
from vision.rules import Detection, SpatialRuleEngine, audit_leave_home
from vision.vlm_client import VLMClient, is_cloud_upload_allowed


class VisionRulesAndVLMTests(unittest.TestCase):
    def setUp(self) -> None:
        # Existing tests in this file exercise the HTTP chat_completions compatibility path.
        self.cfg = deep_merge(
            load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False),
            {"ai": {"protocol": "chat_completions"}},
        )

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

    def test_welcome_home_rearms_after_pet_on_sofa_then_idle(self) -> None:
        engine = SpatialRuleEngine(self.cfg)
        sofa_pet = [Detection("cat", 0.85, (0.35, 0.55, 0.55, 0.78))]
        person_only = [Detection("person", 0.9, (0.1, 0.2, 0.3, 0.9))]

        # Idle long enough, then pet jumps on sofa -> pet_on_sofa fires.
        self.assertEqual(engine.evaluate([], now=0.0), [])
        self.assertEqual(engine.evaluate([], now=190.0), [])
        self.assertEqual(engine.evaluate(sofa_pet, now=191.0), [])
        trigs = engine.evaluate(sofa_pet, now=193.0)
        self.assertEqual([t.rule_id for t in trigs], ["pet_on_sofa"])

        # Person appears while pet is still present -> must not trigger welcome_home.
        self.assertEqual(engine.evaluate(person_only + sofa_pet, now=195.0), [])

        # Pet leaves and room returns to idle at t=200; 150s idle < 180s -> no trigger.
        self.assertEqual(engine.evaluate([], now=200.0), [])
        self.assertEqual(engine.evaluate(person_only, now=350.0), [])

        # Fresh idle period >= threshold, then person enters -> welcome_home fires again.
        self.assertEqual(engine.evaluate([], now=351.0), [])
        self.assertEqual(engine.evaluate([], now=531.0), [])
        trigs2 = engine.evaluate(person_only, now=532.0)
        self.assertEqual([t.rule_id for t in trigs2], ["welcome_home"])

    def test_welcome_home_pet_rearm_bypasses_prior_cooldown_once(self) -> None:
        engine = SpatialRuleEngine(self.cfg)
        sofa_pet = [Detection("dog", 0.85, (0.35, 0.55, 0.55, 0.78))]
        person_only = [Detection("person", 0.9, (0.1, 0.2, 0.3, 0.9))]

        # First welcome_home starts the 300s cooldown.
        self.assertEqual(engine.evaluate([], now=0.0), [])
        trigs1 = engine.evaluate(person_only, now=190.0)
        self.assertEqual([t.rule_id for t in trigs1], ["welcome_home"])

        # Person leaves, pet triggers pet_on_sofa, then leaves; idle starts at t=200.
        self.assertEqual(engine.evaluate([], now=191.0), [])
        self.assertEqual(engine.evaluate(sofa_pet, now=195.0), [])
        trigs_pet = engine.evaluate(sofa_pet, now=197.0)
        self.assertEqual([t.rule_id for t in trigs_pet], ["pet_on_sofa"])
        self.assertEqual(engine.evaluate([], now=200.0), [])

        # At t=381 the idle threshold (181s) is met even though 300s cooldown from
        # the first welcome_home has not elapsed; re-arm must allow welcome_home.
        trigs2 = engine.evaluate(person_only, now=381.0)
        self.assertEqual([t.rule_id for t in trigs2], ["welcome_home"])

        # Person standing still must not re-trigger on subsequent frames.
        self.assertEqual(engine.evaluate(person_only, now=382.0), [])
        self.assertEqual(engine.evaluate(person_only, now=383.0), [])

    def test_welcome_home_requires_idle_threshold_after_pet_leaves(self) -> None:
        engine = SpatialRuleEngine(self.cfg)
        sofa_pet = [Detection("cat", 0.85, (0.35, 0.55, 0.55, 0.78))]
        person_only = [Detection("person", 0.9, (0.1, 0.2, 0.3, 0.9))]

        self.assertEqual(engine.evaluate([], now=0.0), [])
        self.assertEqual(engine.evaluate([], now=190.0), [])
        self.assertEqual(engine.evaluate(sofa_pet, now=191.0), [])
        trigs_pet = engine.evaluate(sofa_pet, now=193.0)
        self.assertEqual([t.rule_id for t in trigs_pet], ["pet_on_sofa"])
        # Person arrives while pet still on sofa: no welcome_home.
        self.assertEqual(engine.evaluate(person_only + sofa_pet, now=194.0), [])
        # Pet leaves -> idle starts at t=200.
        self.assertEqual(engine.evaluate([], now=200.0), [])
        # 179s idle < 180s -> no welcome_home.
        self.assertEqual(engine.evaluate(person_only, now=379.0), [])
        # Leave and stay idle >= threshold -> welcome_home fires on return.
        self.assertEqual(engine.evaluate([], now=380.0), [])
        self.assertEqual(engine.evaluate([], now=560.0), [])
        trigs2 = engine.evaluate(person_only, now=561.0)
        self.assertEqual([t.rule_id for t in trigs2], ["welcome_home"])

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
        dec = vlm.verify_frame(b"jpegdata", "check", task_type="qa")
        self.assertFalse(dec.degraded)
        self.assertEqual(dec.summary, "无人")
        signer.sign_post.assert_called_once()
        _, kwargs = sess.post.call_args
        self.assertEqual(kwargs["data"], b'{"signed":true}')
        self.assertFalse(kwargs["allow_redirects"])
        self.assertEqual(kwargs["headers"]["Signature"], "maix=:abc:")

    def _mock_vlm(self, ai_overrides: dict) -> tuple[VLMClient, MagicMock]:
        cfg = deep_merge(
            self.cfg,
            {
                "ai": deep_merge(
                    {
                        "api_base": "http://192.168.9.10:8000/v1",
                        "api_key": "k",
                        "daily_vlm_budget": 10,
                        "budget_reserve_pct": 20,
                    },
                    ai_overrides,
                )
            },
        )
        sess = MagicMock()
        resp = MagicMock()
        resp.json.return_value = {
            "choices": [
                {"message": {"content": '{"confirmed": true, "summary": "ok", "speech": "speech"}'}}
            ]
        }
        resp.raise_for_status.return_value = None
        sess.post.return_value = resp
        return VLMClient(cfg, session=sess), sess

    def test_analyze_scene_multiframe_and_multi_image_downgrade(self) -> None:
        vlm, sess = self._mock_vlm({"capabilities": {"multi_image": True, "max_frames": 3}})
        dec = vlm.analyze_scene(
            [("f1", b"one"), ("f2", b"two"), ("f3", b"three"), ("f4", b"four")],
            "check",
            task_type="alert_verify",
        )
        self.assertFalse(dec.degraded)
        payload = sess.post.call_args[1]["json"]
        content = payload["messages"][1]["content"]
        image_parts = [part for part in content if part.get("type") == "image_url"]
        self.assertEqual(len(image_parts), 3)
        # Most recent 3 frames are kept in chronological order.
        self.assertEqual(image_parts[0]["image_url"]["url"].split(",")[1], "dHdv")  # "two"
        self.assertEqual(image_parts[2]["image_url"]["url"].split(",")[1], "Zm91cg==")  # "four"

        vlm2, sess2 = self._mock_vlm({"capabilities": {"multi_image": False, "max_frames": 3}})
        vlm2.analyze_scene([("f1", b"one"), ("f2", b"two")], "check")
        content2 = sess2.post.call_args[1]["json"]["messages"][1]["content"]
        image_parts2 = [part for part in content2 if part.get("type") == "image_url"]
        self.assertEqual(len(image_parts2), 1)
        self.assertEqual(image_parts2[0]["image_url"]["url"].split(",")[1], "dHdv")

    def test_analyze_scene_reserves_last_20pct_budget_for_high_priority(self) -> None:
        vlm, _sess = self._mock_vlm({"daily_vlm_budget": 5, "budget_reserve_pct": 20})
        # low_limit = int(5 * 80%) = 4
        for _ in range(4):
            dec = vlm.analyze_scene([("f", b"img")], "digest", task_type="change_digest", priority=2)
            self.assertFalse(dec.degraded)
        blocked = vlm.analyze_scene([("f", b"img")], "digest", task_type="change_digest", priority=2)
        self.assertTrue(blocked.degraded)
        self.assertEqual(blocked.reason, "budget_exhausted")
        # P1 alert verification still allowed inside the reserved tail.
        high = vlm.analyze_scene([("f", b"img")], "alert", task_type="alert_verify", priority=1)
        self.assertFalse(high.degraded)
        self.assertEqual(vlm.calls_today(), 5)
        exhausted = vlm.analyze_scene([("f", b"img")], "qa", task_type="qa", priority=0)
        self.assertTrue(exhausted.degraded)
        self.assertEqual(exhausted.reason, "budget_exhausted")

    def test_analyze_scene_custom_token_field_json_mode_and_null_temperature(self) -> None:
        vlm, sess = self._mock_vlm(
            {
                "capabilities": {
                    "multi_image": True,
                    "max_frames": 2,
                    "json_mode": "json_object",
                    "max_tokens": 123,
                    "max_tokens_field": "max_completion_tokens",
                    "temperature": None,
                }
            }
        )
        dec = vlm.analyze_scene([("f", b"img")], "check")
        self.assertFalse(dec.degraded)
        payload = sess.post.call_args[1]["json"]
        self.assertEqual(payload["max_completion_tokens"], 123)
        self.assertNotIn("max_tokens", payload)
        self.assertNotIn("temperature", payload)
        self.assertEqual(payload["response_format"], {"type": "json_object"})

    def test_cloud_upload_policy_by_mode_and_lan_detection(self) -> None:
        # LAN / localhost endpoints are always local and allowed.
        allowed, reason = is_cloud_upload_allowed(
            "http://192.168.9.57:8000/v1", self.cfg, "home", "alert_verify"
        )
        self.assertTrue(allowed)
        self.assertEqual(reason, "lan_local")
        allowed_local, _ = is_cloud_upload_allowed(
            "http://localhost:11434/v1", self.cfg, "away", "change_digest"
        )
        self.assertTrue(allowed_local)

        cloud = "https://api.example.com/v1"
        # Default home mode = ask_only: blocks background, allows active qa.
        ok_bg, reason_bg = is_cloud_upload_allowed(cloud, self.cfg, "home", "alert_verify")
        self.assertFalse(ok_bg)
        self.assertIn("ask_only", reason_bg)
        ok_qa, _ = is_cloud_upload_allowed(cloud, self.cfg, "home", "qa")
        self.assertTrue(ok_qa)
        # away = guard_and_ask: allows alert verification, blocks proactive digest.
        ok_guard, _ = is_cloud_upload_allowed(cloud, self.cfg, "away", "alert_verify")
        self.assertTrue(ok_guard)
        ok_digest, _ = is_cloud_upload_allowed(cloud, self.cfg, "away", "change_digest")
        self.assertFalse(ok_digest)

        off_cfg = deep_merge(self.cfg, {"vision": {"privacy": {"cloud_upload_policy": "off"}}})
        ok_off, reason_off = is_cloud_upload_allowed(cloud, off_cfg, "home", "qa")
        self.assertFalse(ok_off)
        self.assertEqual(reason_off, "policy_off")

    def test_analyze_scene_self_checks_cloud_policy_and_skips_budget_http(self) -> None:
        cfg_off = deep_merge(
            self.cfg,
            {
                "ai": {
                    "api_base": "https://api.example.com/v1",
                    "api_key": "k",
                    "daily_vlm_budget": 10,
                },
                "vision": {"privacy": {"cloud_upload_policy": "off"}},
            },
        )
        sess = MagicMock()
        vlm = VLMClient(cfg_off, session=sess)
        dec = vlm.analyze_scene([("f", b"img")], "check", task_type="qa")
        self.assertTrue(dec.degraded)
        self.assertEqual(dec.reason, "policy_off")
        sess.post.assert_not_called()
        self.assertEqual(vlm.calls_today(), 0)

        # apply_config() refreshes the stored policy config under lock.
        cfg_allow = deep_merge(
            cfg_off,
            {
                "vision": {"privacy": {"cloud_upload_policy": "ask_only"}},
                "ai": {"api_base": "http://192.168.9.10:8000/v1"},
            },
        )
        resp = MagicMock()
        resp.json.return_value = {
            "choices": [{"message": {"content": '{"confirmed": true, "summary": "ok", "speech": ""}'}}]
        }
        resp.raise_for_status.return_value = None
        sess.post.return_value = resp
        vlm.apply_config(cfg_allow)
        dec2 = vlm.analyze_scene([("f", b"img")], "check", task_type="qa")
        self.assertFalse(dec2.degraded)
        sess.post.assert_called_once()

    def test_is_lan_endpoint_ipv4_mapped_ipv6(self) -> None:
        from vision.vlm_client import is_lan_endpoint

        self.assertTrue(is_lan_endpoint("http://[::ffff:192.168.9.57]:8000/v1"))
        self.assertTrue(is_lan_endpoint("http://[::ffff:127.0.0.1]:8000/v1"))
        self.assertTrue(is_lan_endpoint("::ffff:192.168.9.57"))
        self.assertTrue(is_lan_endpoint("[::ffff:192.168.9.57]"))
        self.assertFalse(is_lan_endpoint("http://[::ffff:8.8.8.8]:8000/v1"))
        allowed, reason = is_cloud_upload_allowed(
            "http://[::ffff:192.168.9.57]:8000/v1", self.cfg, "home", "alert_verify"
        )
        self.assertTrue(allowed)
        self.assertEqual(reason, "lan_local")

    def test_integer_budget_reserve_boundary(self) -> None:
        vlm, _sess = self._mock_vlm({"daily_vlm_budget": 3, "budget_reserve_pct": 50})
        # low_limit = (3 * 50) // 100 = 1
        self.assertFalse(
            vlm.analyze_scene([("f", b"img")], "digest", task_type="change_digest", priority=2).degraded
        )
        blocked = vlm.analyze_scene([("f", b"img")], "digest", task_type="change_digest", priority=2)
        self.assertTrue(blocked.degraded)
        self.assertEqual(blocked.reason, "budget_exhausted")
        self.assertFalse(
            vlm.analyze_scene([("f", b"img")], "alert", task_type="alert_verify", priority=1).degraded
        )
        self.assertEqual(vlm.calls_today(), 2)


if __name__ == "__main__":
    unittest.main()
