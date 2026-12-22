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


class AutoLeaveHysteresisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False)
        self.person = [Detection("person", 0.9, (0.1, 0.2, 0.3, 0.9))]
        self.cat = [Detection("cat", 0.85, (0.35, 0.55, 0.55, 0.78))]

    def _confirm_person(self, engine: SpatialRuleEngine, start_t: float, *, arming_mode: str = "home", duration: float = 2.0):
        trigs = []
        t = start_t
        while t <= start_t + duration + 1e-6:
            trigs.extend(engine.evaluate(self.person, now=t, arming_mode=arming_mode))
            t += 0.5
        return trigs

    def test_short_absence_away_pending_then_return_does_not_turn_on_light(self) -> None:
        engine = SpatialRuleEngine(self.cfg)
        self.assertEqual(engine.evaluate([], now=0.0, arming_mode="home"), [])
        self.assertEqual(engine.evaluate([], now=180.0, arming_mode="home"), [])
        st = engine.status_snapshot(now=180.0, arming_mode="home")
        self.assertTrue(st["away_pending"])
        self.assertAlmostEqual(st["no_person_elapsed_s"], 180.0, places=1)
        self.assertAlmostEqual(st["auto_leave_remaining_s"], 120.0, places=1)

        trigs = self._confirm_person(engine, 185.0, arming_mode="home", duration=2.0)
        wh = [t for t in trigs if t.rule_id == "welcome_home"]
        self.assertEqual(len(wh), 1)
        self.assertIsNone(wh[0].scene_id)
        self.assertEqual(wh[0].meta.get("from_away"), False)
        self.assertEqual(wh[0].meta.get("turn_on_light"), False)
        self.assertFalse(engine.status_snapshot(now=187.5, arming_mode="home")["away_pending"])

    def test_auto_leave_warns_at_240s_and_triggers_at_300s_and_can_disable_warning(self) -> None:
        engine = SpatialRuleEngine(self.cfg)
        self.assertEqual(engine.evaluate([], now=0.0, arming_mode="home"), [])
        self.assertEqual(engine.evaluate([], now=239.0, arming_mode="home"), [])
        warn_trigs = engine.evaluate([], now=240.0, arming_mode="home")
        self.assertEqual([t.rule_id for t in warn_trigs], ["auto_leave_warning"])
        self.assertIsNone(warn_trigs[0].scene_id)
        self.assertEqual(warn_trigs[0].prompt_id, "auto_leave_warning")
        self.assertEqual(warn_trigs[0].speech, "客厅无人，即将进入离家守护模式")
        self.assertEqual(warn_trigs[0].meta["remaining_s"], 60)
        # Warning fires only once per absence cycle.
        self.assertEqual(engine.evaluate([], now=260.0, arming_mode="home"), [])

        leave_trigs = engine.evaluate([], now=300.0, arming_mode="home")
        self.assertEqual([t.rule_id for t in leave_trigs], ["auto_leave"])
        self.assertEqual(leave_trigs[0].scene_id, "scene.leave_home")
        self.assertEqual(leave_trigs[0].prompt_id, "auto_leave")
        self.assertEqual(leave_trigs[0].speech, "已进入离家守护模式")

        # pre_off_warn_s=0 suppresses warning completely; explicit empty speech/warn_speech silence prompts.
        silent_cfg = deep_merge(
            self.cfg,
            {
                "vision": {
                    "rules": {
                        "auto_leave": {"pre_off_warn_s": 0, "speech": "", "warn_speech": ""}
                    }
                }
            },
        )
        eng2 = SpatialRuleEngine(silent_cfg)
        self.assertEqual(eng2.evaluate([], now=0.0, arming_mode="home"), [])
        self.assertEqual(eng2.evaluate([], now=240.0, arming_mode="home"), [])
        trigs2 = eng2.evaluate([], now=300.0, arming_mode="home")
        self.assertEqual([t.rule_id for t in trigs2], ["auto_leave"])
        self.assertEqual(trigs2[0].speech, "")

    def test_ignore_pets_single_false_person_frame_and_dropout_grace(self) -> None:
        engine = SpatialRuleEngine(self.cfg)
        cat_floor = [Detection("cat", 0.85, (0.02, 0.02, 0.12, 0.12))]
        self.assertEqual(engine.evaluate([], now=0.0, arming_mode="home"), [])
        # Pet alone must not reset _no_person_since when ignore_pets=True.
        self.assertEqual(engine.evaluate(cat_floor, now=100.0, arming_mode="home"), [])
        self.assertEqual(engine.evaluate(cat_floor, now=200.0, arming_mode="home"), [])
        # Single false person frame (< person_confirm_s=2.0) must not reset timer.
        self.assertEqual(engine.evaluate(self.person, now=220.0, arming_mode="home"), [])
        self.assertEqual(engine.evaluate([], now=221.0, arming_mode="home"), [])
        trigs = engine.evaluate(cat_floor, now=300.0, arming_mode="home")
        self.assertEqual([t.rule_id for t in trigs], ["auto_leave"])

        # Brief dropout <= 0.6s inside person_confirm_s keeps confirmation alive.
        eng2 = SpatialRuleEngine(self.cfg)
        eng2.on_arming_mode_changed("away", now=0.0, source="manual")
        self.assertEqual(eng2.evaluate(self.person, now=25.0, arming_mode="away"), [])
        self.assertEqual(eng2.evaluate([], now=25.4, arming_mode="away"), [])  # gap 0.4 <= 0.6
        self.assertEqual(eng2.evaluate(self.person, now=25.6, arming_mode="away"), [])  # gap 0.6 <= 0.6
        wh = eng2.evaluate(self.person, now=27.0, arming_mode="away")
        self.assertEqual([t.rule_id for t in wh], ["welcome_home"])
        self.assertTrue(wh[0].meta["turn_on_light"])

    def test_post_leave_guard_blocks_bounce_then_return_bypasses_old_cooldown(self) -> None:
        engine = SpatialRuleEngine(self.cfg)
        # Seed a recent welcome_home timestamp so old 300s cooldown is still active.
        engine.mark_triggered("welcome_home", now=250.0)
        self.assertEqual(engine.evaluate([], now=0.0, arming_mode="home"), [])
        leave = engine.evaluate([], now=300.0, arming_mode="home")
        self.assertEqual([t.rule_id for t in leave], ["auto_leave"])

        # During post_leave_guard_s (20s), sustained pseudo-person frames are ignored.
        self.assertEqual(self._confirm_person(engine, 301.0, arming_mode="away", duration=15.0), [])
        st_guard = engine.status_snapshot(now=315.0, arming_mode="away")
        self.assertGreater(st_guard["post_leave_guard_remaining_s"], 0.0)

        # After 20s guard (t=320), single frame does not fire yet, 2s sustained confirm fires immediately
        # even though 322 - 250 = 72s < welcome_home.cooldown_s (300s).
        self.assertEqual(engine.evaluate(self.person, now=320.0, arming_mode="away"), [])
        self.assertEqual(engine.evaluate(self.person, now=321.5, arming_mode="away"), [])
        ret = engine.evaluate(self.person, now=322.0, arming_mode="away")
        self.assertEqual([t.rule_id for t in ret], ["welcome_home"])
        self.assertEqual(ret[0].scene_id, "scene.home_welcome")
        self.assertTrue(ret[0].meta["from_away"])
        self.assertTrue(ret[0].meta["turn_on_light"])

    def test_welcome_rearmed_in_home_never_turns_on_light(self) -> None:
        engine = SpatialRuleEngine(self.cfg)
        engine.evaluate([], now=0.0, arming_mode="home")
        engine.evaluate(self.cat, now=1.0, arming_mode="home")
        pet_trigs = engine.evaluate(self.cat, now=3.0, arming_mode="home")
        self.assertEqual([t.rule_id for t in pet_trigs], ["pet_on_sofa"])
        self.assertTrue(engine._welcome_rearmed)

        # Default only_turn_on_from_away=True: no light turn-on even after 180s + rearm.
        engine.evaluate([], now=4.0, arming_mode="home")
        engine.evaluate([], now=190.0, arming_mode="home")
        wh_trigs = self._confirm_person(engine, 195.0, arming_mode="home", duration=2.0)
        wh = [t for t in wh_trigs if t.rule_id == "welcome_home"]
        self.assertEqual(len(wh), 1)
        self.assertIsNone(wh[0].scene_id)
        self.assertFalse(wh[0].meta["turn_on_light"])

        # Even if only_turn_on_from_away=False, _welcome_rearmed cannot bypass cooldown.
        cfg_allow = deep_merge(
            self.cfg, {"vision": {"rules": {"welcome_home": {"only_turn_on_from_away": False}}}}
        )
        eng2 = SpatialRuleEngine(cfg_allow)
        eng2.mark_triggered("welcome_home", now=100.0)
        eng2._welcome_rearmed = True
        eng2.evaluate([], now=110.0, arming_mode="home")
        eng2.evaluate([], now=295.0, arming_mode="home")
        blocked = self._confirm_person(eng2, 296.0, arming_mode="home", duration=2.0)
        self.assertEqual([t for t in blocked if t.rule_id == "welcome_home"], [])

    def test_night_and_quiet_hours_pause_auto_leave(self) -> None:
        engine = SpatialRuleEngine(self.cfg)
        self.assertEqual(engine.evaluate([], now=0.0, arming_mode="night"), [])
        self.assertEqual(engine.evaluate([], now=500.0, arming_mode="night"), [])
        self.assertEqual(engine.status_snapshot(now=500.0, arming_mode="night")["auto_leave_paused_reason"], "night")

        self.assertEqual(engine.evaluate([], now=0.0, arming_mode="home", is_quiet_hours=True), [])
        self.assertEqual(engine.evaluate([], now=500.0, arming_mode="home", is_quiet_hours=True), [])
        self.assertEqual(
            engine.status_snapshot(now=500.0, arming_mode="home", is_quiet_hours=True)["auto_leave_paused_reason"],
            "quiet_hours",
        )

    def test_record_activity_and_manual_away_guard(self) -> None:
        engine = SpatialRuleEngine(self.cfg)
        self.assertEqual(engine.evaluate([], now=0.0, arming_mode="home"), [])
        self.assertEqual([t.rule_id for t in engine.evaluate([], now=245.0, arming_mode="home")], ["auto_leave_warning"])
        self.assertTrue(engine._away_pending)
        self.assertTrue(engine._pre_off_warned)

        engine.record_activity(now=250.0)
        self.assertFalse(engine._away_pending)
        self.assertFalse(engine._pre_off_warned)
        # Timer restarted at t=250 so t=300 is only 50s elapsed.
        self.assertEqual(engine.evaluate([], now=300.0, arming_mode="home"), [])
        st = engine.status_snapshot(now=300.0, arming_mode="home")
        self.assertAlmostEqual(st["no_person_elapsed_s"], 50.0, places=1)
        self.assertAlmostEqual(st["auto_leave_remaining_s"], 250.0, places=1)

        # Manual switch to away immediately enforces post_leave_guard_s.
        engine.on_arming_mode_changed("away", now=400.0, source="manual")
        self.assertEqual(self._confirm_person(engine, 405.0, arming_mode="away", duration=10.0), [])
        self.assertEqual(engine.evaluate(self.person, now=420.0, arming_mode="away"), [])
        self.assertEqual(engine.evaluate(self.person, now=421.0, arming_mode="away"), [])
        ret = engine.evaluate(self.person, now=422.0, arming_mode="away")
        self.assertEqual([t.rule_id for t in ret], ["welcome_home"])

    def test_gap_frames_stream_blind_spot_and_time_rollback(self) -> None:
        # PROBE_1: two person frames 35s apart must NOT bypass person_confirm_s.
        eng1 = SpatialRuleEngine(self.cfg)
        eng1.on_arming_mode_changed("away", now=0.0, source="manual")
        self.assertEqual(eng1.evaluate(self.person, now=25.0, arming_mode="away"), [])
        self.assertEqual(eng1.evaluate(self.person, now=60.0, arming_mode="away"), [])
        trigs = self._confirm_person(eng1, 60.5, arming_mode="away", duration=1.5)
        self.assertEqual([t.rule_id for t in trigs], ["welcome_home"])

        # PROBE_2: first frame after a 350s blind spot seeing a person must NOT fire auto_leave.
        eng2 = SpatialRuleEngine(self.cfg)
        self.assertEqual(eng2.evaluate([], now=0.0, arming_mode="home"), [])
        self.assertEqual(eng2.evaluate(self.person, now=350.0, arming_mode="home"), [])
        self._confirm_person(eng2, 350.5, arming_mode="home", duration=1.5)
        self.assertEqual(
            eng2.status_snapshot(now=352.0, arming_mode="home")["auto_leave_paused_reason"],
            "person_present",
        )

        # PROBE_3: monotonic rollback must NOT inflate post_leave_guard_remaining_s.
        eng3 = SpatialRuleEngine(self.cfg)
        eng3.on_arming_mode_changed("away", now=300.0, source="manual")
        st_rb = eng3.status_snapshot(now=250.0, arming_mode="away")
        self.assertLessEqual(st_rb["post_leave_guard_remaining_s"], 20.0)
        self.assertEqual(eng3.evaluate(self.person, now=250.0, arming_mode="away"), [])
        self.assertEqual(self._confirm_person(eng3, 255.0, arming_mode="away", duration=10.0), [])
        self.assertEqual(eng3.evaluate(self.person, now=270.0, arming_mode="away"), [])
        self.assertEqual(eng3.evaluate(self.person, now=271.0, arming_mode="away"), [])
        ret = eng3.evaluate(self.person, now=272.0, arming_mode="away")
        self.assertEqual([t.rule_id for t in ret], ["welcome_home"])

    def test_person_frame_max_gap_tolerates_throttle_jitter_but_resets_long_gap(self) -> None:
        # 1.6s frame gap (e.g., AX630C throttling to ~1 FPS + inference jitter) keeps candidate alive.
        eng = SpatialRuleEngine(self.cfg)
        eng.on_arming_mode_changed("away", now=0.0, source="manual")
        self.assertEqual(eng.evaluate(self.person, now=25.0, arming_mode="away"), [])
        self.assertEqual(eng.evaluate(self.person, now=26.6, arming_mode="away"), [])  # gap 1.6 <= 2.2
        self.assertAlmostEqual(eng._person_candidate_since, 25.0, places=6)
        # Total span 2.2s >= person_confirm_s(2.0s) confirms welcome_home.
        trigs = eng.evaluate(self.person, now=27.2, arming_mode="away")
        self.assertEqual([t.rule_id for t in trigs], ["welcome_home"])

        # Gap > 2.2s (e.g. 2.5s or 35s) must reset _person_candidate_since.
        eng2 = SpatialRuleEngine(self.cfg)
        eng2.on_arming_mode_changed("away", now=0.0, source="manual")
        self.assertEqual(eng2.evaluate(self.person, now=25.0, arming_mode="away"), [])
        self.assertEqual(eng2.evaluate(self.person, now=27.5, arming_mode="away"), [])  # gap 2.5 > 2.2
        self.assertAlmostEqual(eng2._person_candidate_since, 27.5, places=6)
        self.assertEqual(eng2.evaluate(self.person, now=62.5, arming_mode="away"), [])  # gap 35.0 > 2.2
        self.assertAlmostEqual(eng2._person_candidate_since, 62.5, places=6)


if __name__ == "__main__":
    unittest.main()
