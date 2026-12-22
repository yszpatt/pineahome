"""Tests for layered configuration loading and validation."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from config import APP_DIR, deep_merge, load_config, validate_config


class ConfigTests(unittest.TestCase):
    def test_base_config_has_expected_defaults_and_no_secrets(self) -> None:
        cfg = load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False)
        self.assertEqual(cfg["device"]["placement"], "living_room_table")
        self.assertEqual(cfg["device"]["default_room"], "living_room")
        self.assertEqual(cfg["home_assistant"]["url"], "http://192.168.9.28:8123")
        self.assertEqual(cfg["home_assistant"]["token"], "")
        self.assertEqual(cfg["ai"]["api_key"], "")
        self.assertEqual(cfg["voice"]["asr_url"], "http://192.168.9.57:9991/v1")

    def test_deep_merge_and_local_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            base = yaml.safe_load((APP_DIR / "config.yaml").read_text(encoding="utf-8"))
            (tmp_dir / "config.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
            (tmp_dir / "config.local.yaml").write_text(
                yaml.safe_dump(
                    {
                        "home_assistant": {"token": "local_secret_token"},
                        "ai": {"api_base": "http://192.168.9.10:8000/v1", "api_key": "local_ai_key"},
                    }
                ),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"PINEA_HA_TOKEN": "env_override_token"}):
                cfg = load_config(tmp_dir, picoclaw_dir=None, modelbest_dir=None)
                self.assertEqual(cfg["home_assistant"]["token"], "env_override_token")
                self.assertEqual(cfg["home_assistant"]["url"], "http://192.168.9.28:8123")
                self.assertEqual(cfg["ai"]["api_key"], "local_ai_key")
                self.assertEqual(cfg["ai"]["auth_mode"], "bearer")

    def test_modelbest_binding_precedence_and_no_secret_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mb_dir = tmp_dir / "modelbest"
            mb_dir.mkdir()
            (mb_dir / "binding.json").write_text(
                json.dumps(
                    {
                        "v": 1,
                        "binding": {
                            "state": "bound",
                            "binding_id": "id-1",
                            "api_key": "sk-device-secret",
                            "base_url": "https://api.modelbest.cn",
                            "account": "user_test",
                        },
                    }
                ),
                encoding="utf-8",
            )
            (mb_dir / "device_p256.pem").write_text("DUMMY PEM", encoding="utf-8")

            pico_dir = tmp_dir / ".picoclaw"
            pico_dir.mkdir()
            (pico_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_list": [
                            {
                                "model_name": "minicpm-v-4.7-35b",
                                "model": "MiniCPM-V-4.7-35B-A3B",
                                "api_base": "https://api.modelbest.cn/v1",
                                "enabled": True,
                            },
                            {
                                "model_name": "sensevoice-local",
                                "model": "sensevoice",
                                "api_base": "http://192.168.9.57:9991/v1",
                                "enabled": True,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (pico_dir / ".security.yml").write_text(
                yaml.safe_dump(
                    {
                        "model_list": {
                            "minicpm-v-4.7-35b:0": {"api_keys": ["sk-pico-key"]},
                            "sensevoice-local:0": {"api_keys": ["sv-key"]},
                        }
                    }
                ),
                encoding="utf-8",
            )

            cfg = load_config(APP_DIR, picoclaw_dir=pico_dir, modelbest_dir=mb_dir, include_local=False)
            self.assertEqual(cfg["ai"]["auth_mode"], "modelbest_devsig")
            self.assertEqual(cfg["ai"]["api_base"], "https://api.modelbest.cn/v1")
            self.assertEqual(cfg["ai"]["account"], "user_test")
            self.assertEqual(cfg["ai"]["api_key"], "")
            self.assertEqual(cfg["voice"]["asr_api_key"], "sv-key")

            with patch.dict(os.environ, {"PINEA_VLM_API_KEY": "explicit-bearer-key"}):
                cfg2 = load_config(APP_DIR, picoclaw_dir=pico_dir, modelbest_dir=mb_dir, include_local=False)
                self.assertEqual(cfg2["ai"]["auth_mode"], "bearer")
                self.assertEqual(cfg2["ai"]["api_key"], "explicit-bearer-key")

    def test_picoclaw_fallback_discovers_minicpm_and_sensevoice(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pico_dir = tmp_dir / ".picoclaw"
            pico_dir.mkdir()
            (pico_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_list": [
                            {
                                "model_name": "minicpm5-15b",
                                "model": "MiniCPM5-15B-A2.5B",
                                "api_base": "https://api.modelbest.cn/v1",
                                "enabled": True,
                            },
                            {
                                "model_name": "minicpm-v-4.7-35b",
                                "model": "MiniCPM-V-4.7-35B-A3B",
                                "api_base": "https://api.modelbest.cn/v1",
                                "enabled": True,
                            },
                            {
                                "model_name": "sensevoice-local",
                                "model": "sensevoice",
                                "api_base": "http://192.168.9.57:9991/v1",
                                "enabled": True,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (pico_dir / ".security.yml").write_text(
                yaml.safe_dump(
                    {
                        "model_list": {
                            "minicpm5-15b:0": {"api_keys": ["text-key"]},
                            "minicpm-v-4.7-35b:0": {"api_keys": ["vlm-secret-key"]},
                            "sensevoice-local:0": {"api_keys": ["sv-local-key"]},
                        }
                    }
                ),
                encoding="utf-8",
            )

            root = tmp_dir / "cfgroot"
            root.mkdir()
            base_yaml = yaml.safe_load((APP_DIR / "config.yaml").read_text(encoding="utf-8"))
            (root / "config.yaml").write_text(yaml.safe_dump(base_yaml), encoding="utf-8")
            (root / "config.local.yaml").write_text(
                yaml.safe_dump({"ai": {"protocol": "chat_completions"}}), encoding="utf-8"
            )
            cfg = load_config(root, picoclaw_dir=pico_dir, modelbest_dir=None)
            self.assertEqual(cfg["ai"]["api_base"], "https://api.modelbest.cn/v1")
            self.assertEqual(cfg["ai"]["model"], "MiniCPM-V-4.7-35B-A3B")
            self.assertEqual(cfg["ai"]["api_key"], "vlm-secret-key")
            self.assertEqual(cfg["voice"]["asr_api_key"], "sv-local-key")

            # Explicit env override still takes precedence
            with patch.dict(os.environ, {"PINEA_VLM_API_KEY": "explicit-env-key"}):
                cfg2 = load_config(root, picoclaw_dir=pico_dir, modelbest_dir=None)
                self.assertEqual(cfg2["ai"]["api_key"], "explicit-env-key")

    def test_deep_merge_does_not_mutate_inputs(self) -> None:
        a = {"x": {"k1": 1, "k2": 2}}
        b = {"x": {"k2": 9}}
        c = deep_merge(a, b)
        self.assertEqual(a["x"]["k2"], 2)
        self.assertEqual(c["x"]["k1"], 1)
        self.assertEqual(c["x"]["k2"], 9)

    def test_validate_config_errors_and_warnings(self) -> None:
        cfg = load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False)
        warnings = validate_config(cfg)
        self.assertTrue(any("token is empty" in w for w in warnings))

        bad_cfg = deep_merge(cfg, {"watchdog": {"temp_recover_c": 80.0, "temp_throttle_c": 78.0}})
        with self.assertRaises(ValueError):
            validate_config(bad_cfg)

    def test_phase1_defaults_normalization_and_range_validation(self) -> None:
        cfg = load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False)
        self.assertEqual(cfg["ai"]["budget_reserve_pct"], 20)
        self.assertTrue(cfg["ai"]["capabilities"]["multi_image"])
        self.assertEqual(cfg["ai"]["capabilities"]["max_frames"], 3)
        self.assertEqual(cfg["ai"]["capabilities"]["max_tokens_field"], "max_tokens")
        self.assertAlmostEqual(cfg["ai"]["capabilities"]["temperature"], 0.2)
        self.assertEqual(cfg["vision"]["privacy"]["cloud_upload_policy"], "by_mode")
        self.assertEqual(cfg["vision"]["privacy"]["mode_upload_policy"]["home"], "ask_only")
        self.assertEqual(cfg["vision"]["monitor"]["arming_mode"], "home")
        self.assertEqual(cfg["vision"]["storage"]["db_path"], "data/events.db")
        self.assertFalse(cfg["vision"]["storage"]["save_snapshots"])
        self.assertEqual(cfg["alerts"]["ha_notify_min_severity"], "warning")

        # sensitivity clamps into 0.01 ~ 0.5
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            base = yaml.safe_load((APP_DIR / "config.yaml").read_text(encoding="utf-8"))
            (tmp_dir / "config.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
            (tmp_dir / "config.local.yaml").write_text(
                yaml.safe_dump(
                    {
                        "vision": {
                            "motion": {"sensitivity": 0.95},
                            "storage": {"save_snapshots": True},
                        },
                        "ai": {"capabilities": {"temperature": None}},
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_config(tmp_dir, picoclaw_dir=None, modelbest_dir=None)
            self.assertEqual(loaded["vision"]["motion"]["sensitivity"], 0.5)
            self.assertFalse(loaded["vision"]["storage"]["save_snapshots"])
            self.assertIsNone(loaded["ai"]["capabilities"]["temperature"])

        bad_reserve = deep_merge(cfg, {"ai": {"budget_reserve_pct": 95}})
        with self.assertRaises(ValueError):
            validate_config(bad_reserve)
        bad_arm = deep_merge(cfg, {"vision": {"monitor": {"arming_mode": "vacation"}}})
        with self.assertRaises(ValueError):
            validate_config(bad_arm)
        bad_policy = deep_merge(cfg, {"vision": {"privacy": {"cloud_upload_policy": "cloud_all"}}})
        with self.assertRaises(ValueError):
            validate_config(bad_policy)
        bad_mask = deep_merge(cfg, {"vision": {"privacy": {"privacy_masks": [[0.5, 0.5, 0.2, 0.8]]}}})
        with self.assertRaises(ValueError):
            validate_config(bad_mask)
        bad_sev = deep_merge(cfg, {"alerts": {"ha_notify_min_severity": "critical"}})
        with self.assertRaises(ValueError):
            validate_config(bad_sev)
        ok_mask = deep_merge(cfg, {"vision": {"privacy": {"privacy_masks": [[0.1, 0.2, 0.5, 0.6]]}}})
        validate_config(ok_mask)

    def test_picoclaw_fallback_recognizes_minicpm_o_as_multimodal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pico_dir = tmp_dir / ".picoclaw"
            pico_dir.mkdir()
            (pico_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_list": [
                            {
                                "model_name": "minicpm-text-only",
                                "model": "MiniCPM-Text",
                                "api_base": "https://api.modelbest.cn/v1",
                                "enabled": True,
                            },
                            {
                                "model_name": "minicpm-o-4.5",
                                "model": "MiniCPM-o-4.5",
                                "api_base": "https://api.modelbest.cn/v1",
                                "enabled": True,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (pico_dir / ".security.yml").write_text(
                yaml.safe_dump(
                    {
                        "model_list": {
                            "minicpm-text-only:0": {"api_keys": ["text-key"]},
                            "minicpm-o-4.5:0": {"api_keys": ["omni-key"]},
                        }
                    }
                ),
                encoding="utf-8",
            )
            root = tmp_dir / "cfgroot"
            root.mkdir()
            base_yaml = yaml.safe_load((APP_DIR / "config.yaml").read_text(encoding="utf-8"))
            (root / "config.yaml").write_text(yaml.safe_dump(base_yaml), encoding="utf-8")
            (root / "config.local.yaml").write_text(
                yaml.safe_dump({"ai": {"protocol": "chat_completions"}}), encoding="utf-8"
            )
            cfg = load_config(root, picoclaw_dir=pico_dir, modelbest_dir=None)
            self.assertEqual(cfg["ai"]["model"], "MiniCPM-o-4.5")
            self.assertEqual(cfg["ai"]["api_key"], "omni-key")

    def test_auto_leave_defaults_and_rule_threshold_validation(self) -> None:
        cfg = load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False)
        wh = cfg["vision"]["rules"]["welcome_home"]
        al = cfg["vision"]["rules"]["auto_leave"]
        la = cfg["vision"]["rules"]["leave_audit"]

        self.assertTrue(wh["only_turn_on_from_away"])
        self.assertEqual(wh["absence_threshold_s"], 180)
        self.assertEqual(wh["cooldown_s"], 300)
        self.assertTrue(al["enabled"])
        self.assertEqual(al["threshold_s"], 300)
        self.assertEqual(al["person_confirm_s"], 2.0)
        self.assertEqual(al["post_leave_guard_s"], 20.0)
        self.assertEqual(al["cooldown_s"], 600.0)
        self.assertEqual(al["pre_off_warn_s"], 60.0)
        self.assertTrue(al["ignore_pets"])
        self.assertTrue(al["pause_in_night"])
        self.assertTrue(al["pause_in_quiet_hours"])
        self.assertEqual(al["scene_id"], "scene.leave_home")
        self.assertEqual(al["speech"], "已进入离家守护模式")
        self.assertEqual(al["warn_speech"], "客厅无人，即将进入离家守护模式")
        self.assertEqual(cfg["voice"]["local_speaker_enabled"], True)
        self.assertEqual(cfg["voice"]["local_speaker_gain"], 45)
        self.assertEqual(cfg["voice"]["guard_prompt_mode"], "static_wav")
        self.assertEqual(cfg["voice"]["duplex"]["hwref_route"], 3)
        self.assertEqual(cfg["voice"]["duplex"]["hwref_play_rate"], 48000)
        self.assertEqual(cfg["ai"]["model"], "MiniCPM-o-5.5")
        self.assertEqual(cfg["ai"]["realtime"]["audio_output_format"], "auto")
        self.assertIn("light.philips_cn_53515531_bulb_s_2_light", la["check_entities"])

        # Valid 180/300 default and tight test values 20/30 pass.
        validate_config(cfg)
        tight = deep_merge(
            cfg,
            {
                "vision": {
                    "rules": {
                        "welcome_home": {"absence_threshold_s": 20},
                        "auto_leave": {"threshold_s": 30, "pre_off_warn_s": 0},
                    }
                }
            },
        )
        validate_config(tight)

        # pre_off_warn_s >= threshold_s emits a warning instead of crashing.
        warn_cfg = deep_merge(
            cfg,
            {"vision": {"rules": {"auto_leave": {"threshold_s": 300, "pre_off_warn_s": 300}}}},
        )
        warns = validate_config(warn_cfg)
        self.assertTrue(any("pre_off_warn_s" in w for w in warns))

        # Threshold overlap is permitted when one of the two rules is disabled.
        one_off = deep_merge(
            cfg,
            {
                "vision": {
                    "rules": {
                        "welcome_home": {"enabled": False, "absence_threshold_s": 300},
                        "auto_leave": {"enabled": True, "threshold_s": 120},
                    }
                }
            },
        )
        validate_config(one_off)

        bad_cases = [
            {"vision": {"rules": "not-a-mapping"}},
            {"vision": {"rules": {"auto_leave": {"threshold_s": 29.9}}}},
            {"vision": {"rules": {"auto_leave": {"threshold_s": 180}}}},
            {"vision": {"rules": {"auto_leave": {"threshold_s": 100}}}},
            {"vision": {"rules": {"welcome_home": {"absence_threshold_s": -1}}}},
            {"vision": {"rules": {"welcome_home": {"cooldown_s": -5}}}},
            {"vision": {"rules": {"auto_leave": {"person_confirm_s": -0.1}}}},
            {"vision": {"rules": {"auto_leave": {"post_leave_guard_s": -1}}}},
            {"vision": {"rules": {"auto_leave": {"cooldown_s": -1}}}},
            {"vision": {"rules": {"auto_leave": {"pre_off_warn_s": -1}}}},
            {"vision": {"rules": {"pet_on_sofa": {"dwell_s": -1}}}},
            {"vision": {"rules": {"pet_on_sofa": {"cooldown_s": -1}}}},
            {"vision": {"rules": {"leave_audit": {"cooldown_s": -1}}}},
            {"vision": {"rules": {"fall_guard": {"dwell_s": -1}}}},
            {"vision": {"rules": {"fall_guard": {"cooldown_s": -1}}}},
            {"vision": {"rules": {"auto_leave": {"threshold_s": float("nan")}}}},
            {"vision": {"rules": {"auto_leave": {"threshold_s": float("inf")}}}},
            {"vision": {"rules": {"auto_leave": {"threshold_s": True}}}},
            {"vision": {"rules": {"auto_leave": {"threshold_s": "abc"}}}},
            {"vision": {"rules": {"welcome_home": {"absence_threshold_s": None}}}},
            {"vision": {"rules": {"auto_leave": {"threshold_s": 1e9}}}},
            {"vision": {"rules": {"auto_leave": {"post_leave_guard_s": 1e9}}}},
            {"vision": {"rules": {"auto_leave": {"person_confirm_s": 1e9}}}},
            {"vision": {"rules": {"auto_leave": {"cooldown_s": 1e9}}}},
            {"vision": {"rules": {"auto_leave": {"pre_off_warn_s": 1e9}}}},
            {"vision": {"rules": {"welcome_home": {"absence_threshold_s": 1e9}}}},
            {"vision": {"rules": {"pet_on_sofa": {"dwell_s": 1e9}}}},
            {"vision": {"rules": {"fall_guard": {"dwell_s": 1e9}}}},
            {"voice": {"local_speaker_gain": 91}},
            {"voice": {"local_speaker_gain": -1}},
            {"voice": {"local_speaker_gain": True}},
            {"voice": {"guard_prompt_mode": "melotts"}},
            {"voice": {"duplex": {"hwref_route": 5}}},
            {"voice": {"duplex": {"hwref_route": 1.5}}},
            {"voice": {"duplex": {"hwref_play_rate": 44100}}},
            {"ai": {"realtime": {"audio_output_format": "mp3"}}},
        ]
        for patch_cfg in bad_cases:
            with self.subTest(patch_cfg=patch_cfg):
                with self.assertRaises(ValueError):
                    validate_config(deep_merge(cfg, patch_cfg))


if __name__ == "__main__":
    unittest.main()
