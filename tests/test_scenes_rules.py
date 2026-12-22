"""Tests for scene rule bindings, manual switching, safety guards, and UI rendering."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch
import urllib.error
import urllib.request

import requests
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import APP_DIR, deep_merge, load_config, save_local_config, validate_config
from main import PineaHomeController, render_app_frame
from ui.theme import AssetCache, HitMap
from vision.rules import RuleTrigger
from web.server import WebAdminServer

SOFA_LIGHT_ID = "light.philips_cn_53515531_bulb_s_2_light"


def _mock_response(status_code: int = 200, json_data=None, text: str = "{}"):
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.json.return_value = json_data if json_data is not None else []
    resp.raise_for_status.return_value = None
    return resp


class MockCanvas:
    def __init__(self, w: int = 640, h: int = 480) -> None:
        self._w = w
        self._h = h
        self.ops: list[tuple] = []

    def width(self) -> int:
        return self._w

    def height(self) -> int:
        return self._h

    def make_color(self, rgb: tuple[int, int, int]):
        return rgb

    def measure_text(self, text: str, font: str = "cn_26", scale: float = 1.0) -> tuple[int, int]:
        return max(1, len(text) * 12), 24

    def draw_rect(self, x: int, y: int, w: int, h: int, color, thickness: int = 1) -> None:
        self.ops.append(("rect", x, y, w, h, color, thickness))

    def draw_image(self, x: int, y: int, sprite) -> None:
        self.ops.append(("img", x, y, sprite))

    def draw_string(self, x: int, y: int, text: str, color, scale: float = 1.0, font: str = "cn_26") -> None:
        self.ops.append(("str", x, y, text))


def _http_call(url: str, method: str = "GET", body: dict | None = None):
    headers: dict[str, str] = {}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class ScenesRulesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False)
        self.cfg = deep_merge(
            base,
            {
                "home_assistant": {
                    "token": "unit-test-token",
                    "protected_entities": [
                        "switch.cuco_cn_845634950_v3_*",
                        "light.protected_debug_*",
                    ],
                },
                "vision": {
                    "schedule": {"quiet_hours_enabled": False},
                    "storage": {"db_path": ":memory:"},
                },
            },
        )
        self.assets = AssetCache(loader=lambda p: p.name)

    def _make_controller(self, cfg: dict | None = None, entities: list[dict] | None = None):
        use_cfg = cfg if cfg is not None else deep_merge(self.cfg, {})
        ctrl = PineaHomeController(use_cfg, base_dir=Path(self.tmp.name))
        self.addCleanup(ctrl.close)
        sess = MagicMock()
        sess.post.return_value = _mock_response(200, [])
        ctrl.ha.session = sess
        if entities is not None:
            ctrl.store.replace_entities(entities)
        return ctrl, sess

    def _default_entities(self, sofa_state: str = "on") -> list[dict]:
        return [
            {
                "entity_id": SOFA_LIGHT_ID,
                "state": sofa_state,
                "attributes": {"friendly_name": "沙发  灯"},
            },
        ]

    def test_manual_touch_leave_and_home_bind_sofa_light_and_arming_mode(self) -> None:
        ctrl, sess = self._make_controller(entities=self._default_entities("on"))
        ctrl.store.set_active_tab(1)
        seen_events: list[dict] = []
        ctrl.bus.subscribe("scene.triggered", lambda ev: seen_events.append(dict(ev.payload)))

        done = threading.Event()
        scene_done = threading.Event()
        post_resp = _mock_response(200, [])

        def _post_and_signal(*args, **kwargs):
            done.set()
            return post_resp

        sess.post.side_effect = _post_and_signal

        def _on_scene_ev(ev):
            seen_events.append(dict(ev.payload))
            scene_done.set()

        ctrl.bus.unsubscribe("scene.triggered", ctrl.bus._subscribers["scene.triggered"][-1])
        ctrl.bus.subscribe("scene.triggered", _on_scene_ev)

        # Render scenes page and tap the Leave Home card (top-right: 326, 66, 300, 162)
        canvas = MockCanvas()
        hm = HitMap()
        render_app_frame(canvas, ctrl.store.snapshot(), ctrl.cfg, hm, assets=self.assets)
        leave_hit = hm.hit_test((400, 120))
        self.assertIsNotNone(leave_hit)
        self.assertEqual(leave_hit.action, "trigger_scene")
        self.assertEqual(leave_hit.payload, "scene.leave_home")

        orig_push = ctrl.store.push_alert
        toast_done = threading.Event()

        def _push_and_signal(*args, **kwargs):
            entry = orig_push(*args, **kwargs)
            toast_done.set()
            return entry

        ctrl.store.push_alert = _push_and_signal

        with self.assertLogs("ha.tools", level="INFO") as log_cap:
            ctrl.handle_action(leave_hit.action, leave_hit.payload)
            self.assertTrue(done.wait(timeout=3.0), "Leave scene HA turn_off was not dispatched")
            self.assertTrue(scene_done.wait(timeout=3.0), "Leave scene event was not published")
            self.assertTrue(toast_done.wait(timeout=3.0), "Leave scene toast was not pushed")

        self.assertEqual(sess.post.call_count, 1)
        url = sess.post.call_args[0][0]
        payload = sess.post.call_args[1]["json"]
        self.assertEqual(url, "http://192.168.9.28:8123/api/services/light/turn_off")
        self.assertEqual(payload["entity_id"], SOFA_LIGHT_ID)
        self.assertEqual(ctrl.store.snapshot()["vision_status"]["arming_mode"], "away")
        self.assertEqual(ctrl.store.snapshot()["active_scene"], "scene.leave_home")
        self.assertEqual(seen_events[-1]["source"], "touch")
        self.assertTrue(any("[scene]" in ln and "scene.leave_home" in ln and "touch" in ln for ln in log_cap.output))
        toast = ctrl.store.snapshot()["active_toast"]
        self.assertIsNotNone(toast)
        self.assertIn("离家", toast["title"])
        self.assertIn("已关闭沙发灯", toast["message"])

        # Tap Home Welcome card (top-left: 14, 66, 300, 162)
        done.clear()
        scene_done.clear()
        toast_done.clear()
        sess.post.reset_mock()
        render_app_frame(canvas, ctrl.store.snapshot(), ctrl.cfg, hm, assets=self.assets)
        home_hit = hm.hit_test((100, 120))
        self.assertIsNotNone(home_hit)
        self.assertEqual(home_hit.action, "trigger_scene")
        self.assertEqual(home_hit.payload, "scene.home_welcome")

        ctrl.handle_action(home_hit.action, home_hit.payload)
        self.assertTrue(done.wait(timeout=3.0), "Home scene HA turn_on was not dispatched")
        self.assertTrue(scene_done.wait(timeout=3.0), "Home scene event was not published")
        self.assertTrue(toast_done.wait(timeout=3.0), "Home scene toast was not pushed")

        self.assertEqual(sess.post.call_count, 1)
        self.assertEqual(sess.post.call_args[0][0], "http://192.168.9.28:8123/api/services/light/turn_on")
        self.assertEqual(sess.post.call_args[1]["json"]["entity_id"], SOFA_LIGHT_ID)
        self.assertEqual(ctrl.store.snapshot()["vision_status"]["arming_mode"], "home")
        self.assertEqual(ctrl.store.snapshot()["active_scene"], "scene.home_welcome")
        self.assertEqual(seen_events[-1]["source"], "touch")
        toast2 = ctrl.store.snapshot()["active_toast"]
        self.assertIsNotNone(toast2)
        self.assertIn("已打开沙发灯", toast2["message"])

    def test_vision_rule_trigger_executes_bound_sofa_light_rules(self) -> None:
        ctrl, sess = self._make_controller(entities=self._default_entities("off"))
        ctrl.set_arming_mode("away")

        wh_trig = RuleTrigger(
            rule_id="welcome_home",
            title="客厅迎宾联动",
            reason="人员回家",
            severity="info",
            require_vlm=False,
            vlm_prompt="",
            speech="欢迎回家",
            scene_id="scene.home_welcome",
        )
        with self.assertLogs("ha.tools", level="INFO") as log_cap:
            ctrl.vision._finalize_trigger(
                wh_trig,
                wh_trig.reason,
                wh_trig.speech,
                vlm_used=False,
                vlm_confirmed=False,
                degraded=False,
            )

        self.assertEqual(sess.post.call_count, 1)
        self.assertEqual(sess.post.call_args[0][0], "http://192.168.9.28:8123/api/services/light/turn_on")
        self.assertEqual(sess.post.call_args[1]["json"]["entity_id"], SOFA_LIGHT_ID)
        self.assertEqual(ctrl.store.snapshot()["vision_status"]["arming_mode"], "home")
        self.assertEqual(ctrl.store.snapshot()["active_scene"], "scene.home_welcome")
        self.assertTrue(any("source=vision:welcome_home" in ln for ln in log_cap.output))

        # Leave scene triggered from vision rule executes turn_off and sets away
        sess.post.reset_mock()
        leave_trig = RuleTrigger(
            rule_id="leave_debug",
            title="离家联动",
            reason="测试离家",
            severity="info",
            require_vlm=False,
            vlm_prompt="",
            speech="",
            scene_id="scene.leave_home",
        )
        with self.assertLogs("ha.tools", level="INFO") as log_cap2:
            ctrl.vision._finalize_trigger(
                leave_trig,
                leave_trig.reason,
                leave_trig.speech,
                vlm_used=False,
                vlm_confirmed=False,
                degraded=False,
            )

        light_calls = [
            c for c in sess.post.call_args_list
            if "/api/services/light/" in str(c.args[0])
        ]
        self.assertEqual(len(light_calls), 1)
        self.assertEqual(light_calls[0].args[0], "http://192.168.9.28:8123/api/services/light/turn_off")
        self.assertEqual(light_calls[0].kwargs["json"]["entity_id"], SOFA_LIGHT_ID)
        self.assertEqual(ctrl.store.snapshot()["vision_status"]["arming_mode"], "away")
        self.assertEqual(ctrl.store.snapshot()["active_scene"], "scene.leave_home")
        self.assertTrue(any("source=vision:leave_debug" in ln for ln in log_cap2.output))

    def test_unavailable_entity_skips_ha_post_and_surfaces_warning(self) -> None:
        ctrl, sess = self._make_controller(entities=self._default_entities("unavailable"))
        res = ctrl.trigger_scene("scene.leave_home", source="touch")

        self.assertTrue(res["ok"])
        self.assertTrue(res["partial"])
        self.assertFalse(res["actions_ok"])
        self.assertEqual(res["actions"][0]["status"], "unavailable")
        self.assertEqual(ctrl.store.snapshot()["vision_status"]["arming_mode"], "away")
        self.assertEqual(ctrl.store.snapshot()["active_scene"], "scene.leave_home")
        sess.post.assert_not_called()

        toast = ctrl.store.snapshot()["active_toast"]
        self.assertIsNotNone(toast)
        self.assertEqual(toast["severity"], "warning")
        self.assertIn("unavailable", toast["message"])

    def test_protected_and_high_risk_actions_are_blocked(self) -> None:
        cfg = deep_merge(self.cfg, {})
        for sc in cfg["scenes"]:
            if sc["id"] == "scene.leave_home":
                sc["actions"] = [
                    {
                        "enabled": True,
                        "name": "受保护灯",
                        "domain": "light",
                        "service": "turn_off",
                        "entity_id": "light.protected_debug_main",
                    }
                ]
            elif sc["id"] == "scene.home_welcome":
                sc["actions"] = [
                    {
                        "enabled": True,
                        "name": "门锁",
                        "domain": "lock",
                        "service": "unlock",
                        "entity_id": "lock.front_door_lock",
                    }
                ]
        ctrl, sess = self._make_controller(cfg=cfg, entities=[])

        r_prot = ctrl.trigger_scene("scene.leave_home", source="touch")
        self.assertTrue(r_prot["ok"])
        self.assertTrue(r_prot["partial"])
        self.assertEqual(r_prot["actions"][0]["error"], "protected_entity")
        self.assertEqual(r_prot["actions"][0]["status"], "protected")
        self.assertEqual(ctrl.store.snapshot()["active_toast"]["severity"], "warning")
        self.assertIn("保护清单", ctrl.store.snapshot()["active_toast"]["message"])

        r_hr = ctrl.trigger_scene("scene.home_welcome", source="touch")
        self.assertTrue(r_hr["ok"])
        self.assertTrue(r_hr["partial"])
        self.assertEqual(r_hr["actions"][0]["status"], "blocked_high_risk")
        self.assertEqual(r_hr["actions"][0]["error"], "high_risk_blocked")
        sess.post.assert_not_called()

    def test_keyword_auto_match_and_missing_target(self) -> None:
        cfg = deep_merge(self.cfg, {"rooms": [{"id": "living_room", "name": "客厅", "devices": []}]})
        for sc in cfg["scenes"]:
            if sc["id"] == "scene.home_welcome":
                sc["actions"] = [
                    {
                        "enabled": True,
                        "name": "沙发灯",
                        "domain": "light",
                        "service": "turn_on",
                        "entity_id": "",
                        "match_keywords": ["沙发灯", "sofa"],
                    }
                ]
            elif sc["id"] == "scene.leave_home":
                sc["actions"] = [
                    {
                        "enabled": True,
                        "name": "不存在的灯",
                        "domain": "light",
                        "service": "turn_off",
                        "entity_id": "",
                        "match_keywords": ["不存在关键词"],
                    }
                ]
        entities = [
            {
                "entity_id": "light.protected_debug_sofa",
                "state": "off",
                "attributes": {"friendly_name": "沙发  灯"},
            },
            {
                "entity_id": SOFA_LIGHT_ID,
                "state": "off",
                "attributes": {"friendly_name": "沙发  灯"},
            },
        ]
        ctrl, sess = self._make_controller(cfg=cfg, entities=entities)

        r_match = ctrl.trigger_scene("scene.home_welcome", source="touch")
        self.assertTrue(r_match["ok"])
        self.assertTrue(r_match["actions_ok"])
        self.assertEqual(r_match["actions"][0]["entity_id"], SOFA_LIGHT_ID)
        self.assertEqual(r_match["actions"][0]["match_source"], "ha_match")
        sess.post.assert_called_once()

        sess.post.reset_mock()
        r_miss = ctrl.trigger_scene("scene.leave_home", source="touch")
        self.assertTrue(r_miss["ok"])
        self.assertTrue(r_miss["partial"])
        self.assertEqual(r_miss["actions"][0]["status"], "unconfigured")
        sess.post.assert_not_called()

    def test_disabled_action_switches_mode_without_calling_ha(self) -> None:
        cfg = deep_merge(self.cfg, {})
        cfg["vision"]["rules"]["leave_audit"]["enabled"] = False
        for sc in cfg["scenes"]:
            if sc["id"] == "scene.leave_home":
                sc["actions"][0]["enabled"] = False
        ctrl, sess = self._make_controller(cfg=cfg, entities=self._default_entities("on"))

        res = ctrl.trigger_scene("scene.leave_home", source="touch")
        self.assertTrue(res["ok"])
        self.assertFalse(res["partial"])
        self.assertEqual(res["actions"], [])
        self.assertEqual(ctrl.store.snapshot()["vision_status"]["arming_mode"], "away")
        self.assertEqual(ctrl.store.snapshot()["active_scene"], "scene.leave_home")
        sess.post.assert_not_called()

    def test_scenes_screen_renders_active_mode_and_offline_subtitle(self) -> None:
        ctrl, _sess = self._make_controller(entities=self._default_entities("unavailable"))
        ctrl.store.set_active_tab(1)
        canvas = MockCanvas()
        hm = HitMap()

        def _render():
            canvas.ops.clear()
            hm.clear()
            render_app_frame(canvas, ctrl.store.snapshot(), ctrl.cfg, hm, assets=self.assets)
            texts = [op[3] for op in canvas.ops if op[0] == "str"]
            rects = [op for op in canvas.ops if op[0] == "rect"]
            return texts, rects

        texts_home, rects_home = _render()
        self.assertTrue(any("当前: 在家 (home)" in t for t in texts_home))
        self.assertIn("当前", texts_home)
        self.assertTrue(any("开沙发灯(离线)" in t for t in texts_home))
        self.assertTrue(any("关沙发灯(离线)" in t for t in texts_home))
        # Highlight border drawn around home card (14, 66, 300, 162) -> (16, 68, 296, 158)
        self.assertTrue(any(r[1:5] == (16, 68, 296, 158) for r in rects_home))

        ctrl.trigger_scene("scene.leave_home", source="touch")
        texts_away, rects_away = _render()
        self.assertTrue(any("当前: 离家 (away)" in t for t in texts_away))
        # Highlight border moves to leave card (326, 66, 300, 162) -> (328, 68, 296, 158)
        self.assertTrue(any(r[1:5] == (328, 68, 296, 158) for r in rects_away))

        for target in hm.targets:
            rx, ry, rw, rh = target.rect
            self.assertGreaterEqual(rx, 0)
            self.assertGreaterEqual(ry, 0)
            self.assertLessEqual(rx + rw, 640)
            self.assertLessEqual(ry + rh, 480)

    def test_web_admin_trigger_scene_and_config_diff_clean(self) -> None:
        root = Path(self.tmp.name)
        base_yaml = yaml.safe_load((APP_DIR / "config.yaml").read_text(encoding="utf-8"))
        (root / "config.yaml").write_text(yaml.safe_dump(base_yaml, allow_unicode=True), encoding="utf-8")
        (root / "config.local.yaml").write_text(
            yaml.safe_dump({"home_assistant": {"token": "web-tok"}}, allow_unicode=True),
            encoding="utf-8",
        )
        cfg = load_config(root, picoclaw_dir=None, modelbest_dir=None)
        validate_config(cfg)
        ctrl = PineaHomeController(cfg, base_dir=root)
        self.addCleanup(ctrl.close)
        sess = MagicMock()
        sess.post.return_value = _mock_response(200, [])
        ctrl.ha.session = sess
        ctrl.store.replace_entities(self._default_entities("on"))

        srv = WebAdminServer(
            ctrl,
            base_dir=root,
            host="127.0.0.1",
            port=0,
            picoclaw_dir=None,
            modelbest_dir=None,
        )
        port = srv.start()
        self.addCleanup(srv.stop)
        base = f"http://127.0.0.1:{port}"

        st_act, act_res = _http_call(
            f"{base}/api/actions",
            method="POST",
            body={"action": "trigger_scene", "scene_id": "scene.leave_home"},
        )
        self.assertEqual(st_act, 200)
        self.assertTrue(act_res["ok"])
        self.assertEqual(act_res["source"], "web")
        self.assertEqual(sess.post.call_args[0][0], "http://192.168.9.28:8123/api/services/light/turn_off")

        for bad_scene in ("", "leave_home", "light.sofa"):
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                _http_call(
                    f"{base}/api/actions",
                    method="POST",
                    body={"action": "trigger_scene", "scene_id": bad_scene},
                )
            self.assertEqual(ctx.exception.code, 400)
            ctx.exception.close()

        st_stat, stat_res = _http_call(f"{base}/api/status")
        self.assertEqual(st_stat, 200)
        self.assertEqual(stat_res["device"]["active_scene"], "scene.leave_home")

        # Saving an unrelated change must not write `scenes` into config.local.yaml
        _, cfg_res = _http_call(f"{base}/api/config")
        edited = cfg_res["config"]
        edited["device"]["standby_timeout_s"] = 90
        save_local_config(root, edited, picoclaw_dir=None, modelbest_dir=None)
        saved_local = yaml.safe_load((root / "config.local.yaml").read_text(encoding="utf-8"))
        self.assertNotIn("scenes", saved_local)

    def test_leave_home_does_not_clobber_leave_audit_warning_toast(self) -> None:
        cfg = deep_merge(
            self.cfg,
            {
                "vision": {
                    "rules": {
                        "leave_audit": {
                            "enabled": True,
                            "check_entities": [SOFA_LIGHT_ID, "light.living_room_main"],
                        }
                    }
                }
            },
        )
        entities = self._default_entities("on") + [
            {
                "entity_id": "light.living_room_main",
                "state": "on",
                "attributes": {"friendly_name": "客厅主灯"},
            },
        ]
        ctrl, _sess = self._make_controller(cfg=cfg, entities=entities)
        res = ctrl.trigger_scene("scene.leave_home", source="touch")
        self.assertTrue(res["ok"])
        toast = ctrl.store.snapshot()["active_toast"]
        self.assertIsNotNone(toast)
        self.assertEqual(toast["severity"], "warning")
        self.assertIn("离家防呆提醒", toast["title"])
        self.assertIn("客厅主灯", toast["message"])
        self.assertNotIn("沙发", toast["message"])

    def test_voice_scene_entry_pushes_toast_and_returns_warnings(self) -> None:
        ctrl, sess = self._make_controller(entities=self._default_entities("unavailable"))
        res_warn = ctrl.agent.handle_text("回家")
        self.assertTrue(res_warn.handled)
        self.assertEqual(res_warn.mode, "rule")
        self.assertIn("当前离线", res_warn.reply)
        self.assertIn("unavailable", res_warn.reply)
        sess.post.assert_not_called()
        toast = ctrl.store.snapshot()["active_toast"]
        self.assertIsNotNone(toast)
        self.assertEqual(toast["severity"], "warning")
        self.assertIn("场景", toast["title"])
        self.assertEqual(toast["source"], "scene:voice")

        # Success path still triggers HA and pushes an info toast.
        ctrl.store.replace_entities(self._default_entities("on"))
        res_ok = ctrl.agent.handle_text("离家")
        self.assertTrue(res_ok.handled)
        self.assertEqual(res_ok.reply, "已为您切换到离家模式")
        light_calls = [
            c for c in sess.post.call_args_list
            if "/api/services/light/" in str(c.args[0])
        ]
        self.assertEqual(len(light_calls), 1)
        self.assertEqual(light_calls[0].args[0], "http://192.168.9.28:8123/api/services/light/turn_off")
        self.assertEqual(light_calls[0].kwargs["json"]["entity_id"], SOFA_LIGHT_ID)
        toast_ok = ctrl.store.snapshot()["active_toast"]
        self.assertIsNotNone(toast_ok)
        self.assertEqual(toast_ok["severity"], "info")
        self.assertEqual(toast_ok["source"], "scene:voice")

    def test_unknown_entity_skips_ha_post_and_ui_marks_offline(self) -> None:
        ctrl, sess = self._make_controller(entities=self._default_entities("unknown"))
        res = ctrl.trigger_scene("scene.leave_home", source="touch")

        self.assertTrue(res["ok"])
        self.assertTrue(res["partial"])
        self.assertFalse(res["actions_ok"])
        self.assertEqual(res["actions"][0]["status"], "unavailable")
        self.assertEqual(res["actions"][0]["error"], "entity_unavailable")
        self.assertIn("unknown", res["actions"][0]["message"])
        sess.post.assert_not_called()
        toast = ctrl.store.snapshot()["active_toast"]
        self.assertIsNotNone(toast)
        self.assertEqual(toast["severity"], "warning")
        self.assertIn("unknown", toast["message"])

        ctrl.store.set_active_tab(1)
        canvas = MockCanvas()
        hm = HitMap()
        render_app_frame(canvas, ctrl.store.snapshot(), ctrl.cfg, hm, assets=self.assets)
        texts = [op[3] for op in canvas.ops if op[0] == "str"]
        self.assertTrue(any("开沙发灯(离线)" in t for t in texts))
        self.assertTrue(any("关沙发灯(离线)" in t for t in texts))

    def test_ha_http_500_and_exception_degrade_to_warning(self) -> None:
        cfg = deep_merge(self.cfg, {"vision": {"rules": {"leave_audit": {"enabled": False}}}})
        ctrl, sess = self._make_controller(cfg=cfg, entities=self._default_entities("on"))
        bad_resp = MagicMock()
        bad_resp.status_code = 500
        bad_resp.text = "error"
        bad_resp.raise_for_status.side_effect = requests.HTTPError("500 Server Error")
        sess.post.return_value = bad_resp
        with patch("ha.client.pytime.sleep"):
            res_500 = ctrl.trigger_scene("scene.leave_home", source="touch")
        self.assertTrue(res_500["ok"])
        self.assertTrue(res_500["partial"])
        self.assertEqual(res_500["actions"][0]["status"], "error")
        self.assertEqual(sess.post.call_count, 2)
        toast = ctrl.store.snapshot()["active_toast"]
        self.assertIsNotNone(toast)
        self.assertEqual(toast["severity"], "warning")
        self.assertIn("500 Server Error", toast["message"])

        ctrl2, sess2 = self._make_controller(entities=self._default_entities("off"))
        sess2.post.side_effect = requests.ConnectionError("ha down")
        with patch("ha.client.pytime.sleep"):
            res_exc = ctrl2.trigger_scene("scene.home_welcome", source="touch")
        self.assertTrue(res_exc["ok"])
        self.assertTrue(res_exc["partial"])
        self.assertEqual(res_exc["actions"][0]["status"], "error")
        self.assertIn("ha down", res_exc["actions"][0]["message"])
        toast2 = ctrl2.store.snapshot()["active_toast"]
        self.assertIsNotNone(toast2)
        self.assertEqual(toast2["severity"], "warning")
        self.assertIn("ha down", toast2["message"])

    def test_validate_config_rejects_invalid_scene_config(self) -> None:
        base = deep_merge(self.cfg, {})
        bad_cases = [
            ({"scenes": {}}, "scenes must be a list"),
            ({"scenes": [{"name": "缺少ID"}]}, "non-empty id"),
            ({"scenes": [{"id": "scene.x", "actions": {}}]}, "actions must be a list"),
            ({"scenes": [{"id": "scene.x", "actions": ["bad"]}]}, "must be a mapping"),
            ({"scenes": [{"id": "scene.x", "actions": [{"domain": "light", "entity_id": "light.x"}]}]}, "service is required"),
            ({"scenes": [{"id": "scene.x", "actions": [{"service": "turn_on", "entity_id": "sofa"}]}]}, "requires domain"),
            (
                {
                    "scenes": [
                        {
                            "id": "scene.x",
                            "actions": [
                                {
                                    "domain": "light",
                                    "service": "turn_on",
                                    "entity_id": "light.x",
                                    "match_keywords": "sofa",
                                }
                            ],
                        }
                    ]
                },
                "match_keywords must be a list",
            ),
            (
                {
                    "scenes": [
                        {
                            "id": "scene.x",
                            "actions": [
                                {
                                    "domain": "light",
                                    "service": "turn_on",
                                    "entity_id": "light.x",
                                    "data": [],
                                }
                            ],
                        }
                    ]
                },
                "data must be a mapping",
            ),
        ]
        for patch_cfg, pattern in bad_cases:
            with self.subTest(pattern=pattern):
                cfg = deep_merge(base, patch_cfg)
                with self.assertRaisesRegex(ValueError, pattern):
                    validate_config(cfg)

    def test_vision_partial_scene_preserves_leave_audit_toast(self) -> None:
        cfg = deep_merge(
            self.cfg,
            {
                "vision": {
                    "rules": {
                        "leave_audit": {
                            "enabled": True,
                            "check_entities": ["light.living_room_main"],
                        }
                    }
                }
            },
        )
        entities = [
            {
                "entity_id": SOFA_LIGHT_ID,
                "state": "unavailable",
                "attributes": {"friendly_name": "沙发  灯"},
            },
            {
                "entity_id": "light.living_room_main",
                "state": "on",
                "attributes": {"friendly_name": "客厅主灯"},
            },
        ]
        ctrl, sess = self._make_controller(cfg=cfg, entities=entities)
        leave_trig = RuleTrigger(
            rule_id="leave_debug",
            title="离家联动",
            reason="测试离家",
            severity="info",
            require_vlm=False,
            vlm_prompt="",
            speech="",
            scene_id="scene.leave_home",
        )
        ctrl.vision._finalize_trigger(
            leave_trig,
            leave_trig.reason,
            leave_trig.speech,
            vlm_used=False,
            vlm_confirmed=False,
            degraded=False,
        )
        self.assertFalse(
            any("/api/services/light/" in str(call.args[0]) for call in sess.post.call_args_list)
        )
        toast = ctrl.store.snapshot()["active_toast"]
        self.assertIsNotNone(toast)
        self.assertEqual(toast["severity"], "warning")
        self.assertIn("离家防呆提醒", toast["title"])

    def test_vision_quiet_hours_skips_auto_light_but_manual_still_runs(self) -> None:
        ctrl, sess = self._make_controller(entities=self._default_entities("off"))
        ctrl.set_arming_mode("away")
        wh_trig = RuleTrigger(
            rule_id="welcome_home",
            title="客厅迎宾联动",
            reason="深夜回家",
            severity="info",
            require_vlm=False,
            vlm_prompt="",
            speech="欢迎回家",
            scene_id="scene.home_welcome",
        )
        with patch("ha.tools.is_quiet_now", return_value=True):
            with self.assertLogs("ha.tools", level="INFO") as log_cap:
                ctrl.vision._finalize_trigger(
                    wh_trig,
                    wh_trig.reason,
                    wh_trig.speech,
                    vlm_used=False,
                    vlm_confirmed=False,
                    degraded=False,
                )
            sess.post.assert_not_called()
            snap = ctrl.store.snapshot()
            self.assertEqual(snap["vision_status"]["arming_mode"], "home")
            self.assertEqual(snap["active_scene"], "scene.home_welcome")
            self.assertTrue(
                any(
                    "[scene]" in ln
                    and "source=vision:welcome_home" in ln
                    and "quiet_vision=true" in ln
                    and "arming_mode=" in ln
                    for ln in log_cap.output
                )
            )
            self.assertTrue(any("静音时段" in ln for ln in log_cap.output))

            for src in ("touch", "web", "voice"):
                res = ctrl.trigger_scene("scene.home_welcome", source=src)
                self.assertTrue(res["ok"])
                self.assertFalse(res["partial"])
        self.assertEqual(sess.post.call_count, 3)
        self.assertEqual(sess.post.call_args[0][0], "http://192.168.9.28:8123/api/services/light/turn_on")

    def test_scene_action_ignores_area_device_data_and_vision_privacy_skip(self) -> None:
        cfg = deep_merge(self.cfg, {})
        for sc in cfg["scenes"]:
            if sc["id"] == "scene.home_welcome":
                sc["actions"][0]["data"] = {
                    "area_id": "living_room",
                    "device_id": "device-1",
                    "entity_id": "light.other",
                    "brightness_pct": 80,
                }
        ctrl, sess = self._make_controller(cfg=cfg, entities=self._default_entities("off"))
        res = ctrl.trigger_scene("scene.home_welcome", source="touch")
        self.assertTrue(res["ok"])
        payload = sess.post.call_args[1]["json"]
        self.assertEqual(payload["entity_id"], SOFA_LIGHT_ID)
        self.assertNotIn("area_id", payload)
        self.assertNotIn("device_id", payload)
        self.assertEqual(payload["brightness_pct"], 80)

        ctrl2, sess2 = self._make_controller(cfg=cfg, entities=self._default_entities("off"))
        ctrl2.store.set_active_scene("scene.leave_home")
        ctrl2.tools.execute("device_set_privacy_mode", {"enabled": True})
        wh_trig = RuleTrigger(
            rule_id="welcome_home",
            title="客厅迎宾联动",
            reason="人员回家",
            severity="info",
            require_vlm=False,
            vlm_prompt="",
            speech="欢迎回家",
            scene_id="scene.home_welcome",
        )
        ctrl2.vision._finalize_trigger(
            wh_trig,
            wh_trig.reason,
            wh_trig.speech,
            vlm_used=False,
            vlm_confirmed=False,
            degraded=False,
        )
        self.assertFalse(
            any("/api/services/light/" in str(call.args[0]) for call in sess2.post.call_args_list)
        )
        self.assertEqual(ctrl2.store.snapshot()["active_scene"], "scene.leave_home")

    def test_auto_leave_turns_off_light_in_quiet_hours_and_skips_empty_room_tts(self) -> None:
        cfg = deep_merge(
            self.cfg,
            {
                "vision": {
                    "rules": {
                        "leave_audit": {
                            "enabled": True,
                            "check_entities": [SOFA_LIGHT_ID, "light.living_room_main"],
                        }
                    }
                }
            },
        )
        entities = self._default_entities("on") + [
            {
                "entity_id": "light.living_room_main",
                "state": "on",
                "attributes": {"friendly_name": "客厅主灯"},
            },
        ]
        ctrl, sess = self._make_controller(cfg=cfg, entities=entities)
        tts_spy = MagicMock(return_value={"ok": True})
        ctrl.dispatcher.tts = tts_spy

        auto_trig = RuleTrigger(
            rule_id="auto_leave",
            title="自动离家模式",
            reason="客厅连续 300 秒未检测到人员，自动切换离家模式",
            severity="info",
            require_vlm=False,
            vlm_prompt="",
            speech="",
            scene_id="scene.leave_home",
        )
        with patch("ha.tools.is_quiet_now", return_value=True):
            ctrl.vision._finalize_trigger(
                auto_trig,
                auto_trig.reason,
                auto_trig.speech,
                vlm_used=False,
                vlm_confirmed=False,
                degraded=False,
            )

        light_calls = [
            c for c in sess.post.call_args_list
            if "/api/services/light/" in str(c.args[0])
        ]
        self.assertEqual(len(light_calls), 1)
        self.assertEqual(light_calls[0].args[0], "http://192.168.9.28:8123/api/services/light/turn_off")
        self.assertEqual(light_calls[0].kwargs["json"]["entity_id"], SOFA_LIGHT_ID)
        self.assertEqual(ctrl.store.arming_mode, "away")
        tts_spy.speak.assert_not_called()
        events = ctrl.event_store.list_events(limit=10)
        rule_ids = {e["rule_id"] for e in events}
        self.assertIn("auto_leave", rule_ids)
        self.assertIn("leave_audit", rule_ids)

    def test_auto_leave_warning_and_non_away_welcome_do_not_switch_scene(self) -> None:
        ctrl, sess = self._make_controller(entities=self._default_entities("off"))
        ctrl.store.set_screen_awake(False)
        tts_spy = MagicMock(return_value={"ok": True})
        ctrl.dispatcher.tts = tts_spy

        warn_trig = RuleTrigger(
            rule_id="auto_leave_warning",
            title="即将自动离家",
            reason="客厅持续无人，约 60 秒后将自动切换离家模式并关灯",
            severity="info",
            require_vlm=False,
            vlm_prompt="",
            speech="客厅无人，即将进入离家守护模式",
            scene_id=None,
            prompt_id="auto_leave_warning",
        )
        ctrl.vision._finalize_trigger(
            warn_trig, warn_trig.reason, warn_trig.speech,
            vlm_used=False, vlm_confirmed=False, degraded=False,
        )
        sess.post.assert_not_called()
        self.assertTrue(ctrl.vision.wait_tts_idle(timeout=2.0))
        tts_spy.speak.assert_called_once_with(
            "客厅无人，即将进入离家守护模式",
            priority="normal",
            prompt_id="auto_leave_warning",
        )
        self.assertEqual(ctrl.store.arming_mode, "home")
        self.assertFalse(ctrl.store.snapshot()["screen_awake"])

        wh_no_light = RuleTrigger(
            rule_id="welcome_home",
            title="客厅迎宾联动",
            reason="短时离场后检测到家庭成员回到客厅",
            severity="info",
            require_vlm=False,
            vlm_prompt="",
            speech="欢迎回来",
            scene_id="scene.home_welcome",
            meta={"from_away": False, "turn_on_light": False},
        )
        ctrl.vision._finalize_trigger(
            wh_no_light, wh_no_light.reason, wh_no_light.speech,
            vlm_used=False, vlm_confirmed=False, degraded=False,
        )
        sess.post.assert_not_called()
        self.assertTrue(ctrl.store.snapshot()["screen_awake"])

    def test_arming_mode_persists_across_restart_and_activity_rules(self) -> None:
        with tempfile.TemporaryDirectory() as persist_tmp:
            root = Path(persist_tmp)
            cfg = deep_merge(
                self.cfg,
                {"vision": {"storage": {"db_path": "data/events.db"}}},
            )
            ctrl1 = PineaHomeController(cfg, base_dir=root)
            mock_sess1 = MagicMock()
            mock_sess1.post.return_value = _mock_response(200, [])
            ctrl1.ha.session = mock_sess1
            try:
                ctrl1.set_arming_mode("away", source="manual")
                self.assertEqual(ctrl1.store.arming_mode, "away")
            finally:
                ctrl1.close()

            data_files = sorted(p.name for p in (root / "data").iterdir())
            self.assertTrue(all(name.startswith("events.db") for name in data_files))

            ctrl2 = PineaHomeController(cfg, base_dir=root)
            mock_sess2 = MagicMock()
            mock_sess2.post.return_value = _mock_response(200, [])
            ctrl2.ha.session = mock_sess2
            try:
                self.assertEqual(ctrl2.store.arming_mode, "away")
                self.assertEqual(ctrl2.store.snapshot()["active_scene"], "scene.leave_home")
                # Cold start in home mode seeds _no_person_since to boot time so it won't auto-leave immediately.
                ctrl2.set_arming_mode("home", source="manual")
                ctrl2.rules._no_person_since = 100.0
                ctrl2.handle_action("switch_tab", 1)
                self.assertGreater(ctrl2.rules._no_person_since, 100.0)
                with patch("main.threading.Thread"):
                    ctrl2.start_voice_session()
                ts_after_voice = ctrl2.rules._no_person_since
                self.assertIsNotNone(ts_after_voice)
                # vision:auto_leave must not call record_activity()
                with patch.object(ctrl2.rules, "record_activity") as act_spy:
                    ctrl2.trigger_scene("scene.leave_home", source="vision:auto_leave")
                    act_spy.assert_not_called()
            finally:
                ctrl2.close()

    def test_failed_turn_off_is_not_excluded_from_leave_audit(self) -> None:
        cfg = deep_merge(
            self.cfg,
            {
                "vision": {
                    "rules": {
                        "leave_audit": {
                            "enabled": True,
                            "check_entities": [SOFA_LIGHT_ID],
                        }
                    }
                }
            },
        )
        ctrl, sess = self._make_controller(cfg=cfg, entities=self._default_entities("on"))
        bad_resp = MagicMock()
        bad_resp.status_code = 500
        bad_resp.text = "error"
        bad_resp.raise_for_status.side_effect = requests.HTTPError("500 Server Error")
        sess.post.return_value = bad_resp
        with patch("ha.client.pytime.sleep"):
            res = ctrl.trigger_scene("scene.leave_home", source="vision:auto_leave")
        self.assertTrue(res["partial"])
        self.assertFalse(res["actions"][0]["ok"])
        events = ctrl.event_store.list_events(limit=10)
        self.assertTrue(any(e["rule_id"] == "leave_audit" for e in events))
        toast = ctrl.store.snapshot()["active_toast"]
        self.assertIsNotNone(toast)
        self.assertIn("离家防呆提醒", toast["title"])

        # Succeeding turn_off excludes SOFA_LIGHT_ID from leave_audit.
        ctrl2, sess2 = self._make_controller(cfg=cfg, entities=self._default_entities("on"))
        sess2.post.return_value = _mock_response(200, [])
        ctrl2.trigger_scene("scene.leave_home", source="vision:auto_leave")
        events2 = ctrl2.event_store.list_events(limit=10)
        self.assertFalse(any(e["rule_id"] == "leave_audit" for e in events2))

    def test_restore_arming_state_uses_quiet_hours_and_ui_actions_record_activity(self) -> None:
        with patch("main.is_quiet_now", return_value=True):
            ctrl = PineaHomeController(deep_merge(self.cfg, {}), base_dir=Path(self.tmp.name))
            self.addCleanup(ctrl.close)
        self.assertEqual(
            ctrl.store.snapshot()["vision_status"]["auto_leave_paused_reason"],
            "quiet_hours",
        )

        with patch.object(ctrl.rules, "record_activity") as act_spy:
            ctrl.handle_action("dismiss_toast", None)
            ctrl.handle_action("close_voice", None)
            with patch.object(ctrl.tools, "confirm_pending"):
                ctrl.handle_action("resolve_confirm", {"confirm_id": "c1", "approved": True})
            self.assertEqual(act_spy.call_count, 3)


if __name__ == "__main__":
    unittest.main()
