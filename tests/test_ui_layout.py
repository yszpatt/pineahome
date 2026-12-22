"""Tests for Warm Nordic Ceramic UI rendering, HitMap bounds, and assets."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import APP_DIR, load_config
from core.state_store import StateStore
from main import PineaHomeController, render_app_frame
from ui.screens.home import _render_hero_card, _row_value_label
from ui.theme import AssetCache, FONT_SIZES, HitMap, friendly_state_label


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
        self.ops.append(("rect", x, y, w, h))

    def draw_image(self, x: int, y: int, sprite) -> None:
        self.ops.append(("img", x, y))

    def draw_string(self, x: int, y: int, text: str, color, scale: float = 1.0, font: str = "cn_26") -> None:
        self.ops.append(("str", x, y, text))


class UILayoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False)
        self.store = StateStore(self.cfg)
        self.store.set_ha_connection(True, "ws", "")
        self.store.replace_entities(
            [
                {"entity_id": "light.living_room_main", "state": "on", "attributes": {"brightness": 153}},
                {"entity_id": "light.living_room_ambient", "state": "off", "attributes": {}},
                {"entity_id": "climate.living_room_ac", "state": "cool", "attributes": {"temperature": 24}},
                {"entity_id": "cover.living_room_curtain", "state": "closed", "attributes": {}},
                {"entity_id": "lock.front_door_lock", "state": "locked", "attributes": {}},
            ]
        )
        self.assets = AssetCache(loader=lambda p: p.name)

    def _assert_hitmap_in_bounds(self, hm: HitMap) -> None:
        self.assertGreater(len(hm.targets), 0)
        for t in hm.targets:
            rx, ry, rw, rh = t.rect
            self.assertGreater(rw, 0, f"Zero width target: {t}")
            self.assertGreater(rh, 0, f"Zero height target: {t}")
            self.assertGreaterEqual(rx, 0, f"Negative x: {t}")
            self.assertGreaterEqual(ry, 0, f"Negative y: {t}")
            self.assertLessEqual(rx + rw, 640, f"Overflow right edge: {t}")
            self.assertLessEqual(ry + rh, 480, f"Overflow bottom edge: {t}")

    def test_font_scale_minimum_19px(self) -> None:
        for name, px in FONT_SIZES.items():
            self.assertGreaterEqual(px, 19, f"Font {name} too small for 2.4\" screen: {px}px")

    def test_all_tabs_standby_and_overlays_render_within_bounds(self) -> None:
        canvas = MockCanvas()
        hm = HitMap()

        # Standby
        self.store.set_screen_awake(False)
        render_app_frame(canvas, self.store.snapshot(), self.cfg, hm, assets=self.assets)
        self._assert_hitmap_in_bounds(hm)
        self.assertEqual([t.action for t in hm.targets], ["wake"])

        # Tab 0: P0/P1 Asymmetric Switchboard (room switcher pill, hero + dim chip, right rows)
        self.store.set_screen_awake(True)
        self.store.set_active_tab(0)
        render_app_frame(canvas, self.store.snapshot(), self.cfg, hm, assets=self.assets)
        self._assert_hitmap_in_bounds(hm)
        tab0_actions = {t.action for t in hm.targets}
        for req in ("cycle_room", "toggle_entity", "open_device_sheet", "switch_tab", "toggle_privacy", "start_voice"):
            self.assertIn(req, tab0_actions)

        # Hero body tap toggles light; subtle bottom-right chip opens device sheet
        hero_hit = hm.hit_test((48, 120))
        self.assertIsNotNone(hero_hit)
        self.assertEqual(hero_hit.action, "toggle_entity")
        chip_hit = hm.hit_test((210, 265))
        self.assertIsNotNone(chip_hit)
        self.assertEqual(chip_hit.action, "open_device_sheet")
        self.assertEqual(chip_hit.payload, "light.living_room_main")

        # Ambient room card renders quiet time/temp without redundant room pill bar
        self.assertNotIn("select_room", tab0_actions)

        # Tab 1: Scenes
        self.store.set_active_tab(1)
        render_app_frame(canvas, self.store.snapshot(), self.cfg, hm, assets=self.assets)
        self._assert_hitmap_in_bounds(hm)
        self.assertIn("trigger_scene", {t.action for t in hm.targets})

        # Tab 2: Spatial Guard (with privacy shield)
        self.store.set_privacy_mode(True)
        self.store.set_active_tab(2)
        render_app_frame(canvas, self.store.snapshot(), self.cfg, hm, assets=self.assets)
        self._assert_hitmap_in_bounds(hm)
        tab2_actions = {t.action for t in hm.targets}
        self.assertIn("toggle_rule", tab2_actions)
        self.assertIn("toggle_privacy", tab2_actions)
        self.assertIn("manual_vlm_review", tab2_actions)

        # Tab 3: Settings
        self.store.set_active_tab(3)
        render_app_frame(canvas, self.store.snapshot(), self.cfg, hm, assets=self.assets)
        self._assert_hitmap_in_bounds(hm)
        tab3_actions = {t.action for t in hm.targets}
        self.assertIn("set_fill_light", tab3_actions)
        self.assertIn("enter_standby", tab3_actions)
        self.assertIn("refresh_ha", tab3_actions)
        self.assertIn("exit_app", tab3_actions)

        # P2 Focused Single-Device Sheets (climate, light, cover, lock)
        self.store.set_active_tab(0)
        expected_payloads = {
            "climate.living_room_ac": ("climate_temp", lambda p: p.get("entity_id") == "climate.living_room_ac" and p.get("temperature") in (23, 25)),
            "light.living_room_main": ("light_brightness", lambda p: p.get("entity_id") == "light.living_room_main" and p.get("pct") in (25, 60, 100)),
            "cover.living_room_curtain": ("cover_action", lambda p: p.get("entity_id") == "cover.living_room_curtain" and p.get("action") in ("open", "stop", "close")),
            "lock.front_door_lock": ("lock_action", lambda p: p.get("entity_id") == "lock.front_door_lock" and p.get("service") in ("lock", "unlock")),
        }
        for eid, (expected_action, payload_ok) in expected_payloads.items():
            self.store.set_active_device_sheet(eid)
            render_app_frame(canvas, self.store.snapshot(), self.cfg, hm, assets=self.assets)
            self._assert_hitmap_in_bounds(hm)
            sheet_targets = [t for t in hm.targets if t.action == expected_action]
            self.assertGreater(len(sheet_targets), 0, f"Missing {expected_action} for {eid}")
            for t in sheet_targets:
                self.assertTrue(payload_ok(t.payload), f"Bad payload for {expected_action}: {t.payload}")
            self.assertIn("close_device_sheet", {t.action for t in hm.targets})
            scrim_hit = hm.hit_test((10, 200))
            self.assertIsNotNone(scrim_hit)
            self.assertEqual(scrim_hit.action, "close_device_sheet")
            # Blank interior of modal must shield underlying Home tiles with noop
            shield_hit = hm.hit_test((200, 120))
            self.assertIsNotNone(shield_hit)
            self.assertEqual(shield_hit.action, "noop")
        self.store.set_active_device_sheet(None)

        # Overlays (toast, voice, confirm)
        self.store.set_active_tab(0)
        self.store.push_alert("提醒", "宠物跳上沙发")
        self.store.update_voice(open=True, phase="speaking", transcript="开灯", reply="已开灯")
        self.store.set_pending_confirm({"confirm_id": "c1", "title": "确认", "message": "确认解锁？"})
        render_app_frame(canvas, self.store.snapshot(), self.cfg, hm, assets=self.assets)
        self._assert_hitmap_in_bounds(hm)
        overlay_actions = {t.action for t in hm.targets}
        self.assertIn("dismiss_toast", overlay_actions)
        self.assertIn("close_voice", overlay_actions)
        self.assertIn("resolve_confirm", overlay_actions)

    def test_controller_room_cycle_and_sheet_lifecycle(self) -> None:
        ctrl = PineaHomeController(self.cfg)
        self.assertEqual(ctrl.store.snapshot()["selected_room"], "living_room")

        ctrl.handle_action("cycle_room", None)
        self.assertEqual(ctrl.store.snapshot()["selected_room"], "entryway")
        ctrl.handle_action("cycle_room", None)
        self.assertEqual(ctrl.store.snapshot()["selected_room"], "bedroom")
        ctrl.handle_action("cycle_room", None)
        self.assertEqual(ctrl.store.snapshot()["selected_room"], "living_room")

        ctrl.handle_action("open_device_sheet", "climate.living_room_ac")
        self.assertEqual(ctrl.store.snapshot()["active_device_sheet"], "climate.living_room_ac")
        ctrl.handle_action("close_device_sheet", None)
        self.assertIsNone(ctrl.store.snapshot()["active_device_sheet"])

        # Switching tabs or entering standby automatically dismisses any open device sheet
        ctrl.handle_action("open_device_sheet", "light.living_room_main")
        ctrl.handle_action("switch_tab", 1)
        self.assertIsNone(ctrl.store.snapshot()["active_device_sheet"])

        ctrl.handle_action("open_device_sheet", "light.living_room_main")
        ctrl.handle_action("enter_standby", None)
        self.assertIsNone(ctrl.store.snapshot()["active_device_sheet"])

        # noop hits must be safely ignored without error
        ctrl.handle_action("noop", None)

    def test_warm_ceramic_assets_exist(self) -> None:
        count = self.assets.preload_all()
        self.assertGreaterEqual(count, 85)
        for key in (
            "bg_ceramic",
            "bg_standby",
            "header_room_pill",
            "ic_chevron_down",
            "hero_sw_off",
            "hero_sw_amber",
            "hero_sw_blue",
            "hero_sw_teal",
            "hero_ambient",
            "chip_hero_dim",
            "chip_hero_dim_off",
            "row_sw_off",
            "row_sw_amber",
            "row_sw_blue",
            "row_sw_teal",
            "modal_device",
            "sheet_sq_btn",
            "sheet_tile_off",
            "sheet_tile_amber",
            "sheet_tile_teal",
            "sheet_bar_btn_off",
            "sheet_bar_btn_ink",
            "ic_hero_bulb_on",
            "ic_minus_lg",
            "ic_plus_lg",
            "ic_close_ink",
            "scene_home",
            "scene_leave",
            "scene_movie",
            "scene_sleep",
            "nav_bar_quiet",
            "nav_tab_quiet_on",
            "modal_scrim",
            "modal_voice",
            "voice_box",
            "standby_pill",
        ):
            self.assertIsNotNone(self.assets.get(key), f"Missing Warm Ceramic asset: {key}.png")

    def test_real_ha_edge_cases_labels_and_onoff_hero(self) -> None:
        self.assertEqual(friendly_state_label("binary_sensor", "off", {"device_class": "door"}), "已闭合")
        self.assertEqual(friendly_state_label("binary_sensor", "on", {"device_class": "door"}), "已打开")
        self.assertEqual(friendly_state_label("binary_sensor", "on", {}), "检测到移动")
        self.assertEqual(friendly_state_label("binary_sensor", "off", {}), "静默")

        self.assertEqual(_row_value_label("light", "unavailable", {}), "未连接")
        self.assertEqual(_row_value_label("switch", "unknown", {}), "未连接")

        canvas = MockCanvas()
        hm = HitMap()
        onoff_dev = {"entity_id": "light.gw", "name": "网关灯", "type": "light"}
        _render_hero_card(
            canvas,
            onoff_dev,
            {"light.gw": {"state": "off", "attributes": {"supported_color_modes": ["onoff"]}}},
            hm,
            self.assets,
        )
        self.assertNotIn("open_device_sheet", {t.action for t in hm.targets})
        self.assertIn("toggle_entity", {t.action for t in hm.targets})

        hm2 = HitMap()
        dim_dev = {"entity_id": "light.sofa", "name": "沙发灯", "type": "light"}
        _render_hero_card(
            canvas,
            dim_dev,
            {"light.sofa": {"state": "on", "attributes": {"supported_color_modes": ["color_temp"], "brightness": 64}}},
            hm2,
            self.assets,
        )
        self.assertIn("open_device_sheet", {t.action for t in hm2.targets})

        self.assertEqual(friendly_state_label("sensor", "13", {"unit_of_measurement": "W"}), "13 W")
        self.assertEqual(friendly_state_label("sensor", "1.28", {"unit_of_measurement": "W"}), "1.3 W")

        # Read-only sensor rows must stay matte white and produce zero touch targets
        sensor_cfg = {
            "rooms": [
                {
                    "id": "living_room",
                    "name": "客厅",
                    "devices": [
                        {"entity_id": "light.sofa", "name": "沙发灯", "type": "light"},
                        {"entity_id": "sensor.u300_w", "name": "U300功耗", "type": "sensor"},
                    ],
                }
            ]
        }
        hm_s = HitMap()
        self.store.replace_entities([
            {"entity_id": "light.sofa", "state": "off", "attributes": {}},
            {"entity_id": "sensor.u300_w", "state": "13", "attributes": {"unit_of_measurement": "W"}},
        ])
        render_app_frame(canvas, self.store.snapshot(), sensor_cfg, hm_s, assets=self.assets)
        self.assertIsNone(hm_s.hit_test((450, 118)))

    def test_vision_rule_toggle_render_sync_and_arming_badge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = PineaHomeController(self.cfg, base_dir=Path(tmp))
            self.addCleanup(ctrl.close)
            ctrl.store.set_active_tab(2)
            ctrl.store.set_privacy_mode(False)
            canvas = MockCanvas()
            hm = HitMap()

            def rendered_texts() -> list[str]:
                canvas.ops.clear()
                hm.clear()
                render_app_frame(canvas, ctrl.store.snapshot(), ctrl.cfg, hm, assets=self.assets)
                return [op[3] for op in canvas.ops if op[0] == "str"]

            texts = rendered_texts()
            self.assertTrue(any("4/5 启用" in t for t in texts))
            self.assertTrue(any("home" in t for t in texts))
            self.assertTrue(any("跌倒守护" in t for t in texts))
            rule_targets = [t for t in hm.targets if t.action == "toggle_rule"]
            self.assertEqual(len(rule_targets), 5)
            self.assertIn("fall_guard", {t.payload for t in rule_targets})
            self._assert_hitmap_in_bounds(hm)
            # All 5 rule hit rows must not overlap vertically.
            sorted_rows = sorted(rule_targets, key=lambda t: t.rect[1])
            for prev, nxt in zip(sorted_rows, sorted_rows[1:]):
                self.assertLessEqual(prev.rect[1] + prev.rect[3], nxt.rect[1])

            # Toggling the 5th rule (fall_guard) works and updates rendered count to 5/5.
            ctrl.handle_action("toggle_rule", "fall_guard")
            self.assertTrue(ctrl.store.snapshot()["vision_status"]["rules"]["fall_guard"])
            self.assertTrue(any("5/5 启用" in t for t in rendered_texts()))
            ctrl.handle_action("toggle_rule", "fall_guard")

            # Toggling a rule updates snapshot vision_status rules and re-renders synced state.
            ctrl.handle_action("toggle_rule", "welcome_home")
            self.assertFalse(ctrl.store.snapshot()["vision_status"]["rules"]["welcome_home"])
            texts2 = rendered_texts()
            self.assertTrue(any("3/5 启用" in t for t in texts2))
            self.assertFalse(any("4/5 启用" in t for t in texts2))

            ctrl.handle_action("toggle_rule", "welcome_home")
            texts3 = rendered_texts()
            self.assertTrue(any("4/5 启用" in t for t in texts3))

            # Arming mode badge on the left card reflects runtime arming_mode.
            ctrl.set_arming_mode("away")
            texts4 = rendered_texts()
            self.assertTrue(any("away" in t for t in texts4))
            self.assertTrue(any("离家" in t for t in texts4))


if __name__ == "__main__":
    unittest.main()
