"""Tests for HomeAssistantClient and HAToolExecutor safety gates."""
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import APP_DIR, deep_merge, load_config
from core.event_bus import EventBus
from core.state_store import StateStore
from ha.client import HomeAssistantClient
from ha.tools import HAToolExecutor


def _mock_response(status_code=200, json_data=None, text="{}"):
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.json.return_value = json_data if json_data is not None else []
    resp.raise_for_status.return_value = None
    return resp


class HAClientAndToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        base = load_config(APP_DIR, include_local=False)
        self.cfg = deep_merge(base, {"home_assistant": {"token": "test_token"}})
        self.bus = EventBus()
        self.store = StateStore(self.cfg)
        self.session = MagicMock()
        self.ha = HomeAssistantClient(self.cfg, self.bus, self.store, session=self.session)
        self.tools = HAToolExecutor(self.ha, self.store, self.cfg, self.bus)

    def test_get_states_and_control_helpers(self) -> None:
        self.session.get.return_value = _mock_response(
            200,
            [
                {"entity_id": "light.living_room_main", "state": "off", "attributes": {}},
                {"entity_id": "climate.living_room_ac", "state": "cool", "attributes": {"temperature": 25}},
            ],
        )
        states = self.ha.get_states()
        self.assertEqual(len(states), 2)
        self.assertEqual(self.store.get_entity("climate.living_room_ac")["state"], "cool")

        self.session.post.return_value = _mock_response(
            200,
            [{"entity_id": "light.living_room_main", "state": "on", "attributes": {"brightness": 153}}],
        )
        res = self.tools.execute(
            "ha_control_light",
            {"entity_id": "light.living_room_main", "on": True, "brightness_pct": 60},
        )
        self.assertTrue(res["ok"])
        self.assertEqual(self.store.get_entity("light.living_room_main")["state"], "on")
        call_url = self.session.post.call_args[0][0]
        self.assertEqual(call_url, "http://192.168.9.28:8123/api/services/light/turn_on")

    def test_high_risk_lock_requires_confirmation_then_executes(self) -> None:
        res = self.tools.execute(
            "ha_call_service",
            {"domain": "lock", "service": "unlock", "entity_id": "lock.front_door_lock"},
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "needs_confirmation")
        self.session.post.assert_not_called()

        pending = self.store.get_pending_confirm()
        self.assertIsNotNone(pending)
        cid = pending["confirm_id"]

        # Cancel path does not call HA
        cancel_res = self.tools.confirm_pending(cid, approved=False)
        self.assertEqual(cancel_res["status"], "cancelled")
        self.session.post.assert_not_called()

        # Re-request and approve
        res2 = self.tools.execute(
            "ha_call_service",
            {"domain": "lock", "service": "unlock", "entity_id": "lock.front_door_lock"},
        )
        self.session.post.return_value = _mock_response(200, [])
        ok_res = self.tools.confirm_pending(res2["confirm_id"], approved=True)
        self.assertTrue(ok_res["ok"])
        self.assertIn("/api/services/lock/unlock", self.session.post.call_args[0][0])

    def test_unconfigured_token_returns_clean_error(self) -> None:
        no_tok_cfg = load_config(APP_DIR, include_local=False)
        ha_unconf = HomeAssistantClient(no_tok_cfg, self.bus, self.store, session=self.session)
        self.assertFalse(ha_unconf.ping())
        res = ha_unconf.call_service("light", "turn_on", {"entity_id": "light.living_room_main"})
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "unconfigured")

    def test_protected_entities_block_all_service_calls(self) -> None:
        prot_cfg = deep_merge(
            self.cfg,
            {
                "home_assistant": {
                    "protected_entities": [
                        "switch.cuco_cn_845634950_v3_*",
                        "button.cuco_cn_845634950_v3_*",
                        "switch.cuco_cn_944258677_v3_*",
                        "button.cuco_cn_944258677_v3_*",
                        "switch.lumi_cn_lumi_158d000163ad65_v1_*",
                        "button.lumi_cn_lumi_158d000163ad65_v1_*",
                        "switch.tower_homeassistant",
                    ]
                }
            },
        )
        sess = MagicMock()
        ha_prot = HomeAssistantClient(prot_cfg, self.bus, self.store, session=sess)
        tools_prot = HAToolExecutor(ha_prot, self.store, prot_cfg, self.bus)

        for eid in (
            "switch.cuco_cn_845634950_v3_on_p_2_1",
            "button.cuco_cn_845634950_v3_toggle_a_2_1",
            "switch.cuco_cn_944258677_v3_on_p_2_1",
            "switch.lumi_cn_lumi_158d000163ad65_v1_on_p_2_1",
            "switch.tower_homeassistant",
        ):
            r1 = ha_prot.toggle_entity(eid)
            self.assertFalse(r1["ok"])
            self.assertEqual(r1["error"], "protected_entity")

            dom = eid.split(".", 1)[0]
            svc = "press" if dom == "button" else "turn_off"
            r2 = tools_prot.execute("ha_call_service", {"domain": dom, "service": svc, "entity_id": eid})
            self.assertFalse(r2["ok"])
            self.assertEqual(r2["error"], "protected_entity")

        sess.post.assert_not_called()

        sess.post.return_value = _mock_response(200, [])
        r_ok = ha_prot.toggle_entity("switch.cuco_cn_943463563_v3_on_p_2_1")
        self.assertTrue(r_ok["ok"])
        sess.post.assert_called_once()

    def test_call_service_retries_once_on_transient_500_or_connection_error(self) -> None:
        sess = MagicMock()
        sess.post.side_effect = [_mock_response(500, []), _mock_response(200, [])]
        ha_retry = HomeAssistantClient(self.cfg, self.bus, self.store, session=sess)
        res1 = ha_retry.call_service("light", "toggle", {"entity_id": "light.living_room_main"})
        self.assertTrue(res1["ok"])
        self.assertEqual(sess.post.call_count, 2)
        self.assertEqual(sess.post.call_args[1]["headers"].get("Connection"), "close")

        sess.post.reset_mock()
        sess.post.side_effect = [requests.ConnectionError("stale CLOSE-WAIT"), _mock_response(200, [])]
        res2 = ha_retry.call_service("light", "toggle", {"entity_id": "light.living_room_main"})
        self.assertTrue(res2["ok"])
        self.assertEqual(sess.post.call_count, 2)


if __name__ == "__main__":
    unittest.main()
