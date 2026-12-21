"""Tests for EventBus, StateStore, and HitMap."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import APP_DIR, load_config
from core.event_bus import EventBus
from core.state_store import StateStore
from ui.theme import HitMap


class EventBusAndStateTests(unittest.TestCase):
    def test_event_bus_publish_wildcard_and_error_isolation(self) -> None:
        bus = EventBus()
        seen = []

        def broken(_ev):
            raise RuntimeError("boom")

        def good(ev):
            seen.append((ev.topic, ev.payload))

        bus.subscribe("ha.state", broken)
        bus.subscribe("ha.state", good)
        bus.subscribe("*", good)

        bus.publish("ha.state", {"entity_id": "light.living_room_main"})
        self.assertEqual(len(seen), 2)
        bus.unsubscribe("ha.state", good)
        bus.publish("ha.state", {"x": 1})
        # Wildcard still triggers once
        self.assertEqual(len(seen), 3)

    def test_state_store_privacy_and_toast(self) -> None:
        cfg = load_config(APP_DIR, include_local=False)
        store = StateStore(cfg)
        self.assertTrue(store.consume_dirty())
        self.assertFalse(store.consume_dirty())

        store.update_vision(active=True, mode="npu", detections=[{"label": "cat"}], fps=10.0)
        store.set_privacy_mode(True)
        snap = store.snapshot()
        self.assertTrue(snap["privacy_mode"])
        self.assertFalse(snap["vision_status"]["active"])
        self.assertEqual(snap["vision_status"]["mode"], "privacy")
        self.assertEqual(snap["vision_status"]["detections"], [])

        store.push_alert("提示", "测试消息", ttl_s=1.0)
        self.assertIsNotNone(store.snapshot()["active_toast"])
        store.dismiss_toast()
        self.assertIsNone(store.snapshot()["active_toast"])

    def test_hitmap_respects_topmost_overlay(self) -> None:
        hm = HitMap()
        hm.add((0, 0, 640, 480), "wake")
        hm.add((100, 100, 120, 40), "confirm", {"ok": True})
        hit = hm.hit_test((150, 120))
        self.assertIsNotNone(hit)
        self.assertEqual(hit.action, "confirm")
        miss_overlay = hm.hit_test((10, 10))
        self.assertEqual(miss_overlay.action, "wake")


if __name__ == "__main__":
    unittest.main()
