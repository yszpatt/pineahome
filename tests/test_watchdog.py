"""Tests for ThermalPolicy hysteresis, degradation tiering, BusyGuard, and FuncKeyHandler."""
from pathlib import Path
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.watchdog import ThermalPolicy, collect_system_health, compute_degrade_tier
from hardware import BusyGuard, FuncKeyHandler


class WatchdogAndHardwareTests(unittest.TestCase):
    def test_thermal_policy_hysteresis(self) -> None:
        tp = ThermalPolicy(throttle_c=78.0, recover_c=70.0)
        self.assertFalse(tp.evaluate(65.0))
        self.assertTrue(tp.evaluate(78.0))
        # Remains throttled inside hysteresis band
        self.assertTrue(tp.evaluate(73.0))
        # Recovers at <= 70.0
        self.assertFalse(tp.evaluate(70.0))

    def test_degrade_tier_levels(self) -> None:
        self.assertEqual(compute_degrade_tier(False, True, False), "offline")
        self.assertEqual(compute_degrade_tier(True, False, False), "lan_only")
        self.assertEqual(compute_degrade_tier(True, True, True), "lan_only")
        self.assertEqual(compute_degrade_tier(True, True, False), "online")

    def test_collect_system_health_on_host(self) -> None:
        h = collect_system_health()
        self.assertIn("cpu_pct", h)
        self.assertIn("ram_pct", h)
        self.assertIn("disk_pct", h)

    def test_busy_guard_acquire_and_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bpath = Path(tmp) / "run" / "busy"
            guard = BusyGuard(busy_path=bpath)
            guard.acquire()
            self.assertTrue(bpath.exists())
            guard.release()
            self.assertFalse(bpath.exists())

    def test_func_key_gestures(self) -> None:
        events = []
        fk = FuncKeyHandler(
            on_short=lambda: events.append("short"),
            on_long=lambda: events.append("long"),
            on_double=lambda: events.append("double"),
            long_press_s=1.2,
            double_tap_s=0.15,
        )
        # Long press
        fk.feed_state(True, now=1.0)
        fk.feed_state(False, now=2.5)
        self.assertEqual(events, ["long"])

        # Double tap
        fk.feed_state(True, now=5.0)
        fk.feed_state(False, now=5.05)
        fk.feed_state(True, now=5.12)
        fk.feed_state(False, now=5.16)
        self.assertEqual(events, ["long", "double"])

        # Single short tap waits double_tap_s then fires
        fk.feed_state(True, now=10.0)
        fk.feed_state(False, now=10.05)
        time.sleep(0.25)
        fk.stop()
        self.assertEqual(events, ["long", "double", "short"])


if __name__ == "__main__":
    unittest.main()
