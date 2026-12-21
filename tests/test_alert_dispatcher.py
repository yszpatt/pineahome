"""Tests for quiet-hours evaluation and multi-channel AlertDispatcher routing."""
from datetime import datetime, timedelta
import sys
from pathlib import Path
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import APP_DIR, deep_merge, load_config
from core.alert_dispatcher import AlertDispatcher, is_quiet_now
from core.state_store import StateStore
from vision.event_store import VisionEventStore


class AlertDispatcherTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False)
        self.store = StateStore(self.cfg)

    def test_is_quiet_now_handles_cross_midnight_window(self) -> None:
        schedule = {
            "quiet_hours_enabled": True,
            "quiet_start": "23:00",
            "quiet_end": "07:30",
        }
        self.assertTrue(is_quiet_now(schedule, datetime(2026, 1, 1, 23, 30)))
        self.assertTrue(is_quiet_now(schedule, datetime(2026, 1, 1, 3, 15)))
        self.assertTrue(is_quiet_now(schedule, datetime(2026, 1, 1, 7, 29)))
        self.assertFalse(is_quiet_now(schedule, datetime(2026, 1, 1, 7, 30)))
        self.assertFalse(is_quiet_now(schedule, datetime(2026, 1, 1, 12, 0)))

        disabled = dict(schedule, quiet_hours_enabled=False)
        self.assertFalse(is_quiet_now(disabled, datetime(2026, 1, 1, 2, 0)))

        daytime = {"quiet_hours_enabled": True, "quiet_start": "13:00", "quiet_end": "15:00"}
        self.assertTrue(is_quiet_now(daytime, datetime(2026, 1, 1, 14, 0)))
        self.assertFalse(is_quiet_now(daytime, datetime(2026, 1, 1, 15, 0)))

    def _quiet_window_now(self) -> tuple[str, str]:
        now = datetime.now()
        start = (now - timedelta(minutes=5)).strftime("%H:%M")
        end = (now + timedelta(minutes=5)).strftime("%H:%M")
        if start == end:
            end = (now + timedelta(minutes=6)).strftime("%H:%M")
        return start, end

    def test_dispatch_quiet_hours_silences_speaker_but_records_sqlite_and_ha(self) -> None:
        start, end = self._quiet_window_now()
        cfg = deep_merge(
            self.cfg,
            {
                "vision": {
                    "schedule": {
                        "quiet_hours_enabled": True,
                        "quiet_start": start,
                        "quiet_end": end,
                        "suppress_speaker_in_quiet": True,
                    }
                },
                "alerts": {"ha_notify_min_severity": "warning"},
            },
        )
        event_store = VisionEventStore(":memory:", max_events=100, retention_days=7)
        tts = MagicMock()
        tts.speak.return_value = {"ok": True}
        ha = MagicMock()
        ha.send_notification.return_value = {"ok": True}
        dispatcher = AlertDispatcher(
            self.store,
            event_store=event_store,
            tts_router=tts,
            ha_client=ha,
            cfg_getter=lambda: cfg,
        )
        try:
            res = dispatcher.dispatch(
                "rule_trigger",
                "fall_guard",
                "alert",
                "疑似跌倒看护告警",
                "检测到人员处于低矮横卧姿态",
                speech="检测到可能跌倒，请问您还好吗？",
                arming_mode="night",
                vlm_used=True,
                vlm_confirmed=True,
            )
            self.assertTrue(res["quiet"])
            self.assertTrue(res["tts_suppressed"])
            tts.speak.assert_not_called()
            ha.send_notification.assert_called_once_with("疑似跌倒看护告警", "检测到人员处于低矮横卧姿态")
            self.assertIn("toast", res["notified_channels"])
            self.assertIn("ha_notify", res["notified_channels"])
            self.assertIn("sqlite", res["notified_channels"])
            self.assertNotIn("tts", res["notified_channels"])

            events = event_store.list_events(limit=5)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["severity"], "alert")
            self.assertEqual(events[0]["arming_mode"], "night")
            self.assertTrue(events[0]["vlm_used"])
            self.assertIn("sqlite", events[0]["notified_channels"])
            self.assertGreaterEqual(len(self.store.snapshot()["alerts"]), 1)
        finally:
            event_store.close()

    def test_dispatch_respects_ha_severity_threshold_and_speaks_when_not_quiet(self) -> None:
        cfg = deep_merge(
            self.cfg,
            {
                "vision": {"schedule": {"quiet_hours_enabled": False}},
                "alerts": {"ha_notify_min_severity": "warning"},
            },
        )
        event_store = VisionEventStore(":memory:")
        tts = MagicMock()
        tts.speak.return_value = {"ok": True}
        ha = MagicMock()
        ha.send_notification.return_value = {"ok": True}
        dispatcher = AlertDispatcher(
            self.store,
            event_store=event_store,
            tts_router=tts,
            ha_client=ha,
            cfg_getter=lambda: cfg,
        )
        try:
            res = dispatcher.dispatch(
                "rule_trigger",
                "welcome_home",
                "info",
                "客厅迎宾联动",
                "检测到家庭成员回到客厅",
                speech="欢迎回家",
            )
            self.assertFalse(res["quiet"])
            tts.speak.assert_called_once_with("欢迎回家", priority="normal")
            ha.send_notification.assert_not_called()
            self.assertIn("tts", res["notified_channels"])
            self.assertNotIn("ha_notify", res["notified_channels"])

            res2 = dispatcher.dispatch(
                "rule_trigger",
                "pet_on_sofa",
                "warning",
                "宠物上沙发提醒",
                "检测到宠物停留",
                speech="请不要爬上沙发哦",
            )
            self.assertEqual(ha.send_notification.call_count, 1)
            self.assertIn("ha_notify", res2["notified_channels"])
            self.assertEqual(tts.speak.call_args_list[-1].kwargs.get("priority"), "alert")
        finally:
            event_store.close()


if __name__ == "__main__":
    unittest.main()
