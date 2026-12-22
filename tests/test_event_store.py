"""Tests for SQLite VisionEventStore text timeline and retention."""
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision.event_store import VisionEventStore


class EventStoreTests(unittest.TestCase):
    def test_record_paginate_filter_and_timeline_format(self) -> None:
        store = VisionEventStore(":memory:", max_events=100, retention_days=7)
        try:
            base = 1_700_000_000.0
            store.record_event(
                "rule_trigger", "pet_on_sofa", "warning", "宠物上沙发提醒", "检测到猫在沙发",
                ts=base, arming_mode="home", vlm_used=True, vlm_confirmed=True,
                detections=[{"label": "cat", "confidence": 0.9}], notified_channels=["toast", "sqlite"],
            )
            store.record_event("rule_trigger", "welcome_home", "info", "迎宾联动", "检测到人回家", ts=base + 10)
            store.record_event("rule_trigger", "fall_guard", "alert", "疑似跌倒", "检测到异常姿态", ts=base + 20)
            store.record_event("rule_trigger", "pet_on_sofa", "warning", "宠物再次上沙发", "检测到狗在沙发", ts=base + 30)

            latest = store.list_events(limit=2, offset=0)
            self.assertEqual(len(latest), 2)
            self.assertEqual(latest[0]["title"], "宠物再次上沙发")
            self.assertEqual(latest[1]["title"], "疑似跌倒")

            page2 = store.list_events(limit=2, offset=2)
            self.assertEqual([e["title"] for e in page2], ["迎宾联动", "宠物上沙发提醒"])
            first = page2[1]
            self.assertEqual(first["notified_channels"], ["toast", "sqlite"])
            self.assertTrue(first["vlm_used"])
            self.assertEqual(first["detections"][0]["label"], "cat")

            warnings = store.list_events(severity="warning")
            self.assertEqual(len(warnings), 2)
            self.assertTrue(all(e["severity"] == "warning" for e in warnings))

            pets = store.list_events(rule_id="pet_on_sofa")
            self.assertEqual(len(pets), 2)

            timeline = store.recent_text_timeline(limit=3, max_age_s=40.0, now=base + 40)
            self.assertEqual(len(timeline), 3)
            self.assertIn("宠物再次上沙发", timeline[-1])
            self.assertIn("疑似跌倒", timeline[-2])
            self.assertIn("迎宾联动", timeline[-3])
            self.assertNotIn("宠物上沙发提醒", "\n".join(timeline))
        finally:
            store.close()

    def test_auto_trim_over_max_events(self) -> None:
        store = VisionEventStore(":memory:", max_events=3, retention_days=7)
        try:
            now = time.time()
            for i in range(6):
                store.record_event("rule_trigger", "r", "info", f"事件{i}", f"摘要{i}", ts=now - 10 + i)
            events = store.list_events(limit=10)
            self.assertEqual(len(events), 3)
            self.assertEqual([e["title"] for e in events], ["事件5", "事件4", "事件3"])
        finally:
            store.close()

    def test_retention_prunes_old_events(self) -> None:
        store = VisionEventStore(":memory:", max_events=50, retention_days=1)
        try:
            now = 2_000_000_000.0
            store.record_event("rule_trigger", "old", "info", "旧事件", "超过保留期", ts=now - 3 * 86400)
            store.record_event("rule_trigger", "new", "info", "新事件", "仍在保留期", ts=now - 60)
            titles = [e["title"] for e in store.list_events(limit=10)]
            self.assertNotIn("旧事件", titles)
            self.assertIn("新事件", titles)

            # Explicit prune removes events that aged past retention relative to supplied now.
            deleted = store.prune(now=now + 2 * 86400)
            self.assertGreaterEqual(deleted, 1)
            self.assertEqual(store.list_events(limit=10), [])
        finally:
            store.close()

    def test_ensure_conn_closes_connection_on_schema_failure(self) -> None:
        store = VisionEventStore(":memory:")
        fake_conn = MagicMock()
        fake_conn.execute.side_effect = [
            None,  # PRAGMA journal_mode
            None,  # PRAGMA synchronous
            RuntimeError("schema failure"),
        ]
        with patch("vision.event_store.sqlite3.connect", return_value=fake_conn):
            with self.assertRaises(RuntimeError):
                store.record_event("rule_trigger", "r", "info", "t", "s")
        fake_conn.close.assert_called_once()
        self.assertIsNone(store._conn)

    def test_set_runtime_state_rolls_back_on_error(self) -> None:
        store = VisionEventStore(":memory:")
        fake_conn = MagicMock()
        fake_conn.in_transaction = True
        fake_conn.commit.side_effect = RuntimeError("disk full")
        store._conn = fake_conn
        with self.assertRaises(RuntimeError):
            store.set_runtime_state("arming_mode", {"mode": "away"})
        fake_conn.rollback.assert_called_once()

    def test_file_backend_persists_across_restart_without_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "data" / "events.db"
            store = VisionEventStore(db_path, max_events=50, retention_days=7)
            store.record_event(
                "rule_trigger", "pet_on_sofa", "warning", "持久化事件", "文字摘要",
                arming_mode="away", notified_channels=["toast", "sqlite"],
            )
            store.close()

            reopened = VisionEventStore(db_path, max_events=50, retention_days=7)
            try:
                events = reopened.list_events(limit=5)
                self.assertEqual(len(events), 1)
                self.assertEqual(events[0]["title"], "持久化事件")
                self.assertEqual(events[0]["arming_mode"], "away")
                self.assertEqual(events[0]["notified_channels"], ["toast", "sqlite"])
            finally:
                reopened.close()

            files = sorted(p.name for p in db_path.parent.iterdir())
            self.assertTrue(any(name.startswith("events.db") for name in files))
            # Only sqlite files are allowed; no jpg/png camera frames persisted.
            self.assertFalse(any(name.lower().endswith((".jpg", ".jpeg", ".png")) for name in files))


if __name__ == "__main__":
    unittest.main()
