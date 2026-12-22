"""Tests for quiet-hours evaluation and multi-channel AlertDispatcher routing."""
from datetime import datetime, timedelta
import sys
from pathlib import Path
import threading
import time
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import APP_DIR, deep_merge, load_config
from core.alert_dispatcher import AlertDispatcher, AsyncTTSWorker, is_quiet_now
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

    def test_async_tts_is_non_blocking_dedups_bounds_queue_and_prioritizes_alert(self) -> None:
        cfg = deep_merge(
            self.cfg,
            {"vision": {"schedule": {"quiet_hours_enabled": False}}},
        )
        entered = threading.Event()
        release = threading.Event()
        calls: list[tuple[str, str, str]] = []
        calls_lock = threading.Lock()

        def _speak(text: str, priority: str = "normal", prompt_id: str = ""):
            with calls_lock:
                calls.append((text, priority, prompt_id))
            if text == "第一条":
                entered.set()
                release.wait(timeout=3.0)
            return {"ok": True}

        tts = MagicMock()
        tts.speak.side_effect = _speak
        dispatcher = AlertDispatcher(
            self.store,
            tts_router=tts,
            cfg_getter=lambda: cfg,
            async_tts=True,
            tts_queue_maxsize=2,
        )
        try:
            t0 = time.monotonic()
            res1 = dispatcher.dispatch(
                "rule_trigger", "r1", "info", "t1", "s1", speech="第一条", prompt_id="p1"
            )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.2)
            self.assertIn("tts", res1["notified_channels"])
            self.assertTrue(entered.wait(timeout=1.5))

            # Duplicate inflight prompt is deduped.
            res_dup = dispatcher.dispatch(
                "rule_trigger", "r1", "info", "t1", "s1", speech="第一条", prompt_id="p1"
            )
            self.assertNotIn("tts", res_dup["notified_channels"])

            # Queue capacity is 2: enqueue normal_a, normal_b, then normal_c evicts normal_a.
            dispatcher.dispatch("rule_trigger", "ra", "info", "ta", "sa", speech="normal_a", prompt_id="pa")
            dispatcher.dispatch("rule_trigger", "rb", "info", "tb", "sb", speech="normal_b", prompt_id="pb")
            dispatcher.dispatch("rule_trigger", "rc", "info", "tc", "sc", speech="normal_c", prompt_id="pc")
            # Urgent alert evicts remaining normal_b and jumps ahead of normal_c.
            dispatcher.dispatch("rule_trigger", "rd", "alert", "td", "sd", speech="urgent_d", prompt_id="pd")

            stats_busy = dispatcher.tts_stats()
            self.assertEqual(stats_busy["queued"], 2)
            self.assertEqual(stats_busy["deduped"], 1)
            self.assertGreaterEqual(stats_busy["dropped"], 2)

            release.set()
            self.assertTrue(dispatcher.wait_tts_idle(timeout=2.0))
            with calls_lock:
                self.assertEqual(
                    [(t, p) for t, p, _ in calls],
                    [("第一条", "normal"), ("urgent_d", "alert"), ("normal_c", "normal")],
                )
        finally:
            release.set()
            dispatcher.close(timeout=2.0)
        self.assertFalse(dispatcher.tts_stats()["thread_alive"])

    def test_async_tts_coordinates_with_audio_arbiter_and_cancels_on_preempt_or_close(self) -> None:
        cfg = deep_merge(
            self.cfg,
            {"vision": {"schedule": {"quiet_hours_enabled": False}}},
        )
        tts = MagicMock()
        arbiter = MagicMock()
        tts.audio = MagicMock()
        tts.audio.arbiter = arbiter
        tts.audio.is_duplex_active.return_value = True
        tts._duplex_active = lambda: False

        entered = threading.Event()
        release = threading.Event()

        def _speak(text: str, priority: str = "normal", prompt_id: str = ""):
            if text == "低优播报":
                entered.set()
                release.wait(timeout=3.0)
            return {"ok": True}

        tts.speak.side_effect = _speak
        dispatcher = AlertDispatcher(
            self.store,
            tts_router=tts,
            cfg_getter=lambda: cfg,
            async_tts=True,
        )
        try:
            # Low-priority prompt suppressed while duplex is active.
            res_sup = dispatcher.dispatch(
                "rule_trigger", "r0", "info", "t0", "s0", speech="被抑制", prompt_id="p0"
            )
            self.assertNotIn("tts", res_sup["notified_channels"])

            # Alert bypasses duplex suppression.
            tts.audio.is_duplex_active.return_value = False
            dispatcher.dispatch(
                "rule_trigger", "r1", "info", "t1", "s1", speech="低优播报", prompt_id="p1"
            )
            self.assertTrue(entered.wait(timeout=1.5))

            dispatcher.dispatch(
                "rule_trigger", "r2", "alert", "t2", "s2", speech="高优告警", prompt_id="p2"
            )
            arbiter.cancel_playback.assert_any_call(only_if_below="alert")

            release.set()
            self.assertTrue(dispatcher.wait_tts_idle(timeout=2.0))
        finally:
            release.set()
            dispatcher.close(timeout=2.0)
        arbiter.cancel_playback.assert_any_call(only_if_below="alert")
        arbiter.cancel_playback.assert_called_once_with(only_if_below="alert")
        self.assertFalse(dispatcher.tts_stats()["thread_alive"])

    def test_async_tts_dedup_key_includes_text_for_same_prompt_id(self) -> None:
        entered = threading.Event()
        release = threading.Event()
        calls: list[str] = []
        calls_lock = threading.Lock()

        def _speak(text: str, priority: str = "normal", prompt_id: str = ""):
            with calls_lock:
                calls.append(text)
            if text == "第一条":
                entered.set()
                release.wait(timeout=3.0)
            return {"ok": True}

        tts = MagicMock()
        tts.speak.side_effect = _speak
        worker = AsyncTTSWorker(lambda: tts, maxsize=4)
        try:
            self.assertTrue(worker.enqueue("第一条", priority="normal", prompt_id="p1"))
            self.assertTrue(entered.wait(timeout=1.5))
            self.assertFalse(worker.enqueue("第一条", priority="normal", prompt_id="p1"))
            self.assertTrue(worker.enqueue("第二条", priority="normal", prompt_id="p1"))
            stats = worker.stats()
            self.assertEqual(stats["deduped"], 1)
            self.assertEqual(stats["queued"], 1)
            release.set()
            self.assertTrue(worker.wait_idle(timeout=2.0))
            with calls_lock:
                self.assertEqual(calls, ["第一条", "第二条"])
        finally:
            release.set()
            worker.stop(timeout=2.0)
        self.assertFalse(worker.stats()["thread_alive"])

    def test_async_tts_stop_cancels_only_when_playback_active(self) -> None:
        arbiter = MagicMock()
        tts = MagicMock()
        tts.audio = MagicMock()
        tts.audio.arbiter = arbiter
        tts._duplex_active = lambda: False

        idle_worker = AsyncTTSWorker(lambda: tts)
        idle_worker.stop(timeout=1.0)
        arbiter.cancel_playback.assert_not_called()

        entered = threading.Event()
        release = threading.Event()

        def _speak(text: str, priority: str = "normal", prompt_id: str = ""):
            entered.set()
            release.wait(timeout=3.0)
            return {"ok": True}

        tts.speak.side_effect = _speak
        active_worker = AsyncTTSWorker(lambda: tts)
        stopper: threading.Thread | None = None
        try:
            self.assertTrue(active_worker.enqueue("播放中", priority="normal"))
            self.assertTrue(entered.wait(timeout=1.5))
            stopper = threading.Thread(target=active_worker.stop, kwargs={"timeout": 2.0})
            stopper.start()
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline and not arbiter.cancel_playback.called:
                time.sleep(0.01)
            self.assertTrue(arbiter.cancel_playback.called)
            release.set()
            stopper.join(timeout=2.0)
            arbiter.cancel_playback.assert_called_once_with()
        finally:
            release.set()
            active_worker.stop(timeout=2.0)
            if stopper is not None:
                stopper.join(timeout=1.0)
        self.assertFalse(active_worker.stats()["thread_alive"])


if __name__ == "__main__":
    unittest.main()
