"""Tests for async VisionPipeline priority queue, privacy cleanup, dedup, and motion fallback."""
import io
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import APP_DIR, deep_merge, load_config
from core.alert_dispatcher import AlertDispatcher
from core.event_bus import EventBus
from core.state_store import StateStore
from vision.pipeline import VisionPipeline
from vision.rules import SpatialRuleEngine
from vision.vlm_client import VLMDecision


def _make_frame(luma: int) -> Image.Image:
    return Image.new("RGB", (64, 48), (luma, luma, luma))


class FakeCam:
    def __init__(self, frame_factory) -> None:
        self._factory = frame_factory
        self.reads = 0
        self.closed = False

    def read(self):
        self.reads += 1
        return self._factory(self.reads)

    def close(self) -> None:
        self.closed = True


class SlowFakeVLM:
    api_base = "http://192.168.1.10:8000/v1"
    daily_budget = 100
    budget_reserve_pct = 20
    capabilities = {
        "multi_image": True,
        "max_frames": 3,
        "json_mode": "prompt",
        "max_tokens": 350,
        "max_tokens_field": "max_tokens",
        "temperature": 0.2,
    }

    def __init__(self, delay: float = 0.5) -> None:
        self.delay = delay
        self.calls: list[dict] = []
        self.called_event = threading.Event()
        self.done_event = threading.Event()

    def calls_today(self) -> int:
        return len(self.calls)

    def budget_remaining(self) -> int:
        return max(0, self.daily_budget - len(self.calls))

    def analyze_scene(
        self,
        frames,
        prompt,
        context=None,
        *,
        task_type="alert_verify",
        priority=1,
        arming_mode="home",
        fallback_speech="",
    ) -> VLMDecision:
        self.calls.append(
            {
                "task_type": task_type,
                "priority": priority,
                "prompt": prompt,
                "frames": len(frames),
                "arming_mode": arming_mode,
            }
        )
        self.called_event.set()
        time.sleep(self.delay)
        self.done_event.set()
        return VLMDecision(confirmed=True, summary="慢速复核完成", speech="已完成", degraded=False)


class VisionPipelineAsyncTests(unittest.TestCase):
    def _make_pipeline(self, vlm: SlowFakeVLM, frame_factory=None):
        cfg = deep_merge(
            load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False),
            {
                "vision": {
                    "idle_fps": 20,
                    "active_fps": 20,
                    "motion": {
                        "enabled": True,
                        "grid_size": [8, 6],
                        "sensitivity": 0.05,
                        "settle_delay_s": 0.3,
                    },
                }
            },
        )
        store = StateStore(cfg)
        bus = EventBus()
        rules = SpatialRuleEngine(cfg)
        tools = MagicMock()
        tts = MagicMock()
        tts.speak.return_value = {"ok": True}
        pipe = VisionPipeline(cfg, rules, vlm, tools, tts, store, bus)
        pipe._cam = FakeCam(frame_factory or (lambda i: _make_frame(20 if i % 2 == 0 else 220)))
        pipe._detector_mode = "motion"
        return pipe, store, bus

    def _wait_for(self, predicate, timeout: float = 2.5) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if predicate():
                return True
            time.sleep(0.02)
        return predicate()

    def test_slow_vlm_does_not_block_frame_loop(self) -> None:
        vlm = SlowFakeVLM(delay=0.5)
        pipe, store, _bus = self._make_pipeline(vlm)
        cam = pipe._cam
        pipe.start()
        try:
            status = pipe.submit_task(
                "qa", "请描述客厅", {"room": "客厅"}, dedup_key="qa:slow", priority=0, title="复核"
            )
            self.assertEqual(status, "queued")
            self.assertTrue(vlm.called_event.wait(timeout=1.5))
            reads_at_call = pipe._cam.reads
            time.sleep(0.25)
            # While the VLM call is still sleeping, the camera loop keeps reading frames.
            self.assertGreater(pipe._cam.reads, reads_at_call + 1)
            self.assertTrue(vlm.done_event.wait(timeout=2.0))
            self.assertTrue(
                self._wait_for(
                    lambda: store.snapshot()["vision_status"].get("last_vlm_summary") == "慢速复核完成"
                )
            )
            self.assertEqual(len(vlm.calls), 1)
            self.assertEqual(vlm.calls[0]["task_type"], "qa")
        finally:
            pipe.stop()
        self.assertTrue(cam.closed)

    def test_privacy_mode_clears_ring_instantly_and_blocks_vlm(self) -> None:
        vlm = SlowFakeVLM(delay=0.05)
        pipe, store, bus = self._make_pipeline(vlm)
        self.assertTrue(pipe.frame_ring.push(b"\xff\xd8fakejpeg", tag="a"))
        self.assertEqual(pipe.frame_ring.stats()["count"], 1)

        store.set_privacy_mode(True)
        bus.publish("device.privacy_changed", {"enabled": True})
        self.assertEqual(pipe.frame_ring.stats()["count"], 0)
        self.assertEqual(pipe.frame_ring.stats()["total_bytes"], 0)
        self.assertEqual(pipe.submit_task("qa", "describe", dedup_key="qa:privacy"), "privacy")
        pipe.trigger_manual_review()
        time.sleep(0.1)
        self.assertEqual(vlm.calls, [])
        self.assertIsNone(pipe.capture_sanitized_jpeg())

    def test_same_dedup_key_coalesces_concurrent_tasks(self) -> None:
        vlm = SlowFakeVLM(delay=0.4)
        pipe, _store, _bus = self._make_pipeline(vlm)
        pipe.start()
        try:
            s1 = pipe.submit_task("qa", "first", dedup_key="same-key", priority=0)
            s2 = pipe.submit_task("qa", "second", dedup_key="same-key", priority=0)
            self.assertEqual(s1, "queued")
            self.assertEqual(s2, "duplicate")
            self.assertTrue(vlm.done_event.wait(timeout=2.0))
            self.assertTrue(self._wait_for(lambda: len(pipe._inflight_keys) == 0))
            self.assertEqual(len(vlm.calls), 1)

            # Once finished, the same key may be submitted again.
            s3 = pipe.submit_task("qa", "third", dedup_key="same-key", priority=0)
            self.assertEqual(s3, "queued")
            self.assertTrue(self._wait_for(lambda: len(vlm.calls) == 2, timeout=2.5))
        finally:
            pipe.stop()

    def test_motion_fallback_mode_reports_motion_metrics(self) -> None:
        vlm = SlowFakeVLM(delay=0.01)
        pipe, store, _bus = self._make_pipeline(vlm)
        pipe.start()
        try:
            got_motion = self._wait_for(
                lambda: bool(store.snapshot()["vision_status"].get("motion_triggered")),
                timeout=2.5,
            )
            self.assertTrue(got_motion)
            vis = store.snapshot()["vision_status"]
            self.assertEqual(vis["mode"], "motion")
            self.assertGreater(vis["motion_score"], 0.0)
            self.assertGreater(vis["luma_delta"], 0.0)
            self.assertGreater(vis["mean_luma"], 0.0)
        finally:
            pipe.stop()

    def test_capture_sanitized_jpeg_resizes_and_applies_privacy_mask(self) -> None:
        vlm = SlowFakeVLM(delay=0.01)
        pipe, _store, _bus = self._make_pipeline(vlm)
        pipe._latest_frame = Image.new("RGB", (1000, 500), (255, 255, 255))
        pipe.frame_max_width = 200
        pipe.privacy_masks = [[0.0, 0.0, 0.5, 1.0]]
        jpeg = pipe.capture_sanitized_jpeg(apply_masks=True)
        self.assertIsNotNone(jpeg)
        self.assertEqual(jpeg[:2], b"\xff\xd8")
        img = Image.open(io.BytesIO(jpeg))
        self.assertEqual(img.size[0], 200)
        self.assertEqual(img.size[1], 100)
        left = img.getpixel((20, 50))
        right = img.getpixel((180, 50))
        self.assertLess(sum(left), 60)
        self.assertGreater(sum(right), 600)

    def test_privacy_toggled_mid_encoding_aborts_capture_and_epoch_blocks_stale_task(self) -> None:
        vlm = SlowFakeVLM(delay=0.01)
        pipe, store, bus = self._make_pipeline(vlm)
        pipe._latest_frame = Image.new("RGB", (64, 48), (120, 120, 120))
        original_encode = pipe._encode_frame_jpeg

        def racy_encode(frame, mw, q, apply_masks):
            data = original_encode(frame, mw, q, apply_masks)
            store.set_privacy_mode(True)
            bus.publish("device.privacy_changed", {"enabled": True})
            return data

        pipe._encode_frame_jpeg = racy_encode
        self.assertIsNone(pipe.capture_sanitized_jpeg(apply_masks=True))
        self.assertEqual(pipe.frame_ring.stats()["count"], 0)
        self.assertEqual(vlm.calls, [])

        # Epoch bump alone (privacy toggled on then off during encoding) also aborts return.
        pipe2, store2, bus2 = self._make_pipeline(vlm)
        pipe2._latest_frame = Image.new("RGB", (64, 48), (120, 120, 120))
        original_encode2 = pipe2._encode_frame_jpeg

        def epoch_racy_encode(frame, mw, q, apply_masks):
            data = original_encode2(frame, mw, q, apply_masks)
            pipe2._bump_privacy_epoch(True)
            pipe2._bump_privacy_epoch(False)
            return data

        pipe2._encode_frame_jpeg = epoch_racy_encode
        self.assertIsNone(pipe2.capture_sanitized_jpeg(apply_masks=True))

        # Stale task carrying an old privacy_epoch is discarded before VLM call.
        stale_epoch = pipe2._current_privacy_epoch()
        pipe2._bump_privacy_epoch(True)
        pipe2._bump_privacy_epoch(False)
        pipe2.frame_ring.push(b"\xff\xd8fake", tag="stale")
        stale_task = {
            "task_type": "qa",
            "priority": 0,
            "privacy_epoch": stale_epoch,
            "prompt": "describe",
            "context": {},
            "arming_mode": "home",
            "title": "stale",
        }
        pipe2._process_vlm_task(stale_task)
        self.assertEqual(vlm.calls, [])
        self.assertEqual(store2.snapshot()["vision_status"].get("last_vlm_summary", ""), "")

    def test_queue_full_evicts_lowest_priority_oldest_and_drops_lowest_new(self) -> None:
        vlm = SlowFakeVLM(delay=0.01)
        pipe, _store, _bus = self._make_pipeline(vlm)
        # Prevent worker thread from consuming tasks so we can inspect queue behavior.
        pipe._ensure_worker = lambda: True  # type: ignore[method-assign]
        self.assertEqual(pipe.submit_task("change_digest", "p2-a", dedup_key="k1"), "queued")
        self.assertEqual(pipe.submit_task("periodic_digest", "p3-a", dedup_key="k2"), "queued")
        self.assertEqual(pipe.submit_task("change_digest", "p2-b", dedup_key="k3"), "queued")
        self.assertEqual(pipe.submit_task("periodic_digest", "p3-b", dedup_key="k4"), "queued")
        self.assertEqual(len(pipe._vlm_tasks), 4)

        # P0 preempts lowest-priority oldest queued task (P3 p3-a).
        self.assertEqual(pipe.submit_task("qa", "p0", dedup_key="k5", priority=0), "queued")
        self.assertEqual(len(pipe._vlm_tasks), 4)
        self.assertEqual(pipe._vlm_evicted_count, 1)
        prompts = [t["prompt"] for t in pipe._vlm_tasks]
        self.assertNotIn("p3-a", prompts)
        self.assertIn("p0", prompts)
        self.assertNotIn("k2", pipe._inflight_keys)

        # Same-priority P3 replaces oldest P3; then P1 evicts remaining P3.
        self.assertEqual(pipe.submit_task("periodic_digest", "p3-c", dedup_key="k6", priority=3), "queued")
        self.assertNotIn("p3-b", [t["prompt"] for t in pipe._vlm_tasks])
        self.assertEqual(pipe.submit_task("alert_verify", "p1", dedup_key="k7", priority=1), "queued")
        self.assertEqual(len(pipe._vlm_tasks), 4)
        self.assertEqual(pipe._vlm_evicted_count, 3)

        # Queue now holds priorities [2, 2, 0, 1]; a new P3 is lower than all -> dropped.
        before_prompts = sorted(t["prompt"] for t in pipe._vlm_tasks)
        self.assertEqual(pipe.submit_task("periodic_digest", "p3-drop", dedup_key="k8", priority=3), "queue_full")
        self.assertEqual(pipe._vlm_dropped_count, 1)
        self.assertEqual(sorted(t["prompt"] for t in pipe._vlm_tasks), before_prompts)
        self.assertNotIn("k8", pipe._inflight_keys)

        # Highest priority task (P0) is selected first by the worker pop path.
        next_task = pipe._pop_vlm_task(timeout=0.0)
        self.assertIsNotNone(next_task)
        self.assertEqual(next_task["prompt"], "p0")

    def test_privacy_resume_resets_tracking_and_prevents_immediate_auto_leave(self) -> None:
        from vision.rules import Detection

        vlm = SlowFakeVLM(delay=0.01)
        pipe, _store, _bus = self._make_pipeline(vlm)
        pipe.rules._no_person_since = 0.0
        pipe.rules._last_eval_ts = 0.0
        pipe.rules._away_pending = True
        pipe._on_privacy_mode_changed(True)
        pipe._on_privacy_mode_changed(False)
        self.assertIsNotNone(pipe._last_eval_mono)
        self.assertFalse(pipe.rules._away_pending)
        self.assertGreater(pipe.rules._no_person_since, 0.0)
        self.assertEqual(
            pipe.rules.evaluate([], now=pipe._last_eval_mono + 1.0, arming_mode="home"),
            [],
        )
        self.assertEqual(
            pipe.rules.evaluate(
                [Detection("person", 0.9, (0.1, 0.2, 0.3, 0.9))],
                now=pipe._last_eval_mono + 1.0,
                arming_mode="home",
            ),
            [],
        )

    def test_compute_loop_sleep_s_compensates_frame_elapsed(self) -> None:
        # idle_fps=2 (500ms budget) on AX630C (~490ms work) should yield 10ms, not add 500ms.
        self.assertAlmostEqual(VisionPipeline._compute_loop_sleep_s(2, 0.49), 0.01, places=6)
        # Overrun (>500ms) clamps to 10ms yield floor to avoid busy-spin.
        self.assertAlmostEqual(VisionPipeline._compute_loop_sleep_s(2, 0.60), 0.01, places=6)
        # Normal fast frame subtracts elapsed time from target interval.
        self.assertAlmostEqual(VisionPipeline._compute_loop_sleep_s(2, 0.20), 0.30, places=6)
        # Thermal throttle (1 FPS) compensates processing time as well.
        self.assertAlmostEqual(VisionPipeline._compute_loop_sleep_s(1, 0.49), 0.51, places=6)
        # Safe bounds for invalid/edge inputs.
        self.assertAlmostEqual(VisionPipeline._compute_loop_sleep_s(0, -0.5), 1.0, places=6)

    def test_slow_auto_leave_warning_tts_does_not_block_loop_or_reset_countdown(self) -> None:
        cfg = deep_merge(
            load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False),
            {
                "vision": {
                    "idle_fps": 100,
                    "active_fps": 100,
                    "motion": {"enabled": False},
                    "schedule": {"quiet_hours_enabled": False},
                    "rules": {
                        "welcome_home": {"enabled": False},
                        "pet_on_sofa": {"enabled": False},
                        "fall_guard": {"enabled": False},
                        "auto_leave": {
                            "enabled": True,
                            "threshold_s": 300.0,
                            "pre_off_warn_s": 60.0,
                            "person_confirm_s": 2.0,
                            "cooldown_s": 600.0,
                            "scene_id": "scene.leave_home",
                        },
                    },
                }
            },
        )
        store = StateStore(cfg)
        bus = EventBus()
        rules = SpatialRuleEngine(cfg)
        tools = MagicMock()
        vlm = SlowFakeVLM(delay=0.01)

        tts_entered = threading.Event()
        tts_release = threading.Event()
        tts_calls: list[tuple[str, str]] = []

        def _slow_speak(text: str, priority: str = "normal", prompt_id: str = ""):
            tts_calls.append((prompt_id, text))
            if prompt_id == "auto_leave_warning":
                tts_entered.set()
                tts_release.wait(timeout=6.0)
            return {"ok": True}

        tts = MagicMock()
        tts.speak.side_effect = _slow_speak
        dispatcher = AlertDispatcher(
            store,
            tts_router=tts,
            cfg_getter=lambda: cfg,
            async_tts=True,
        )
        scene_calls: list[tuple[str, str]] = []
        pipe = VisionPipeline(
            cfg,
            rules,
            vlm,
            tools,
            tts,
            store,
            bus,
            alert_dispatcher=dispatcher,
            scene_trigger=lambda sid, src: scene_calls.append((sid, src)) or {"ok": True},
            async_tts=True,
        )
        cam = FakeCam(lambda _i: _make_frame(120))
        pipe._cam = cam
        pipe._detector_mode = "npu"
        pipe._detect_frame = lambda _frame: []

        clock_lock = threading.Lock()
        fake_now = [1239.0]

        def _fake_mono() -> float:
            with clock_lock:
                return fake_now[0]

        def _set_now(val: float) -> None:
            with clock_lock:
                fake_now[0] = val

        rules._last_arming_mode = "home"
        rules._no_person_since = 1000.0
        rules._last_eval_ts = 1239.0
        pipe._last_eval_mono = 1239.0

        gap_spy = MagicMock(wraps=rules.reset_tracking_after_gap)
        rules.reset_tracking_after_gap = gap_spy
        real_monotonic = time.monotonic

        try:
            with (
                patch("vision.pipeline.time.monotonic", side_effect=_fake_mono),
                patch("vision.rules.time.monotonic", side_effect=_fake_mono),
            ):
                pipe.start()
                self.assertTrue(self._wait_for(lambda: cam.reads >= 1, timeout=1.5))

                # Advance to warning window (elapsed=240.2s, remaining=59.8s).
                t_wall_start = real_monotonic()
                _set_now(1240.2)
                self.assertTrue(tts_entered.wait(timeout=1.5))
                self.assertTrue(rules._pre_off_warned)
                self.assertIn("将自动切换离家模式", store.snapshot()["vision_status"]["last_summary"])

                # While warning TTS is still blocked (>5s wall-equivalent), advance fake time by 7s in <=2s steps.
                for step_t in (1241.5, 1243.0, 1244.5, 1246.0, 1247.5):
                    prev_reads = cam.reads
                    _set_now(step_t)
                    self.assertTrue(self._wait_for(lambda r=prev_reads: cam.reads > r, timeout=1.5))
                self.assertLess(real_monotonic() - t_wall_start, 2.0)
                self.assertFalse(tts_release.is_set())
                gap_spy.assert_not_called()
                self.assertTrue(rules._pre_off_warned)
                self.assertIn("将自动切换离家模式", store.snapshot()["vision_status"]["last_summary"])

                # Continue advancing fake clock to 60s after warning -> auto_leave fires cleanly.
                cur_t = 1247.5
                while cur_t < 1301.0:
                    cur_t = min(1301.0, cur_t + 2.0)
                    prev_reads = cam.reads
                    _set_now(cur_t)
                    self.assertTrue(self._wait_for(lambda r=prev_reads: cam.reads > r, timeout=1.5))

                self.assertTrue(
                    self._wait_for(lambda: ("scene.leave_home", "vision:auto_leave") in scene_calls, timeout=1.5)
                )
                gap_spy.assert_not_called()
                self.assertIn("自动切换离家模式", store.snapshot()["vision_status"]["last_summary"])
                self.assertNotIn("将自动切换离家模式", store.snapshot()["vision_status"]["last_summary"])
        finally:
            tts_release.set()
            pipe.wait_tts_idle(timeout=2.0)
            pipe.stop()
            dispatcher.close(timeout=2.0)

        self.assertFalse(dispatcher.tts_stats()["thread_alive"])
        self.assertFalse(pipe._tts_worker.stats()["thread_alive"])

    def test_stream_gap_excludes_trigger_duration_resets_on_real_gap_and_clears_last_summary(self) -> None:
        from vision.rules import Detection

        cfg = deep_merge(
            load_config(APP_DIR, picoclaw_dir=None, modelbest_dir=None, include_local=False),
            {
                "vision": {
                    "idle_fps": 100,
                    "active_fps": 100,
                    "motion": {"enabled": False},
                    "schedule": {"quiet_hours_enabled": False},
                    "rules": {
                        "welcome_home": {"enabled": False},
                        "pet_on_sofa": {"enabled": False},
                        "fall_guard": {"enabled": False},
                        "auto_leave": {
                            "enabled": True,
                            "threshold_s": 300.0,
                            "pre_off_warn_s": 60.0,
                            "person_confirm_s": 2.0,
                            "cooldown_s": 600.0,
                            "scene_id": "scene.leave_home",
                        },
                    },
                }
            },
        )
        store = StateStore(cfg)
        bus = EventBus()
        rules = SpatialRuleEngine(cfg)
        tools = MagicMock()
        vlm = SlowFakeVLM(delay=0.01)

        clock_lock = threading.Lock()
        fake_now = [2239.0]

        def _fake_mono() -> float:
            with clock_lock:
                return fake_now[0]

        def _set_now(val: float) -> None:
            with clock_lock:
                fake_now[0] = val

        def _advance_now(delta: float) -> None:
            with clock_lock:
                fake_now[0] += delta

        def _sync_slow_speak(_text: str, priority: str = "normal", prompt_id: str = ""):
            del priority
            if prompt_id == "auto_leave_warning":
                # Simulate a >5s trigger/dispatch duration inside _handle_trigger.
                _advance_now(5.5)
            return {"ok": True}

        tts = MagicMock()
        tts.speak.side_effect = _sync_slow_speak
        dispatcher = AlertDispatcher(
            store,
            tts_router=tts,
            cfg_getter=lambda: cfg,
            async_tts=False,
        )
        pipe = VisionPipeline(
            cfg,
            rules,
            vlm,
            tools,
            tts,
            store,
            bus,
            alert_dispatcher=dispatcher,
            async_tts=False,
        )

        stall_next_read = threading.Event()
        current_dets: list[Detection] = []
        dets_lock = threading.Lock()

        def _read_frame(_i: int):
            if stall_next_read.is_set():
                stall_next_read.clear()
                _advance_now(6.5)
            return _make_frame(120)

        def _detect(_frame):
            with dets_lock:
                return list(current_dets)

        cam = FakeCam(_read_frame)
        pipe._cam = cam
        pipe._detector_mode = "npu"
        pipe._detect_frame = _detect

        rules._last_arming_mode = "home"
        rules._no_person_since = 2000.0
        rules._last_eval_ts = 2239.0
        pipe._last_eval_mono = 2239.0

        gap_spy = MagicMock(wraps=rules.reset_tracking_after_gap)
        rules.reset_tracking_after_gap = gap_spy

        try:
            with (
                patch("vision.pipeline.time.monotonic", side_effect=_fake_mono),
                patch("vision.rules.time.monotonic", side_effect=_fake_mono),
            ):
                pipe.start()
                self.assertTrue(self._wait_for(lambda: cam.reads >= 1, timeout=1.5))

                # Part A: trigger callback advances clock by 5.5s (>5.0s gap_limit).
                # Next frame (+0.5s after callback finishes) must NOT trigger stream_gap reset.
                _set_now(2240.2)
                self.assertTrue(self._wait_for(lambda: rules._pre_off_warned, timeout=1.5))
                prev_reads = cam.reads
                _advance_now(0.5)
                self.assertTrue(self._wait_for(lambda r=prev_reads: cam.reads > r, timeout=1.5))
                gap_spy.assert_not_called()
                self.assertTrue(rules._pre_off_warned)
                self.assertIn("将自动切换离家模式", store.snapshot()["vision_status"]["last_summary"])

                # Part B: genuine 6.5s camera stall triggers stream_gap reset & clears last_summary.
                prev_reads = cam.reads
                stall_next_read.set()
                self.assertTrue(self._wait_for(lambda r=prev_reads: cam.reads > r, timeout=1.5))
                self.assertTrue(self._wait_for(lambda: gap_spy.call_count == 1, timeout=1.5))
                self.assertEqual(gap_spy.call_args.kwargs.get("reason"), "stream_gap")
                self.assertFalse(rules._pre_off_warned)
                self.assertEqual(store.snapshot()["vision_status"]["last_summary"], "")
                self.assertAlmostEqual(
                    store.snapshot()["vision_status"]["auto_leave_remaining_s"],
                    300.0,
                    places=1,
                )

                # Part C: re-enter warning, then confirmed person return clears stale last_summary.
                cur_t = _fake_mono()
                rules._no_person_since = cur_t - 240.5
                prev_reads = cam.reads
                _advance_now(0.5)
                self.assertTrue(self._wait_for(lambda r=prev_reads: cam.reads > r, timeout=1.5))
                self.assertTrue(self._wait_for(lambda: rules._pre_off_warned, timeout=1.5))
                self.assertIn("将自动切换离家模式", store.snapshot()["vision_status"]["last_summary"])

                with dets_lock:
                    current_dets[:] = [Detection("person", 0.92, (0.1, 0.2, 0.4, 0.9))]
                for _ in range(3):
                    prev_reads = cam.reads
                    _advance_now(1.0)
                    self.assertTrue(self._wait_for(lambda r=prev_reads: cam.reads > r, timeout=1.5))
                self.assertTrue(self._wait_for(lambda: not rules._pre_off_warned, timeout=1.5))
                self.assertEqual(store.snapshot()["vision_status"]["last_summary"], "")
        finally:
            pipe.stop()
            dispatcher.close(timeout=2.0)

    def test_clear_stale_warning_summary_does_not_clobber_newer_rule_summary(self) -> None:
        vlm = SlowFakeVLM(delay=0.01)
        pipe, store, _bus = self._make_pipeline(vlm)

        warn_version = pipe._update_vision_summary(
            "auto_leave_warning", last_summary="将于 60 秒后自动切换离家模式"
        )
        pipe._update_vision_summary("fall_guard", last_summary="疑似跌倒看护告警")

        # Stale precomputed version must not clear a newer rule summary.
        self.assertFalse(
            pipe.clear_stale_warning_summary(reason="stream_gap", expected_version=warn_version)
        )
        self.assertEqual(store.snapshot()["vision_status"]["last_summary"], "疑似跌倒看护告警")

        # Even unconditional clears must respect the newer owner.
        self.assertFalse(pipe.clear_stale_warning_summary(reason="stream_gap"))
        self.assertEqual(store.snapshot()["vision_status"]["last_summary"], "疑似跌倒看护告警")
        self.assertEqual(pipe._last_summary_rule_id, "fall_guard")

        pipe._update_vision_summary("auto_leave", last_summary="已自动切换离家模式")
        self.assertFalse(pipe.clear_stale_warning_summary(reason="activity"))
        self.assertEqual(store.snapshot()["vision_status"]["last_summary"], "已自动切换离家模式")

        # Genuine stale auto_leave_warning summaries still clear.
        pipe._update_vision_summary(
            "auto_leave_warning", last_summary="将于 30 秒后自动切换离家模式"
        )
        self.assertTrue(pipe.clear_stale_warning_summary(reason="activity"))
        self.assertEqual(store.snapshot()["vision_status"]["last_summary"], "")
        self.assertEqual(pipe._last_summary_rule_id, "")

    def test_clear_stale_warning_summary_concurrent_new_rule_write_is_preserved(self) -> None:
        vlm = SlowFakeVLM(delay=0.01)
        pipe, store, _bus = self._make_pipeline(vlm)
        for i in range(20):
            pipe._update_vision_summary(
                "auto_leave_warning", last_summary="将于 30 秒后自动切换离家模式"
            )
            barrier = threading.Barrier(2)

            def _clear() -> None:
                barrier.wait(timeout=2.0)
                pipe.clear_stale_warning_summary(reason="stream_gap")

            def _write() -> None:
                barrier.wait(timeout=2.0)
                pipe._update_vision_summary(
                    "fall_guard", last_summary=f"并发跌倒告警-{i}"
                )

            t_clear = threading.Thread(target=_clear)
            t_write = threading.Thread(target=_write)
            t_clear.start()
            t_write.start()
            t_clear.join(timeout=2.0)
            t_write.join(timeout=2.0)
            self.assertEqual(
                store.snapshot()["vision_status"]["last_summary"], f"并发跌倒告警-{i}"
            )
            self.assertEqual(pipe._last_summary_rule_id, "fall_guard")


if __name__ == "__main__":
    unittest.main()
