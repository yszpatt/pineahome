"""Tests for async VisionPipeline priority queue, privacy cleanup, dedup, and motion fallback."""
import io
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import MagicMock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import APP_DIR, deep_merge, load_config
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


if __name__ == "__main__":
    unittest.main()
