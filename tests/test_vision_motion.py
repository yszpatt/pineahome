"""Tests for motion detection, in-memory keyframe ring, and privacy masks."""
from pathlib import Path
import sys
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision.motion import (
    MemoryKeyframeRing,
    MotionDetector,
    apply_privacy_masks,
    extract_gray_grid,
)


class MotionAndPrivacyTests(unittest.TestCase):
    def test_static_frames_score_zero_and_sudden_change_triggers(self) -> None:
        det = MotionDetector(grid_size=(4, 4), sensitivity=0.08, settle_delay_s=1.5)
        static_grid = [0.2] * 16
        r0 = det.analyze_gray_grid(static_grid, now=0.0)
        self.assertFalse(r0.triggered)
        self.assertEqual(r0.score, 0.0)

        r1 = det.analyze_gray_grid(static_grid, now=1.0)
        self.assertEqual(r1.score, 0.0)
        self.assertEqual(r1.changed_ratio, 0.0)
        self.assertFalse(r1.triggered)
        self.assertAlmostEqual(r1.mean_luma, 0.2, places=5)

        changed = [1.0] * 16
        r2 = det.analyze_gray_grid(changed, now=1.5)
        self.assertTrue(r2.triggered)
        self.assertEqual(r2.changed_ratio, 1.0)
        self.assertGreater(r2.score, 0.5)
        self.assertGreater(r2.luma_delta, 0.5)

        # Bytes input is accepted and normalized from 0..255.
        r3 = det.analyze_gray_grid(bytes([255] * 16), now=1.6)
        self.assertFalse(r3.triggered)
        self.assertAlmostEqual(r3.mean_luma, 1.0, places=5)

    def test_settle_debounce_and_reset(self) -> None:
        det = MotionDetector(grid_size=(2, 2), sensitivity=0.08, settle_delay_s=1.5)
        det.analyze_gray_grid([0.0] * 4, now=0.0)
        r_move = det.analyze_gray_grid([1.0] * 4, now=1.0)
        self.assertTrue(r_move.triggered)
        self.assertFalse(r_move.settled)

        # Still within settle delay -> not yet settled
        r_wait = det.analyze_gray_grid([1.0] * 4, now=2.0)
        self.assertFalse(r_wait.triggered)
        self.assertFalse(r_wait.settled)

        # Past settle delay -> settled
        r_done = det.analyze_gray_grid([1.0] * 4, now=2.6)
        self.assertFalse(r_done.triggered)
        self.assertTrue(r_done.settled)

        det.reset()
        r_after = det.analyze_gray_grid([1.0] * 4, now=3.0)
        self.assertFalse(r_after.triggered)
        self.assertEqual(r_after.score, 0.0)

    def test_ring_evicts_by_frame_count_and_150kb_hard_limit(self) -> None:
        ring = MemoryKeyframeRing(max_frames=3, max_total_bytes=153600, ttl_s=60.0)
        for i in range(5):
            ok = ring.push(bytes([i]) * 1000, tag=f"f{i}", ts=1000.0 + i)
            self.assertTrue(ok)
        frames = ring.snapshot_frames(now=1004.0)
        self.assertEqual([t for t, _ in frames], ["f2", "f3", "f4"])
        stats = ring.stats(now=1004.0)
        self.assertEqual(stats["count"], 3)
        self.assertLessEqual(stats["total_bytes"], 153600)

        # Byte cap dominates when frames are large: 60KB * 2 = 120KB fits, 3rd evicts.
        ring2 = MemoryKeyframeRing(max_frames=5, max_total_bytes=153600, ttl_s=60.0)
        chunk = b"x" * 60000
        for i in range(4):
            self.assertTrue(ring2.push(chunk, tag=f"b{i}", ts=2000.0 + i))
        stats2 = ring2.stats(now=2004.0)
        self.assertEqual(stats2["count"], 2)
        self.assertLessEqual(stats2["total_bytes"], 153600)
        self.assertEqual([t for t, _ in ring2.snapshot_frames(now=2004.0)], ["b2", "b3"])

        # A single frame larger than the hard cap is rejected.
        self.assertFalse(ring2.push(b"y" * 200000, tag="huge", ts=2005.0))
        self.assertLessEqual(ring2.stats(now=2005.0)["total_bytes"], 153600)

    def test_ring_ttl_expiry_and_clear_release(self) -> None:
        ring = MemoryKeyframeRing(max_frames=3, max_total_bytes=153600, ttl_s=10.0)
        self.assertTrue(ring.push(b"abc", tag="a", ts=1000.0))
        self.assertEqual(len(ring.snapshot_frames(now=1005.0)), 1)
        self.assertEqual(ring.snapshot_frames(now=1011.0), [])
        self.assertEqual(ring.stats(now=1011.0)["count"], 0)
        self.assertEqual(ring.stats(now=1011.0)["total_bytes"], 0)

        ring.push(b"xyz", tag="b", ts=1020.0)
        self.assertEqual(ring.stats(now=1021.0)["count"], 1)
        ring.clear()
        self.assertEqual(ring.stats(now=1021.0)["count"], 0)
        self.assertEqual(ring.snapshot_frames(now=1021.0), [])

    def test_privacy_masks_paint_pixels_black_on_pil_and_draw_rect_api(self) -> None:
        img = Image.new("RGB", (100, 100), (255, 255, 255))
        out = apply_privacy_masks(img, [[0.1, 0.2, 0.5, 0.6]])
        self.assertIs(out, img)
        self.assertEqual(out.getpixel((20, 30)), (0, 0, 0))
        self.assertEqual(out.getpixel((10, 20)), (0, 0, 0))
        self.assertEqual(out.getpixel((90, 90)), (255, 255, 255))

        # maix.image-like object with draw_rect API
        calls: list[tuple] = []

        class FakeMaixImage:
            def width(self):
                return 100

            def height(self):
                return 50

            def make_color(self, rgb):
                return rgb

            def draw_rect(self, x, y, w, h, color, thickness=1):
                calls.append((x, y, w, h, color, thickness))

        fake = FakeMaixImage()
        apply_privacy_masks(fake, [[0.1, 0.2, 0.5, 0.6]])
        self.assertEqual(len(calls), 1)
        x, y, w, h, color, thickness = calls[0]
        self.assertEqual((x, y, w, h, thickness), (10, 10, 40, 20, -1))
        self.assertEqual(color, (0, 0, 0))

        calls.clear()

        class ZeroSizeMaixImage(FakeMaixImage):
            def width(self):
                return 0

            def height(self):
                return 0

        apply_privacy_masks(ZeroSizeMaixImage(), [[0.1, 0.2, 0.5, 0.6]])
        self.assertEqual(calls, [])

    def test_extract_gray_grid_from_pil_image(self) -> None:
        img = Image.new("RGB", (64, 48), (255, 255, 255))
        grid = extract_gray_grid(img, (8, 6))
        self.assertEqual(len(grid), 48)
        self.assertTrue(all(v > 0.9 for v in grid))

    def test_ring_apply_config_trims_over_limit_frames(self) -> None:
        ring = MemoryKeyframeRing(max_frames=3, max_total_bytes=153600, ttl_s=60.0)
        for i in range(3):
            ring.push(bytes([i + 1]) * 100, tag=f"f{i}", ts=100.0 + i)
        self.assertEqual(ring.stats(now=102.0)["count"], 3)
        ring.apply_config(max_frames=1, max_total_bytes=153600, now=102.0)
        stats = ring.stats(now=102.0)
        self.assertEqual(stats["count"], 1)
        self.assertEqual([t for t, _ in ring.snapshot_frames(now=102.0)], ["f2"])


if __name__ == "__main__":
    unittest.main()
