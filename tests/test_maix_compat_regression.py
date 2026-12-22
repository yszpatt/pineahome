"""Host-side regression tests for real MaixCAM2 maix.image.Image API quirks."""
from pathlib import Path
import sys
import types
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import vision.motion as motion_mod
from vision.motion import apply_privacy_masks
from vision.pipeline import VisionPipeline


class _EncodedImage:
    def to_bytes(self):
        return b"\xff\xd8fake-jpeg\xff\xd9"


class _MaixLikeFrame:
    """Mimics maix.image.Image: callable size/mode methods, save, to_jpeg, no convert."""

    def __init__(self, width=640, height=480) -> None:
        self.quality = None
        self.resized = None
        self.draw_calls = []
        self._w = width
        self._h = height

    def size(self):
        return (self._w, self._h)

    def mode(self):
        return "RGB"

    def save(self, *args, **kwargs):
        raise AssertionError("PIL save should not be used for maix-like frames")

    def width(self):
        return self._w

    def height(self):
        return self._h

    def resize(self, w, h):
        self.resized = (w, h)
        self._w = w
        self._h = h
        return self

    def draw_rect(self, x, y, w, h, color, thickness=1):
        if isinstance(color, int):
            raise TypeError("draw_rect requires maix.image.Color")
        self.draw_calls.append((x, y, w, h, color, thickness))
        return self

    def to_jpeg(self, quality=70):
        self.quality = quality
        return _EncodedImage()


class MaixCompatRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        motion_mod._mask_warn_last.clear()

    def test_maix_like_frame_uses_native_to_jpeg_not_pil_branch(self) -> None:
        frame = _MaixLikeFrame()
        owner = SimpleNamespace(privacy_masks=[])
        data = VisionPipeline._encode_frame_jpeg(owner, frame, 320, 77, False)
        self.assertEqual(data, b"\xff\xd8fake-jpeg\xff\xd9")
        self.assertEqual(frame.quality, 77)

    def _install_fake_maix_color(self):
        class FakeColor:
            def __init__(self, r, g, b):
                self.rgb = (r, g, b)
                self.via = "init"

            @classmethod
            def from_rgb(cls, r, g, b):
                obj = cls(r, g, b)
                obj.via = "from_rgb"
                return obj

        image_mod = types.ModuleType("maix.image")
        image_mod.Color = FakeColor
        maix_mod = types.ModuleType("maix")
        maix_mod.image = image_mod
        old_maix = sys.modules.get("maix")
        old_image = sys.modules.get("maix.image")
        sys.modules["maix"] = maix_mod
        sys.modules["maix.image"] = image_mod
        return FakeColor, old_maix, old_image

    def _restore_fake_maix(self, old_maix, old_image) -> None:
        if old_maix is None:
            sys.modules.pop("maix", None)
        else:
            sys.modules["maix"] = old_maix
        if old_image is None:
            sys.modules.pop("maix.image", None)
        else:
            sys.modules["maix.image"] = old_image

    def test_privacy_mask_builds_image_color_for_strict_draw_rect(self) -> None:
        FakeColor, old_maix, old_image = self._install_fake_maix_color()
        calls: list[tuple] = []

        class StrictMaixImage:
            def width(self):
                return 100

            def height(self):
                return 50

            def draw_rect(self, x, y, w, h, color, thickness=1):
                if not isinstance(color, FakeColor):
                    raise TypeError("draw_rect requires maix.image.Color")
                calls.append((x, y, w, h, color, thickness))

        try:
            img = StrictMaixImage()
            out = apply_privacy_masks(img, [[0.1, 0.2, 0.5, 0.6]])
            self.assertIs(out, img)
            apply_privacy_masks(img, [[0.1, 0.2, 0.5, 0.6]])
        finally:
            self._restore_fake_maix(old_maix, old_image)

        self.assertEqual(len(calls), 2)
        x, y, w, h, color, thickness = calls[0]
        self.assertEqual((x, y, w, h, thickness), (10, 10, 40, 20, -1))
        self.assertEqual(color.rgb, (0, 0, 0))
        self.assertEqual(color.via, "from_rgb")
        # Black Color object is cached across calls.
        self.assertIs(calls[1][4], calls[0][4])

    def test_maix_like_frame_apply_masks_end_to_end_uses_color_and_native_jpeg(self) -> None:
        FakeColor, old_maix, old_image = self._install_fake_maix_color()
        try:
            frame = _MaixLikeFrame()
            owner = SimpleNamespace(privacy_masks=[[0.0, 0.0, 0.5, 0.5]])
            data = VisionPipeline._encode_frame_jpeg(owner, frame, 320, 77, True)
        finally:
            self._restore_fake_maix(old_maix, old_image)

        self.assertEqual(data, b"\xff\xd8fake-jpeg\xff\xd9")
        self.assertEqual(frame.quality, 77)
        self.assertEqual(frame.resized, (320, 240))
        self.assertEqual(len(frame.draw_calls), 1)
        x, y, w, h, color, thickness = frame.draw_calls[0]
        self.assertEqual((x, y, w, h, thickness), (0, 0, 160, 120, -1))
        self.assertIsInstance(color, FakeColor)
        self.assertEqual(color.rgb, (0, 0, 0))

    def test_maix_like_frame_apply_masks_failure_is_fail_closed(self) -> None:
        _FakeColor, old_maix, old_image = self._install_fake_maix_color()

        class FailingMaixFrame(_MaixLikeFrame):
            def draw_rect(self, *args, **kwargs):
                raise TypeError("simulated draw_rect failure")

        try:
            frame = FailingMaixFrame()
            owner = SimpleNamespace(privacy_masks=[[0.0, 0.0, 0.5, 0.5]])
            with self.assertLogs("vision.pipeline", level="WARNING") as captured:
                data = VisionPipeline._encode_frame_jpeg(owner, frame, 320, 70, True)
        finally:
            self._restore_fake_maix(old_maix, old_image)

        self.assertIsNone(data)
        self.assertIsNone(frame.quality)
        self.assertTrue(
            any("privacy mask failed" in line for line in captured.output),
            captured.output,
        )

    def test_privacy_mask_strict_raises_runtime_error_on_failure(self) -> None:
        _FakeColor, old_maix, old_image = self._install_fake_maix_color()

        class FailingMaixImage:
            def width(self):
                return 100

            def height(self):
                return 50

            def draw_rect(self, *args, **kwargs):
                raise TypeError("simulated draw_rect failure")

        try:
            with self.assertRaises(RuntimeError):
                apply_privacy_masks(
                    FailingMaixImage(),
                    [[0.1, 0.2, 0.5, 0.6]],
                    strict=True,
                )
        finally:
            self._restore_fake_maix(old_maix, old_image)

    def test_privacy_mask_logs_warning_when_draw_rect_fails(self) -> None:
        _FakeColor, old_maix, old_image = self._install_fake_maix_color()

        class FailingMaixImage:
            def width(self):
                return 100

            def height(self):
                return 50

            def draw_rect(self, *args, **kwargs):
                raise TypeError("simulated draw_rect failure")

        try:
            with self.assertLogs("vision.motion", level="WARNING") as captured:
                apply_privacy_masks(FailingMaixImage(), [[0.1, 0.2, 0.5, 0.6]])
        finally:
            self._restore_fake_maix(old_maix, old_image)

        self.assertTrue(
            any("draw_rect privacy mask" in line for line in captured.output),
            captured.output,
        )

    def test_privacy_mask_warning_is_throttled(self) -> None:
        _FakeColor, old_maix, old_image = self._install_fake_maix_color()

        class FailingMaixImage:
            def width(self):
                return 100

            def height(self):
                return 50

            def draw_rect(self, *args, **kwargs):
                raise TypeError("simulated draw_rect failure")

        try:
            with self.assertLogs("vision.motion", level="WARNING") as captured:
                apply_privacy_masks(FailingMaixImage(), [[0.1, 0.2, 0.5, 0.6]])
                apply_privacy_masks(FailingMaixImage(), [[0.1, 0.2, 0.5, 0.6]])
        finally:
            self._restore_fake_maix(old_maix, old_image)

        mask_warnings = [line for line in captured.output if "draw_rect privacy mask" in line]
        self.assertEqual(len(mask_warnings), 1, captured.output)


if __name__ == "__main__":
    unittest.main()
