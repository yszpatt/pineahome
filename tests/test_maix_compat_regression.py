"""Host-side regression tests for real MaixCAM2 maix.image.Image API quirks."""
from pathlib import Path
import sys
import types
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision.motion import apply_privacy_masks
from vision.pipeline import VisionPipeline


class _EncodedImage:
    def to_bytes(self):
        return b"\xff\xd8fake-jpeg\xff\xd9"


class _MaixLikeFrame:
    """Mimics maix.image.Image: callable size/mode methods, save, to_jpeg, no convert."""

    def __init__(self) -> None:
        self.quality = None

    def size(self):
        return (640, 480)

    def mode(self):
        return "RGB"

    def save(self, *args, **kwargs):
        raise AssertionError("PIL save should not be used for maix-like frames")

    def width(self):
        return 640

    def height(self):
        return 480

    def to_jpeg(self, quality=70):
        self.quality = quality
        return _EncodedImage()


class MaixCompatRegressionTests(unittest.TestCase):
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
                calls.append((x, y, w, h, color.rgb, thickness))

        try:
            img = StrictMaixImage()
            out = apply_privacy_masks(img, [[0.1, 0.2, 0.5, 0.6]])
            self.assertIs(out, img)
        finally:
            self._restore_fake_maix(old_maix, old_image)

        self.assertEqual(calls, [(10, 10, 40, 20, (0, 0, 0), -1)])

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


if __name__ == "__main__":
    unittest.main()
