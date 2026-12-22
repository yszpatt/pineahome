"""Lightweight motion detection, in-memory keyframe ring, and privacy masks.

Strict privacy invariant: this module never writes camera frames or JPEG bytes to
disk or /tmp. All keyframe storage is in-process memory and cleared on privacy.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
import time
from typing import Any, Sequence

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MotionResult:
    """Result of analyzing one low-resolution grayscale grid frame."""

    score: float
    changed_ratio: float
    mean_luma: float
    luma_delta: float
    triggered: bool
    settled: bool
    ts: float


def _flatten_values(grid: Sequence[Any] | bytes | bytearray) -> list[float]:
    if isinstance(grid, (bytes, bytearray)):
        return [b / 255.0 for b in grid]
    vals: list[float] = []
    for item in grid:
        if isinstance(item, (list, tuple)):
            vals.extend(_flatten_values(item))
        else:
            try:
                vals.append(float(item))
            except (TypeError, ValueError):
                vals.append(0.0)
    return vals


def coerce_gray_grid(grid: Sequence[Any] | bytes | bytearray) -> list[float]:
    """Normalize bytes (0..255) or numeric sequences into [0..1] luma values."""
    vals = _flatten_values(grid)
    if not vals:
        return []
    if max(vals) > 1.5:
        vals = [max(0.0, min(1.0, v / 255.0)) for v in vals]
    else:
        vals = [max(0.0, min(1.0, v)) for v in vals]
    return vals


def _resample_flat(vals: list[float], grid_size: tuple[int, int]) -> list[float]:
    w, h = max(1, int(grid_size[0])), max(1, int(grid_size[1]))
    target = w * h
    if len(vals) == target:
        return vals
    if not vals:
        return [0.0] * target
    out: list[float] = []
    n = len(vals)
    for idx in range(target):
        src = int(idx * n / target)
        out.append(vals[min(n - 1, max(0, src))])
    return out


def extract_gray_grid(
    frame: Any,
    grid_size: tuple[int, int] = (32, 24),
) -> list[float]:
    """Extract a tiny normalized grayscale grid from PIL, maix image, bytes, or matrix."""
    w, h = max(1, int(grid_size[0])), max(1, int(grid_size[1]))
    if frame is None:
        return [0.0] * (w * h)
    if isinstance(frame, (bytes, bytearray)):
        return _resample_flat(coerce_gray_grid(frame), (w, h))
    if isinstance(frame, (list, tuple)):
        return _resample_flat(coerce_gray_grid(frame), (w, h))

    # Pillow Image: convert to grayscale and resize in memory.
    if hasattr(frame, "convert") and hasattr(frame, "resize") and hasattr(frame, "size"):
        try:
            gray = frame.convert("L").resize((w, h))
            data = gray.tobytes() if hasattr(gray, "tobytes") else bytes(gray.getdata())
            return _resample_flat(coerce_gray_grid(data), (w, h))
        except Exception:
            pass

    # maix.image.Image style: sample pixels or resize + grayscale in memory.
    try:
        resized = frame.resize(w, h) if hasattr(frame, "resize") else frame
    except Exception:
        resized = frame
    get_pixel = getattr(resized, "get_pixel", None)
    if callable(get_pixel):
        vals: list[float] = []
        try:
            for y in range(h):
                for x in range(w):
                    px = get_pixel(x, y)
                    if isinstance(px, (list, tuple)) and len(px) >= 3:
                        vals.append((float(px[0]) + float(px[1]) + float(px[2])) / (3.0 * 255.0))
                    else:
                        vals.append(float(px) / 255.0)
            return coerce_gray_grid(vals)
        except Exception:
            pass
    for method_name in ("to_grayscale", "to_gray"):
        meth = getattr(resized, method_name, None)
        if callable(meth):
            try:
                gray = meth()
                to_bytes = getattr(gray, "to_bytes", None)
                if callable(to_bytes):
                    raw = bytes(to_bytes())
                    if raw:
                        return _resample_flat(coerce_gray_grid(raw[: w * h]), (w, h))
            except Exception:
                pass
    to_bytes = getattr(resized, "to_bytes", None)
    if callable(to_bytes):
        try:
            raw = bytes(to_bytes())
            if raw:
                return _resample_flat(coerce_gray_grid(raw), (w, h))
        except Exception:
            pass
    return [0.0] * (w * h)


class MotionDetector:
    """Frame-difference motion detector with sensitivity threshold and settle debounce."""

    def __init__(
        self,
        grid_size: tuple[int, int] = (32, 24),
        sensitivity: float = 0.08,
        settle_delay_s: float = 1.5,
    ) -> None:
        self.grid_size = (max(1, int(grid_size[0])), max(1, int(grid_size[1])))
        self.sensitivity = max(0.01, min(0.5, float(sensitivity)))
        self.settle_delay_s = max(0.0, float(settle_delay_s))
        self._prev: list[float] | None = None
        self._prev_mean: float = 0.0
        self._last_motion_ts: float | None = None

    def reset(self) -> None:
        self._prev = None
        self._prev_mean = 0.0
        self._last_motion_ts = None

    def analyze_gray_grid(
        self,
        grid: Sequence[float] | bytes | bytearray,
        now: float | None = None,
    ) -> MotionResult:
        ts = time.time() if now is None else float(now)
        if not isinstance(grid, (bytes, bytearray, list, tuple)):
            grid = extract_gray_grid(grid, self.grid_size)
        vals = _resample_flat(coerce_gray_grid(grid), self.grid_size)
        if not vals:
            return MotionResult(0.0, 0.0, 0.0, 0.0, False, False, ts)
        mean_luma = sum(vals) / len(vals)
        if self._prev is None or len(self._prev) != len(vals):
            self._prev = vals
            self._prev_mean = mean_luma
            return MotionResult(
                score=0.0,
                changed_ratio=0.0,
                mean_luma=round(mean_luma, 6),
                luma_delta=0.0,
                triggered=False,
                settled=False,
                ts=ts,
            )

        cell_thresh = 0.04
        diffs = [abs(a - b) for a, b in zip(vals, self._prev)]
        n = len(diffs)
        score = sum(diffs) / n
        changed_count = sum(1 for d in diffs if d >= cell_thresh)
        changed_ratio = changed_count / n
        luma_delta = abs(mean_luma - self._prev_mean)
        triggered = changed_ratio >= self.sensitivity
        if triggered:
            self._last_motion_ts = ts
            settled = False
        else:
            settled = (
                self._last_motion_ts is not None
                and (ts - self._last_motion_ts) >= self.settle_delay_s
            )
        self._prev = vals
        self._prev_mean = mean_luma
        return MotionResult(
            score=round(score, 6),
            changed_ratio=round(changed_ratio, 6),
            mean_luma=round(mean_luma, 6),
            luma_delta=round(luma_delta, 6),
            triggered=triggered,
            settled=settled,
            ts=ts,
        )


class MemoryKeyframeRing:
    """Thread-safe in-memory JPEG keyframe ring with hard byte/frame/TTL limits."""

    def __init__(
        self,
        max_frames: int = 3,
        max_total_bytes: int = 153600,
        ttl_s: float = 60.0,
    ) -> None:
        self.max_frames = max(1, int(max_frames))
        self.max_total_bytes = max(0, int(max_total_bytes))
        self.ttl_s = max(0.0, float(ttl_s))
        self._lock = threading.Lock()
        self._frames: list[tuple[str, bytes, float]] = []
        self._total_bytes = 0

    def _purge_locked(self, now: float) -> None:
        if self.ttl_s <= 0:
            self._frames.clear()
            self._total_bytes = 0
            return
        kept: list[tuple[str, bytes, float]] = []
        for item in self._frames:
            if now - item[2] > self.ttl_s:
                continue
            kept.append(item)
        if len(kept) != len(self._frames):
            self._frames = kept
            self._total_bytes = sum(len(item[1]) for item in kept)

    def apply_config(
        self,
        max_frames: int | None = None,
        max_total_bytes: int | None = None,
        ttl_s: float | None = None,
        now: float | None = None,
    ) -> None:
        """Update ring limits under lock and immediately trim over-limit old frames."""
        ts = time.time() if now is None else float(now)
        with self._lock:
            if max_frames is not None:
                self.max_frames = max(1, int(max_frames))
            if max_total_bytes is not None:
                self.max_total_bytes = max(0, int(max_total_bytes))
            if ttl_s is not None:
                self.ttl_s = max(0.0, float(ttl_s))
            self._purge_locked(ts)
            while self._frames and (
                len(self._frames) > self.max_frames
                or self._total_bytes > self.max_total_bytes
                or self.max_total_bytes <= 0
            ):
                _, old_data, _ = self._frames.pop(0)
                self._total_bytes -= len(old_data)

    def push(self, jpeg_bytes: bytes, tag: str = "", ts: float | None = None) -> bool:
        if not jpeg_bytes or not isinstance(jpeg_bytes, (bytes, bytearray)):
            return False
        data = bytes(jpeg_bytes)
        if self.max_total_bytes <= 0 or len(data) > self.max_total_bytes:
            return False
        now = time.time() if ts is None else float(ts)
        with self._lock:
            self._purge_locked(now)
            self._frames.append((str(tag), data, now))
            self._total_bytes += len(data)
            while self._frames and (
                len(self._frames) > self.max_frames
                or self._total_bytes > self.max_total_bytes
            ):
                _, old_data, _ = self._frames.pop(0)
                self._total_bytes -= len(old_data)
        return True

    def snapshot_frames(
        self,
        max_count: int | None = None,
        now: float | None = None,
    ) -> list[tuple[str, bytes]]:
        ts = time.time() if now is None else float(now)
        with self._lock:
            self._purge_locked(ts)
            frames = list(self._frames)
        if max_count is not None:
            count = max(0, int(max_count))
            if count == 0:
                return []
            frames = frames[-count:]
        return [(tag, bytes(data)) for tag, data, _ in frames]

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()
            self._total_bytes = 0

    def stats(self, now: float | None = None) -> dict[str, Any]:
        ts = time.time() if now is None else float(now)
        with self._lock:
            self._purge_locked(ts)
            count = len(self._frames)
            total = self._total_bytes
            tags = [item[0] for item in self._frames]
            oldest = self._frames[0][2] if self._frames else 0.0
            newest = self._frames[-1][2] if self._frames else 0.0
        return {
            "count": count,
            "frames": count,
            "total_bytes": total,
            "max_frames": self.max_frames,
            "max_total_bytes": self.max_total_bytes,
            "ttl_s": self.ttl_s,
            "tags": tags,
            "oldest_ts": oldest,
            "newest_ts": newest,
        }


_MASK_WARN_INTERVAL_S = 30.0
_mask_warn_lock = threading.Lock()
_mask_warn_last: dict[str, float] = {}
_black_color_lock = threading.Lock()
_black_color_cache: tuple[Any, Any] | None = None


def _warn_mask_failure_throttled(key: str, message: str, *args: Any) -> None:
    """Emit at most one mask-failure warning per key every 30 seconds."""
    now = time.monotonic()
    with _mask_warn_lock:
        last = _mask_warn_last.get(key)
        if last is not None and (now - last) < _MASK_WARN_INTERVAL_S:
            return
        _mask_warn_last[key] = now
    logger.warning(message, *args)


def _get_maix_black_color() -> Any:
    """Return a cached maix.image.Color(0, 0, 0), preferring Color.from_rgb."""
    global _black_color_cache
    try:
        from maix import image as _maix_image  # type: ignore
    except Exception:
        return None
    color_cls = getattr(_maix_image, "Color", None)
    if color_cls is None:
        return None
    with _black_color_lock:
        if _black_color_cache is not None and _black_color_cache[0] is color_cls:
            return _black_color_cache[1]
        try:
            from_rgb = getattr(color_cls, "from_rgb", None)
            if callable(from_rgb):
                color = from_rgb(0, 0, 0)
            else:
                color = color_cls(0, 0, 0)
        except Exception:
            return None
        _black_color_cache = (color_cls, color)
        return color


def apply_privacy_masks(
    img: Any,
    masks: list[list[float]] | None,
    *,
    strict: bool = False,
) -> Any:
    """Paint normalized privacy mask rectangles black on PIL or maix image objects.

    When strict is True and any valid mask cannot be drawn, raise RuntimeError so
    callers can fail closed instead of releasing an unmasked frame.
    """
    if img is None or not masks:
        return img
    boxes: list[tuple[float, float, float, float]] = []
    for box in masks:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in box)
        except (TypeError, ValueError):
            continue
        x1 = max(0.0, min(1.0, x1))
        y1 = max(0.0, min(1.0, y1))
        x2 = max(0.0, min(1.0, x2))
        y2 = max(0.0, min(1.0, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append((x1, y1, x2, y2))
    if not boxes:
        return img

    pil_error: str | None = None
    failed_boxes = 0
    first_error = ""
    warn_key = "draw_rect"
    warn_message = "draw_rect privacy mask failed: %s"

    # Pillow Image path
    if (
        hasattr(img, "convert")
        and not callable(getattr(img, "size", None))
        and hasattr(img, "mode")
        and hasattr(img, "load")
    ):
        try:
            from PIL import ImageDraw

            w, h = img.size
            if w <= 0 or h <= 0:
                raise ValueError(f"invalid image size {w}x{h}")
            draw = ImageDraw.Draw(img)
            mode = str(getattr(img, "mode", "")).upper()
            if mode in ("L", "1", "I", "F"):
                fill: Any = 0
            elif "A" in mode:
                fill = (0, 0, 0, 255)
            else:
                fill = (0, 0, 0)
            for x1, y1, x2, y2 in boxes:
                px1 = int(round(x1 * w))
                py1 = int(round(y1 * h))
                px2 = int(round(x2 * w))
                py2 = int(round(y2 * h))
                if px2 <= px1 or py2 <= py1:
                    failed_boxes += 1
                    if not first_error:
                        first_error = f"mask box rounded to empty rectangle: {(x1, y1, x2, y2)}"
                    continue
                draw.rectangle((px1, py1, min(w, px2) - 1, min(h, py2) - 1), fill=fill)
            if failed_boxes == 0:
                return img
        except Exception as exc:
            pil_error = str(exc)
            logger.debug("PIL privacy mask path failed (%s); trying draw_rect fallback", exc)

    # maix.image.Image / draw_rect-compatible path
    draw_rect = getattr(img, "draw_rect", None)
    if callable(draw_rect):
        w_attr = getattr(img, "width", None)
        h_attr = getattr(img, "height", None)
        try:
            w = int(w_attr() if callable(w_attr) else w_attr)
            h = int(h_attr() if callable(h_attr) else h_attr)
            if w <= 0 or h <= 0:
                raise ValueError(f"invalid image size {w}x{h}")
        except Exception as exc:
            failed_boxes = max(failed_boxes, len(boxes))
            if not first_error:
                first_error = f"unable to read image dimensions: {exc}"
            warn_key = "draw_rect_dims"
            warn_message = "draw_rect privacy mask failed: %s"
        else:
            color = _get_maix_black_color()
            if color is None:
                maker = getattr(img, "make_color", None)
                if callable(maker):
                    try:
                        color = maker((0, 0, 0))
                    except Exception:
                        color = 0
                else:
                    color = 0
            for x1, y1, x2, y2 in boxes:
                px1 = int(round(x1 * w))
                py1 = int(round(y1 * h))
                px2 = int(round(x2 * w))
                py2 = int(round(y2 * h))
                bw = px2 - px1
                bh = py2 - py1
                if bw <= 0 or bh <= 0:
                    failed_boxes += 1
                    if not first_error:
                        first_error = f"mask box rounded to empty rectangle: {(x1, y1, x2, y2)}"
                    continue
                try:
                    draw_rect(px1, py1, bw, bh, color, thickness=-1)
                except TypeError:
                    try:
                        draw_rect(px1, py1, bw, bh, color, -1)
                    except Exception as exc:
                        failed_boxes += 1
                        if not first_error:
                            first_error = str(exc)
                            warn_key = "draw_rect_fallback"
                            warn_message = "draw_rect privacy mask fallback failed: %s"
                except Exception as exc:
                    failed_boxes += 1
                    if not first_error:
                        first_error = str(exc)
    else:
        failed_boxes = len(boxes)
        if not first_error:
            first_error = pil_error or "no supported image adapter (PIL/draw_rect unavailable)"
            warn_key = "unsupported"
            warn_message = "privacy mask failed: unsupported image adapter: %s"

    if failed_boxes > 0:
        _warn_mask_failure_throttled(
            warn_key,
            warn_message,
            first_error or f"{failed_boxes}/{len(boxes)} masks not drawn",
        )
        if strict:
            raise RuntimeError(
                f"privacy mask failed for {failed_boxes}/{len(boxes)} masks: {first_error}"
            )
    return img
