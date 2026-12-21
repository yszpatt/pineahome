"""MaixCAM2 hardware controllers (lazy-imported so host tests work without maix)."""
import logging
import os
from pathlib import Path
import threading
import time
from typing import Callable

logger = logging.getLogger(__name__)

BUSY_PATH = Path("/maixapp/modelbest/run/busy")
LED_PATH = Path("/sys/class/leds/sys-heartbeat")


class BusyGuard:
    """Protect active hardware sessions against background OTA interruption."""

    def __init__(self, busy_path: Path = BUSY_PATH) -> None:
        self.busy_path = busy_path
        self._pid = str(os.getpid())

    def acquire(self) -> None:
        try:
            self.busy_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.busy_path.with_name(f"busy.{self._pid}")
            tmp.write_text(self._pid, encoding="utf-8")
            os.replace(tmp, self.busy_path)
        except OSError:
            pass

    def release(self) -> None:
        try:
            if self.busy_path.exists() and self.busy_path.read_text(encoding="utf-8").strip() == self._pid:
                self.busy_path.unlink()
        except OSError:
            pass


class FillLightController:
    """Control front fill light on B25 / PWM6 (0..100%)."""

    def __init__(self) -> None:
        self.duty = 0
        self._pwm = None

    def set_duty(self, pct: int) -> int:
        pct = max(0, min(100, int(pct)))
        if self._pwm is not None:
            try:
                self._pwm.disable()
            except Exception:
                pass
            self._pwm = None

        try:
            from maix import gpio, pinmap, pwm  # type: ignore
        except ImportError:
            self.duty = pct
            return self.duty

        if pct == 0:
            self.duty = 0
            try:
                pinmap.set_pin_function("B25", "GPIOB25")
                g = gpio.GPIO("GPIOB25", gpio.Mode.OUT)
                g.value(0)
            except Exception as exc:
                logger.debug("Fill light off warning: %s", exc)
            return self.duty

        try:
            pinmap.set_pin_function("B25", "PWM6")
            self._pwm = pwm.PWM(6, freq=1000, duty=pct, enable=True)
            self.duty = pct
        except Exception as exc:
            logger.warning("Failed to set fill light PWM: %s", exc)
            self.duty = 0
        return self.duty

    def cleanup(self) -> None:
        self.set_duty(0)


class StateLedController:
    """Control bottom status LED (A6 / sys-heartbeat): 'activity' | 'on' | 'off'."""

    def __init__(self, led_path: Path = LED_PATH) -> None:
        self.led_path = led_path
        self.mode = "activity"

    def set_mode(self, mode: str) -> str:
        if mode not in ("activity", "on", "off"):
            raise ValueError(f"Unsupported LED mode: {mode}")
        self.mode = mode
        try:
            if mode == "activity":
                (self.led_path / "trigger").write_text("activity", encoding="utf-8")
            else:
                (self.led_path / "trigger").write_text("none", encoding="utf-8")
                val = "255" if mode == "on" else "0"
                (self.led_path / "brightness").write_text(val, encoding="utf-8")
        except OSError:
            pass
        return self.mode

    def cleanup(self) -> None:
        self.set_mode("activity")


class FuncKeyHandler:
    """Classify side Func key gestures: short press, long press (>=1.2s), double press (<=0.4s)."""

    def __init__(
        self,
        on_short: Callable[[], None] | None = None,
        on_long: Callable[[], None] | None = None,
        on_double: Callable[[], None] | None = None,
        long_press_s: float = 1.2,
        double_tap_s: float = 0.4,
    ) -> None:
        self.on_short = on_short
        self.on_long = on_long
        self.on_double = on_double
        self.long_press_s = long_press_s
        self.double_tap_s = double_tap_s

        self._lock = threading.Lock()
        self._down_ts: float | None = None
        self._long_fired = False
        self._pending_timer: threading.Timer | None = None
        self._last_tap_ts: float = 0.0
        self._key_obj = None

    def start(self) -> bool:
        try:
            from maix import key as mkey  # type: ignore

            def _cb(_kid, st):
                is_pressed = st != mkey.State.KEY_RELEASED
                self.feed_state(is_pressed, now=time.monotonic())

            self._key_obj = mkey.Key(_cb)
            return True
        except Exception as exc:
            logger.info("FuncKey hardware unavailable (%s); running without physical key", exc)
            return False

    def feed_state(self, pressed: bool, now: float | None = None) -> None:
        """Process raw press/release transitions (deterministic for unit tests)."""
        ts = time.monotonic() if now is None else float(now)
        action: Callable[[], None] | None = None

        with self._lock:
            if pressed:
                if self._down_ts is None:
                    self._down_ts = ts
                    self._long_fired = False
                return

            if self._down_ts is None:
                return
            held = ts - self._down_ts
            self._down_ts = None

            if held >= self.long_press_s:
                self._cancel_pending_locked()
                self._last_tap_ts = 0.0
                self._long_fired = True
                action = self.on_long
            else:
                if self._last_tap_ts > 0.0 and (ts - self._last_tap_ts) <= self.double_tap_s:
                    self._cancel_pending_locked()
                    self._last_tap_ts = 0.0
                    action = self.on_double
                else:
                    self._last_tap_ts = ts
                    self._cancel_pending_locked()
                    timer = threading.Timer(self.double_tap_s, self._fire_short)
                    timer.daemon = True
                    self._pending_timer = timer
                    timer.start()

        if action is not None:
            self._safe_invoke(action)

    def _cancel_pending_locked(self) -> None:
        if self._pending_timer is not None:
            self._pending_timer.cancel()
            self._pending_timer = None

    def _fire_short(self) -> None:
        with self._lock:
            self._pending_timer = None
            self._last_tap_ts = 0.0
        self._safe_invoke(self.on_short)

    @staticmethod
    def _safe_invoke(cb: Callable[[], None] | None) -> None:
        if cb is None:
            return
        try:
            cb()
        except Exception:
            logger.exception("FuncKey callback error")

    def stop(self) -> None:
        with self._lock:
            self._cancel_pending_locked()
        if self._key_obj is not None:
            try:
                del self._key_obj
            except Exception:
                pass
            self._key_obj = None
