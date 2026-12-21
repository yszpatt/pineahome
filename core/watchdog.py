"""System health telemetry, thermal throttling hysteresis, and offline degradation watchdog."""
import logging
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any

from core.event_bus import EventBus
from core.state_store import StateStore

logger = logging.getLogger(__name__)

_PREV_CPU: tuple[int, int] | None = None


def _read_text(path: str | Path, default: str = "") -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return default


def _fmt_bytes(n: int | float) -> str:
    if n >= 1024 ** 3:
        return f"{n / (1024 ** 3):.1f}G"
    if n >= 1024 ** 2:
        return f"{n / (1024 ** 2):.0f}M"
    return f"{n / 1024:.0f}K"


def _sample_cpu_percent() -> float:
    global _PREV_CPU
    raw = _read_text("/proc/stat")
    if not raw:
        return 0.0
    parts = [int(x) for x in raw.splitlines()[0].split()[1:] if x.isdigit()]
    if len(parts) < 4:
        return 0.0
    idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
    total = sum(parts)
    if _PREV_CPU is None:
        _PREV_CPU = (idle, total)
        return 0.0
    prev_idle, prev_total = _PREV_CPU
    _PREV_CPU = (idle, total)
    dt = total - prev_total
    di = idle - prev_idle
    if dt <= 0:
        return 0.0
    return max(0.0, min(100.0, (dt - di) * 100.0 / dt))


def _sample_linux_memory() -> tuple[int, int]:
    """Read RAM via maix.sys.memory_info() if present, else /proc/meminfo."""
    try:
        from maix import sys as msys  # type: ignore

        mem = msys.memory_info()
        return int(mem.get("used", 0)), int(mem.get("total", 0))
    except Exception:
        pass

    meminfo = _read_text("/proc/meminfo")
    if not meminfo:
        return 0, 0
    vals: dict[str, int] = {}
    for line in meminfo.splitlines():
        if ":" not in line:
            continue
        k, rest = line.split(":", 1)
        toks = rest.strip().split()
        if toks and toks[0].isdigit():
            vals[k] = int(toks[0]) * 1024
    total = vals.get("MemTotal", 0)
    avail = vals.get("MemAvailable", vals.get("MemFree", 0))
    used = max(0, total - avail)
    return used, total


def _sample_cmm_memory() -> tuple[int, int]:
    try:
        from maix import sys as msys  # type: ignore

        mem = msys.memory_info()
        return int(mem.get("cmm_used", 0)), int(mem.get("cmm_total", 0))
    except Exception:
        return 0, 0


def _iface_ip(iface: str) -> str:
    try:
        out = subprocess.check_output(
            ["ip", "-4", "-o", "addr", "show", "dev", iface],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=1.5,
        )
        for tok in out.split():
            if "/" in tok and tok[0].isdigit():
                return tok.split("/", 1)[0]
    except Exception:
        pass
    return "-"


def collect_system_health() -> dict[str, Any]:
    """Collect hardware telemetry safely on MaixCAM2 or host Linux."""
    cpu_pct = _sample_cpu_percent()
    temp_raw = _read_text("/sys/class/thermal/thermal_zone0/temp", "0")
    soc_temp = int(temp_raw) / 1000.0 if temp_raw.isdigit() else 0.0

    ram_used, ram_total = _sample_linux_memory()
    ram_pct = (ram_used * 100.0 / ram_total) if ram_total > 0 else 0.0
    ram_str = f"{_fmt_bytes(ram_used)}/{_fmt_bytes(ram_total)}" if ram_total > 0 else "-/-"

    cmm_used, cmm_total = _sample_cmm_memory()
    cmm_pct = (cmm_used * 100.0 / cmm_total) if cmm_total > 0 else 0.0
    cmm_str = f"{_fmt_bytes(cmm_used)}/{_fmt_bytes(cmm_total)}" if cmm_total > 0 else "-/-"

    try:
        du = shutil.disk_usage("/")
        disk_pct = (du.used * 100.0 / du.total) if du.total > 0 else 0.0
    except OSError:
        disk_pct = 0.0

    v_uv = _read_text("/sys/class/power_supply/cw2015-battery/voltage_now", "0")
    bat_v = int(v_uv) / 1_000_000.0 if v_uv.isdigit() else 0.0
    bat_pct = _read_text("/sys/class/power_supply/cw2015-battery/capacity", "-")

    wlan_ip = _iface_ip("wlan0")

    return {
        "cpu_pct": round(cpu_pct, 1),
        "soc_temp": round(soc_temp, 1),
        "ram_pct": round(ram_pct, 1),
        "ram_str": ram_str,
        "cmm_pct": round(cmm_pct, 1),
        "cmm_str": cmm_str,
        "disk_pct": round(disk_pct, 1),
        "bat_v": round(bat_v, 3),
        "bat_pct": bat_pct,
        "wlan_ip": wlan_ip,
        "ts": time.time(),
    }


class ThermalPolicy:
    """Hysteresis-based thermal throttle state machine."""

    def __init__(self, throttle_c: float = 78.0, recover_c: float = 70.0) -> None:
        if recover_c >= throttle_c:
            raise ValueError("recover_c must be less than throttle_c")
        self.throttle_c = float(throttle_c)
        self.recover_c = float(recover_c)
        self.throttled = False

    def evaluate(self, soc_temp_c: float) -> bool:
        if not self.throttled and soc_temp_c >= self.throttle_c:
            self.throttled = True
        elif self.throttled and soc_temp_c <= self.recover_c:
            self.throttled = False
        return self.throttled


def compute_degrade_tier(ha_connected: bool, vlm_configured: bool, vlm_degraded: bool) -> str:
    """Compute 3-tier operating mode: 'online', 'lan_only', or 'offline'."""
    if not ha_connected:
        return "offline"
    if vlm_configured and not vlm_degraded:
        return "online"
    return "lan_only"


class SystemWatchdog:
    """Background monitor publishing health snapshots and thermal/network states."""

    def __init__(
        self,
        cfg: dict[str, Any],
        state_store: StateStore,
        event_bus: EventBus,
        vlm_client: Any = None,
    ) -> None:
        wd_cfg = cfg.get("watchdog", {})
        self.interval_s = max(1.0, float(wd_cfg.get("health_interval_s", 3.0)))
        self.thermal = ThermalPolicy(
            throttle_c=float(wd_cfg.get("temp_throttle_c", 78.0)),
            recover_c=float(wd_cfg.get("temp_recover_c", 70.0)),
        )
        self.ram_warn_pct = float(wd_cfg.get("ram_warn_pct", 85.0))
        self.cmm_warn_pct = float(wd_cfg.get("cmm_warn_pct", 85.0))
        ai_cfg = cfg.get("ai", {})
        if vlm_client is not None:
            self.vlm_configured = bool(getattr(vlm_client, "configured", False))
        else:
            self.vlm_configured = bool(
                ai_cfg.get("api_base")
                and (ai_cfg.get("api_key") or ai_cfg.get("auth_mode") == "modelbest_devsig")
            )

        self.store = state_store
        self.bus = event_bus
        self.vlm_client = vlm_client

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._was_throttled = False

    def apply_config(self, cfg: dict[str, Any], vlm_client: Any = None) -> None:
        """Hot-reload watchdog polling and thermal/warning thresholds."""
        wd_cfg = cfg.get("watchdog", {})
        self.interval_s = max(1.0, float(wd_cfg.get("health_interval_s", 3.0)))
        self.thermal.throttle_c = float(wd_cfg.get("temp_throttle_c", 78.0))
        self.thermal.recover_c = float(wd_cfg.get("temp_recover_c", 70.0))
        self.ram_warn_pct = float(wd_cfg.get("ram_warn_pct", 85.0))
        self.cmm_warn_pct = float(wd_cfg.get("cmm_warn_pct", 85.0))
        if vlm_client is not None:
            self.vlm_client = vlm_client
            self.vlm_configured = bool(getattr(vlm_client, "configured", False))
        else:
            ai_cfg = cfg.get("ai", {})
            self.vlm_configured = bool(
                ai_cfg.get("api_base")
                and (ai_cfg.get("api_key") or ai_cfg.get("auth_mode") == "modelbest_devsig")
            )

    def poll_once(self) -> dict[str, Any]:
        health = collect_system_health()
        throttled = self.thermal.evaluate(float(health["soc_temp"]))
        vlm_degraded = bool(getattr(self.vlm_client, "last_degraded", False))
        tier = compute_degrade_tier(
            ha_connected=self.store.is_ha_connected(),
            vlm_configured=self.vlm_configured,
            vlm_degraded=vlm_degraded,
        )
        health["throttled"] = throttled
        health["degrade_tier"] = tier

        self.store.update_health(health)
        self.bus.publish("system.health", health)

        if throttled and not self._was_throttled:
            self.store.push_alert(
                "高温降频保护",
                f"SoC 温度达 {health['soc_temp']:.1f}℃，视觉检测已自动降帧降温",
                severity="warning",
                source="watchdog",
            )
        self._was_throttled = throttled
        return health

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="pinea-watchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll_once()
            except Exception:
                logger.exception("Watchdog poll failed")
            self._stop.wait(self.interval_s)
