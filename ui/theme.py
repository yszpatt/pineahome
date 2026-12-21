"""Warm Nordic Ceramic theme, large-scale 2.4-inch typography, AssetCache, and HitMap."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

FONT_PATH_CN = "/maixapp/share/font/SourceHanSansCN-Regular.otf"

# Ergonomic font scale for 2.4" 640x480 physical display (333 PPI -> >= 19px everywhere)
FONT_XS = "cn_19"
FONT_SM = "cn_22"
FONT_MD = "cn_26"
FONT_LG = "cn_30"
FONT_XL = "cn_36"
FONT_HERO_VAL = "cn_56"
FONT_STANDBY = "cn_120"
FONT_CN = FONT_MD

FONT_SIZES: dict[str, int] = {
    FONT_XS: 19,
    FONT_SM: 22,
    FONT_MD: 26,
    FONT_LG: 30,
    FONT_XL: 36,
    FONT_HERO_VAL: 56,
    FONT_STANDBY: 120,
}


def hero_icon_name(dev: dict[str, Any], is_active: bool) -> str:
    """Return the 52x52 hero sprite icon name for a device."""
    base = device_icon_name(dev, is_active)
    if base.startswith("ic_"):
        return f"ic_hero_{base[3:]}"
    return base

DEFAULT_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets" / "ui"

# Warm Nordic Ceramic palette
RGB_CANVAS = (240, 236, 228)
RGB_CARD = (255, 255, 255)
RGB_CARD_BORDER = (218, 211, 198)
RGB_STONE = (232, 226, 215)
RGB_TRACK = (216, 209, 196)

RGB_INK = (26, 29, 36)
RGB_INK_SUB = (106, 100, 92)
RGB_INK_MUTED = (146, 139, 130)

RGB_WHITE = (255, 255, 255)
RGB_WHITE_SUB = (242, 246, 252)

RGB_AMBER = (224, 134, 8)
RGB_BLUE = (24, 126, 214)
RGB_TEAL = (20, 148, 110)
RGB_PLUM = (78, 60, 122)
RGB_DANGER = (214, 46, 56)

# Dark standby screen text colors
RGB_STANDBY_BG = (16, 19, 25)
RGB_STANDBY_TEXT = (244, 240, 234)
RGB_STANDBY_SUB = (168, 162, 152)

# Compatibility aliases
RGB_BG = RGB_CANVAS
RGB_TEXT = RGB_INK
RGB_TEXT_SUB = RGB_INK_SUB
RGB_TEXT_MUTED = RGB_INK_MUTED
RGB_CYAN = RGB_BLUE
RGB_GREEN = RGB_TEAL
RGB_YELLOW = RGB_AMBER
RGB_RED = RGB_DANGER
RGB_PURPLE = RGB_PLUM


def _c(rgb: tuple[int, int, int]) -> Any:
    from maix import image  # type: ignore

    return image.Color.from_rgb(rgb[0], rgb[1], rgb[2])


def _make_color(img: Any, rgb: tuple[int, int, int]) -> Any:
    maker = getattr(img, "make_color", None)
    if callable(maker):
        return maker(rgb)
    return _c(rgb)


def _measure_text(img: Any, text: str, font: str, scale: float = 1.0) -> tuple[int, int]:
    measurer = getattr(img, "measure_text", None)
    if callable(measurer):
        return measurer(text, font=font, scale=scale)
    from maix import image  # type: ignore

    sz = image.string_size(text, scale=scale, font=font)
    return int(sz.width()), int(sz.height())


def load_fonts() -> None:
    """Register native pixel sizes of SourceHanSansCN so text renders crisp at scale=1.0."""
    from maix import image  # type: ignore

    for name, px in FONT_SIZES.items():
        image.load_font(name, FONT_PATH_CN, size=px)
    image.set_default_font(FONT_MD)


class AssetCache:
    """Loads pre-rendered RGBA PNG UI sprites once and caches them by stem name."""

    def __init__(
        self,
        assets_dir: Path | str | None = None,
        loader: Callable[[Path], Any] | None = None,
    ) -> None:
        self.assets_dir = Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR
        self._loader = loader
        self._cache: dict[str, Any] = {}

    def get(self, name: str) -> Any | None:
        if name in self._cache:
            return self._cache[name]
        path = self.assets_dir / f"{name}.png"
        if not path.is_file():
            self._cache[name] = None
            return None
        try:
            if self._loader is not None:
                sprite = self._loader(path)
            else:
                from maix import image  # type: ignore

                sprite = image.load(str(path), image.Format.FMT_RGBA8888)
            self._cache[name] = sprite
            return sprite
        except Exception:
            self._cache[name] = None
            return None

    def preload_all(self) -> int:
        if not self.assets_dir.is_dir():
            return 0
        loaded = 0
        for p in sorted(self.assets_dir.glob("*.png")):
            if self.get(p.stem) is not None:
                loaded += 1
        return loaded


def in_rect(pos: tuple[int, int] | list[int] | None, rect: tuple[int, int, int, int]) -> bool:
    if not pos:
        return False
    x, y = int(pos[0]), int(pos[1])
    rx, ry, rw, rh = rect
    return rx <= x <= rx + rw and ry <= y <= ry + rh


@dataclass(frozen=True)
class HitTarget:
    rect: tuple[int, int, int, int]
    action: str
    payload: Any = None


class HitMap:
    """Per-frame interactive hit-target registry eliminating UI/touch drift."""

    def __init__(self) -> None:
        self._targets: list[HitTarget] = []

    def clear(self) -> None:
        self._targets.clear()

    def add(self, rect: tuple[int, int, int, int], action: str, payload: Any = None) -> None:
        self._targets.append(HitTarget(rect=rect, action=action, payload=payload))

    def hit_test(self, pos: tuple[int, int] | list[int] | None) -> HitTarget | None:
        for target in reversed(self._targets):
            if in_rect(pos, target.rect):
                return target
        return None

    @property
    def targets(self) -> list[HitTarget]:
        return list(self._targets)


def draw_sprite(
    img: Any,
    assets: AssetCache | None,
    name: str,
    x: int,
    y: int,
    fallback_rect: tuple[int, int, int, int] | None = None,
    fallback_rgb: tuple[int, int, int] = RGB_CARD,
) -> bool:
    sprite = assets.get(name) if assets is not None else None
    if sprite is not None:
        img.draw_image(x, y, sprite)
        return True
    if fallback_rect is not None:
        fx, fy, fw, fh = fallback_rect
        img.draw_rect(fx, fy, fw, fh, _make_color(img, fallback_rgb), thickness=-1)
    return False


def draw_text(
    img: Any,
    x: int,
    y: int,
    text: str,
    color: tuple[int, int, int] = RGB_INK,
    font: str = FONT_MD,
    scale: float = 1.0,
) -> None:
    img.draw_string(x, y, text, _make_color(img, color), scale=scale, font=font)


def draw_right(
    img: Any,
    right_x: int,
    y: int,
    text: str,
    color: tuple[int, int, int] = RGB_INK,
    font: str = FONT_SM,
    scale: float = 1.0,
) -> None:
    w, _ = _measure_text(img, text, font=font, scale=scale)
    img.draw_string(right_x - w, y, text, _make_color(img, color), scale=scale, font=font)


def draw_center_text(
    img: Any,
    rect: tuple[int, int, int, int],
    text: str,
    color: tuple[int, int, int] = RGB_INK,
    font: str = FONT_SM,
    y_offset: int = -2,
) -> None:
    rx, ry, rw, rh = rect
    w, h = _measure_text(img, text, font=font, scale=1.0)
    tx = rx + max(2, (rw - w) // 2)
    ty = ry + max(0, (rh - h) // 2 + y_offset)
    img.draw_string(tx, ty, text, _make_color(img, color), scale=1.0, font=font)


def draw_wrapped_text(
    img: Any,
    x: int,
    y: int,
    max_w: int,
    text: str,
    color: tuple[int, int, int] = RGB_INK,
    font: str = FONT_SM,
    max_lines: int = 3,
    line_step: int = 28,
) -> None:
    if not text:
        return
    lines: list[str] = []
    cur = ""
    for ch in text:
        if ch == "\n":
            lines.append(cur)
            cur = ""
            continue
        cand = cur + ch
        w, _ = _measure_text(img, cand, font=font, scale=1.0)
        if w > max_w and cur:
            lines.append(cur)
            cur = ch
        else:
            cur = cand
    if cur:
        lines.append(cur)
    for idx, ln in enumerate(lines[:max_lines]):
        img.draw_string(x, y + idx * line_step, ln, _make_color(img, color), scale=1.0, font=font)


def draw_bar(
    img: Any,
    x: int,
    y: int,
    w: int,
    h: int,
    pct: float,
    color: tuple[int, int, int] | None = None,
) -> None:
    pct = max(0.0, min(100.0, float(pct)))
    if color is None:
        color = RGB_TEAL if pct < 60 else (RGB_AMBER if pct < 85 else RGB_DANGER)
    img.draw_rect(x, y, w, h, _make_color(img, RGB_TRACK), thickness=-1)
    fw = int(w * pct / 100.0)
    if pct > 0 and fw < 2:
        fw = 2
    if fw > 0:
        img.draw_rect(x, y, fw, h, _make_color(img, color), thickness=-1)


def draw_pill_button(
    img: Any,
    assets: AssetCache | None,
    rect: tuple[int, int, int, int],
    label: str,
    sprite_name: str,
    text_color: tuple[int, int, int] = RGB_INK,
    font: str = FONT_SM,
    fallback_rgb: tuple[int, int, int] = RGB_STONE,
) -> None:
    draw_sprite(img, assets, sprite_name, rect[0], rect[1], fallback_rect=rect, fallback_rgb=fallback_rgb)
    draw_center_text(img, rect, label, color=text_color, font=font)


def device_theme(dtype: str, state: str) -> tuple[str, tuple[int, int, int], bool]:
    """Return (theme_key, accent_rgb, is_active) for a smart-home entity."""
    st = str(state or "").lower()
    if dtype == "light":
        on = st == "on"
        return ("amber" if on else "off"), (RGB_AMBER if on else RGB_INK_MUTED), on
    if dtype == "climate":
        on = st not in ("off", "unavailable", "unknown", "")
        return ("blue" if on else "off"), (RGB_BLUE if on else RGB_INK_MUTED), on
    if dtype == "cover":
        on = st in ("open", "opening")
        return ("teal" if on else "off"), (RGB_TEAL if on else RGB_INK_MUTED), on
    if dtype == "lock":
        unlocked = st == "unlocked"
        if st == "locked":
            return "teal", RGB_TEAL, True
        if unlocked:
            return "amber", RGB_AMBER, True
        return "off", RGB_INK_MUTED, False
    if dtype == "sensor":
        return "off", RGB_INK_MUTED, False
    on = st in ("on", "open", "true", "home")
    return ("teal" if on else "off"), (RGB_TEAL if on else RGB_INK_MUTED), on


def device_icon_name(dev: dict[str, Any], is_active: bool) -> str:
    dtype = str(dev.get("type", "switch"))
    name = str(dev.get("name", "")) + str(dev.get("entity_id", ""))
    suffix = "on" if is_active else "off"
    if dtype == "light":
        if "带" in name or "ambient" in name.lower():
            return f"ic_strip_{suffix}"
        return f"ic_bulb_{suffix}"
    if dtype == "climate":
        return f"ic_ac_{suffix}"
    if dtype == "cover":
        return f"ic_curtain_{suffix}"
    if dtype == "lock":
        return f"ic_lock_{suffix}"
    return f"ic_switch_{suffix}"


def friendly_state_label(dtype: str, state: str, attrs: dict[str, Any] | None = None) -> str:
    """Translate raw Home Assistant states into concise Chinese labels."""
    attrs = attrs or {}
    st = str(state or "").lower()
    if st in ("", "unavailable", "unknown"):
        return "未连接"
    if dtype == "light":
        if st == "on":
            bright = attrs.get("brightness")
            if isinstance(bright, (int, float)):
                return f"已开 · {round(int(bright) * 100 / 255)}%"
            return "已开启"
        return "已关闭"
    if dtype == "climate":
        if st == "off":
            return "已关机"
        mode_map = {"cool": "制冷", "heat": "制热", "dry": "除湿", "fan_only": "送风", "auto": "自动"}
        tgt = attrs.get("temperature")
        m_txt = mode_map.get(st, "运行")
        return f"{m_txt} {tgt:g}°" if isinstance(tgt, (int, float)) else m_txt
    if dtype == "cover":
        return {"open": "已打开", "closed": "已合拢", "opening": "开启中", "closing": "合拢中"}.get(st, st)
    if dtype == "lock":
        return {"locked": "已上锁", "unlocked": "已解锁"}.get(st, st)
    if dtype == "binary_sensor":
        dc = str(attrs.get("device_class") or "").lower()
        if dc in ("door", "window", "opening", "garage_door"):
            return "已打开" if st == "on" else "已闭合"
        return "检测到移动" if st == "on" else "静默"
    if dtype == "sensor":
        unit = str(attrs.get("unit_of_measurement") or "").strip()
        try:
            val = float(state)
            num = f"{int(round(val))}" if abs(val - round(val)) < 0.05 else f"{val:.1f}"
        except (TypeError, ValueError):
            num = str(state)
        return f"{num} {unit}".strip() if unit else num
    return {"on": "已开启", "off": "已关闭"}.get(st, st)
