#!/usr/bin/env python3
"""Generate pre-baked 4x supersampled Warm Nordic Ceramic UI sprites for MaixCAM2 (640x480).

No PIL dependency is needed at runtime on the board: all rounded corners, soft
drop shadows, specular rims, gradients, and anti-aliased icons are baked into
exact-fit RGBA PNG sprites here on the development host.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFilter

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSET_DIR = ROOT_DIR / "assets" / "ui"

# Warm Nordic Ceramic palette
COL_BG_TOP = (245, 241, 234, 255)
COL_BG_BOT = (234, 228, 217, 255)
COL_CERAMIC = (250, 248, 244, 255)
COL_CERAMIC_BORDER = (224, 217, 206, 255)
COL_STONE = (236, 230, 220, 255)
COL_STONE_FLAT = (233, 226, 215, 255)
COL_STONE_BORDER = (218, 210, 198, 255)
COL_INK = (34, 39, 49, 255)
COL_INK_MUTED = (114, 108, 100, 255)
COL_SHADOW = (44, 38, 30, 28)
COL_MODAL_SHADOW = (26, 24, 22, 68)

GRAD_AMBER = ((240, 174, 76), (217, 141, 38))
GRAD_BLUE = ((82, 136, 206), (56, 105, 176))
GRAD_TEAL = ((52, 158, 138), (34, 125, 108))
GRAD_DANGER = ((216, 86, 74), (186, 62, 52))
GRAD_PRIVACY = ((146, 86, 174), (118, 64, 148))


def _save(img: Image.Image, name: str) -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ASSET_DIR / f"{name}.png"
    img.save(out_path, format="PNG", optimize=True)


def _rounded_rect_card(
    width: int,
    height: int,
    radius: int,
    fill_rgba: tuple[int, int, int, int],
    border_rgba: tuple[int, int, int, int] | None = None,
    border_px: int = 1,
    grad_rgb: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None,
    shadow_rgba: tuple[int, int, int, int] | None = COL_SHADOW,
    shadow_offset_y: int = 3,
    shadow_blur: int = 4,
    inner_highlight: bool = True,
) -> Image.Image:
    """Render an exact-width/height card with 4x AA rounded corners & optional shadow."""
    ss = 4
    pad = shadow_blur + abs(shadow_offset_y) + 2 if shadow_rgba else 0
    cw, ch = width * ss, height * ss
    px_pad = pad * ss

    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    # Leave small inner margin inside exact card dimensions if shadow is drawn
    margin = (shadow_blur + 1) * ss if shadow_rgba else 0
    top_margin = max(ss, margin - shadow_offset_y * ss) if shadow_rgba else 0
    bot_margin = margin + max(0, shadow_offset_y) * ss if shadow_rgba else 0
    rect_x0 = margin
    rect_y0 = top_margin
    rect_x1 = cw - margin - 1
    rect_y1 = ch - bot_margin - 1
    if rect_x1 <= rect_x0 or rect_y1 <= rect_y0:
        rect_x0, rect_y0, rect_x1, rect_y1 = 0, 0, cw - 1, ch - 1

    r_ss = min(radius * ss, (rect_x1 - rect_x0) // 2, (rect_y1 - rect_y0) // 2)

    if shadow_rgba:
        sh = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(sh)
        sy_off = shadow_offset_y * ss
        sdraw.rounded_rectangle(
            (rect_x0, rect_y0 + sy_off, rect_x1, rect_y1 + sy_off),
            radius=r_ss,
            fill=shadow_rgba,
        )
        sh = sh.filter(ImageFilter.GaussianBlur(radius=shadow_blur * ss))
        canvas = Image.alpha_composite(canvas, sh)

    body = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    if grad_rgb:
        top_c, bot_c = grad_rgb
        grad_img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        gdraw = ImageDraw.Draw(grad_img)
        span = max(1, rect_y1 - rect_y0)
        for y in range(rect_y0, rect_y1 + 1):
            t = (y - rect_y0) / span
            r = int(top_c[0] + (bot_c[0] - top_c[0]) * t)
            g = int(top_c[1] + (bot_c[1] - top_c[1]) * t)
            b = int(top_c[2] + (bot_c[2] - top_c[2]) * t)
            gdraw.line([(rect_x0, y), (rect_x1, y)], fill=(r, g, b, fill_rgba[3]))
        mask = Image.new("L", (cw, ch), 0)
        ImageDraw.Draw(mask).rounded_rectangle(
            (rect_x0, rect_y0, rect_x1, rect_y1), radius=r_ss, fill=255
        )
        body.paste(grad_img, (0, 0), mask)
    else:
        ImageDraw.Draw(body).rounded_rectangle(
            (rect_x0, rect_y0, rect_x1, rect_y1), radius=r_ss, fill=fill_rgba
        )

    if inner_highlight:
        hi_col = (255, 255, 255, 55 if grad_rgb else 110)
        ImageDraw.Draw(body).rounded_rectangle(
            (rect_x0 + ss, rect_y0 + ss, rect_x1 - ss, rect_y1 - ss),
            radius=max(ss, r_ss - ss),
            outline=hi_col,
            width=ss,
        )

    if border_rgba and border_px > 0:
        ImageDraw.Draw(body).rounded_rectangle(
            (rect_x0, rect_y0, rect_x1, rect_y1),
            radius=r_ss,
            outline=border_rgba,
            width=border_px * ss,
        )

    canvas = Image.alpha_composite(canvas, body)
    return canvas.resize((width, height), Image.Resampling.LANCZOS)


def _circle_btn(
    size: int,
    fill_rgba: tuple[int, int, int, int],
    border_rgba: tuple[int, int, int, int] | None = None,
    grad_rgb: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None,
    shadow_rgba: tuple[int, int, int, int] | None = COL_SHADOW,
) -> Image.Image:
    return _rounded_rect_card(
        width=size,
        height=size,
        radius=size // 2,
        fill_rgba=fill_rgba,
        border_rgba=border_rgba,
        border_px=1 if border_rgba else 0,
        grad_rgb=grad_rgb,
        shadow_rgba=shadow_rgba,
        shadow_offset_y=2,
        shadow_blur=3,
    )


def _gen_backgrounds() -> None:
    # 640x480 warm Nordic ceramic canvas
    bg = Image.new("RGBA", (640, 480), COL_BG_TOP)
    draw = ImageDraw.Draw(bg)
    for y in range(480):
        t = y / 479.0
        r = int(COL_BG_TOP[0] + (COL_BG_BOT[0] - COL_BG_TOP[0]) * t)
        g = int(COL_BG_TOP[1] + (COL_BG_BOT[1] - COL_BG_TOP[1]) * t)
        b = int(COL_BG_TOP[2] + (COL_BG_BOT[2] - COL_BG_TOP[2]) * t)
        draw.line([(0, y), (639, y)], fill=(r, g, b, 255))
    _save(bg, "bg_ceramic")

    # 640x480 dark midnight standby backdrop with gentle radial glow
    st = Image.new("RGBA", (640, 480), (17, 20, 26, 255))
    px = st.load()
    cx, cy = 320.0, 210.0
    max_d = math.hypot(320.0, 270.0)
    for y in range(480):
        for x in range(640):
            d = math.hypot(x - cx, (y - cy) * 1.15) / max_d
            glow = max(0.0, 1.0 - d * 1.15) ** 1.8
            r = int(17 + glow * 16)
            g = int(20 + glow * 18)
            b = int(26 + glow * 22)
            px[x, y] = (r, g, b, 255)
    _save(st, "bg_standby")


def _gen_chrome_and_home() -> None:
    # Quiet Header room dropdown pill (152x44) + vector chevron
    _save(
        _rounded_rect_card(
            152, 44, 22, COL_CERAMIC, COL_CERAMIC_BORDER, 1,
            shadow_offset_y=2, shadow_blur=2,
        ),
        "header_room_pill",
    )
    ss = 4
    ch_sz = 18
    chev = Image.new("RGBA", (ch_sz * ss, ch_sz * ss), (0, 0, 0, 0))
    cd = ImageDraw.Draw(chev)
    cd.line(
        [(4 * ss, 6 * ss), (9 * ss, 12 * ss), (14 * ss, 6 * ss)],
        fill=COL_INK, width=2 * ss, joint="curve",
    )
    _save(chev.resize((ch_sz, ch_sz), Image.Resampling.LANCZOS), "ic_chevron_down")

    # Global header circular buttons (46x46)
    _save(_circle_btn(46, COL_CERAMIC, COL_CERAMIC_BORDER), "circle_ceramic")
    _save(_circle_btn(46, COL_INK, None), "circle_ink")
    _save(_circle_btn(46, (140, 82, 168, 255), None, grad_rgb=GRAD_PRIVACY), "circle_privacy")

    # Quiet Bottom Navigation Dock (608x48) + Active Tab Pill (144x38)
    _save(
        _rounded_rect_card(
            608, 48, 24, (232, 225, 214, 248), (214, 206, 194, 255), 1,
            shadow_rgba=None, inner_highlight=False,
        ),
        "nav_bar_quiet",
    )
    _save(
        _rounded_rect_card(
            144, 38, 19, COL_CERAMIC, COL_CERAMIC_BORDER, 1,
            shadow_rgba=(44, 38, 30, 32), shadow_offset_y=2, shadow_blur=2,
        ),
        "nav_tab_quiet_on",
    )

    # P0 Left Hero Switch cards (268x234, r=26)
    _save(
        _rounded_rect_card(
            268, 234, 26, COL_CERAMIC, COL_CERAMIC_BORDER, 1,
            shadow_offset_y=4, shadow_blur=4,
        ),
        "hero_sw_off",
    )
    for tone, grad in [("amber", GRAD_AMBER), ("blue", GRAD_BLUE), ("teal", GRAD_TEAL)]:
        _save(
            _rounded_rect_card(
                268, 234, 26, (255, 255, 255, 255), None, 0,
                grad_rgb=grad, shadow_offset_y=4, shadow_blur=4,
            ),
            f"hero_sw_{tone}",
        )

    # Left Ambient Context card (268x98, r=22) - flat & quiet so P0 stays dominant
    _save(
        _rounded_rect_card(
            268, 98, 22, COL_STONE_FLAT, COL_STONE_BORDER, 1,
            shadow_rgba=None, inner_highlight=False,
        ),
        "hero_ambient",
    )

    # Hero subtle detail chip (92x34, r=17) for ON and OFF hero background
    _save(
        _rounded_rect_card(
            92, 34, 17, (255, 255, 255, 76), (255, 255, 255, 110), 1,
            shadow_rgba=None, inner_highlight=False,
        ),
        "chip_hero_dim",
    )
    _save(
        _rounded_rect_card(
            92, 34, 17, (235, 229, 219, 255), (216, 208, 196, 255), 1,
            shadow_rgba=None, inner_highlight=False,
        ),
        "chip_hero_dim_off",
    )

    # P1 Right Switch rows (328x106, r=24)
    _save(
        _rounded_rect_card(
            328, 106, 24, COL_CERAMIC, COL_CERAMIC_BORDER, 1,
            shadow_offset_y=3, shadow_blur=3,
        ),
        "row_sw_off",
    )
    for tone, grad in [("amber", GRAD_AMBER), ("blue", GRAD_BLUE), ("teal", GRAD_TEAL)]:
        _save(
            _rounded_rect_card(
                328, 106, 24, (255, 255, 255, 255), None, 0,
                grad_rgb=grad, shadow_offset_y=3, shadow_blur=3,
            ),
            f"row_sw_{tone}",
        )


def _gen_device_sheet() -> None:
    # P2 Focused Single-Device Sheet (500x326, r=28)
    _save(
        _rounded_rect_card(
            500, 326, 28, COL_CERAMIC, COL_CERAMIC_BORDER, 1,
            shadow_rgba=COL_MODAL_SHADOW, shadow_offset_y=8, shadow_blur=8,
        ),
        "modal_device",
    )
    # 84x84 Giant - / + tactile buttons
    _save(
        _rounded_rect_card(
            84, 84, 22, COL_STONE, COL_STONE_BORDER, 1,
            shadow_offset_y=3, shadow_blur=3,
        ),
        "sheet_sq_btn",
    )
    # 138x92 Preset / Cover tiles
    _save(
        _rounded_rect_card(
            138, 92, 20, COL_STONE, COL_STONE_BORDER, 1,
            shadow_rgba=None, inner_highlight=True,
        ),
        "sheet_tile_off",
    )
    for tone, grad in [("amber", GRAD_AMBER), ("teal", GRAD_TEAL), ("blue", GRAD_BLUE)]:
        _save(
            _rounded_rect_card(
                138, 92, 20, (255, 255, 255, 255), None, 0,
                grad_rgb=grad, shadow_offset_y=2, shadow_blur=3,
            ),
            f"sheet_tile_{tone}",
        )
    # 220x54 Bottom wide action button (for Light / AC / Switch)
    _save(
        _rounded_rect_card(
            220, 54, 18, COL_STONE, COL_STONE_BORDER, 1,
            shadow_rgba=None, inner_highlight=False,
        ),
        "sheet_bar_btn_off",
    )
    _save(
        _rounded_rect_card(
            220, 54, 18, COL_INK, None, 0,
            shadow_offset_y=2, shadow_blur=2,
        ),
        "sheet_bar_btn_ink",
    )
    _save(
        _rounded_rect_card(
            220, 54, 18, (255, 255, 255, 255), None, 0,
            grad_rgb=GRAD_BLUE, shadow_offset_y=2, shadow_blur=2,
        ),
        "sheet_bar_btn_blue",
    )
    # 206x54 Pair action buttons (for Lock: lock / unlock)
    _save(
        _rounded_rect_card(
            206, 54, 18, COL_STONE, COL_STONE_BORDER, 1,
            shadow_rgba=None, inner_highlight=False,
        ),
        "sheet_bar_btn_pair_off",
    )
    _save(
        _rounded_rect_card(
            206, 54, 18, COL_INK, None, 0,
            shadow_offset_y=2, shadow_blur=2,
        ),
        "sheet_bar_btn_pair_ink",
    )
    _save(
        _rounded_rect_card(
            206, 54, 18, (255, 255, 255, 255), None, 0,
            grad_rgb=GRAD_DANGER, shadow_offset_y=2, shadow_blur=2,
        ),
        "sheet_bar_btn_pair_danger",
    )


def _gen_scenes_guard_settings_overlays() -> None:
    # Scene cards (300x162, r=24)
    scene_grads = {
        "scene_home": GRAD_AMBER,
        "scene_leave": GRAD_TEAL,
        "scene_movie": ((68, 76, 98), (44, 50, 66)),
        "scene_sleep": ((74, 96, 148), (52, 70, 114)),
    }
    for name, grad in scene_grads.items():
        card = _rounded_rect_card(
            300, 162, 24, (255, 255, 255, 255), None, 0,
            grad_rgb=grad, shadow_offset_y=3, shadow_blur=3,
        )
        badge = Image.new("RGBA", (300 * 4, 162 * 4), (0, 0, 0, 0))
        ImageDraw.Draw(badge).ellipse(
            (20 * 4, 20 * 4, 86 * 4, 86 * 4),
            fill=(255, 255, 255, 44),
        )
        card = Image.alpha_composite(card, badge.resize((300, 162), Image.Resampling.LANCZOS))
        _save(card, name)

    # Guard screen cards & buttons
    _save(
        _rounded_rect_card(
            316, 346, 24, COL_CERAMIC, COL_CERAMIC_BORDER, 1,
            shadow_offset_y=3, shadow_blur=3,
        ),
        "card_guard_left",
    )
    _save(
        _rounded_rect_card(
            278, 346, 24, COL_CERAMIC, COL_CERAMIC_BORDER, 1,
            shadow_offset_y=3, shadow_blur=3,
        ),
        "card_guard_right",
    )
    _save(
        _rounded_rect_card(
            136, 44, 16, COL_STONE, COL_STONE_BORDER, 1,
            shadow_rgba=None, inner_highlight=False,
        ),
        "guard_btn_off",
    )
    _save(
        _rounded_rect_card(
            136, 44, 16, COL_INK, None, 0,
            shadow_offset_y=2, shadow_blur=2,
        ),
        "guard_btn_ink",
    )
    _save(
        _rounded_rect_card(
            136, 44, 16, (255, 255, 255, 255), None, 0,
            grad_rgb=GRAD_PRIVACY, shadow_offset_y=2, shadow_blur=2,
        ),
        "guard_btn_privacy",
    )

    # Toggle switches (52x28)
    _save(
        _rounded_rect_card(
            52, 28, 14, (214, 206, 194, 255), (198, 190, 178, 255), 1,
            shadow_rgba=None, inner_highlight=False,
        ),
        "toggle_off_track",
    )
    # Draw knob inside toggle sprites so screens just draw 1 sprite
    ss = 4
    def _make_toggle(bg_rgb: tuple[int, int, int, int], on_right: bool) -> Image.Image:
        img = Image.new("RGBA", (52 * ss, 28 * ss), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((0, 0, 52 * ss - 1, 28 * ss - 1), radius=14 * ss, fill=bg_rgb)
        kx = (52 - 24) * ss if on_right else 4 * ss
        d.ellipse((kx, 4 * ss, kx + 20 * ss, 24 * ss), fill=(255, 255, 255, 255))
        return img.resize((52, 28), Image.Resampling.LANCZOS)

    _save(_make_toggle((208, 200, 188, 255), False), "toggle_off")
    _save(_make_toggle((40, 145, 126, 255), True), "toggle_on_teal")
    _save(_make_toggle((255, 255, 255, 180), True), "toggle_on_white")

    # Settings screen cards & pills & bottom system buttons
    _save(
        _rounded_rect_card(
            608, 124, 24, COL_CERAMIC, COL_CERAMIC_BORDER, 1,
            shadow_offset_y=3, shadow_blur=3,
        ),
        "card_set_top",
    )
    _save(
        _rounded_rect_card(
            608, 126, 24, COL_CERAMIC, COL_CERAMIC_BORDER, 1,
            shadow_offset_y=3, shadow_blur=3,
        ),
        "card_set_mid",
    )
    _save(
        _rounded_rect_card(
            138, 48, 16, COL_STONE, COL_STONE_BORDER, 1,
            shadow_rgba=None, inner_highlight=False,
        ),
        "set_pill_off",
    )
    _save(
        _rounded_rect_card(
            138, 48, 16, (255, 255, 255, 255), None, 0,
            grad_rgb=GRAD_AMBER, shadow_offset_y=2, shadow_blur=2,
        ),
        "set_pill_on",
    )
    _save(
        _rounded_rect_card(
            194, 54, 18, COL_CERAMIC, COL_CERAMIC_BORDER, 1,
            shadow_offset_y=2, shadow_blur=2,
        ),
        "sys_act_off",
    )
    _save(
        _rounded_rect_card(
            194, 54, 18, COL_INK, None, 0,
            shadow_offset_y=2, shadow_blur=2,
        ),
        "sys_act_ink",
    )
    _save(
        _rounded_rect_card(
            194, 54, 18, (255, 255, 255, 255), None, 0,
            grad_rgb=GRAD_DANGER, shadow_offset_y=2, shadow_blur=2,
        ),
        "sys_act_danger",
    )

    # Standby bottom pill (540x58)
    _save(
        _rounded_rect_card(
            540, 58, 29, (255, 255, 255, 26), (255, 255, 255, 64), 1,
            shadow_rgba=None, inner_highlight=False,
        ),
        "standby_pill",
    )

    # Overlays: Scrim, Voice modal, Confirm dialog, Toasts
    _save(Image.new("RGBA", (640, 480), (18, 20, 26, 152)), "modal_scrim")
    _save(
        _rounded_rect_card(
            520, 316, 28, COL_CERAMIC, COL_CERAMIC_BORDER, 1,
            shadow_rgba=COL_MODAL_SHADOW, shadow_offset_y=8, shadow_blur=8,
        ),
        "modal_voice",
    )
    _save(
        _rounded_rect_card(
            468, 118, 18, (240, 235, 226, 255), COL_STONE_BORDER, 1,
            shadow_rgba=None, inner_highlight=False,
        ),
        "voice_box",
    )
    _save(
        _rounded_rect_card(
            460, 266, 26, COL_CERAMIC, COL_CERAMIC_BORDER, 1,
            shadow_rgba=COL_MODAL_SHADOW, shadow_offset_y=8, shadow_blur=8,
        ),
        "modal_confirm",
    )
    _save(
        _rounded_rect_card(
            196, 52, 16, COL_STONE, COL_STONE_BORDER, 1,
            shadow_rgba=None, inner_highlight=False,
        ),
        "modal_btn_off",
    )
    _save(
        _rounded_rect_card(
            196, 52, 16, COL_INK, None, 0,
            shadow_offset_y=2, shadow_blur=2,
        ),
        "modal_btn_ink",
    )
    _save(
        _rounded_rect_card(
            196, 52, 16, (255, 255, 255, 255), None, 0,
            grad_rgb=GRAD_DANGER, shadow_offset_y=2, shadow_blur=2,
        ),
        "modal_btn_danger",
    )
    _save(
        _rounded_rect_card(
            600, 64, 20, (36, 40, 48, 242), (70, 76, 88, 255), 1,
            shadow_rgba=COL_MODAL_SHADOW, shadow_offset_y=4, shadow_blur=4,
            inner_highlight=False,
        ),
        "toast_banner",
    )
    _save(
        _rounded_rect_card(
            84, 38, 14, (255, 255, 255, 36), (255, 255, 255, 64), 1,
            shadow_rgba=None, inner_highlight=False,
        ),
        "toast_dismiss",
    )


def _draw_icon(size: int, kind: str, color: tuple[int, int, int, int]) -> Image.Image:
    """Draw a crisp 4x supersampled monochrome icon."""
    ss = 4
    s = size * ss
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    w = max(2, int(size * 0.085 * ss))
    c = s // 2

    if kind == "bulb":
        r = int(s * 0.25)
        cy = int(s * 0.37)
        d.ellipse((c - r, cy - r, c + r, cy + r), outline=color, width=w)
        d.line([(c - int(r * 0.5), cy + r - ss), (c - int(r * 0.45), int(s * 0.72))], fill=color, width=w)
        d.line([(c + int(r * 0.5), cy + r - ss), (c + int(r * 0.45), int(s * 0.72))], fill=color, width=w)
        d.line([(c - int(s * 0.13), int(s * 0.73)), (c + int(s * 0.13), int(s * 0.73))], fill=color, width=w)
        d.line([(c - int(s * 0.09), int(s * 0.84)), (c + int(s * 0.09), int(s * 0.84))], fill=color, width=w)
    elif kind == "strip":
        d.rounded_rectangle(
            (int(s * 0.12), int(s * 0.36), int(s * 0.88), int(s * 0.64)),
            radius=int(s * 0.14), outline=color, width=w,
        )
        for ox in (0.30, 0.50, 0.70):
            px = int(s * ox)
            d.ellipse((px - int(s * 0.05), c - int(s * 0.05), px + int(s * 0.05), c + int(s * 0.05)), fill=color)
        for ox in (0.28, 0.50, 0.72):
            px = int(s * ox)
            d.line([(px, int(s * 0.16)), (px, int(s * 0.26))], fill=color, width=w)
            d.line([(px, int(s * 0.74)), (px, int(s * 0.84))], fill=color, width=w)
    elif kind == "ac":
        d.rounded_rectangle(
            (int(s * 0.10), int(s * 0.22), int(s * 0.90), int(s * 0.56)),
            radius=int(s * 0.08), outline=color, width=w,
        )
        d.line([(int(s * 0.20), int(s * 0.44)), (int(s * 0.80), int(s * 0.44))], fill=color, width=max(1, w // 2))
        for ox in (0.28, 0.50, 0.72):
            px = int(s * ox)
            d.arc((px - int(s * 0.06), int(s * 0.62), px + int(s * 0.06), int(s * 0.84)), 250, 110, fill=color, width=w)
    elif kind == "curtain":
        d.line([(int(s * 0.10), int(s * 0.18)), (int(s * 0.90), int(s * 0.18))], fill=color, width=w)
        d.rounded_rectangle(
            (int(s * 0.14), int(s * 0.18), int(s * 0.40), int(s * 0.82)),
            radius=int(s * 0.05), outline=color, width=w,
        )
        d.rounded_rectangle(
            (int(s * 0.60), int(s * 0.18), int(s * 0.86), int(s * 0.82)),
            radius=int(s * 0.05), outline=color, width=w,
        )
        d.line([(int(s * 0.27), int(s * 0.24)), (int(s * 0.27), int(s * 0.76))], fill=color, width=max(1, w // 2))
        d.line([(int(s * 0.73), int(s * 0.24)), (int(s * 0.73), int(s * 0.76))], fill=color, width=max(1, w // 2))
    elif kind == "lock":
        d.arc(
            (int(s * 0.29), int(s * 0.14), int(s * 0.71), int(s * 0.54)),
            180, 360, fill=color, width=w,
        )
        d.rounded_rectangle(
            (int(s * 0.20), int(s * 0.38), int(s * 0.80), int(s * 0.84)),
            radius=int(s * 0.10), outline=color, width=w,
        )
        d.ellipse((c - int(s * 0.06), int(s * 0.54), c + int(s * 0.06), int(s * 0.66)), fill=color)
    elif kind == "switch":
        d.arc((int(s * 0.18), int(s * 0.20), int(s * 0.82), int(s * 0.84)), 310, 230, fill=color, width=w)
        d.line([(c, int(s * 0.14)), (c, int(s * 0.52))], fill=color, width=w)
    elif kind == "mic":
        d.rounded_rectangle(
            (int(s * 0.35), int(s * 0.12), int(s * 0.65), int(s * 0.58)),
            radius=int(s * 0.15), outline=color, width=w,
        )
        d.arc((int(s * 0.22), int(s * 0.32), int(s * 0.78), int(s * 0.74)), 0, 180, fill=color, width=w)
        d.line([(c, int(s * 0.74)), (c, int(s * 0.88))], fill=color, width=w)
        d.line([(int(s * 0.34), int(s * 0.88)), (int(s * 0.66), int(s * 0.88))], fill=color, width=w)
    elif kind in ("privacy_off", "privacy_on"):
        d.arc((int(s * 0.12), int(s * 0.28), int(s * 0.88), int(s * 0.72)), 190, 350, fill=color, width=w)
        d.arc((int(s * 0.12), int(s * 0.28), int(s * 0.88), int(s * 0.72)), 10, 170, fill=color, width=w)
        d.ellipse((c - int(s * 0.11), c - int(s * 0.11), c + int(s * 0.11), c + int(s * 0.11)), outline=color, width=w)
        if kind == "privacy_on":
            d.line([(int(s * 0.18), int(s * 0.82)), (int(s * 0.82), int(s * 0.18))], fill=color, width=w)
    elif kind == "shield":
        pts = [
            (c, int(s * 0.10)),
            (int(s * 0.84), int(s * 0.22)),
            (int(s * 0.80), int(s * 0.58)),
            (c, int(s * 0.90)),
            (int(s * 0.20), int(s * 0.58)),
            (int(s * 0.16), int(s * 0.22)),
        ]
        d.polygon(pts, outline=color, width=w)
        d.line([(int(s * 0.36), int(s * 0.50)), (int(s * 0.47), int(s * 0.62)), (int(s * 0.66), int(s * 0.38))], fill=color, width=w)
    elif kind == "minus":
        d.line([(int(s * 0.18), c), (int(s * 0.82), c)], fill=color, width=w + ss)
    elif kind == "plus":
        d.line([(int(s * 0.18), c), (int(s * 0.82), c)], fill=color, width=w + ss)
        d.line([(c, int(s * 0.18)), (c, int(s * 0.82))], fill=color, width=w + ss)
    elif kind == "close":
        d.line([(int(s * 0.22), int(s * 0.22)), (int(s * 0.78), int(s * 0.78))], fill=color, width=w)
        d.line([(int(s * 0.78), int(s * 0.22)), (int(s * 0.22), int(s * 0.78))], fill=color, width=w)
    elif kind == "scene_home":
        d.line([(int(s * 0.14), int(s * 0.48)), (c, int(s * 0.16)), (int(s * 0.86), int(s * 0.48))], fill=color, width=w)
        d.rounded_rectangle((int(s * 0.24), int(s * 0.44), int(s * 0.76), int(s * 0.84)), radius=ss, outline=color, width=w)
    elif kind == "scene_leave":
        d.rounded_rectangle((int(s * 0.20), int(s * 0.16), int(s * 0.62), int(s * 0.84)), radius=ss, outline=color, width=w)
        d.line([(int(s * 0.52), c), (int(s * 0.86), c)], fill=color, width=w)
        d.line([(int(s * 0.72), int(s * 0.36)), (int(s * 0.86), c), (int(s * 0.72), int(s * 0.64))], fill=color, width=w)
    elif kind == "scene_movie":
        d.rounded_rectangle((int(s * 0.12), int(s * 0.24), int(s * 0.88), int(s * 0.76)), radius=int(s * 0.08), outline=color, width=w)
        d.polygon([(int(s * 0.42), int(s * 0.37)), (int(s * 0.42), int(s * 0.63)), (int(s * 0.66), c)], fill=color)
    elif kind == "scene_sleep":
        d.arc((int(s * 0.18), int(s * 0.18), int(s * 0.82), int(s * 0.82)), 60, 290, fill=color, width=w)
        d.arc((int(s * 0.34), int(s * 0.14), int(s * 0.86), int(s * 0.68)), 95, 255, fill=color, width=w)

    return img.resize((size, size), Image.Resampling.LANCZOS)


def _gen_icons() -> None:
    white = (255, 255, 255, 255)
    ink_off = (92, 86, 80, 255)

    for kind in ("bulb", "strip", "ac", "curtain", "lock", "switch"):
        _save(_draw_icon(40, kind, white), f"ic_{kind}_on")
        _save(_draw_icon(40, kind, ink_off), f"ic_{kind}_off")
        _save(_draw_icon(52, kind, white), f"ic_hero_{kind}_on")
        _save(_draw_icon(52, kind, ink_off), f"ic_hero_{kind}_off")

    for sk in ("home", "leave", "movie", "sleep"):
        _save(_draw_icon(44, f"scene_{sk}", white), f"ic_scene_{sk}")

    _save(_draw_icon(56, "shield", (40, 145, 126, 255)), "ic_shield_big")
    _save(_draw_icon(24, "mic", white), "ic_mic_white")
    _save(_draw_icon(24, "privacy_off", COL_INK), "ic_privacy_off_ink")
    _save(_draw_icon(24, "privacy_on", white), "ic_privacy_on_white")
    _save(_draw_icon(28, "minus", COL_INK), "ic_minus_lg")
    _save(_draw_icon(28, "plus", COL_INK), "ic_plus_lg")
    _save(_draw_icon(20, "close", (102, 96, 88, 255)), "ic_close_ink")


def generate_all() -> list[str]:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    # Remove stale sprites from previous UI revisions so deployed bundle stays minimal
    for old_png in ASSET_DIR.glob("*.png"):
        old_png.unlink()

    _gen_backgrounds()
    _gen_chrome_and_home()
    _gen_device_sheet()
    _gen_scenes_guard_settings_overlays()
    _gen_icons()
    return sorted(p.name for p in ASSET_DIR.glob("*.png"))


if __name__ == "__main__":
    files = generate_all()
    print(f"Generated {len(files)} UI sprites in {ASSET_DIR}")
