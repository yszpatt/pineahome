"""P2 progressive-disclosure single-device control sheet overlay."""

from __future__ import annotations

from typing import Any

from ui.theme import (
    AssetCache,
    FONT_HERO_VAL,
    FONT_LG,
    FONT_MD,
    FONT_SM,
    FONT_XS,
    HitMap,
    RGB_INK,
    RGB_INK_SUB,
    RGB_WHITE,
    device_icon_name,
    device_theme,
    draw_center_text,
    draw_pill_button,
    draw_sprite,
    draw_text,
    friendly_state_label,
)

RGB_WARN_LOCK = (196, 72, 58)


def _find_device(cfg: dict[str, Any], snap: dict[str, Any], entity_id: str) -> dict[str, Any]:
    rooms = cfg.get("rooms") or cfg.get("devices", {}).get("rooms", [])
    for room in rooms:
        for dev in room.get("devices", []):
            if dev.get("entity_id") == entity_id:
                return dev
    ent = snap.get("entities", {}).get(entity_id, {})
    attrs = ent.get("attributes", {})
    dtype = entity_id.split(".", 1)[0] if "." in entity_id else "switch"
    return {
        "entity_id": entity_id,
        "name": attrs.get("friendly_name", entity_id),
        "type": dtype,
    }


def _active_light_preset(brightness: int) -> int:
    if brightness <= 96:
        return 64
    if brightness <= 204:
        return 153
    return 255


def _render_climate(
    img: Any,
    eid: str,
    state: str,
    attrs: dict[str, Any],
    hitmap: HitMap,
    assets: AssetCache | None,
) -> None:
    is_on = state not in ("off", "unavailable", "unknown")
    raw_temp = attrs.get("temperature", 24)
    try:
        t_val = float(raw_temp)
        cur_t = int(round(t_val))
        temp_str = f"{cur_t}°C" if abs(t_val - cur_t) < 0.1 else f"{t_val:.1f}°C"
    except (TypeError, ValueError):
        cur_t = 24
        temp_str = f"{raw_temp}°C"

    sub_str = friendly_state_label("climate", state, attrs) if is_on else "空调已关闭"
    draw_center_text(img, (70, 166, 500, 28), sub_str, color=RGB_INK_SUB, font=FONT_SM)

    # Left "-" and Right "+" 84x84 giant buttons flanking 56px temperature readout
    draw_sprite(img, assets, "sheet_sq_btn", 112, 198, fallback_rect=(112, 198, 84, 84))
    draw_sprite(img, assets, "ic_minus_lg", 140, 226)
    hitmap.add((112, 198, 84, 84), "climate_temp", {"entity_id": eid, "temperature": max(16, cur_t - 1)})

    draw_center_text(img, (204, 200, 232, 80), temp_str, color=RGB_INK, font=FONT_HERO_VAL, y_offset=-4)

    draw_sprite(img, assets, "sheet_sq_btn", 444, 198, fallback_rect=(444, 198, 84, 84))
    draw_sprite(img, assets, "ic_plus_lg", 472, 226)
    hitmap.add((444, 198, 84, 84), "climate_temp", {"entity_id": eid, "temperature": min(30, cur_t + 1)})

    if is_on:
        draw_pill_button(
            img, assets, (210, 326, 220, 54), "关闭空调",
            "sheet_bar_btn_off", text_color=RGB_INK, font=FONT_MD,
        )
    else:
        draw_pill_button(
            img, assets, (210, 326, 220, 54), "开启空调",
            "sheet_bar_btn_blue", text_color=RGB_WHITE, font=FONT_MD,
        )
    hitmap.add((210, 326, 220, 54), "toggle_entity", eid)


def _render_light(
    img: Any,
    eid: str,
    state: str,
    attrs: dict[str, Any],
    hitmap: HitMap,
    assets: AssetCache | None,
) -> None:
    is_on = state == "on"
    bri = int(attrs.get("brightness", 255 if is_on else 0) or 0)
    pct = max(1, int(round(bri * 100 / 255))) if is_on and bri > 0 else 0
    sub_str = f"当前亮度 · {pct}%" if is_on else "灯光已关闭"
    draw_center_text(img, (70, 166, 500, 28), sub_str, color=RGB_INK_SUB, font=FONT_SM)

    active_level = _active_light_preset(bri) if is_on else -1
    presets = [
        ("柔和", "25%", 64, 25, 98),
        ("舒适", "60%", 153, 60, 251),
        ("明亮", "100%", 255, 100, 404),
    ]
    for label, pct_lbl, level, pct_val, px in presets:
        rect = (px, 210, 138, 92)
        selected = level == active_level
        sprite = "sheet_tile_amber" if selected else "sheet_tile_off"
        draw_sprite(img, assets, sprite, px, 210, fallback_rect=rect)
        t_col = RGB_WHITE if selected else RGB_INK
        s_col = (255, 246, 232) if selected else RGB_INK_SUB
        draw_center_text(img, (px, 222, 138, 34), label, color=t_col, font=FONT_MD)
        draw_center_text(img, (px, 260, 138, 28), pct_lbl, color=s_col, font=FONT_XS)
        hitmap.add(rect, "light_brightness", {"entity_id": eid, "pct": pct_val})

    if is_on:
        draw_pill_button(
            img, assets, (210, 326, 220, 54), "关闭灯光",
            "sheet_bar_btn_off", text_color=RGB_INK, font=FONT_MD,
        )
    else:
        draw_pill_button(
            img, assets, (210, 326, 220, 54), "开启灯光",
            "sheet_bar_btn_ink", text_color=RGB_WHITE, font=FONT_MD,
        )
    hitmap.add((210, 326, 220, 54), "toggle_entity", eid)


def _render_cover(
    img: Any,
    eid: str,
    state: str,
    attrs: dict[str, Any],
    hitmap: HitMap,
    assets: AssetCache | None,
) -> None:
    sub_str = f"当前状态 · {friendly_state_label('cover', state, attrs)}"
    draw_center_text(img, (70, 170, 500, 28), sub_str, color=RGB_INK_SUB, font=FONT_SM)

    actions = [
        ("打开", "open", state == "open", 98),
        ("暂停", "stop", False, 251),
        ("关闭", "close", state == "closed", 404),
    ]
    for label, act, selected, px in actions:
        rect = (px, 226, 138, 92)
        sprite = "sheet_tile_teal" if selected else "sheet_tile_off"
        draw_sprite(img, assets, sprite, px, 226, fallback_rect=rect)
        draw_center_text(
            img, rect, label,
            color=RGB_WHITE if selected else RGB_INK, font=FONT_LG,
        )
        hitmap.add(rect, "cover_action", {"entity_id": eid, "action": act})


def _render_lock(
    img: Any,
    eid: str,
    state: str,
    attrs: dict[str, Any],
    hitmap: HitMap,
    assets: AssetCache | None,
) -> None:
    locked = state == "locked"
    status_str = "门锁已上锁" if locked else "门锁未上锁"
    draw_center_text(
        img, (70, 200, 500, 40), status_str,
        color=RGB_INK if locked else RGB_WARN_LOCK, font=FONT_LG,
    )
    draw_center_text(
        img, (70, 252, 500, 28), "解锁需要安全二次确认",
        color=RGB_INK_SUB, font=FONT_XS,
    )

    lock_sprite = "sheet_bar_btn_pair_off" if locked else "sheet_bar_btn_pair_ink"
    lock_col = RGB_INK if locked else RGB_WHITE
    draw_pill_button(
        img, assets, (105, 326, 206, 54), "上锁",
        lock_sprite, text_color=lock_col, font=FONT_MD,
    )
    hitmap.add((105, 326, 206, 54), "lock_action", {"entity_id": eid, "service": "lock"})

    unlock_sprite = "sheet_bar_btn_pair_danger" if locked else "sheet_bar_btn_pair_off"
    unlock_col = RGB_WHITE if locked else RGB_INK
    draw_pill_button(
        img, assets, (329, 326, 206, 54), "解锁",
        unlock_sprite, text_color=unlock_col, font=FONT_MD,
    )
    hitmap.add((329, 326, 206, 54), "lock_action", {"entity_id": eid, "service": "unlock"})


def render_device_sheet(
    img: Any,
    snap: dict[str, Any],
    cfg: dict[str, Any],
    hitmap: HitMap,
    assets: AssetCache | None = None,
) -> None:
    """Render focused single-device modal control sheet when active_device_sheet is set."""
    eid = snap.get("active_device_sheet")
    if not eid:
        return

    dev = _find_device(cfg, snap, eid)
    ent = snap.get("entities", {}).get(eid, {})
    state = ent.get("state", "off")
    attrs = ent.get("attributes", {})
    dtype = dev.get("type") or (eid.split(".", 1)[0] if "." in eid else "switch")

    draw_sprite(img, assets, "modal_scrim", 0, 0, fallback_rect=(0, 0, 640, 480))
    # Backdrop closes sheet; modal body shields underlying Home controls from click-through
    hitmap.add((0, 0, 640, 480), "close_device_sheet", None)
    hitmap.add((70, 77, 500, 326), "noop", None)

    draw_sprite(img, assets, "modal_device", 70, 77, fallback_rect=(70, 77, 500, 326))

    # Header inside sheet: always use dark charcoal icon for contrast on ceramic card
    _, _, is_active = device_theme(dtype, state)
    hdr_icon = device_icon_name(dev, False)
    draw_sprite(img, assets, hdr_icon, 98, 99)
    draw_text(img, 148, 104, dev.get("name", eid), color=RGB_INK, font=FONT_LG)

    draw_sprite(img, assets, "ic_close_ink", 524, 108)
    hitmap.add((504, 90, 56, 52), "close_device_sheet", None)

    if dtype == "climate":
        _render_climate(img, eid, state, attrs, hitmap, assets)
    elif dtype == "light":
        _render_light(img, eid, state, attrs, hitmap, assets)
    elif dtype == "cover":
        _render_cover(img, eid, state, attrs, hitmap, assets)
    elif dtype == "lock":
        _render_lock(img, eid, state, attrs, hitmap, assets)
    else:
        status_str = friendly_state_label(dtype, state, attrs)
        draw_center_text(img, (70, 206, 500, 40), status_str, color=RGB_INK, font=FONT_LG)
        btn_sprite = "sheet_bar_btn_off" if is_active else "sheet_bar_btn_ink"
        btn_label = "关闭设备" if is_active else "开启设备"
        draw_pill_button(
            img, assets, (210, 326, 220, 54), btn_label,
            btn_sprite, text_color=RGB_INK if is_active else RGB_WHITE, font=FONT_MD,
        )
        hitmap.add((210, 326, 220, 54), "toggle_entity", eid)
