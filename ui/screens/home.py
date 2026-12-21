"""Home P0/P1 asymmetric switchboard screen (640x480 Warm Nordic Ceramic)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from ui.theme import (
    AssetCache,
    FONT_LG,
    FONT_MD,
    FONT_SM,
    FONT_XL,
    FONT_XS,
    HitMap,
    RGB_INK,
    RGB_INK_SUB,
    RGB_WHITE,
    device_icon_name,
    device_theme,
    draw_center_text,
    draw_right,
    draw_sprite,
    draw_text,
    friendly_state_label,
    hero_icon_name,
)

RGB_ON_SUB = (255, 246, 234)


def _find_room(cfg: dict[str, Any], room_id: str) -> dict[str, Any]:
    rooms = cfg.get("rooms") or cfg.get("devices", {}).get("rooms", [])
    for room in rooms:
        if room.get("id") == room_id:
            return room
    return rooms[0] if rooms else {"id": "living_room", "name": "客厅", "devices": []}


def _ambient_temperature(
    room: dict[str, Any],
    entities: dict[str, Any],
    room_devs: list[dict[str, Any]],
) -> str:
    candidates = [room.get("temp_sensor"), "sensor.living_room_temperature", "sensor.temperature"]
    for eid in candidates:
        if not eid:
            continue
        ent = entities.get(eid)
        if ent and ent.get("state") not in (None, "unknown", "unavailable"):
            try:
                return f"室温 {float(ent['state']):.1f}°"
            except (TypeError, ValueError):
                pass
    for dev in room_devs:
        if (dev.get("type") or "") == "climate":
            ent = entities.get(dev.get("entity_id", ""), {})
            ct = ent.get("attributes", {}).get("current_temperature")
            if ct is not None:
                try:
                    return f"室温 {float(ct):.1f}°"
                except (TypeError, ValueError):
                    pass
    for eid, ent in entities.items():
        if eid.startswith("weather."):
            wt = ent.get("attributes", {}).get("temperature")
            if wt is not None:
                try:
                    return f"室外 {float(wt):.0f}°"
                except (TypeError, ValueError):
                    pass
    return "室内舒适"


def _row_value_label(dtype: str, state: str, attrs: dict[str, Any]) -> str:
    if str(state or "").lower() in ("", "unavailable", "unknown"):
        return "未连接"
    if dtype == "climate":
        if state in ("off", "unavailable", "unknown"):
            return "已关闭 ›"
        temp = attrs.get("temperature", 24)
        try:
            t_val = float(temp)
            t_str = f"{int(round(t_val))}°C" if abs(t_val - round(t_val)) < 0.1 else f"{t_val:.1f}°C"
        except (TypeError, ValueError):
            t_str = f"{temp}°C"
        return f"{t_str} ›"
    if dtype in ("cover", "lock"):
        return f"{friendly_state_label(dtype, state, attrs)} ›"
    if dtype == "light":
        if state == "on" and "brightness" in attrs and attrs["brightness"] is not None:
            pct = max(1, int(round(int(attrs["brightness"]) * 100 / 255)))
            return f"{pct}%"
        return "已开启" if state == "on" else "已关闭"
    return friendly_state_label(dtype, state, attrs)


def _render_hero_card(
    img: Any,
    dev: dict[str, Any],
    entities: dict[str, Any],
    hitmap: HitMap,
    assets: AssetCache | None,
) -> None:
    eid = dev.get("entity_id", "")
    dtype = dev.get("type") or (eid.split(".", 1)[0] if "." in eid else "switch")
    ent = entities.get(eid, {})
    state = ent.get("state", "off")
    attrs = ent.get("attributes", {})

    tone, _, is_active = device_theme(dtype, state)
    hero_sprite = f"hero_sw_{tone}" if is_active else "hero_sw_off"
    rect = (16, 66, 268, 234)
    draw_sprite(img, assets, hero_sprite, 16, 66, fallback_rect=rect)

    draw_sprite(img, assets, hero_icon_name(dev, is_active), 36, 86)

    title_col = RGB_WHITE if is_active else RGB_INK
    sub_col = RGB_ON_SUB if is_active else RGB_INK_SUB
    draw_text(img, 36, 154, dev.get("name", eid), color=title_col, font=FONT_LG)
    draw_text(img, 36, 198, friendly_state_label(dtype, state, attrs), color=sub_col, font=FONT_SM)

    # Register hero primary tap target first so optional secondary chip overrides cleanly
    if dtype == "cover":
        act = "close" if state == "open" else "open"
        hitmap.add(rect, "cover_action", {"entity_id": eid, "action": act})
    elif dtype == "lock":
        hitmap.add(rect, "open_device_sheet", eid)
    elif dtype in ("light", "switch", "climate"):
        hitmap.add(rect, "toggle_entity", eid)

    # Subtle progressive-disclosure chip (P2) when device supports detailed control
    show_chip = dtype in ("climate", "cover", "lock") or (
        dtype == "light" and attrs.get("supported_color_modes") != ["onoff"]
    )
    if show_chip:
        chip_rect = (176, 250, 92, 34)
        chip_sprite = "chip_hero_dim" if is_active else "chip_hero_dim_off"
        chip_label = "调光 ›" if dtype == "light" else ("调温 ›" if dtype == "climate" else "控制 ›")
        draw_sprite(img, assets, chip_sprite, 176, 250, fallback_rect=chip_rect)
        draw_center_text(
            img, chip_rect, chip_label,
            color=RGB_WHITE if is_active else RGB_INK_SUB, font=FONT_XS,
        )
        hitmap.add(chip_rect, "open_device_sheet", eid)


def _render_ambient_card(
    img: Any,
    room: dict[str, Any],
    room_devs: list[dict[str, Any]],
    entities: dict[str, Any],
    assets: AssetCache | None,
) -> None:
    draw_sprite(img, assets, "hero_ambient", 16, 314, fallback_rect=(16, 314, 268, 98))
    now_str = datetime.now().strftime("%H:%M")
    draw_text(img, 34, 326, now_str, color=RGB_INK, font=FONT_XL)

    temp_str = _ambient_temperature(room, entities, room_devs)
    draw_right(img, 266, 336, temp_str, color=RGB_INK_SUB, font=FONT_XS)

    active_cnt = 0
    for dev in room_devs:
        eid = dev.get("entity_id", "")
        dtype = dev.get("type") or (eid.split(".", 1)[0] if "." in eid else "switch")
        state = entities.get(eid, {}).get("state", "off")
        if device_theme(dtype, state)[2]:
            active_cnt += 1
    room_name = room.get("name", "客厅")
    summary = f"{room_name} · {active_cnt}/{len(room_devs)} 开启"
    draw_text(img, 34, 376, summary, color=RGB_INK_SUB, font=FONT_XS)


def _render_right_row(
    img: Any,
    idx: int,
    dev: dict[str, Any],
    entities: dict[str, Any],
    hitmap: HitMap,
    assets: AssetCache | None,
) -> None:
    ry = 66 + idx * 120
    rect = (296, ry, 328, 106)
    eid = dev.get("entity_id", "")
    dtype = dev.get("type") or (eid.split(".", 1)[0] if "." in eid else "switch")
    ent = entities.get(eid, {})
    state = ent.get("state", "off")
    attrs = ent.get("attributes", {})

    tone, _, is_active = device_theme(dtype, state)
    row_sprite = f"row_sw_{tone}" if is_active else "row_sw_off"
    draw_sprite(img, assets, row_sprite, 296, ry, fallback_rect=rect)

    draw_sprite(img, assets, device_icon_name(dev, is_active), 316, ry + 33)

    name_col = RGB_WHITE if is_active else RGB_INK
    val_col = RGB_ON_SUB if is_active else RGB_INK_SUB
    draw_text(img, 370, ry + 38, dev.get("name", eid), color=name_col, font=FONT_MD)
    draw_right(img, 604, ry + 41, _row_value_label(dtype, state, attrs), color=val_col, font=FONT_SM)

    if dtype in ("climate", "cover", "lock"):
        hitmap.add(rect, "open_device_sheet", eid)
    elif dtype in ("light", "switch"):
        hitmap.add(rect, "toggle_entity", eid)


def render_home(
    img: Any,
    snap: dict[str, Any],
    cfg: dict[str, Any],
    hitmap: HitMap,
    assets: AssetCache | None = None,
) -> None:
    """Render P0/P1 asymmetric switchboard without noisy chrome or nested micro-controls."""
    entities = snap.get("entities", {})
    room = _find_room(cfg, snap.get("selected_room", "living_room"))
    devs = room.get("devices", [])

    if devs:
        _render_hero_card(img, devs[0], entities, hitmap, assets)
    _render_ambient_card(img, room, devs, entities, assets)

    for idx, dev in enumerate(devs[1:4]):
        _render_right_row(img, idx, dev, entities, hitmap, assets)
