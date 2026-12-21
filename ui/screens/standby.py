"""Glare-free dark matte standby clock with giant 120px typography."""
from datetime import datetime
from typing import Any

from ui.theme import (
    AssetCache,
    FONT_LG,
    FONT_SM,
    FONT_STANDBY,
    FONT_XS,
    HitMap,
    RGB_AMBER,
    RGB_STANDBY_BG,
    RGB_STANDBY_SUB,
    RGB_STANDBY_TEXT,
    RGB_TEAL,
    draw_center_text,
    draw_sprite,
)

WEEKDAYS_ZH = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


def _living_room_metrics(snap: dict[str, Any], cfg: dict[str, Any]) -> tuple[str, str, int]:
    entities = snap["entities"]
    rooms = cfg.get("rooms", [])
    lr = next((r for r in rooms if r.get("id") == "living_room"), rooms[0] if rooms else {})
    t_val = (entities.get(lr.get("temp_sensor", "")) or {}).get("state", "--")
    h_val = (entities.get(lr.get("humidity_sensor", "")) or {}).get("state", "--")
    if str(t_val) in ("unavailable", "unknown", ""):
        t_val = "--"
    if str(h_val) in ("unavailable", "unknown", ""):
        h_val = "--"

    active_lights = sum(
        1
        for r in rooms
        for d in r.get("devices", [])
        if d.get("type") == "light"
        and str((entities.get(d["entity_id"]) or {}).get("state", "")).lower() == "on"
    )
    return str(t_val), str(h_val), active_lights


def render_standby(
    img: Any,
    snap: dict[str, Any],
    cfg: dict[str, Any],
    hitmap: HitMap,
    assets: AssetCache | None = None,
) -> None:
    draw_sprite(img, assets, "bg_standby", 0, 0, fallback_rect=(0, 0, 640, 480), fallback_rgb=RGB_STANDBY_BG)

    now = datetime.now()
    time_str = now.strftime("%H:%M")
    date_str = f"{now.month}月{now.day}日  {WEEKDAYS_ZH[now.weekday()]}"

    draw_center_text(img, (0, 88, 640, 140), time_str, color=RGB_STANDBY_TEXT, font=FONT_STANDBY)
    draw_center_text(img, (0, 248, 640, 38), date_str, color=RGB_STANDBY_SUB, font=FONT_LG)

    temp_v, hum_v, active_lights = _living_room_metrics(snap, cfg)
    lights_txt = f"{active_lights} 盏灯开启" if active_lights > 0 else "灯光全关"
    guard_txt = "隐私中" if snap["privacy_mode"] else ("守护中" if snap["vision_status"].get("active") else "待命")
    pill_col = RGB_AMBER if active_lights > 0 else (RGB_TEAL if snap["vision_status"].get("active") else RGB_STANDBY_TEXT)

    draw_sprite(img, assets, "standby_pill", 50, 344, fallback_rect=(50, 344, 540, 58))
    summary = f"客厅 {temp_v}° · {hum_v}%   |   {lights_txt}   |   {guard_txt}"
    draw_center_text(img, (50, 344, 540, 58), summary, color=pill_col, font=FONT_SM)
    draw_center_text(img, (0, 422, 640, 30), "轻触屏幕进入开关面板", color=RGB_STANDBY_SUB, font=FONT_XS)

    hitmap.add((0, 0, 640, 480), "wake")
