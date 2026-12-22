"""2x2 Giant Ceramic Scene Plates screen."""
from typing import Any

from ui.theme import (
    AssetCache,
    FONT_SM,
    FONT_XL,
    FONT_XS,
    HitMap,
    RGB_INK,
    RGB_INK_SUB,
    RGB_WHITE,
    _make_color,
    draw_center_text,
    draw_sprite,
    draw_text,
)

RGB_SCENE_SUB = (242, 245, 250)

SCENE_CARD_RECTS = [
    (14, 66, 300, 162),
    (326, 66, 300, 162),
    (14, 240, 300, 162),
    (326, 240, 300, 162),
]

SCENE_META = {
    "scene.home_welcome": ("scene_home", "ic_scene_home", "回家", "亮灯 · 舒适空调"),
    "scene.leave_home": ("scene_leave", "ic_scene_leave", "离家", "全关 · 巡检门窗"),
    "scene.movie_time": ("scene_movie", "ic_scene_movie", "观影", "柔光 · 合拢窗帘"),
    "scene.sleep_mode": ("scene_sleep", "ic_scene_sleep", "睡眠", "关灯 · 静音守护"),
}

_ARMING_LABELS = {
    "home": "在家",
    "away": "离家",
    "night": "夜间",
}


def _active_scene_id(snap: dict[str, Any], cfg: dict[str, Any]) -> tuple[str, str]:
    vis = snap.get("vision_status") if isinstance(snap.get("vision_status"), dict) else {}
    monitor_cfg = (cfg.get("vision", {}).get("monitor", {}) or {})
    arming_mode = str(vis.get("arming_mode") or monitor_cfg.get("arming_mode") or "home").strip().lower()
    active_scene = str(snap.get("active_scene") or "").strip()
    if not active_scene:
        scene_map = monitor_cfg.get("scene_arming_map", {})
        if isinstance(scene_map, dict):
            for sid, mapped in scene_map.items():
                if str(mapped or "").strip().lower() == arming_mode:
                    active_scene = str(sid).strip()
                    break
    return active_scene, arming_mode


def _scene_subtitle(
    sc: dict[str, Any],
    snap: dict[str, Any],
    cfg: dict[str, Any],
    default_desc: str,
) -> str:
    actions = [
        a
        for a in (sc.get("actions") or [])
        if isinstance(a, dict) and a.get("enabled", True)
    ]
    if not actions:
        return default_desc
    act = actions[0]
    svc = str(act.get("service", "") or "").strip().lower()
    verb = "开" if svc == "turn_on" else ("关" if svc == "turn_off" else "控")
    label = str(act.get("name") or "设备").strip()
    eid = str(act.get("entity_id") or "").strip()
    entities = snap.get("entities") if isinstance(snap.get("entities"), dict) else {}
    ent = entities.get(eid) if eid else None
    offline = isinstance(ent, dict) and str(ent.get("state", "")).strip().lower() in ("unavailable", "unknown")
    action_txt = f"{verb}{label}(离线)" if offline else f"{verb}{label}"

    sid = str(sc.get("id") or "").strip()
    scene_map = (cfg.get("vision", {}).get("monitor", {}) or {}).get("scene_arming_map", {})
    mapped = str(scene_map.get(sid, "") or "").strip().lower() if isinstance(scene_map, dict) else ""
    arm_txt = _ARMING_LABELS.get(mapped, "")
    return f"{action_txt} · {arm_txt}" if arm_txt else action_txt


def render_scenes(
    img: Any,
    snap: dict[str, Any],
    cfg: dict[str, Any],
    hitmap: HitMap,
    assets: AssetCache | None = None,
) -> None:
    active_scene, arming_mode = _active_scene_id(snap, cfg)
    active_label = _ARMING_LABELS.get(arming_mode, arming_mode)
    draw_text(img, 176, 17, f"当前: {active_label} ({arming_mode})", color=RGB_INK_SUB, font=FONT_XS)

    scenes = list(cfg.get("scenes", []))[:4]
    for idx, sc in enumerate(scenes):
        rect = SCENE_CARD_RECTS[idx]
        cx, cy, cw, ch = rect
        sid = str(sc["id"])
        card_spr, ic_spr, short_title, default_desc = SCENE_META.get(
            sid,
            ("scene_home", "ic_scene_home", str(sc["name"]).replace("模式", ""), "一键触发场景"),
        )
        desc = _scene_subtitle(sc, snap, cfg, default_desc)
        draw_sprite(img, assets, card_spr, cx, cy, fallback_rect=rect)
        if sid == active_scene:
            img.draw_rect(cx + 2, cy + 2, cw - 4, ch - 4, _make_color(img, RGB_WHITE), thickness=3)
            badge_rect = (cx + 206, cy + 24, 74, 30)
            img.draw_rect(badge_rect[0], badge_rect[1], badge_rect[2], badge_rect[3], _make_color(img, RGB_WHITE), thickness=-1)
            draw_center_text(img, badge_rect, "当前", color=RGB_INK, font=FONT_XS, y_offset=-2)
        # 44x44 icon centered inside the 62x62 pastel badge circle at (cx+22, cy+22)
        draw_sprite(img, assets, ic_spr, cx + 31, cy + 31)
        draw_text(img, cx + 102, cy + 32, short_title, color=RGB_WHITE, font=FONT_XL)
        draw_text(img, cx + 26, cy + 112, desc, color=RGB_SCENE_SUB, font=FONT_SM)
        hitmap.add(rect, "trigger_scene", sid)
