"""2x2 Giant Ceramic Scene Plates screen."""
from typing import Any

from ui.theme import (
    AssetCache,
    FONT_SM,
    FONT_XL,
    HitMap,
    RGB_WHITE,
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


def render_scenes(
    img: Any,
    snap: dict[str, Any],
    cfg: dict[str, Any],
    hitmap: HitMap,
    assets: AssetCache | None = None,
) -> None:
    scenes = list(cfg.get("scenes", []))[:4]
    for idx, sc in enumerate(scenes):
        rect = SCENE_CARD_RECTS[idx]
        cx, cy, _, _ = rect
        sid = str(sc["id"])
        card_spr, ic_spr, short_title, desc = SCENE_META.get(
            sid,
            ("scene_home", "ic_scene_home", str(sc["name"]).replace("模式", ""), "一键触发场景"),
        )
        draw_sprite(img, assets, card_spr, cx, cy, fallback_rect=rect)
        # 44x44 icon centered inside the 62x62 pastel badge circle at (cx+22, cy+22)
        draw_sprite(img, assets, ic_spr, cx + 31, cy + 31)
        draw_text(img, cx + 102, cy + 32, short_title, color=RGB_WHITE, font=FONT_XL)
        draw_text(img, cx + 26, cy + 112, desc, color=RGB_SCENE_SUB, font=FONT_SM)
        hitmap.add(rect, "trigger_scene", sid)
