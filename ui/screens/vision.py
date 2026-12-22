"""Streamlined 2-card Spatial Guard screen (privacy-first, calm hierarchy)."""

from __future__ import annotations

from typing import Any

from ui.theme import (
    AssetCache,
    FONT_MD,
    FONT_SM,
    FONT_XS,
    HitMap,
    RGB_INK,
    RGB_INK_SUB,
    RGB_TEAL,
    RGB_WHITE,
    draw_center_text,
    draw_pill_button,
    draw_right,
    draw_sprite,
    draw_text,
)

RGB_PRIVACY = (134, 76, 160)

_RULE_SHORT_NAMES = {
    "welcome_home": "回家亮灯",
    "auto_leave": "自动离家",
    "pet_on_sofa": "宠物看护",
    "leave_audit": "离家巡检",
    "fall_guard": "跌倒守护",
}


def _wrap_lines(text: str, width: int = 14, max_lines: int = 2) -> list[str]:
    clean = (text or "").strip()
    if not clean:
        return ["空间状态正常，暂无异常"]
    lines: list[str] = []
    cur = ""
    units = 0.0
    for ch in clean:
        w = 0.55 if ord(ch) < 128 else 1.0
        if units + w > width:
            lines.append(cur)
            if len(lines) >= max_lines:
                lines[-1] = lines[-1][:-1] + "…"
                return lines
            cur = ch
            units = w
        else:
            cur += ch
            units += w
    if cur:
        lines.append(cur)
    return lines[:max_lines]


def render_vision(
    img: Any,
    snap: dict[str, Any],
    cfg: dict[str, Any],
    hitmap: HitMap,
    assets: AssetCache | None = None,
    cam_frame: Any = None,
) -> None:
    """Render left camera/guard summary card and right rule toggles card."""
    priv_on = bool(snap.get("privacy_mode", False))
    vis = snap.get("vision_status", {})

    # Left Card (16, 66, 316, 346)
    draw_sprite(img, assets, "card_guard_left", 16, 66, fallback_rect=(16, 66, 316, 346))
    status_title = "隐私模式" if priv_on else "空间守护中"
    status_sub = "摄像头已停止" if priv_on else ("AI 巡检在线" if vis.get("active", True) else "待机中")
    status_col = RGB_PRIVACY if priv_on else RGB_TEAL

    draw_text(img, 36, 84, status_title, color=RGB_INK, font=FONT_MD)
    draw_right(img, 312, 89, status_sub, color=status_col, font=FONT_XS)

    arming_mode = str(
        vis.get("arming_mode")
        or cfg.get("vision", {}).get("monitor", {}).get("arming_mode", "home")
        or "home"
    ).strip().lower()
    arming_label = {"home": "在家", "away": "离家", "night": "夜间"}.get(arming_mode, "在家")
    draw_text(img, 36, 102, f"{arming_label} · {arming_mode}", color=RGB_TEAL, font=FONT_XS)

    if not priv_on and cam_frame is not None:
        try:
            thumb = cam_frame.resize(200, 150)
            img.draw_image(74, 122, thumb)
        except Exception:
            draw_sprite(img, assets, "ic_shield_big", 146, 152)
    else:
        draw_sprite(img, assets, "ic_shield_big", 146, 146)
        hint = "镜头已物理断开" if priv_on else "等待本地视觉画面"
        draw_center_text(img, (32, 214, 284, 30), hint, color=RGB_INK_SUB, font=FONT_SM)

    summary = vis.get("last_summary") or "客厅区域正常，暂无异常事件。"
    for idx, line in enumerate(_wrap_lines(summary, width=14, max_lines=2)):
        draw_text(img, 36, 282 + idx * 26, line, color=RGB_INK_SUB, font=FONT_XS)

    # Bottom 2 Guard action buttons (34, 348) & (180, 348)
    priv_spr = "guard_btn_privacy" if priv_on else "guard_btn_ink"
    priv_lbl = "恢复监测" if priv_on else "开启隐私"
    draw_pill_button(
        img, assets, (34, 348, 136, 44), priv_lbl,
        priv_spr, text_color=RGB_WHITE, font=FONT_SM,
    )
    hitmap.add((34, 348, 136, 44), "toggle_privacy")

    draw_pill_button(
        img, assets, (178, 348, 136, 44), "立即复核",
        "guard_btn_off", text_color=RGB_INK, font=FONT_SM,
    )
    hitmap.add((178, 348, 136, 44), "manual_vlm_review")

    # Right Card (346, 66, 278, 346) - Spatial Rules
    draw_sprite(img, assets, "card_guard_right", 346, 66, fallback_rect=(346, 66, 278, 346))
    rules_cfg = cfg.get("vision", {}).get("rules", {})
    raw_rule_states = vis.get("rules", {})
    rule_states = raw_rule_states if isinstance(raw_rule_states, dict) else {}

    if isinstance(rules_cfg, dict):
        rules_list = [
            {
                "id": rid,
                "name": (meta.get("name") if isinstance(meta, dict) else None)
                or _RULE_SHORT_NAMES.get(rid, rid),
                "enabled": meta.get("enabled", True) if isinstance(meta, dict) else bool(meta),
            }
            for rid, meta in rules_cfg.items()
        ]
    elif isinstance(rules_cfg, list):
        rules_list = [r for r in rules_cfg if isinstance(r, dict)]
    else:
        rules_list = []

    if not rules_list:
        rules_list = [
            {"id": rid, "name": _RULE_SHORT_NAMES.get(rid, rid), "enabled": bool(en)}
            for rid, en in rule_states.items()
        ]

    enabled_cnt = sum(1 for r in rules_list if rule_states.get(r.get("id"), r.get("enabled", True)))
    draw_text(img, 366, 84, "守护规则", color=RGB_INK, font=FONT_MD)
    draw_right(img, 604, 89, f"{enabled_cnt}/{len(rules_list)} 启用", color=RGB_INK_SUB, font=FONT_XS)

    visible_rules = rules_list[:5]
    if len(visible_rules) <= 4:
        start_y, pitch, hit_y_off, hit_h = 140, 62, -10, 52
    else:
        start_y, pitch, hit_y_off, hit_h = 128, 54, -6, 48

    for idx, rule in enumerate(visible_rules):
        rid = rule.get("id", f"rule_{idx}")
        label = _RULE_SHORT_NAMES.get(rid, rule.get("name", rid))
        enabled = bool(rule_states.get(rid, rule.get("enabled", True)))
        ry = start_y + idx * pitch
        draw_text(img, 366, ry + 4, label, color=RGB_INK, font=FONT_SM)
        draw_sprite(img, assets, "toggle_on_teal" if enabled else "toggle_off", 552, ry + 2)
        hitmap.add((354, ry + hit_y_off, 260, hit_h), "toggle_rule", rid)
