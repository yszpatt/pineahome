"""Settings & system health screen (spacious 3-column metrics + calm controls)."""

from __future__ import annotations

from typing import Any

from ui.theme import (
    AssetCache,
    FONT_LG,
    FONT_MD,
    FONT_SM,
    FONT_XS,
    HitMap,
    RGB_INK,
    RGB_INK_SUB,
    RGB_WHITE,
    _make_color,
    draw_pill_button,
    draw_right,
    draw_sprite,
    draw_text,
)

RGB_DIVIDER = (224, 217, 206)


def render_system(
    img: Any,
    snap: dict[str, Any],
    cfg: dict[str, Any],
    hitmap: HitMap,
    assets: AssetCache | None = None,
) -> None:
    """Render 3-column hardware diagnostics, fill-light pills, and 3 system actions."""
    health = snap.get("health", {})
    ha_ok = bool(snap.get("ha_connected", False))
    wlan_ip = health.get("wlan_ip") or "--"

    # Top Diagnostics Card (16, 66, 608, 124)
    draw_sprite(img, assets, "card_set_top", 16, 66, fallback_rect=(16, 66, 608, 124))
    draw_text(img, 36, 80, "运行状态", color=RGB_INK_SUB, font=FONT_SM)
    ha_text = "HA 在线" if ha_ok else ("HA 待配令牌" if snap.get("ha_mode") == "unconfigured" else "HA 离线")
    web_cfg = cfg.get("web", {})
    if web_cfg.get("enabled", True) and wlan_ip not in ("", "-", "--"):
        addr_label = f"后台 {wlan_ip}:{int(web_cfg.get('port', 8088))}"
    else:
        addr_label = f"IP {wlan_ip}"
    draw_right(img, 604, 82, f"{addr_label} · {ha_text}", color=RGB_INK_SUB, font=FONT_XS)

    soc_temp = health.get("soc_temp", 0.0)
    ram_pct = health.get("ram_pct", 0.0)
    bat_raw = str(health.get("bat_pct", "--"))
    bat_text = f"{bat_raw}%" if bat_raw.isdigit() else ("外接电源" if bat_raw in ("--", "AC", "") else bat_raw)

    cols = [
        (36, "SoC 温度", f"{soc_temp:.0f}°C"),
        (238, "内存占用", f"{ram_pct:.0f}%"),
        (440, "供电电量", bat_text),
    ]
    for cx, lbl, val in cols:
        draw_text(img, cx, 114, lbl, color=RGB_INK_SUB, font=FONT_XS)
        draw_text(img, cx, 140, val, color=RGB_INK, font=FONT_LG)

    div_col = _make_color(img, RGB_DIVIDER)
    img.draw_rect(216, 118, 1, 54, div_col, thickness=-1)
    img.draw_rect(418, 118, 1, 54, div_col, thickness=-1)

    # Middle Hardware & AI Controls Card (16, 204, 608, 126)
    draw_sprite(img, assets, "card_set_mid", 16, 204, fallback_rect=(16, 204, 608, 126))
    draw_text(img, 36, 229, "补光灯", color=RGB_INK, font=FONT_MD)

    duty = int(snap.get("fill_light_duty", 0))
    levels = [
        ("关闭", 0, duty == 0, 156),
        ("柔光", 25, 0 < duty <= 50, 308),
        ("高亮", 80, duty > 50, 460),
    ]
    for label, val, active, px in levels:
        rect = (px, 218, 138, 48)
        draw_pill_button(
            img, assets, rect, label,
            "set_pill_on" if active else "set_pill_off",
            text_color=RGB_WHITE if active else RGB_INK, font=FONT_SM,
        )
        hitmap.add(rect, "set_fill_light", val)

    tier = health.get("degrade_tier", "online")
    v_cfg = cfg.get("voice", {})
    asr_url = str(v_cfg.get("asr_url", "")).strip()
    asr_mode = str(v_cfg.get("asr_mode", "auto")).strip().lower()
    if asr_mode == "offline":
        asr_lbl = "本机离线 KWS"
    elif asr_mode == "offline_first":
        asr_lbl = "离线+SenseVoice" if asr_url else "本机离线 KWS"
    elif asr_mode == "auto":
        asr_lbl = "SenseVoice+离线" if asr_url else "本机离线 KWS"
    else:
        if v_cfg.get("wake_word", {}).get("enabled") and asr_url:
            asr_lbl = "唤醒+SenseVoice"
        else:
            asr_lbl = "SenseVoice 就绪" if asr_url else "未配置"
    vlm_lbl = "MiniCPM 在线" if tier == "online" else f"降级 ({tier})"
    draw_text(img, 36, 288, f"语音服务：{asr_lbl}   |   视觉模型：{vlm_lbl}", color=RGB_INK_SUB, font=FONT_XS)

    # Bottom 3 Action Buttons (y=346, 194x54)
    actions = [
        ("刷新状态", (16, 346, 194, 54), "sys_act_off", RGB_INK, "refresh_ha"),
        ("息屏待机", (223, 346, 194, 54), "sys_act_ink", RGB_WHITE, "enter_standby"),
        ("退出应用", (430, 346, 194, 54), "sys_act_danger", RGB_WHITE, "exit_app"),
    ]
    for label, rect, sprite, tcol, act in actions:
        draw_pill_button(img, assets, rect, label, sprite, text_color=tcol, font=FONT_MD)
        hitmap.add(rect, act)
