"""Warm Ceramic voice interaction modal overlay with large 22-26px text."""
from typing import Any

from ui.theme import (
    AssetCache,
    FONT_MD,
    FONT_SM,
    HitMap,
    RGB_AMBER,
    RGB_BLUE,
    RGB_DANGER,
    RGB_INK,
    RGB_INK_SUB,
    RGB_TEAL,
    RGB_WHITE,
    draw_bar,
    draw_pill_button,
    draw_sprite,
    draw_text,
    draw_wrapped_text,
)


def render_voice_overlay(
    img: Any,
    snap: dict[str, Any],
    hitmap: HitMap,
    assets: AssetCache | None = None,
) -> None:
    vs = snap["voice_status"]
    if not vs.get("open"):
        return

    mx, my, mw, mh = 60, 74, 520, 320
    draw_sprite(img, assets, "modal_scrim", 0, 0)
    draw_sprite(img, assets, "modal_voice", mx, my, fallback_rect=(mx, my, mw, mh))

    phase = str(vs.get("phase", "idle"))
    phase_lbl = {
        "listening": "请说话，正在聆听...",
        "recognizing": "正在识别语音...",
        "thinking": "正在执行中...",
        "speaking": "执行完成",
        "error": "未能听清",
    }.get(phase, "语音控制")
    accent = RGB_TEAL if phase in ("listening", "speaking") else (RGB_DANGER if phase == "error" else RGB_BLUE)

    draw_text(img, mx + 24, my + 18, phase_lbl, color=accent, font=FONT_MD)

    mic_db = float(vs.get("mic_db", -60.0))
    lvl_pct = max(0.0, min(100.0, (mic_db + 60.0) * 100.0 / 60.0))
    draw_bar(img, mx + 24, my + 56, mw - 48, 8, lvl_pct, RGB_TEAL if phase == "listening" else RGB_BLUE)

    # Rounded stone transcript box
    draw_sprite(img, assets, "voice_box", mx + 24, my + 76, fallback_rect=(mx + 24, my + 76, mw - 48, 68))
    transcript = str(vs.get("transcript") or "试试说：“打开客厅主灯”")
    draw_wrapped_text(img, mx + 38, my + 86, mw - 76, transcript, color=RGB_INK, font=FONT_SM, max_lines=2, line_step=25)

    # Rounded stone reply box
    draw_sprite(img, assets, "voice_box", mx + 24, my + 156, fallback_rect=(mx + 24, my + 156, mw - 48, 68))
    reply = str(vs.get("error") or vs.get("reply") or "支持：调高空调温度、打开观影模式、开启隐私")
    r_col = RGB_AMBER if vs.get("error") else RGB_INK_SUB
    draw_wrapped_text(img, mx + 38, my + 166, mw - 76, reply, color=r_col, font=FONT_SM, max_lines=2, line_step=25)

    retry_rect = (mx + 40, my + 244, 206, 54)
    close_rect = (mx + 274, my + 244, 206, 54)
    draw_pill_button(img, assets, retry_rect, "再说一句", "modal_btn_ink", text_color=RGB_WHITE, font=FONT_MD)
    draw_pill_button(img, assets, close_rect, "关闭", "modal_btn_off", text_color=RGB_INK, font=FONT_MD)
    hitmap.add(retry_rect, "start_voice")
    hitmap.add(close_rect, "close_voice")
