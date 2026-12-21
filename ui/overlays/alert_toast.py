"""High-contrast floating alert toast and Warm Ceramic confirmation dialog."""
from typing import Any

from ui.theme import (
    AssetCache,
    FONT_MD,
    FONT_SM,
    FONT_XS,
    HitMap,
    RGB_AMBER,
    RGB_DANGER,
    RGB_INK,
    RGB_INK_SUB,
    RGB_WHITE,
    RGB_WHITE_SUB,
    draw_pill_button,
    draw_sprite,
    draw_text,
    draw_wrapped_text,
)


def render_alert_toast(
    img: Any,
    snap: dict[str, Any],
    hitmap: HitMap,
    assets: AssetCache | None = None,
) -> None:
    toast = snap.get("active_toast")
    if not toast:
        return

    tx, ty, tw, th = 30, 58, 580, 74
    draw_sprite(img, assets, "toast_banner", tx, ty, fallback_rect=(tx, ty, tw, th))

    sev = str(toast.get("severity", "info"))
    title_col = RGB_DANGER if sev == "alert" else (RGB_AMBER if sev == "warning" else RGB_WHITE)
    draw_text(img, tx + 20, ty + 10, str(toast.get("title", "提示")), color=title_col, font=FONT_SM)
    draw_wrapped_text(img, tx + 20, ty + 40, 444, str(toast.get("message", "")), color=RGB_WHITE_SUB, font=FONT_XS, max_lines=1)

    dismiss_rect = (tx + 480, ty + 15, 84, 44)
    draw_pill_button(img, assets, dismiss_rect, "忽略", "toast_dismiss", text_color=RGB_WHITE, font=FONT_SM)
    hitmap.add(dismiss_rect, "dismiss_toast")


def render_confirm_dialog(
    img: Any,
    snap: dict[str, Any],
    hitmap: HitMap,
    assets: AssetCache | None = None,
) -> None:
    pending = snap.get("pending_confirm")
    if not pending:
        return

    mx, my, mw, mh = 70, 102, 500, 270
    draw_sprite(img, assets, "modal_scrim", 0, 0)
    draw_sprite(img, assets, "modal_confirm", mx, my, fallback_rect=(mx, my, mw, mh))

    draw_text(img, mx + 28, my + 22, str(pending.get("title", "安全确认")), color=RGB_DANGER, font=FONT_MD)
    draw_wrapped_text(
        img,
        mx + 28,
        my + 66,
        mw - 56,
        str(pending.get("message", "")),
        color=RGB_INK,
        font=FONT_SM,
        max_lines=3,
        line_step=30,
    )
    draw_text(img, mx + 28, my + 162, "高危操作涉及门锁或安防，请确认。", color=RGB_INK_SUB, font=FONT_XS)

    cancel_rect = (mx + 28, my + 196, 206, 54)
    confirm_rect = (mx + 266, my + 196, 206, 54)
    draw_pill_button(img, assets, cancel_rect, "取消", "modal_btn_off", text_color=RGB_INK, font=FONT_MD)
    draw_pill_button(img, assets, confirm_rect, "确认执行", "modal_btn_danger", text_color=RGB_WHITE, font=FONT_MD)
    hitmap.add(cancel_rect, "resolve_confirm", {"confirm_id": pending["confirm_id"], "approved": False})
    hitmap.add(confirm_rect, "resolve_confirm", {"confirm_id": pending["confirm_id"], "approved": True})
