"""Compatibility module re-exporting room switchboard and scenes screens."""
from ui.screens.home import render_home as render_devices
from ui.screens.scenes import render_scenes

__all__ = ["render_devices", "render_scenes"]
