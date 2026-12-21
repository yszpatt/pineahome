"""Render 640x480 host PIL previews of the Warm Nordic Ceramic PineaHome UI."""
import argparse
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from config import load_config
from core.state_store import StateStore
from main import render_app_frame
from ui.theme import AssetCache, FONT_SIZES, HitMap

FONT_PATH = "/usr/share/fonts/adobe-source-han-sans/SourceHanSansCN-Normal.otf"
OUT_DIR = APP_ROOT / "tmp" / "ui_preview"


class PILCanvasShim:
    """Mimics maix.image.Image drawing API using Pillow for accurate host preview."""

    def __init__(self, w: int = 640, h: int = 480) -> None:
        self._w = w
        self._h = h
        self.image = Image.new("RGBA", (w, h), (240, 236, 228, 255))
        self.draw = ImageDraw.Draw(self.image)
        self._fonts = {
            name: ImageFont.truetype(FONT_PATH, size=px)
            for name, px in FONT_SIZES.items()
        }

    def width(self) -> int:
        return self._w

    def height(self) -> int:
        return self._h

    def make_color(self, rgb: tuple[int, int, int]):
        return (rgb[0], rgb[1], rgb[2], 255)

    def measure_text(self, text: str, font: str = "cn_26", scale: float = 1.0) -> tuple[int, int]:
        f = self._fonts.get(font, self._fonts["cn_26"])
        bbox = self.draw.textbbox((0, 0), text, font=f)
        return max(1, int((bbox[2] - bbox[0]) * scale)), max(1, int((bbox[3] - bbox[1]) * scale))

    def draw_rect(self, x: int, y: int, w: int, h: int, color, thickness: int = 1) -> None:
        if thickness == -1:
            self.draw.rectangle((x, y, x + w - 1, y + h - 1), fill=color)
        else:
            self.draw.rectangle((x, y, x + w - 1, y + h - 1), outline=color, width=thickness)

    def draw_image(self, x: int, y: int, sprite: Image.Image) -> None:
        self.image.alpha_composite(sprite, dest=(x, y))

    def draw_string(self, x: int, y: int, text: str, color, scale: float = 1.0, font: str = "cn_26") -> None:
        f = self._fonts.get(font, self._fonts["cn_26"])
        # Compensate PIL font top bearing so preview matches MaixPy top-left layout
        bbox = self.draw.textbbox((0, 0), text, font=f)
        self.draw.text((x - bbox[0], y - bbox[1] // 2), text, font=f, fill=color)


class MockCamFrame:
    def __init__(self, w: int = 264, h: int = 198) -> None:
        im = Image.new("RGBA", (w, h), (36, 44, 56, 255))
        dr = ImageDraw.Draw(im)
        dr.rectangle((45, 85, 220, 178), fill=(68, 76, 92, 255), outline=(104, 118, 138, 255), width=2)
        dr.rectangle((70, 110, 130, 155), fill=(88, 138, 118, 255))
        self.im = im

    def resize(self, w: int, h: int):
        return self.im.resize((w, h), Image.Resampling.LANCZOS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Directory for preview PNGs")
    out_dir = parser.parse_args().out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(APP_ROOT, picoclaw_dir=None, modelbest_dir=None)
    store = StateStore(cfg)
    store.set_ha_connection(True, "ws", "")
    store.replace_entities(
        [
            {"entity_id": "sensor.living_room_temperature", "state": "24.5", "attributes": {}},
            {"entity_id": "sensor.living_room_humidity", "state": "52", "attributes": {}},
            {"entity_id": "light.living_room_main", "state": "on", "attributes": {"brightness": 153, "friendly_name": "客厅主灯"}},
            {"entity_id": "light.living_room_ambient", "state": "off", "attributes": {"friendly_name": "氛围灯带"}},
            {"entity_id": "climate.living_room_ac", "state": "cool", "attributes": {"temperature": 24, "current_temperature": 25.1, "friendly_name": "客厅空调"}},
            {"entity_id": "cover.living_room_curtain", "state": "closed", "attributes": {"current_position": 0, "friendly_name": "客厅窗帘"}},
        ]
    )
    store.update_health(
        {
            "cpu_pct": 14.2,
            "soc_temp": 38.6,
            "ram_pct": 31.0,
            "ram_str": "138M/447M",
            "bat_v": 3.98,
            "bat_pct": "95",
            "wlan_ip": "192.168.9.32",
            "degrade_tier": "online",
        }
    )
    store.update_vision(
        active=True,
        mode="npu",
        fps=10.0,
        person_present=True,
        last_summary="客厅沙发区域正常，未见宠物上沙发。",
        detections=[{"label": "person", "confidence": 0.92, "bbox": (0.18, 0.22, 0.45, 0.85)}],
        vlm_calls_today=3,
    )
    store.set_fill_light_duty(25)

    assets = AssetCache(loader=lambda p: Image.open(p).convert("RGBA"))
    hm = HitMap()
    canvas = PILCanvasShim()

    # 1. Switchboard Home (P0/P1 asymmetric layout)
    store.set_screen_awake(True)
    store.set_active_tab(0)
    store.set_active_device_sheet(None)
    render_app_frame(canvas, store.snapshot(), cfg, hm, assets=assets)
    canvas.image.save(out_dir / "01_home_living.png")

    # 2. P2 Focused Device Sheet - Climate
    store.set_active_device_sheet("climate.living_room_ac")
    render_app_frame(canvas, store.snapshot(), cfg, hm, assets=assets)
    canvas.image.save(out_dir / "02_device_sheet_ac.png")

    # 3. P2 Focused Device Sheet - Light Dimming
    store.set_active_device_sheet("light.living_room_main")
    render_app_frame(canvas, store.snapshot(), cfg, hm, assets=assets)
    canvas.image.save(out_dir / "03_device_sheet_light.png")

    # 4. Scenes
    store.set_active_tab(1)
    render_app_frame(canvas, store.snapshot(), cfg, hm, assets=assets)
    canvas.image.save(out_dir / "04_scenes.png")

    # 5. Spatial Guard
    store.set_active_tab(2)
    render_app_frame(canvas, store.snapshot(), cfg, hm, cam_frame=MockCamFrame(), assets=assets)
    canvas.image.save(out_dir / "05_guard.png")

    # 6. Settings
    store.set_active_tab(3)
    render_app_frame(canvas, store.snapshot(), cfg, hm, assets=assets)
    canvas.image.save(out_dir / "06_settings.png")

    # 7. Standby Clock
    store.set_screen_awake(False)
    render_app_frame(canvas, store.snapshot(), cfg, hm, assets=assets)
    canvas.image.save(out_dir / "07_standby.png")

    print("Rendered 7 v3 previews in", out_dir)


if __name__ == "__main__":
    main()
