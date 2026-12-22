"""Layered configuration loader and validator for PineaHome."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any

import yaml

from core.modelbest_auth import DEFAULT_MODELBEST_CFG_DIR, is_bound
from core.o5_protocol import O5_MODE_ALIASES, normalize_o5_mode
from voice.voice_ref import validate_voice_ref_spec

APP_DIR = Path(__file__).resolve().parent
DEFAULT_PICOCLAW_DIR = Path("/root/.picoclaw")

SECRET_PATHS: tuple[tuple[str, str], ...] = (
    ("home_assistant", "token"),
    ("voice", "asr_api_key"),
    ("ai", "api_key"),
    ("web", "auth_token"),
)
SECRET_MASK_SENTINEL = "__PINEA_SECRET_KEEP__"
VALID_ASR_MODES = frozenset({"auto", "lan", "offline_first", "offline"})
VALID_ARMING_MODES = frozenset({"home", "away", "night"})
VALID_CLOUD_UPLOAD_POLICIES = frozenset({"off", "ask_only", "guard_and_ask", "by_mode"})
VALID_JSON_MODES = frozenset({"prompt", "json_object"})
VALID_MAX_TOKENS_FIELDS = frozenset({"max_tokens", "max_completion_tokens"})
VALID_HA_NOTIFY_SEVERITIES = frozenset({"off", "info", "warning", "alert"})
VALID_AI_PROTOCOLS = frozenset({"o5_realtime", "chat_completions"})
VALID_O5_PROTOCOL_VERSIONS = frozenset({"3", "4", "5", "auto"})
VALID_AUDIO_OUTPUT_FORMATS = frozenset({"auto", "f32le", "pcm16"})
VALID_O5_MODES = frozenset({"full_duplex"})
VALID_O5_OMNI_MODES = frozenset({"video", "audio"})
VALID_O5_INPUT_MODES = frozenset({"fc_duplex", "full_duplex"})
VALID_ECHO_MODES = frozenset(
    {"auto", "hwref", "axfixed", "subband", "gate", "half_duplex", "off"}
)
VALID_GUARD_PROMPT_MODES = frozenset({"off", "static_wav", "voxcpm2", "ha_speaker"})
VALID_HWREF_PLAY_RATES = frozenset({16000, 24000, 48000})

PHASE1_DEFAULTS: dict[str, Any] = {
    "voice": {
        "local_speaker_enabled": True,
        "local_speaker_gain": 45,
        "guard_prompt_mode": "static_wav",
        "tts_ref_audio": "builtin:zh-female-calm.wav",
        "voxcpm_dynamic_fallback": True,
        "audio_assets_dir": "assets/audio",
        "duplex": {
            "hwref_route": 3,
            "hwref_play_rate": 48000,
        },
    },
    "ai": {
        "protocol": "o5_realtime",
        "realtime_url": "wss://api.modelbest.cn/v1/realtime",
        "model": "MiniCPM-o-5.5",
        "fallback_http_model": "MiniCPM-V-4.7-35B-A3B",
        "budget_reserve_pct": 20,
        "capabilities": {
            "multi_image": True,
            "max_frames": 3,
            "json_mode": "prompt",
            "max_tokens": 350,
            "max_tokens_field": "max_tokens",
            "temperature": 0.2,
        },
        "realtime": {
            "enabled": True,
            "mode": "full_duplex",
            "omni_mode": "video",
            "input_mode": "fc_duplex",
            "protocol_version": "5",
            "audio_output_format": "auto",
            "voice": "builtin:zh-female-calm.wav",
            "echo_mode": "auto",
            "input_volume": 1.0,
            "output_volume": 0.65,
            "mic_gate_while_playing": False,
            "allow_barge_in": True,
            "gate_tail_ms": 200,
            "idle_timeout_s": 25,
            "max_session_s": 180,
            "enable_video": True,
            "video_jpeg_quality": 60,
            "fallback_to_legacy_voice": True,
            "system_prompt": "",
        },
    },
    "vision": {
        "privacy": {
            "cloud_upload_policy": "by_mode",
            "mode_upload_policy": {
                "home": "ask_only",
                "away": "guard_and_ask",
                "night": "guard_and_ask",
            },
            "require_web_auth_for_media": True,
            "privacy_masks": [],
        },
        "motion": {
            "enabled": True,
            "grid_size": [32, 24],
            "sensitivity": 0.08,
            "settle_delay_s": 1.5,
        },
        "frame_ring": {
            "max_frames": 3,
            "max_width": 512,
            "jpeg_quality": 70,
            "max_total_bytes": 153600,
            "ttl_s": 60.0,
        },
        "monitor": {
            "arming_mode": "home",
            "scene_arming_map": {
                "scene.leave_home": "away",
                "scene.home_welcome": "home",
                "scene.sleep_mode": "night",
            },
            "context_reuse_ttl_s": 30.0,
            "change_digest": {"enabled": True, "cooldown_s": 300.0},
        },
        "schedule": {
            "quiet_hours_enabled": True,
            "quiet_start": "23:00",
            "quiet_end": "07:30",
            "suppress_speaker_in_quiet": True,
        },
        "storage": {
            "db_path": "data/events.db",
            "max_events": 500,
            "retention_days": 7,
            "save_snapshots": False,
        },
        "rules": {
            "welcome_home": {
                "only_turn_on_from_away": True,
            },
            "auto_leave": {
                "enabled": True,
                "name": "自动离家",
                "threshold_s": 300,
                "person_confirm_s": 2.0,
                "post_leave_guard_s": 20.0,
                "cooldown_s": 600.0,
                "pre_off_warn_s": 60.0,
                "ignore_pets": True,
                "pause_in_night": True,
                "pause_in_quiet_hours": True,
                "scene_id": "scene.leave_home",
                "speech": "已进入离家守护模式",
                "warn_speech": "客厅无人，即将进入离家守护模式",
            },
        },
    },
    "alerts": {
        "ha_notify_min_severity": "warning",
    },
}

_TIME_HHMM_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def _coerce_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("", "0", "false", "no", "off", "none", "null"):
            return False
        if low in ("1", "true", "yes", "on"):
            return True
    return default if val is None else bool(val)


def _coerce_float(val: Any, default: float) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _try_coerce_float(val: Any) -> Any:
    if isinstance(val, bool) or val is None:
        return val
    try:
        num = float(val)
    except (TypeError, ValueError):
        return val
    return num if math.isfinite(num) else val


def _require_finite_number(
    val: Any,
    field: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"{field} must be a finite number")
    try:
        num = float(val)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be a finite number")
    if not math.isfinite(num):
        raise ValueError(f"{field} must be a finite number")
    if min_val is not None and num < min_val:
        raise ValueError(f"{field} must be >= {min_val}")
    if max_val is not None and num > max_val:
        raise ValueError(f"{field} must be <= {max_val}")
    return num


def _coerce_int(val: Any, default: int) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _normalize_scenes(cfg: dict[str, Any]) -> None:
    """Normalize optional `scenes[].actions` without injecting empty keys onto plain scenes."""
    scenes = cfg.get("scenes")
    if not isinstance(scenes, list):
        return
    for sc in scenes:
        if not isinstance(sc, dict):
            continue
        if "actions" not in sc or not isinstance(sc.get("actions"), list):
            continue
        norm_actions: list[Any] = []
        for raw_act in sc["actions"]:
            if not isinstance(raw_act, dict):
                norm_actions.append(raw_act)
                continue
            act = dict(raw_act)
            act["enabled"] = _coerce_bool(act.get("enabled", True), True)
            domain = str(act.get("domain", "") or "").strip().lower()
            service = str(act.get("service", "") or "").strip().lower()
            entity_id = str(act.get("entity_id", "") or "").strip()
            if not domain and "." in entity_id:
                domain = entity_id.split(".", 1)[0].strip().lower()
            act["domain"] = domain
            act["service"] = service
            act["entity_id"] = entity_id
            if "name" in act:
                act["name"] = str(act.get("name", "") or "").strip()
            if "match_keywords" in act and isinstance(act["match_keywords"], (list, tuple)):
                act["match_keywords"] = [
                    str(k).strip() for k in act["match_keywords"] if str(k or "").strip()
                ]
            if "data" in act and isinstance(act["data"], dict):
                act["data"] = deepcopy(act["data"])
            norm_actions.append(act)
        sc["actions"] = norm_actions


def _normalize_phase1_fields(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fill Phase 1 defaults and coerce UI-submitted fields into clean primitives."""
    out = deep_merge(PHASE1_DEFAULTS, cfg) if isinstance(cfg, dict) else deepcopy(PHASE1_DEFAULTS)
    voice_cfg = out.get("voice")
    if isinstance(voice_cfg, dict):
        voice_cfg["local_speaker_enabled"] = _coerce_bool(
            voice_cfg.get("local_speaker_enabled", True), True
        )
        voice_cfg["local_speaker_gain"] = _try_coerce_float(
            voice_cfg.get("local_speaker_gain", 45)
        )
        if isinstance(voice_cfg["local_speaker_gain"], float) and voice_cfg["local_speaker_gain"].is_integer():
            voice_cfg["local_speaker_gain"] = int(voice_cfg["local_speaker_gain"])
        voice_cfg["guard_prompt_mode"] = str(
            voice_cfg.get("guard_prompt_mode", "static_wav") or "static_wav"
        ).strip().lower()
        voice_cfg["tts_ref_audio"] = str(
            voice_cfg.get("tts_ref_audio", "builtin:zh-female-calm.wav")
            or "builtin:zh-female-calm.wav"
        ).strip()
        voice_cfg["voxcpm_dynamic_fallback"] = _coerce_bool(
            voice_cfg.get("voxcpm_dynamic_fallback", True), True
        )
        voice_cfg["audio_assets_dir"] = str(
            voice_cfg.get("audio_assets_dir", "assets/audio") or "assets/audio"
        ).strip()
        duplex_cfg = voice_cfg.get("duplex")
        if not isinstance(duplex_cfg, dict):
            duplex_cfg = deepcopy(PHASE1_DEFAULTS["voice"]["duplex"])
            voice_cfg["duplex"] = duplex_cfg
        duplex_cfg["hwref_route"] = _try_coerce_float(duplex_cfg.get("hwref_route", 3))
        if isinstance(duplex_cfg["hwref_route"], float) and duplex_cfg["hwref_route"].is_integer():
            duplex_cfg["hwref_route"] = int(duplex_cfg["hwref_route"])
        duplex_cfg["hwref_play_rate"] = _try_coerce_float(duplex_cfg.get("hwref_play_rate", 48000))
        if isinstance(duplex_cfg["hwref_play_rate"], float) and duplex_cfg["hwref_play_rate"].is_integer():
            duplex_cfg["hwref_play_rate"] = int(duplex_cfg["hwref_play_rate"])
    ai_cfg = out.get("ai")
    if isinstance(ai_cfg, dict):
        ai_cfg["budget_reserve_pct"] = _coerce_int(ai_cfg.get("budget_reserve_pct", 20), 20)
        caps = ai_cfg.get("capabilities")
        if not isinstance(caps, dict):
            caps = deepcopy(PHASE1_DEFAULTS["ai"]["capabilities"])
            ai_cfg["capabilities"] = caps
        caps["multi_image"] = _coerce_bool(caps.get("multi_image", True), True)
        caps["max_frames"] = max(1, _coerce_int(caps.get("max_frames", 3), 3))
        caps["json_mode"] = str(caps.get("json_mode", "prompt") or "prompt").strip().lower()
        caps["max_tokens"] = max(1, _coerce_int(caps.get("max_tokens", 350), 350))
        caps["max_tokens_field"] = str(
            caps.get("max_tokens_field", "max_tokens") or "max_tokens"
        ).strip()
        temp = caps.get("temperature", 0.2)
        if temp is None or (isinstance(temp, str) and temp.strip() == ""):
            caps["temperature"] = None
        else:
            caps["temperature"] = _coerce_float(temp, 0.2)
        ai_cfg["protocol"] = str(
            ai_cfg.get("protocol", "o5_realtime") or "o5_realtime"
        ).strip().lower()
        ai_cfg["realtime_url"] = str(
            ai_cfg.get("realtime_url", "wss://api.modelbest.cn/v1/realtime") or ""
        ).strip()
        fb_raw = ai_cfg.get("fallback_http_model", "MiniCPM-V-4.7-35B-A3B")
        ai_cfg["fallback_http_model"] = "" if fb_raw is None else str(fb_raw).strip()
        rt_defaults = PHASE1_DEFAULTS["ai"]["realtime"]
        rt = ai_cfg.get("realtime")
        if not isinstance(rt, dict):
            rt = deepcopy(rt_defaults)
            ai_cfg["realtime"] = rt
        else:
            for dk, dv in rt_defaults.items():
                if dk not in rt or rt.get(dk) is None:
                    rt[dk] = deepcopy(dv)
        rt["enabled"] = _coerce_bool(rt.get("enabled", True), True)
        rt_mode_raw = str(rt.get("mode", "full_duplex") or "full_duplex").strip().lower()
        rt["mode"] = (
            normalize_o5_mode(rt_mode_raw)
            if (rt_mode_raw in VALID_O5_MODES or rt_mode_raw in O5_MODE_ALIASES or rt_mode_raw in ("", "full-duplex"))
            else rt_mode_raw
        )
        rt["omni_mode"] = str(rt.get("omni_mode", "video") or "video").strip().lower()
        rt["input_mode"] = str(
            rt.get("input_mode", "fc_duplex") or "fc_duplex"
        ).strip().lower()
        pv_raw = rt.get("protocol_version", "5")
        pv_txt = str(pv_raw).strip().lower()
        if pv_txt in ("", "none", "null"):
            pv_txt = "5"
        elif pv_txt not in ("auto",):
            try:
                pv_txt = str(int(float(pv_txt)))
            except (TypeError, ValueError):
                pass
        rt["protocol_version"] = pv_txt
        rt["audio_output_format"] = str(
            rt.get("audio_output_format", "auto") or "auto"
        ).strip().lower()
        rt["voice"] = str(
            rt.get("voice", "builtin:zh-female-calm.wav")
            or "builtin:zh-female-calm.wav"
        ).strip()
        rt["echo_mode"] = str(rt.get("echo_mode", "auto") or "auto").strip().lower()
        for vkey in ("input_volume", "output_volume"):
            val_f = _coerce_float(rt.get(vkey, rt_defaults[vkey]), float(rt_defaults[vkey]))
            if val_f > 2.0 and val_f <= 100.0:
                val_f = val_f / 100.0
            rt[vkey] = round(val_f, 4)
        rt["mic_gate_while_playing"] = _coerce_bool(
            rt.get("mic_gate_while_playing", False), False
        )
        rt["allow_barge_in"] = _coerce_bool(rt.get("allow_barge_in", True), True)
        rt["gate_tail_ms"] = _coerce_int(rt.get("gate_tail_ms", 200), 200)
        idle_raw = rt.get("idle_timeout_s", 25)
        rt["idle_timeout_s"] = _coerce_float(idle_raw, 25.0)
        max_raw = rt.get("max_session_s", 180)
        rt["max_session_s"] = _coerce_float(max_raw, 180.0)
        rt["enable_video"] = _coerce_bool(rt.get("enable_video", True), True)
        rt["video_jpeg_quality"] = _coerce_int(rt.get("video_jpeg_quality", 60), 60)
        rt["fallback_to_legacy_voice"] = _coerce_bool(
            rt.get("fallback_to_legacy_voice", True), True
        )
        rt["system_prompt"] = str(rt.get("system_prompt", "") or "")

    vis_cfg = out.get("vision")
    if isinstance(vis_cfg, dict):
        privacy = vis_cfg.get("privacy")
        if not isinstance(privacy, dict):
            privacy = deepcopy(PHASE1_DEFAULTS["vision"]["privacy"])
            vis_cfg["privacy"] = privacy
        privacy["cloud_upload_policy"] = str(
            privacy.get("cloud_upload_policy", "by_mode") or "by_mode"
        ).strip().lower()
        mode_map = privacy.get("mode_upload_policy")
        if not isinstance(mode_map, dict):
            mode_map = deepcopy(PHASE1_DEFAULTS["vision"]["privacy"]["mode_upload_policy"])
            privacy["mode_upload_policy"] = mode_map
        privacy["mode_upload_policy"] = {
            str(k).strip().lower(): str(v or "").strip().lower()
            for k, v in mode_map.items()
        }
        privacy["require_web_auth_for_media"] = _coerce_bool(
            privacy.get("require_web_auth_for_media", True), True
        )
        masks = privacy.get("privacy_masks")
        if masks is None:
            masks = []
        if isinstance(masks, (list, tuple)):
            norm_masks: list[Any] = []
            for item in masks:
                if isinstance(item, (list, tuple)):
                    norm_masks.append([x for x in item])
                else:
                    norm_masks.append(item)
            privacy["privacy_masks"] = norm_masks
        else:
            privacy["privacy_masks"] = masks

        motion = vis_cfg.get("motion")
        if not isinstance(motion, dict):
            motion = deepcopy(PHASE1_DEFAULTS["vision"]["motion"])
            vis_cfg["motion"] = motion
        motion["enabled"] = _coerce_bool(motion.get("enabled", True), True)
        grid = motion.get("grid_size", [32, 24])
        if isinstance(grid, (list, tuple)) and len(grid) == 2:
            motion["grid_size"] = [
                max(1, _coerce_int(grid[0], 32)),
                max(1, _coerce_int(grid[1], 24)),
            ]
        else:
            motion["grid_size"] = [32, 24]
        sens = _coerce_float(motion.get("sensitivity", 0.08), 0.08)
        motion["sensitivity"] = round(max(0.01, min(0.5, sens)), 4)
        motion["settle_delay_s"] = max(
            0.0, _coerce_float(motion.get("settle_delay_s", 1.5), 1.5)
        )

        ring = vis_cfg.get("frame_ring")
        if not isinstance(ring, dict):
            ring = deepcopy(PHASE1_DEFAULTS["vision"]["frame_ring"])
            vis_cfg["frame_ring"] = ring
        ring["max_frames"] = max(1, _coerce_int(ring.get("max_frames", 3), 3))
        ring["max_width"] = max(16, _coerce_int(ring.get("max_width", 512), 512))
        ring["jpeg_quality"] = max(
            1, min(95, _coerce_int(ring.get("jpeg_quality", 70), 70))
        )
        ring["max_total_bytes"] = max(
            1024, _coerce_int(ring.get("max_total_bytes", 153600), 153600)
        )
        ring["ttl_s"] = max(1.0, _coerce_float(ring.get("ttl_s", 60.0), 60.0))

        monitor = vis_cfg.get("monitor")
        if not isinstance(monitor, dict):
            monitor = deepcopy(PHASE1_DEFAULTS["vision"]["monitor"])
            vis_cfg["monitor"] = monitor
        monitor["arming_mode"] = str(
            monitor.get("arming_mode", "home") or "home"
        ).strip().lower()
        scene_map = monitor.get("scene_arming_map")
        if not isinstance(scene_map, dict):
            scene_map = deepcopy(PHASE1_DEFAULTS["vision"]["monitor"]["scene_arming_map"])
            monitor["scene_arming_map"] = scene_map
        monitor["scene_arming_map"] = {
            str(k).strip(): str(v or "").strip().lower() for k, v in scene_map.items()
        }
        monitor["context_reuse_ttl_s"] = max(
            0.0, _coerce_float(monitor.get("context_reuse_ttl_s", 30.0), 30.0)
        )
        change_digest = monitor.get("change_digest")
        if not isinstance(change_digest, dict):
            change_digest = deepcopy(PHASE1_DEFAULTS["vision"]["monitor"]["change_digest"])
            monitor["change_digest"] = change_digest
        change_digest["enabled"] = _coerce_bool(change_digest.get("enabled", True), True)
        change_digest["cooldown_s"] = max(
            0.0, _coerce_float(change_digest.get("cooldown_s", 300.0), 300.0)
        )

        schedule = vis_cfg.get("schedule")
        if not isinstance(schedule, dict):
            schedule = deepcopy(PHASE1_DEFAULTS["vision"]["schedule"])
            vis_cfg["schedule"] = schedule
        schedule["quiet_hours_enabled"] = _coerce_bool(
            schedule.get("quiet_hours_enabled", True), True
        )
        schedule["quiet_start"] = str(schedule.get("quiet_start", "23:00") or "23:00").strip()
        schedule["quiet_end"] = str(schedule.get("quiet_end", "07:30") or "07:30").strip()
        schedule["suppress_speaker_in_quiet"] = _coerce_bool(
            schedule.get("suppress_speaker_in_quiet", True), True
        )

        storage = vis_cfg.get("storage")
        if not isinstance(storage, dict):
            storage = deepcopy(PHASE1_DEFAULTS["vision"]["storage"])
            vis_cfg["storage"] = storage
        storage["db_path"] = str(
            storage.get("db_path", "data/events.db") or "data/events.db"
        ).strip()
        storage["max_events"] = max(1, _coerce_int(storage.get("max_events", 500), 500))
        storage["retention_days"] = max(
            0, _coerce_int(storage.get("retention_days", 7), 7)
        )
        # Privacy redline: never allow camera frames to be persisted to disk.
        storage["save_snapshots"] = False

        rules = vis_cfg.get("rules")
        if isinstance(rules, dict):
            wh = rules.get("welcome_home")
            if isinstance(wh, dict):
                wh["enabled"] = _coerce_bool(wh.get("enabled", True), True)
                wh["only_turn_on_from_away"] = _coerce_bool(
                    wh.get("only_turn_on_from_away", True), True
                )
                wh["require_vlm"] = _coerce_bool(wh.get("require_vlm", False), False)
                if "absence_threshold_s" in wh:
                    wh["absence_threshold_s"] = _try_coerce_float(wh["absence_threshold_s"])
                if "cooldown_s" in wh:
                    wh["cooldown_s"] = _try_coerce_float(wh["cooldown_s"])
                if "scene_id" in wh:
                    wh["scene_id"] = str(wh.get("scene_id") or "").strip()
                if "speech" in wh:
                    wh["speech"] = str(wh.get("speech") or "")

            al = rules.get("auto_leave")
            if isinstance(al, dict):
                al["enabled"] = _coerce_bool(al.get("enabled", True), True)
                al["ignore_pets"] = _coerce_bool(al.get("ignore_pets", True), True)
                al["pause_in_night"] = _coerce_bool(al.get("pause_in_night", True), True)
                al["pause_in_quiet_hours"] = _coerce_bool(
                    al.get("pause_in_quiet_hours", True), True
                )
                for fkey in (
                    "threshold_s",
                    "person_confirm_s",
                    "post_leave_guard_s",
                    "cooldown_s",
                    "pre_off_warn_s",
                ):
                    if fkey in al:
                        al[fkey] = _try_coerce_float(al[fkey])
                if "name" in al:
                    al["name"] = str(al.get("name") or "").strip()
                if "scene_id" in al:
                    al["scene_id"] = str(al.get("scene_id") or "").strip()
                if "speech" in al:
                    al["speech"] = str(al.get("speech") or "")
                if "warn_speech" in al:
                    al["warn_speech"] = str(al.get("warn_speech") or "")

            pet = rules.get("pet_on_sofa")
            if isinstance(pet, dict):
                for fkey in ("dwell_s", "cooldown_s"):
                    if fkey in pet:
                        pet[fkey] = _try_coerce_float(pet[fkey])

            la = rules.get("leave_audit")
            if isinstance(la, dict) and "cooldown_s" in la:
                la["cooldown_s"] = _try_coerce_float(la["cooldown_s"])

            fall = rules.get("fall_guard")
            if isinstance(fall, dict):
                for fkey in (
                    "dwell_s",
                    "cooldown_s",
                    "aspect_ratio_threshold",
                    "min_bottom_y",
                ):
                    if fkey in fall:
                        fall[fkey] = _try_coerce_float(fall[fkey])

    alerts_cfg = out.get("alerts")
    if not isinstance(alerts_cfg, dict):
        alerts_cfg = deepcopy(PHASE1_DEFAULTS["alerts"])
        out["alerts"] = alerts_cfg
    alerts_cfg["ha_notify_min_severity"] = str(
        alerts_cfg.get("ha_notify_min_severity", "warning") or "warning"
    ).strip().lower()
    _normalize_scenes(out)
    return out


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` onto a copy of `base` without mutating inputs."""
    merged = deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = deepcopy(val)
    return merged


def _read_yaml_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration file {path} must contain a YAML mapping")
    return raw


def _apply_env_overrides(cfg: dict[str, Any]) -> dict[str, Any]:
    """Apply environment variable overrides for secrets and endpoint URLs."""
    env_map = (
        ("PINEA_HA_URL", ("home_assistant", "url")),
        ("PINEA_HA_TOKEN", ("home_assistant", "token")),
        ("PINEA_ASR_URL", ("voice", "asr_url")),
        ("PINEA_ASR_API_KEY", ("voice", "asr_api_key")),
        ("PINEA_VLM_URL", ("ai", "api_base")),
        ("PINEA_VLM_API_KEY", ("ai", "api_key")),
        ("PINEA_VLM_MODEL", ("ai", "model")),
        ("PINEA_WEB_TOKEN", ("web", "auth_token")),
    )
    for env_name, (section, key) in env_map:
        val = os.environ.get(env_name)
        if val is not None and val != "":
            cfg.setdefault(section, {})[key] = val.strip()
    return cfg


def validate_config(cfg: dict[str, Any], *, base_dir: Path | str | None = None) -> list[str]:
    """Validate structural invariants and return non-fatal warnings."""
    warnings: list[str] = []
    ha_cfg = cfg.get("home_assistant", {})
    if not ha_cfg.get("url"):
        raise ValueError("home_assistant.url is required")
    if not ha_cfg.get("token"):
        warnings.append("home_assistant.token is empty; HA requests will run in unconfigured mode")

    wd_cfg = cfg.get("watchdog", {})
    throttle_c = float(wd_cfg.get("temp_throttle_c", 78.0))
    recover_c = float(wd_cfg.get("temp_recover_c", 70.0))
    if recover_c >= throttle_c:
        raise ValueError("watchdog.temp_recover_c must be lower than watchdog.temp_throttle_c")

    rooms = cfg.get("rooms", [])
    if not isinstance(rooms, list) or not rooms:
        raise ValueError("rooms must be a non-empty list")
    for idx, room in enumerate(rooms):
        if not isinstance(room, dict) or not str(room.get("id", "")).strip() or not str(room.get("name", "")).strip():
            raise ValueError(f"rooms[{idx}] must include non-empty id and name")

    if "scenes" in cfg and cfg.get("scenes") is not None:
        scenes = cfg.get("scenes")
        if not isinstance(scenes, list):
            raise ValueError("scenes must be a list")
        for sidx, sc in enumerate(scenes):
            if not isinstance(sc, dict) or not str(sc.get("id", "")).strip():
                raise ValueError(f"scenes[{sidx}] must be a mapping with non-empty id")
            if "actions" in sc and sc.get("actions") is not None:
                actions = sc.get("actions")
                if not isinstance(actions, list):
                    raise ValueError(f"scenes[{sidx}].actions must be a list")
                for aidx, act in enumerate(actions):
                    if not isinstance(act, dict):
                        raise ValueError(f"scenes[{sidx}].actions[{aidx}] must be a mapping")
                    svc = str(act.get("service", "") or "").strip()
                    dom = str(act.get("domain", "") or "").strip()
                    eid = str(act.get("entity_id", "") or "").strip()
                    if not svc:
                        raise ValueError(f"scenes[{sidx}].actions[{aidx}].service is required")
                    if not dom and "." not in eid:
                        raise ValueError(
                            f"scenes[{sidx}].actions[{aidx}] requires domain or entity_id containing '.'"
                        )
                    if "match_keywords" in act and act.get("match_keywords") is not None:
                        if not isinstance(act["match_keywords"], list):
                            raise ValueError(
                                f"scenes[{sidx}].actions[{aidx}].match_keywords must be a list"
                            )
                    if "data" in act and act.get("data") is not None:
                        if not isinstance(act["data"], dict):
                            raise ValueError(
                                f"scenes[{sidx}].actions[{aidx}].data must be a mapping"
                            )

    web_cfg = cfg.get("web", {})
    if web_cfg:
        port = web_cfg.get("port", 8088)
        if isinstance(port, bool) or not isinstance(port, int):
            try:
                if isinstance(port, bool):
                    raise ValueError
                port = int(port)
            except (TypeError, ValueError):
                raise ValueError("web.port must be an integer between 1 and 65535")
        if port < 1 or port > 65535:
            raise ValueError("web.port must be between 1 and 65535")

    voice_cfg = cfg.get("voice", {})
    if voice_cfg:
        asr_mode = str(voice_cfg.get("asr_mode", "auto")).strip().lower()
        if asr_mode not in VALID_ASR_MODES:
            raise ValueError(f"voice.asr_mode must be one of {sorted(VALID_ASR_MODES)}")
        dig_gain = float(voice_cfg.get("mic_dig_gain", 36) or 0)
        if dig_gain < 0 or dig_gain > 120:
            raise ValueError("voice.mic_dig_gain must be between 0 and 120")
        wake_cfg = voice_cfg.get("wake_word", {})
        if isinstance(wake_cfg, dict) and "threshold" in wake_cfg:
            w_th = float(wake_cfg.get("threshold", 0.18))
            if w_th < 0.01 or w_th > 1.0:
                raise ValueError("voice.wake_word.threshold must be between 0.01 and 1.0")
        spk_gain = _require_finite_number(
            voice_cfg.get("local_speaker_gain", 45),
            "voice.local_speaker_gain",
            min_val=0.0,
            max_val=90.0,
        )
        del spk_gain
        g_mode = str(voice_cfg.get("guard_prompt_mode", "static_wav")).strip().lower()
        if g_mode not in VALID_GUARD_PROMPT_MODES:
            raise ValueError(
                f"voice.guard_prompt_mode must be one of {sorted(VALID_GUARD_PROMPT_MODES)}"
            )
        if "tts_ref_audio" in voice_cfg and voice_cfg.get("tts_ref_audio") is not None:
            validate_voice_ref_spec(
                voice_cfg.get("tts_ref_audio"),
                field_name="voice.tts_ref_audio",
                base_dir=base_dir,
            )
        duplex_cfg = voice_cfg.get("duplex")
        if duplex_cfg is not None:
            if not isinstance(duplex_cfg, dict):
                raise ValueError("voice.duplex must be a mapping")
            route_val = duplex_cfg.get("hwref_route", 3)
            route_num = _require_finite_number(
                route_val, "voice.duplex.hwref_route", min_val=0.0, max_val=4.0
            )
            if int(route_num) != route_num:
                raise ValueError("voice.duplex.hwref_route must be an integer between 0 and 4")
            rate_val = duplex_cfg.get("hwref_play_rate", 48000)
            rate_num = _require_finite_number(
                rate_val, "voice.duplex.hwref_play_rate", min_val=16000.0, max_val=48000.0
            )
            if int(rate_num) not in VALID_HWREF_PLAY_RATES:
                raise ValueError(
                    f"voice.duplex.hwref_play_rate must be one of {sorted(VALID_HWREF_PLAY_RATES)}"
                )

    vision_cfg = cfg.get("vision", {})
    if vision_cfg:
        if int(vision_cfg.get("idle_fps", 2)) < 1 or int(vision_cfg.get("active_fps", 10)) < 1:
            raise ValueError("vision.idle_fps and vision.active_fps must be >= 1")
        conf_th = float(vision_cfg.get("confidence_threshold", 0.45))
        if conf_th < 0.05 or conf_th > 0.99:
            raise ValueError("vision.confidence_threshold must be between 0.05 and 0.99")

        motion_cfg = vision_cfg.get("motion")
        if isinstance(motion_cfg, dict):
            try:
                sens = float(motion_cfg.get("sensitivity", 0.08))
            except (TypeError, ValueError):
                sens = 0.08
            motion_cfg["sensitivity"] = round(max(0.01, min(0.5, sens)), 4)
            grid = motion_cfg.get("grid_size", [32, 24])
            if (
                not isinstance(grid, (list, tuple))
                or len(grid) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or v < 1 for v in grid)
            ):
                raise ValueError("vision.motion.grid_size must be [width, height] positive numbers")
            if float(motion_cfg.get("settle_delay_s", 1.5)) < 0:
                raise ValueError("vision.motion.settle_delay_s must be >= 0")

        privacy_cfg = vision_cfg.get("privacy")
        if isinstance(privacy_cfg, dict):
            policy = str(privacy_cfg.get("cloud_upload_policy", "by_mode")).strip().lower()
            if policy not in VALID_CLOUD_UPLOAD_POLICIES:
                raise ValueError(
                    f"vision.privacy.cloud_upload_policy must be one of {sorted(VALID_CLOUD_UPLOAD_POLICIES)}"
                )
            mode_map = privacy_cfg.get("mode_upload_policy")
            if isinstance(mode_map, dict):
                for mode_key, mode_policy in mode_map.items():
                    if str(mode_policy).strip().lower() not in VALID_CLOUD_UPLOAD_POLICIES:
                        raise ValueError(
                            f"vision.privacy.mode_upload_policy.{mode_key} must be one of "
                            f"{sorted(VALID_CLOUD_UPLOAD_POLICIES)}"
                        )
            masks = privacy_cfg.get("privacy_masks", [])
            if not isinstance(masks, list):
                raise ValueError("vision.privacy.privacy_masks must be a list of [x1, y1, x2, y2]")
            for idx, box in enumerate(masks):
                if not isinstance(box, (list, tuple)) or len(box) != 4:
                    raise ValueError(f"vision.privacy.privacy_masks[{idx}] must have 4 numbers")
                try:
                    x1, y1, x2, y2 = (float(v) for v in box)
                except (TypeError, ValueError):
                    raise ValueError(f"vision.privacy.privacy_masks[{idx}] must be numeric")
                if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                    raise ValueError(
                        f"vision.privacy.privacy_masks[{idx}] must be normalized and satisfy "
                        "0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1"
                    )

        monitor_cfg = vision_cfg.get("monitor")
        if isinstance(monitor_cfg, dict):
            arming = str(monitor_cfg.get("arming_mode", "home")).strip().lower()
            if arming not in VALID_ARMING_MODES:
                raise ValueError(
                    f"vision.monitor.arming_mode must be one of {sorted(VALID_ARMING_MODES)}"
                )
            scene_map = monitor_cfg.get("scene_arming_map")
            if isinstance(scene_map, dict):
                for scene_key, scene_mode in scene_map.items():
                    if str(scene_mode).strip().lower() not in VALID_ARMING_MODES:
                        raise ValueError(
                            f"vision.monitor.scene_arming_map[{scene_key}] must be one of "
                            f"{sorted(VALID_ARMING_MODES)}"
                        )

        schedule_cfg = vision_cfg.get("schedule")
        if isinstance(schedule_cfg, dict):
            for tkey in ("quiet_start", "quiet_end"):
                tval = str(schedule_cfg.get(tkey, "")).strip()
                if tval and not _TIME_HHMM_RE.match(tval):
                    raise ValueError(f"vision.schedule.{tkey} must be HH:MM")

        ring_cfg = vision_cfg.get("frame_ring")
        if isinstance(ring_cfg, dict):
            if int(ring_cfg.get("max_frames", 3)) < 1:
                raise ValueError("vision.frame_ring.max_frames must be >= 1")
            if int(ring_cfg.get("max_width", 512)) < 16:
                raise ValueError("vision.frame_ring.max_width must be >= 16")
            q = int(ring_cfg.get("jpeg_quality", 70))
            if q < 1 or q > 95:
                raise ValueError("vision.frame_ring.jpeg_quality must be between 1 and 95")
            if int(ring_cfg.get("max_total_bytes", 153600)) < 1024:
                raise ValueError("vision.frame_ring.max_total_bytes must be >= 1024")
            if float(ring_cfg.get("ttl_s", 60.0)) <= 0:
                raise ValueError("vision.frame_ring.ttl_s must be > 0")

        storage_cfg = vision_cfg.get("storage")
        if isinstance(storage_cfg, dict):
            if bool(storage_cfg.get("save_snapshots", False)):
                raise ValueError("vision.storage.save_snapshots is locked to false")
            if int(storage_cfg.get("max_events", 500)) < 1:
                raise ValueError("vision.storage.max_events must be >= 1")
            if int(storage_cfg.get("retention_days", 7)) < 0:
                raise ValueError("vision.storage.retention_days must be >= 0")

        rules_cfg = vision_cfg.get("rules")
        if rules_cfg is not None and not isinstance(rules_cfg, dict):
            raise ValueError("vision.rules must be a mapping")
        if isinstance(rules_cfg, dict):
            wh_enabled = False
            wh_abs: float | None = None
            wh_cfg = rules_cfg.get("welcome_home")
            if isinstance(wh_cfg, dict):
                wh_enabled = bool(wh_cfg.get("enabled", False))
                wh_abs = _require_finite_number(
                    wh_cfg.get("absence_threshold_s", 180.0),
                    "vision.rules.welcome_home.absence_threshold_s",
                    min_val=0.0,
                    max_val=86400.0,
                )
                _require_finite_number(
                    wh_cfg.get("cooldown_s", 300.0),
                    "vision.rules.welcome_home.cooldown_s",
                    min_val=0.0,
                    max_val=86400.0,
                )

            al_cfg = rules_cfg.get("auto_leave")
            if isinstance(al_cfg, dict):
                al_enabled = bool(al_cfg.get("enabled", False))
                al_thresh = _require_finite_number(
                    al_cfg.get("threshold_s", 300.0),
                    "vision.rules.auto_leave.threshold_s",
                    min_val=30.0,
                    max_val=86400.0,
                )
                _require_finite_number(
                    al_cfg.get("person_confirm_s", 2.0),
                    "vision.rules.auto_leave.person_confirm_s",
                    min_val=0.0,
                    max_val=60.0,
                )
                _require_finite_number(
                    al_cfg.get("post_leave_guard_s", 20.0),
                    "vision.rules.auto_leave.post_leave_guard_s",
                    min_val=0.0,
                    max_val=600.0,
                )
                _require_finite_number(
                    al_cfg.get("cooldown_s", 600.0),
                    "vision.rules.auto_leave.cooldown_s",
                    min_val=0.0,
                    max_val=86400.0,
                )
                al_warn = _require_finite_number(
                    al_cfg.get("pre_off_warn_s", 60.0),
                    "vision.rules.auto_leave.pre_off_warn_s",
                    min_val=0.0,
                    max_val=86400.0,
                )
                if al_warn > 0.0 and al_warn >= al_thresh:
                    warnings.append(
                        "vision.rules.auto_leave.pre_off_warn_s is >= threshold_s; "
                        "pre-off warning will be suppressed at runtime"
                    )
                if al_enabled and wh_enabled and wh_abs is not None and al_thresh <= wh_abs:
                    raise ValueError(
                        "vision.rules.auto_leave.threshold_s must be greater than "
                        "vision.rules.welcome_home.absence_threshold_s when both rules are enabled"
                    )

            pet_cfg = rules_cfg.get("pet_on_sofa")
            if isinstance(pet_cfg, dict):
                _require_finite_number(
                    pet_cfg.get("dwell_s", 1.5),
                    "vision.rules.pet_on_sofa.dwell_s",
                    min_val=0.0,
                    max_val=600.0,
                )
                _require_finite_number(
                    pet_cfg.get("cooldown_s", 45.0),
                    "vision.rules.pet_on_sofa.cooldown_s",
                    min_val=0.0,
                    max_val=86400.0,
                )

            la_cfg = rules_cfg.get("leave_audit")
            if isinstance(la_cfg, dict):
                _require_finite_number(
                    la_cfg.get("cooldown_s", 120.0),
                    "vision.rules.leave_audit.cooldown_s",
                    min_val=0.0,
                    max_val=86400.0,
                )

            fall_cfg = rules_cfg.get("fall_guard")
            if isinstance(fall_cfg, dict):
                _require_finite_number(
                    fall_cfg.get("dwell_s", 2.5),
                    "vision.rules.fall_guard.dwell_s",
                    min_val=0.0,
                    max_val=600.0,
                )
                _require_finite_number(
                    fall_cfg.get("cooldown_s", 120.0),
                    "vision.rules.fall_guard.cooldown_s",
                    min_val=0.0,
                    max_val=86400.0,
                )

    ai_cfg = cfg.get("ai", {})
    if ai_cfg:
        reserve = ai_cfg.get("budget_reserve_pct", 20)
        try:
            reserve_f = float(reserve)
        except (TypeError, ValueError):
            raise ValueError("ai.budget_reserve_pct must be a number between 0 and 90")
        if reserve_f < 0 or reserve_f > 90:
            raise ValueError("ai.budget_reserve_pct must be between 0 and 90")
        caps = ai_cfg.get("capabilities")
        if isinstance(caps, dict):
            if str(caps.get("json_mode", "prompt")).strip().lower() not in VALID_JSON_MODES:
                raise ValueError(f"ai.capabilities.json_mode must be one of {sorted(VALID_JSON_MODES)}")
            if str(caps.get("max_tokens_field", "max_tokens")).strip() not in VALID_MAX_TOKENS_FIELDS:
                raise ValueError(
                    f"ai.capabilities.max_tokens_field must be one of {sorted(VALID_MAX_TOKENS_FIELDS)}"
                )
            if int(caps.get("max_frames", 3)) < 1:
                raise ValueError("ai.capabilities.max_frames must be >= 1")
            if int(caps.get("max_tokens", 350)) < 1:
                raise ValueError("ai.capabilities.max_tokens must be >= 1")
            temp = caps.get("temperature", 0.2)
            if temp is not None:
                try:
                    temp_f = float(temp)
                except (TypeError, ValueError):
                    raise ValueError("ai.capabilities.temperature must be null or a number")
                if temp_f < 0 or temp_f > 2:
                    raise ValueError("ai.capabilities.temperature must be between 0 and 2")
        protocol = str(ai_cfg.get("protocol", "o5_realtime")).strip().lower()
        if protocol not in VALID_AI_PROTOCOLS:
            raise ValueError(f"ai.protocol must be one of {sorted(VALID_AI_PROTOCOLS)}")
        rt_cfg = ai_cfg.get("realtime")
        if isinstance(rt_cfg, dict):
            rt_mode = str(rt_cfg.get("mode", "full_duplex")).strip().lower()
            if rt_mode not in VALID_O5_MODES and rt_mode not in O5_MODE_ALIASES:
                raise ValueError(
                    "ai.realtime.mode must be 'full_duplex' (legacy 'omni' is auto-mapped)"
                )
            omni_mode = str(rt_cfg.get("omni_mode", "video")).strip().lower()
            if omni_mode not in VALID_O5_OMNI_MODES:
                raise ValueError(
                    f"ai.realtime.omni_mode must be one of {sorted(VALID_O5_OMNI_MODES)}"
                )
            input_mode = str(rt_cfg.get("input_mode", "fc_duplex")).strip().lower()
            if input_mode not in VALID_O5_INPUT_MODES:
                raise ValueError(
                    f"ai.realtime.input_mode must be one of {sorted(VALID_O5_INPUT_MODES)}"
                )
            pv = str(rt_cfg.get("protocol_version", "5")).strip().lower()
            if pv not in VALID_O5_PROTOCOL_VERSIONS:
                raise ValueError(
                    f"ai.realtime.protocol_version must be one of {sorted(VALID_O5_PROTOCOL_VERSIONS)}"
                )
            audio_fmt = str(rt_cfg.get("audio_output_format", "auto")).strip().lower()
            if audio_fmt not in VALID_AUDIO_OUTPUT_FORMATS:
                raise ValueError(
                    f"ai.realtime.audio_output_format must be one of {sorted(VALID_AUDIO_OUTPUT_FORMATS)}"
                )
            if "voice" in rt_cfg and rt_cfg.get("voice") is not None:
                validate_voice_ref_spec(
                    rt_cfg.get("voice"),
                    field_name="ai.realtime.voice",
                    base_dir=base_dir,
                )
            echo_mode = str(rt_cfg.get("echo_mode", "auto")).strip().lower()
            if echo_mode not in VALID_ECHO_MODES:
                raise ValueError(
                    f"ai.realtime.echo_mode must be one of {sorted(VALID_ECHO_MODES)}"
                )
            for vkey in ("input_volume", "output_volume"):
                try:
                    vval = float(rt_cfg.get(vkey, 0.65 if vkey == "output_volume" else 1.0))
                except (TypeError, ValueError):
                    raise ValueError(f"ai.realtime.{vkey} must be a number between 0 and 100")
                if vval < 0.0 or vval > 100.0:
                    raise ValueError(f"ai.realtime.{vkey} must be between 0 and 100")
            try:
                gate_tail = int(float(rt_cfg.get("gate_tail_ms", 200)))
            except (TypeError, ValueError):
                raise ValueError("ai.realtime.gate_tail_ms must be between 0 and 5000")
            if gate_tail < 0 or gate_tail > 5000:
                raise ValueError("ai.realtime.gate_tail_ms must be between 0 and 5000")
            try:
                idle_s = float(rt_cfg.get("idle_timeout_s", 25))
            except (TypeError, ValueError):
                raise ValueError("ai.realtime.idle_timeout_s must be between 1 and 3600")
            if idle_s <= 0.0 or idle_s > 3600.0:
                raise ValueError("ai.realtime.idle_timeout_s must be between 0 and 3600")
            try:
                max_s = float(rt_cfg.get("max_session_s", 180))
            except (TypeError, ValueError):
                raise ValueError("ai.realtime.max_session_s must be between 1 and 3600")
            if max_s <= 0.0 or max_s > 3600.0:
                raise ValueError("ai.realtime.max_session_s must be between 0 and 3600")
            try:
                jpeg_q = int(float(rt_cfg.get("video_jpeg_quality", 60)))
            except (TypeError, ValueError):
                raise ValueError("ai.realtime.video_jpeg_quality must be between 30 and 85")
            if jpeg_q < 30 or jpeg_q > 85:
                raise ValueError("ai.realtime.video_jpeg_quality must be between 30 and 85")

    alerts_cfg = cfg.get("alerts")
    if isinstance(alerts_cfg, dict):
        sev = str(alerts_cfg.get("ha_notify_min_severity", "warning")).strip().lower()
        if sev not in VALID_HA_NOTIFY_SEVERITIES:
            raise ValueError(
                f"alerts.ha_notify_min_severity must be one of {sorted(VALID_HA_NOTIFY_SEVERITIES)}"
            )

    return warnings


def _extract_security_key(sec_models: dict[str, Any], model_name: str) -> str:
    """Extract first non-empty API key from PicoClaw .security.yml model_list entry."""
    for candidate_key in (f"{model_name}:0", model_name):
        entry = sec_models.get(candidate_key)
        if not isinstance(entry, dict):
            continue
        keys = entry.get("api_keys") or entry.get("api_key")
        if isinstance(keys, list):
            for k in keys:
                if isinstance(k, str) and k.strip():
                    return k.strip()
        elif isinstance(keys, str) and keys.strip():
            return keys.strip()
    return ""


def _apply_picoclaw_fallback(cfg: dict[str, Any], picoclaw_dir: Path | None) -> dict[str, Any]:
    """Auto-discover on-board MiniCPM and SenseVoice credentials if not explicitly set."""
    if picoclaw_dir is None:
        return cfg
    try:
        cfg_json_path = picoclaw_dir / "config.json"
        sec_yml_path = picoclaw_dir / ".security.yml"
        if not cfg_json_path.exists() or not sec_yml_path.exists():
            return cfg
        pico_cfg = json.loads(cfg_json_path.read_text(encoding="utf-8"))
        sec_cfg = yaml.safe_load(sec_yml_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return cfg

    model_list = pico_cfg.get("model_list") or []
    sec_models = sec_cfg.get("model_list") or {}
    if not isinstance(model_list, list) or not isinstance(sec_models, dict):
        return cfg

    ai_cfg = cfg.setdefault("ai", {})
    if not ai_cfg.get("api_key") and ai_cfg.get("auth_mode") != "modelbest_devsig":
        candidates: list[tuple[int, dict[str, Any], str]] = []
        for item in model_list:
            if not isinstance(item, dict) or not item.get("enabled", True):
                continue
            mname = str(item.get("model_name", ""))
            mid = str(item.get("model", ""))
            api_base = str(item.get("api_base", "")).strip()
            if "minicpm" not in mname.lower() and "minicpm" not in mid.lower():
                continue
            key = _extract_security_key(sec_models, mname)
            if key and api_base:
                # Prefer multimodal MiniCPM-V / MiniCPM-o models over text-only variants
                mm_tokens = ("minicpm-v", "minicpm-o")
                is_mm = any(tok in mname.lower() or tok in mid.lower() for tok in mm_tokens)
                score = 0 if is_mm else 1
                candidates.append((score, item, key))
        if candidates:
            candidates.sort(key=lambda x: x[0])
            _, chosen, chosen_key = candidates[0]
            if not ai_cfg.get("api_base"):
                ai_cfg["api_base"] = str(chosen.get("api_base", "")).strip()
            protocol = str(ai_cfg.get("protocol", "o5_realtime") or "o5_realtime").strip().lower()
            if protocol != "o5_realtime":
                ai_cfg["model"] = str(chosen.get("model") or ai_cfg.get("model") or "MiniCPM-V-4.7-35B-A3B").strip()
            elif not str(ai_cfg.get("model") or "").strip():
                ai_cfg["model"] = "MiniCPM-o-5.5"
            ai_cfg["api_key"] = chosen_key
            ai_cfg["auth_mode"] = "bearer"

    voice_cfg = cfg.setdefault("voice", {})
    if not voice_cfg.get("asr_api_key"):
        for item in model_list:
            if not isinstance(item, dict) or not item.get("enabled", True):
                continue
            mname = str(item.get("model_name", ""))
            mid = str(item.get("model", ""))
            if "sensevoice" in mname.lower() or "sensevoice" in mid.lower():
                key = _extract_security_key(sec_models, mname)
                if key:
                    voice_cfg["asr_api_key"] = key
                if not voice_cfg.get("asr_url") and item.get("api_base"):
                    voice_cfg["asr_url"] = str(item["api_base"]).strip()
                break

    return cfg


def _apply_modelbest_binding(cfg: dict[str, Any], modelbest_dir: Path | None) -> bool:
    """Use ModelBest bound-device signature auth when no explicit api_key was provided."""
    ai_cfg = cfg.setdefault("ai", {})
    if ai_cfg.get("api_key"):
        ai_cfg["auth_mode"] = "bearer"
        return False
    bound = is_bound(modelbest_dir)
    if not bound:
        return False
    ai_cfg["auth_mode"] = "modelbest_devsig"
    ai_cfg["account"] = bound["account"]
    if not ai_cfg.get("api_base"):
        ai_cfg["api_base"] = f"{bound['base_url']}/v1"
    if not str(ai_cfg.get("realtime_url") or "").strip():
        from urllib.parse import urlsplit

        parts = urlsplit(str(bound["base_url"]))
        host = parts.netloc or parts.path
        if host:
            ws_scheme = "ws" if parts.scheme == "http" else "wss"
            ai_cfg["realtime_url"] = f"{ws_scheme}://{host}/v1/realtime"
    return True


def load_config(
    base_dir: Path | str | None = None,
    picoclaw_dir: Path | str | None = DEFAULT_PICOCLAW_DIR,
    modelbest_dir: Path | str | None = DEFAULT_MODELBEST_CFG_DIR,
    include_local: bool = True,
) -> dict[str, Any]:
    """Load `config.yaml`, layer `config.local.yaml`, env overrides, and on-board credentials."""
    root = Path(base_dir) if base_dir is not None else APP_DIR
    base_cfg = _read_yaml_dict(root / "config.yaml")
    if not base_cfg:
        raise FileNotFoundError(f"Missing base config.yaml in {root}")
    local_cfg = _read_yaml_dict(root / "config.local.yaml") if include_local else {}
    merged = deep_merge(base_cfg, local_cfg)
    _apply_env_overrides(merged)
    merged = _normalize_phase1_fields(merged)

    mb_path = Path(modelbest_dir) if modelbest_dir is not None else None
    _apply_modelbest_binding(merged, mb_path)

    pico_path = Path(picoclaw_dir) if picoclaw_dir is not None else None
    _apply_picoclaw_fallback(merged, pico_path)
    validate_config(merged, base_dir=root)
    return merged


def mask_secret_hint(value: str) -> str:
    """Return a non-reversible masked hint for a configured secret."""
    raw = str(value or "").strip()
    if not raw:
        return ""
    if len(raw) <= 8:
        return "***"
    return f"{raw[:3]}***{raw[-3:]}"


def get_secret_status(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Summarize whether each secret field is configured without exposing its value."""
    status: dict[str, dict[str, Any]] = {}
    for section, key in SECRET_PATHS:
        val = str((cfg.get(section) or {}).get(key, "") or "").strip()
        status[f"{section}.{key}"] = {
            "configured": bool(val),
            "hint": mask_secret_hint(val),
        }
    return status


def sanitize_config_for_api(cfg: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy `cfg` with all secret tokens/keys cleared for safe API responses."""
    sanitized = deepcopy(cfg)
    for section, key in SECRET_PATHS:
        sec_obj = sanitized.get(section)
        if isinstance(sec_obj, dict) and key in sec_obj:
            sec_obj[key] = ""
    return sanitized


def _diff_from_base(base: Any, candidate: Any) -> Any:
    """Compute minimal override dict relative to `config.yaml` defaults."""
    if not isinstance(base, dict) or not isinstance(candidate, dict):
        return deepcopy(candidate)
    diff: dict[str, Any] = {}
    for key, val in candidate.items():
        if key not in base:
            if isinstance(val, dict):
                sub = _diff_from_base({}, val)
                if sub:
                    diff[key] = sub
            else:
                diff[key] = deepcopy(val)
        elif isinstance(val, dict) and isinstance(base[key], dict):
            sub = _diff_from_base(base[key], val)
            if sub:
                diff[key] = sub
        elif val != base[key]:
            diff[key] = deepcopy(val)
    return diff


def _normalize_config_types(cfg: dict[str, Any]) -> dict[str, Any]:
    """Coerce UI-submitted numeric/boolean fields into clean Python primitives."""
    out = deepcopy(cfg)
    web_cfg = out.get("web")
    if isinstance(web_cfg, dict) and "port" in web_cfg and not isinstance(web_cfg["port"], bool):
        try:
            web_cfg["port"] = int(web_cfg["port"])
        except (TypeError, ValueError):
            pass
    if isinstance(web_cfg, dict) and "host" in web_cfg:
        web_cfg["host"] = str(web_cfg["host"]).strip() or "0.0.0.0"

    ha_cfg = out.get("home_assistant")
    if isinstance(ha_cfg, dict):
        if "url" in ha_cfg:
            ha_cfg["url"] = str(ha_cfg["url"]).strip().rstrip("/")
        for fkey in ("poll_interval_s", "timeout_s"):
            if fkey in ha_cfg:
                ha_cfg[fkey] = float(ha_cfg[fkey])
        if "protected_entities" in ha_cfg and isinstance(ha_cfg["protected_entities"], list):
            ha_cfg["protected_entities"] = [
                str(x).strip() for x in ha_cfg["protected_entities"] if str(x).strip()
            ]

    dev_cfg = out.get("device")
    if isinstance(dev_cfg, dict) and "standby_timeout_s" in dev_cfg:
        dev_cfg["standby_timeout_s"] = int(float(dev_cfg["standby_timeout_s"]))

    v_cfg = out.get("voice")
    if isinstance(v_cfg, dict):
        if "mic_dig_gain" in v_cfg:
            v_cfg["mic_dig_gain"] = int(float(v_cfg["mic_dig_gain"]))
        if "local_speaker_gain" in v_cfg:
            v_cfg["local_speaker_gain"] = _try_coerce_float(v_cfg["local_speaker_gain"])
            if isinstance(v_cfg["local_speaker_gain"], float) and v_cfg["local_speaker_gain"].is_integer():
                v_cfg["local_speaker_gain"] = int(v_cfg["local_speaker_gain"])
        for fkey in ("offline_threshold", "record_max_s", "silence_stop_s", "silence_threshold_db"):
            if fkey in v_cfg:
                v_cfg[fkey] = float(v_cfg[fkey])
        wake_cfg = v_cfg.get("wake_word")
        if isinstance(wake_cfg, dict):
            for fkey in ("threshold", "cooldown_s"):
                if fkey in wake_cfg:
                    wake_cfg[fkey] = float(wake_cfg[fkey])

    ai_cfg = out.get("ai")
    if isinstance(ai_cfg, dict):
        ai_cfg.pop("auth_mode", None)
        ai_cfg.pop("account", None)
        if "timeout_s" in ai_cfg:
            ai_cfg["timeout_s"] = float(ai_cfg["timeout_s"])
        if "daily_vlm_budget" in ai_cfg:
            ai_cfg["daily_vlm_budget"] = int(float(ai_cfg["daily_vlm_budget"]))

    vis_cfg = out.get("vision")
    if isinstance(vis_cfg, dict):
        for ikey in ("idle_fps", "active_fps"):
            if ikey in vis_cfg:
                vis_cfg[ikey] = int(float(vis_cfg[ikey]))
        if "confidence_threshold" in vis_cfg:
            vis_cfg["confidence_threshold"] = float(vis_cfg["confidence_threshold"])

    wd_cfg = out.get("watchdog")
    if isinstance(wd_cfg, dict):
        for fkey in ("health_interval_s", "temp_throttle_c", "temp_recover_c", "ram_warn_pct", "cmm_warn_pct"):
            if fkey in wd_cfg:
                wd_cfg[fkey] = float(wd_cfg[fkey])
    return _normalize_phase1_fields(out)


def save_local_config(
    base_dir: Path | str | None,
    new_cfg: dict[str, Any],
    clear_secrets: list[str] | set[str] | tuple[str, ...] | None = None,
    picoclaw_dir: Path | str | None = DEFAULT_PICOCLAW_DIR,
    modelbest_dir: Path | str | None = DEFAULT_MODELBEST_CFG_DIR,
) -> tuple[dict[str, Any], list[str]]:
    """Validate and atomically persist overrides to `config.local.yaml` (chmod 0600)."""
    if not isinstance(new_cfg, dict):
        raise ValueError("Configuration payload must be a JSON object")

    root = Path(base_dir) if base_dir is not None else APP_DIR
    base_cfg = _read_yaml_dict(root / "config.yaml")
    if not base_cfg:
        raise FileNotFoundError(f"Missing base config.yaml in {root}")

    local_path = root / "config.local.yaml"
    existing_local = _read_yaml_dict(local_path)
    clear_set = {str(x).strip() for x in (clear_secrets or []) if str(x).strip()}

    cleaned = _normalize_config_types(new_cfg)
    cleaned.pop("secret_status", None)
    cleaned.pop("_meta", None)

    for section, key in SECRET_PATHS:
        dotted = f"{section}.{key}"
        sec_in = cleaned.get(section)
        existing_val = str((existing_local.get(section) or {}).get(key, "") or "").strip()
        if dotted in clear_set:
            if isinstance(sec_in, dict):
                sec_in[key] = ""
            else:
                cleaned.setdefault(section, {})[key] = ""
            continue
        raw_val = sec_in.get(key) if isinstance(sec_in, dict) else None
        val_str = str(raw_val or "").strip()
        if not val_str or val_str == SECRET_MASK_SENTINEL:
            if existing_val:
                cleaned.setdefault(section, {})[key] = existing_val
            elif isinstance(sec_in, dict) and key in sec_in:
                sec_in[key] = ""
        else:
            cleaned.setdefault(section, {})[key] = val_str

    baseline = deep_merge(base_cfg, existing_local)
    candidate_merged = deep_merge(baseline, cleaned)
    local_payload = _diff_from_base(base_cfg, candidate_merged)

    effective = deep_merge(base_cfg, local_payload)
    _apply_env_overrides(effective)
    mb_path = Path(modelbest_dir) if modelbest_dir is not None else None
    _apply_modelbest_binding(effective, mb_path)
    pico_path = Path(picoclaw_dir) if picoclaw_dir is not None else None
    _apply_picoclaw_fallback(effective, pico_path)
    warnings = validate_config(effective, base_dir=root)

    yaml_text = yaml.safe_dump(local_payload, allow_unicode=True, sort_keys=False)
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(dir=str(root), prefix=".config.local.", suffix=".tmp")
        tmp_path = Path(tmp_name)
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(yaml_text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, local_path)
        os.chmod(local_path, 0o600)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return effective, warnings
