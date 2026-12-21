"""Layered configuration loader and validator for PineaHome."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import yaml

from core.modelbest_auth import DEFAULT_MODELBEST_CFG_DIR, is_bound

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


def validate_config(cfg: dict[str, Any]) -> list[str]:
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

    vision_cfg = cfg.get("vision", {})
    if vision_cfg:
        if int(vision_cfg.get("idle_fps", 2)) < 1 or int(vision_cfg.get("active_fps", 10)) < 1:
            raise ValueError("vision.idle_fps and vision.active_fps must be >= 1")
        conf_th = float(vision_cfg.get("confidence_threshold", 0.45))
        if conf_th < 0.05 or conf_th > 0.99:
            raise ValueError("vision.confidence_threshold must be between 0.05 and 0.99")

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
                # Prefer multimodal MiniCPM-V models over text-only variants
                score = 0 if ("minicpm-v" in mname.lower() or "minicpm-v" in mid.lower()) else 1
                candidates.append((score, item, key))
        if candidates:
            candidates.sort(key=lambda x: x[0])
            _, chosen, chosen_key = candidates[0]
            if not ai_cfg.get("api_base"):
                ai_cfg["api_base"] = str(chosen.get("api_base", "")).strip()
            ai_cfg["model"] = str(chosen.get("model") or ai_cfg.get("model") or "MiniCPM-V-4.7-35B-A3B").strip()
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

    mb_path = Path(modelbest_dir) if modelbest_dir is not None else None
    _apply_modelbest_binding(merged, mb_path)

    pico_path = Path(picoclaw_dir) if picoclaw_dir is not None else None
    _apply_picoclaw_fallback(merged, pico_path)
    validate_config(merged)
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
    return out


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
    warnings = validate_config(effective)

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
