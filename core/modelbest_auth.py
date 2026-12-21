"""ModelBest bound-device ECDSA P-256 (devsig) authentication helper for MaixCAM2."""
import logging
from pathlib import Path
import sys
import time
from typing import Any

import requests

logger = logging.getLogger(__name__)

DEFAULT_MODELBEST_CFG_DIR = Path("/root/.config/modelbest")
DEFAULT_MAP_APP_DIR = Path("/maixapp/modelbest/current/apps/map_vision_cam2")


def is_bound(modelbest_cfg_dir: Path | str | None = DEFAULT_MODELBEST_CFG_DIR) -> dict[str, str] | None:
    """Return non-secret binding metadata if this board is bound to a ModelBest account."""
    if modelbest_cfg_dir is None:
        return None
    cfg_dir = Path(modelbest_cfg_dir)
    try:
        binding_path = cfg_dir / "binding.json"
        key_path = cfg_dir / "device_p256.pem"
        if not binding_path.is_file() or not key_path.is_file():
            return None
        import json

        raw = json.loads(binding_path.read_text(encoding="utf-8"))
        binding = raw.get("binding") if isinstance(raw, dict) else None
        if not isinstance(binding, dict):
            return None
        if binding.get("state") != "bound":
            return None
        api_key = str(binding.get("api_key") or "").strip()
        base_url = str(binding.get("base_url") or "").strip().rstrip("/")
        if not api_key or not base_url:
            return None
        return {
            "base_url": base_url,
            "account": str(binding.get("account") or "").strip(),
        }
    except Exception:
        return None


class ModelBestDeviceSigner:
    """Signs OpenAI-compatible POST requests using the board's ModelBest devsig identity."""

    def __init__(self, api_key: str, device_key: Any, devsig_mod: Any, account: str = "", api_origin: str = "") -> None:
        self._api_key = api_key
        self._device_key = device_key
        self._devsig = devsig_mod
        self.account = account
        self.api_origin = api_origin

    def sign_post(self, url: str, payload: dict[str, Any]) -> tuple[str, bytes, dict[str, str]]:
        signed = self._devsig.build(
            self._device_key,
            "POST",
            url,
            payload=payload,
            api_key=self._api_key,
        )
        return str(signed.url), bytes(signed.body), dict(signed.headers)


def load_modelbest_signer(
    map_app_dir: Path | str | None = DEFAULT_MAP_APP_DIR,
) -> ModelBestDeviceSigner | None:
    """Load the board's ModelBest DeviceKey + bound sk-device key via on-device map_demos."""
    if map_app_dir is None:
        return None
    app_path = Path(map_app_dir)
    if not app_path.is_dir():
        return None
    try:
        app_str = str(app_path)
        if app_str not in sys.path:
            sys.path.insert(0, app_str)
        from map_demos import config as md_cfg, devsig, environment  # type: ignore

        if not md_cfg.has_credentials():
            return None
        creds = md_cfg.credentials()
        if not creds.api_key or creds.signer is None:
            return None
        return ModelBestDeviceSigner(
            api_key=creds.api_key,
            device_key=creds.signer,
            devsig_mod=devsig,
            account=str(creds.account or ""),
            api_origin=str(environment.current().api_origin or ""),
        )
    except Exception as exc:
        logger.debug("ModelBest device signer unavailable: %s", exc)
        return None


def post_chat_completions(
    session: requests.Session,
    api_base: str,
    payload: dict[str, Any],
    timeout_s: float,
    api_key: str = "",
    device_signer: Any = None,
) -> requests.Response:
    """Send `/chat/completions` using Bearer key or ModelBest devsig device signature."""
    url = f"{api_base.rstrip('/')}/chat/completions"
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            if device_signer is not None and not api_key:
                signed_url, body, headers = device_signer.sign_post(url, payload)
                req_headers = dict(headers)
                req_headers["Connection"] = "close"
                resp = session.post(
                    signed_url,
                    data=body,
                    headers=req_headers,
                    allow_redirects=False,
                    timeout=timeout_s,
                )
            else:
                resp = session.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                        "Connection": "close",
                    },
                    json=payload,
                    timeout=timeout_s,
                )
            status = getattr(resp, "status_code", 200)
            if isinstance(status, int) and status in (502, 503, 504) and attempt == 0:
                logger.warning("ModelBest POST HTTP %s; retrying once", status)
                time.sleep(0.3)
                continue
            resp.raise_for_status()
            return resp
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_exc = exc
            if attempt == 0:
                logger.warning("ModelBest POST transient error (%s); retrying once", exc)
                time.sleep(0.3)
                continue
            raise
    assert last_exc is not None
    raise last_exc
