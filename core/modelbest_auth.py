"""ModelBest bound-device ECDSA P-256 (devsig) authentication helper for MaixCAM2."""
import logging
from pathlib import Path
import sys
import time
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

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

    def sign_ws_handshake(self, ws_url: str) -> dict[str, str]:
        """Sign one WebSocket upgrade GET request with the board's ModelBest devsig.

        RFC 9421 signatures are single-use (fresh nonce + 60s ``created`` window), so
        this must be called once per WebSocket connection attempt. The ``wss://`` URL is
        mapped to ``https://`` for signing while the actual connect still uses ``wss://``;
        the real query string is carried as ``@query``.
        """
        raw_url = str(ws_url or "").strip()
        if not raw_url:
            raise ValueError("ws_url is required for WebSocket handshake signing")
        parts = urlsplit(raw_url)
        scheme = parts.scheme.lower()
        if scheme == "wss":
            sign_scheme = "https"
        elif scheme == "ws":
            sign_scheme = "http"
        elif scheme in ("https", "http"):
            sign_scheme = scheme
        else:
            raise ValueError(f"Unsupported WebSocket URL scheme: {parts.scheme!r}")
        query = parts.query
        https_url = urlunsplit((sign_scheme, parts.netloc, parts.path, query, ""))
        signed = self._devsig.build(
            self._device_key,
            "GET",
            https_url,
            api_key=self._api_key,
            sign_query=("?" + query) if query else "",
        )
        return dict(signed.headers)


_FALLBACK_MAP_APP_DIRS: tuple[Path, ...] = (
    Path("/maixapp/modelbest/current/apps/map_omni_cam2"),
    Path("/maixapp/modelbest/current/apps/map_vision_cam2"),
    Path("/maixapp/apps/map_vision_cam2"),
)


def load_modelbest_signer(
    map_app_dir: Path | str | None = DEFAULT_MAP_APP_DIR,
) -> ModelBestDeviceSigner | None:
    """Load the board's ModelBest DeviceKey + bound sk-device key via on-device map_demos."""
    if map_app_dir is None:
        return None
    candidates: list[Path] = [Path(map_app_dir)]
    candidates.extend(p for p in _FALLBACK_MAP_APP_DIRS if p not in candidates)
    app_path: Path | None = None
    for cand in candidates:
        try:
            if cand.is_dir() and (cand / "map_demos" / "config.py").is_file():
                app_path = cand
                break
        except OSError:
            continue
    if app_path is None:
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


def build_realtime_ws_url(
    realtime_url: str,
    model: str = "minicpm-o5-realtime",
    omni_mode: str = "video",
    protocol_version: str = "5",
    mode: str = "full_duplex",
) -> str:
    """Return the realtime WebSocket URL with the target model query parameter.

    ``omni_mode``/``protocol_version``/``mode`` are accepted for call-site symmetry with
    ``session.init`` but kept out of the URL: the official endpoint expects the model
    id in the query string and session options in ``session.init``.
    """
    raw = str(realtime_url or "").strip()
    if not raw:
        raise ValueError("realtime_url is empty")
    parts = urlsplit(raw)
    if parts.scheme.lower() not in ("ws", "wss"):
        raise ValueError("realtime_url must start with ws:// or wss://")
    query_items = parse_qsl(parts.query, keep_blank_values=True)
    model_id = str(model or "").strip()
    filtered: list[tuple[str, str]] = []
    replaced = False
    for key, val in query_items:
        if key == "model":
            if model_id:
                filtered.append((key, model_id))
                replaced = True
            continue
        filtered.append((key, val))
    if model_id and not replaced:
        filtered.insert(0, ("model", model_id))
    new_query = urlencode(filtered, doseq=True)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, new_query, parts.fragment))


def build_realtime_headers(
    ws_url: str,
    api_key: str = "",
    device_signer: Any = None,
    auth_mode: str = "",
) -> dict[str, str]:
    """Build WS upgrade headers: explicit Bearer key wins, otherwise devsig handshake.

    When a custom Bearer ``api_key`` is configured we never attach a device signature
    (o5gw / account-level realtime endpoints reject devsig combinations).
    """
    key = str(api_key or "").strip()
    if key:
        return {"Authorization": f"Bearer {key}"}
    mode = str(auth_mode or "").strip().lower()
    signer = device_signer
    if signer is None and mode in ("", "modelbest_devsig"):
        signer = load_modelbest_signer()
    if signer is not None:
        return signer.sign_ws_handshake(ws_url)
    return {}
