"""Tests for embedded WebAdminServer, config persistence, secret masking, and hot-reload."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import stat
import sys
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import APP_DIR, SECRET_MASK_SENTINEL, load_config, save_local_config
from main import PineaHomeController
from voice.intent_agent import IntentResult
from web.server import WebAdminServer

from PIL import Image


class _FakeResp:
    def __init__(self, payload: dict, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._payload


class _FakeDiagSession:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.post_calls: list[dict] = []

    def get(self, url: str, headers=None, timeout=None) -> _FakeResp:
        self.calls.append(("GET", url))
        if url.endswith("/api/config"):
            return _FakeResp({"location_name": "我的家", "version": "2026.1.2"})
        return _FakeResp({"message": "API running."})

    def post(self, url: str, headers=None, files=None, data=None, json=None, timeout=None, allow_redirects=None) -> _FakeResp:
        self.calls.append(("POST", url))
        self.post_calls.append({"url": url, "json": json, "data": data})
        if "/audio/transcriptions" in url:
            return _FakeResp({"text": ""})
        if "/chat/completions" in url:
            return _FakeResp({"choices": [{"message": {"content": "OK"}}]})
        return _FakeResp({})


def _http_call(
    url: str,
    method: str = "GET",
    body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    raw_body = json.dumps(body).encode("utf-8") if body is not None else None
    req = Request(url, data=raw_body, method=method)
    provided_headers = headers or {}
    has_ctype = any(k.lower() == "content-type" for k in provided_headers)
    if raw_body is not None and not has_ctype:
        req.add_header("Content-Type", "application/json")
    for k, v in provided_headers.items():
        req.add_header(k, v)
    try:
        with urlopen(req, timeout=5) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except HTTPError as err:
        try:
            return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()
        finally:
            err.close()


class WebAdminTests(unittest.TestCase):
    def _make_temp_cfg_dir(self, tmp: str, local_override: dict | None = None) -> Path:
        root = Path(tmp)
        base_text = (APP_DIR / "config.yaml").read_text(encoding="utf-8")
        (root / "config.yaml").write_text(base_text, encoding="utf-8")
        if local_override is not None:
            local_path = root / "config.local.yaml"
            local_path.write_text(yaml.safe_dump(local_override, allow_unicode=True), encoding="utf-8")
            local_path.chmod(0o600)
        return root

    def test_save_local_config_preserves_secrets_atomic_chmod_and_keeps_base_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._make_temp_cfg_dir(
                tmp,
                {
                    "home_assistant": {
                        "token": "ha-secret-token-999",
                        "protected_entities": ["*cuco_cn_845634950_v3*"],
                    },
                    "ai": {
                        "api_base": "https://api.modelbest.cn/v1",
                        "api_key": "ai-secret-key-888",
                    },
                },
            )
            base_before = (root / "config.yaml").read_text(encoding="utf-8")

            cur = load_config(root, picoclaw_dir=None, modelbest_dir=None)
            cur["device"]["standby_timeout_s"] = 45
            cur["home_assistant"]["token"] = ""
            cur["ai"]["api_key"] = SECRET_MASK_SENTINEL

            eff, _warnings = save_local_config(root, cur, picoclaw_dir=None, modelbest_dir=None)
            self.assertEqual(eff["device"]["standby_timeout_s"], 45)
            self.assertEqual(eff["home_assistant"]["token"], "ha-secret-token-999")
            self.assertEqual(eff["ai"]["api_key"], "ai-secret-key-888")
            self.assertEqual(eff["home_assistant"]["protected_entities"], ["*cuco_cn_845634950_v3*"])

            local_path = root / "config.local.yaml"
            self.assertEqual(stat.S_IMODE(local_path.stat().st_mode), 0o600)
            self.assertEqual((root / "config.yaml").read_text(encoding="utf-8"), base_before)

            eff2, _ = save_local_config(
                root,
                eff,
                clear_secrets=["ai.api_key"],
                picoclaw_dir=None,
                modelbest_dir=None,
            )
            self.assertEqual(eff2["ai"]["api_key"], "")
            self.assertEqual(eff2["home_assistant"]["token"], "ha-secret-token-999")

            bad = dict(eff2)
            bad["watchdog"] = dict(eff2["watchdog"], temp_recover_c=85.0, temp_throttle_c=75.0)
            local_before = local_path.read_text(encoding="utf-8")
            with self.assertRaises(ValueError):
                save_local_config(root, bad, picoclaw_dir=None, modelbest_dir=None)
            self.assertEqual(local_path.read_text(encoding="utf-8"), local_before)

    def test_http_api_status_config_masking_and_hot_reload(self) -> None:
        ha_secret = "eyJ_TEST_HA_SECRET_TOKEN_12345"
        ai_secret = "sk-TEST-AI-SECRET-KEY-67890"

        with tempfile.TemporaryDirectory() as tmp:
            root = self._make_temp_cfg_dir(
                tmp,
                {
                    "home_assistant": {
                        "token": ha_secret,
                        "protected_entities": ["*cuco_cn_845634950_v3*"],
                    },
                    "ai": {
                        "api_base": "https://api.modelbest.cn/v1",
                        "api_key": ai_secret,
                    },
                    "voice": {"asr_mode": "lan"},
                },
            )
            cfg = load_config(root, picoclaw_dir=None, modelbest_dir=None)
            ctrl = PineaHomeController(cfg, base_dir=root)
            ctrl.store.set_ha_connection(True, "ws", "")
            ctrl.store.replace_entities(
                [
                    {
                        "entity_id": "light.living_room_main",
                        "state": "on",
                        "attributes": {"friendly_name": "沙发灯"},
                    },
                    {
                        "entity_id": "switch.cuco_cn_845634950_v3",
                        "state": "on",
                        "attributes": {"friendly_name": "U300 总电源"},
                    },
                    {
                        "entity_id": "sensor.cuco_cn_845634950_v3_power",
                        "state": "42.5",
                        "attributes": {"friendly_name": "U300 功率", "unit_of_measurement": "W"},
                    },
                ]
            )

            srv = WebAdminServer(
                ctrl,
                base_dir=root,
                host="127.0.0.1",
                port=0,
                picoclaw_dir=None,
                modelbest_dir=None,
                diag_session=_FakeDiagSession(),
            )
            port = srv.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # Static assets with gzip + ETag 304
                st_code, hdrs, body = _http_call(f"{base}/", headers={"Accept-Encoding": "gzip"})
                self.assertEqual(st_code, 200)
                self.assertEqual(hdrs.get("content-encoding"), "gzip")
                html = gzip.decompress(body).decode("utf-8")
                self.assertIn("PineaHome", html)
                etag = hdrs.get("etag", "")
                self.assertTrue(etag)
                st_304, _, _ = _http_call(f"{base}/", headers={"If-None-Match": etag})
                self.assertEqual(st_304, 304)

                st_js, _, _ = _http_call(f"{base}/static/app.js")
                self.assertEqual(st_js, 200)
                st_css, _, _ = _http_call(f"{base}/static/style.css")
                self.assertEqual(st_css, 200)

                # Status endpoint omits raw entity map
                st_s, _, s_raw = _http_call(f"{base}/api/status")
                self.assertEqual(st_s, 200)
                s_json = json.loads(s_raw.decode("utf-8"))
                self.assertNotIn("entities", s_json)
                self.assertEqual(s_json["ha"]["entity_count"], 3)
                self.assertEqual(s_json["web"]["port"], port)

                # Config endpoint strictly masks secrets
                st_c, _, c_raw = _http_call(f"{base}/api/config")
                self.assertEqual(st_c, 200)
                c_text = c_raw.decode("utf-8")
                self.assertNotIn(ha_secret, c_text)
                self.assertNotIn(ai_secret, c_text)
                c_json = json.loads(c_text)
                self.assertEqual(c_json["config"]["home_assistant"]["token"], "")
                self.assertTrue(c_json["secret_status"]["home_assistant.token"]["configured"])
                self.assertTrue(c_json["secret_status"]["ai.api_key"]["configured"])

                # Entities picker endpoint marks protected entities and filters by domain/query
                st_e, _, e_raw = _http_call(f"{base}/api/ha/entities?q=cuco")
                self.assertEqual(st_e, 200)
                e_json = json.loads(e_raw.decode("utf-8"))
                self.assertEqual(e_json["count"], 2)
                self.assertTrue(all(item["protected"] for item in e_json["entities"]))

                st_el, _, el_raw = _http_call(f"{base}/api/ha/entities?domain=light")
                self.assertEqual(st_el, 200)
                self.assertEqual(json.loads(el_raw.decode("utf-8"))["count"], 1)

                # Hot-reload config save preserving secrets
                edited = c_json["config"]
                edited["ai"]["model"] = "MiniCPM-o-2.6"
                edited["voice"]["asr_mode"] = "auto"
                edited["voice"]["wake_word"]["threshold"] = 0.24
                edited["watchdog"]["temp_throttle_c"] = 82.0
                edited["rooms"][0]["devices"][0]["aliases"].append("测试别名灯")
                edited["home_assistant"]["protected_entities"].append("*ups_test*")

                st_save, _, save_raw = _http_call(
                    f"{base}/api/config",
                    method="POST",
                    body={"config": edited},
                )
                self.assertEqual(st_save, 200)
                save_json = json.loads(save_raw.decode("utf-8"))
                self.assertTrue(save_json["ok"])
                self.assertFalse(save_json["restart_required"])
                self.assertNotIn(ha_secret, save_raw.decode("utf-8"))

                self.assertEqual(ctrl.vlm.model, "MiniCPM-o-2.6")
                self.assertEqual(ctrl.agent.model, "MiniCPM-o-2.6")
                self.assertEqual(ctrl.asr.asr_mode, "auto")
                self.assertAlmostEqual(ctrl.wake_listener.threshold, 0.24)
                self.assertAlmostEqual(ctrl.watchdog.thermal.throttle_c, 82.0)
                self.assertIn("*ups_test*", ctrl.ha.protected_entities)
                self.assertEqual(ctrl.ha.token, ha_secret)
                self.assertEqual(ctrl.vlm.api_key, ai_secret)
                self.assertTrue(any(a == "测试别名灯" for a, _ in ctrl.agent._device_aliases))

                # Changing web.port reports restart_required=True
                edited["web"]["port"] = 8099
                st_port, _, port_raw = _http_call(f"{base}/api/config", method="POST", body={"config": edited})
                self.assertEqual(st_port, 200)
                self.assertTrue(json.loads(port_raw.decode("utf-8"))["restart_required"])

                # Invalid config rejected with 400
                bad = json.loads(json.dumps(edited))
                bad["voice"]["asr_mode"] = "bogus_mode"
                st_bad, _, _ = _http_call(f"{base}/api/config", method="POST", body={"config": bad})
                self.assertEqual(st_bad, 400)

                # Actions endpoint
                st_act, _, act_raw = _http_call(
                    f"{base}/api/actions",
                    method="POST",
                    body={"action": "set_fill_light", "duty": 25},
                )
                self.assertEqual(st_act, 200)
                self.assertEqual(ctrl.store.status_summary()["fill_light_duty"], 25)

                st_bad_act, _, _ = _http_call(
                    f"{base}/api/actions",
                    method="POST",
                    body={"action": "drop_database"},
                )
                self.assertEqual(st_bad_act, 400)

                # Export YAML must stay sanitized
                st_exp, _, exp_raw = _http_call(f"{base}/api/config/export")
                self.assertEqual(st_exp, 200)
                self.assertNotIn(ha_secret, exp_raw.decode("utf-8"))
            finally:
                srv.stop()

        self.assertFalse(any(t.name == "pinea-web-admin" and t.is_alive() for t in threading.enumerate()))

    def test_optional_auth_token_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._make_temp_cfg_dir(tmp, {"web": {"auth_token": "pass-pinea-42"}})
            srv = WebAdminServer(
                controller=None,
                base_dir=root,
                host="127.0.0.1",
                port=0,
                picoclaw_dir=None,
                modelbest_dir=None,
            )
            port = srv.start()
            base = f"http://127.0.0.1:{port}"
            try:
                st_auth, _, auth_raw = _http_call(f"{base}/api/auth/status")
                self.assertEqual(st_auth, 200)
                self.assertEqual(
                    json.loads(auth_raw.decode("utf-8")),
                    {"auth_required": True, "authenticated": False},
                )

                st_no, _, _ = _http_call(f"{base}/api/config")
                self.assertEqual(st_no, 401)

                st_bad, _, _ = _http_call(f"{base}/api/config", headers={"X-Pinea-Token": "wrong"})
                self.assertEqual(st_bad, 401)

                st_ok, _, ok_raw = _http_call(f"{base}/api/config", headers={"X-Pinea-Token": "pass-pinea-42"})
                self.assertEqual(st_ok, 200)
                self.assertNotIn("pass-pinea-42", ok_raw.decode("utf-8"))

                st_bearer, _, _ = _http_call(
                    f"{base}/api/status",
                    headers={"Authorization": "Bearer pass-pinea-42"},
                )
                self.assertEqual(st_bearer, 200)
            finally:
                srv.stop()

    def test_diagnostics_and_protected_tts_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._make_temp_cfg_dir(
                tmp,
                {
                    "home_assistant": {
                        "token": "ha-diag-tok-999",
                        "protected_entities": ["switch.cuco_cn_845634950_v3"],
                    },
                    "ai": {
                        "protocol": "chat_completions",
                        "api_base": "https://api.modelbest.cn/v1",
                        "api_key": "ai-diag-key-888",
                    },
                },
            )
            cfg = load_config(root, picoclaw_dir=None, modelbest_dir=None)
            ctrl = PineaHomeController(cfg, base_dir=root)
            fake_sess = _FakeDiagSession()
            srv = WebAdminServer(
                ctrl,
                base_dir=root,
                host="127.0.0.1",
                port=0,
                picoclaw_dir=None,
                modelbest_dir=None,
                diag_session=fake_sess,
            )
            port = srv.start()
            base = f"http://127.0.0.1:{port}"
            try:
                st_ha, _, raw_ha = _http_call(f"{base}/api/test/ha", method="POST", body={})
                self.assertEqual(st_ha, 200)
                self.assertTrue(json.loads(raw_ha.decode("utf-8"))["ok"])
                self.assertNotIn("ha-diag-tok-999", raw_ha.decode("utf-8"))

                st_asr, _, raw_asr = _http_call(f"{base}/api/test/asr", method="POST", body={})
                self.assertEqual(st_asr, 200)
                self.assertTrue(json.loads(raw_asr.decode("utf-8"))["ok"])

                st_llm, _, raw_llm = _http_call(f"{base}/api/test/llm", method="POST", body={})
                self.assertEqual(st_llm, 200)
                res_llm = json.loads(raw_llm.decode("utf-8"))
                self.assertTrue(res_llm["ok"])
                self.assertEqual(res_llm["reply"], "OK")
                self.assertNotIn("ai-diag-key-888", raw_llm.decode("utf-8"))

                st_tts, _, _ = _http_call(
                    f"{base}/api/test/tts",
                    method="POST",
                    body={"mode": "ha_speaker", "speaker_entity": "switch.cuco_cn_845634950_v3"},
                )
                self.assertEqual(st_tts, 403)
            finally:
                srv.stop()

    def test_vision_apis_events_arm_ask_snapshot_gate_and_probe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._make_temp_cfg_dir(
                tmp,
                {
                    "ai": {
                        "protocol": "chat_completions",
                        "api_base": "https://api.example.com/v1",
                        "api_key": "ai-vision-key-777",
                    },
                    "home_assistant": {"token": "ha-vision-tok-555"},
                },
            )
            cfg = load_config(root, picoclaw_dir=None, modelbest_dir=None)
            ctrl = PineaHomeController(cfg, base_dir=root)
            fake_sess = _FakeDiagSession()
            srv = WebAdminServer(
                ctrl,
                base_dir=root,
                host="127.0.0.1",
                port=0,
                picoclaw_dir=None,
                modelbest_dir=None,
                diag_session=fake_sess,
            )
            port = srv.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # No web.auth_token configured -> media snapshot must be blocked (403).
                st_snap, _, snap_raw = _http_call(f"{base}/api/vision/snapshot")
                self.assertEqual(st_snap, 403)
                self.assertIn("auth_token", snap_raw.decode("utf-8"))

                # Vision context endpoint
                st_ctx, _, ctx_raw = _http_call(f"{base}/api/vision/context")
                self.assertEqual(st_ctx, 200)
                ctx = json.loads(ctx_raw.decode("utf-8"))
                self.assertTrue(ctx["ok"])
                self.assertEqual(ctx["arming_mode"], "home")
                self.assertIn("motion_score", ctx)
                self.assertIn("frame_ring", ctx)
                self.assertIn("budget_remaining", ctx)
                self.assertIn("rules", ctx)
                self.assertTrue(ctx["privacy"]["require_web_auth_for_media"])

                # Events pagination and filtering
                now = 1_700_000_000.0
                ctrl.event_store.record_event(
                    "rule_trigger", "pet_on_sofa", "warning", "宠物上沙发", "猫在沙发", ts=now
                )
                ctrl.event_store.record_event(
                    "rule_trigger", "welcome_home", "info", "迎宾联动", "有人回家", ts=now + 10
                )
                ctrl.event_store.record_event(
                    "rule_trigger", "pet_on_sofa", "warning", "宠物再次上沙发", "狗在沙发", ts=now + 20
                )
                st_ev, _, ev_raw = _http_call(f"{base}/api/vision/events?limit=2&offset=0")
                self.assertEqual(st_ev, 200)
                ev_json = json.loads(ev_raw.decode("utf-8"))
                self.assertEqual(ev_json["count"], 2)
                self.assertEqual(ev_json["events"][0]["title"], "宠物再次上沙发")
                st_ev2, _, ev2_raw = _http_call(f"{base}/api/vision/events?severity=info")
                self.assertEqual(st_ev2, 200)
                self.assertEqual(json.loads(ev2_raw.decode("utf-8"))["count"], 1)
                st_ev3, _, ev3_raw = _http_call(f"{base}/api/vision/events?rule_id=pet_on_sofa&limit=10")
                self.assertEqual(st_ev3, 200)
                self.assertEqual(json.loads(ev3_raw.decode("utf-8"))["count"], 2)

                # Arming mode hot switch
                st_arm, _, arm_raw = _http_call(
                    f"{base}/api/vision/arm",
                    method="POST",
                    body={"arming_mode": "away"},
                )
                self.assertEqual(st_arm, 200)
                self.assertEqual(json.loads(arm_raw.decode("utf-8"))["arming_mode"], "away")
                self.assertEqual(ctrl.cfg["vision"]["monitor"]["arming_mode"], "away")
                self.assertEqual(ctrl.store.snapshot()["vision_status"]["arming_mode"], "away")
                st_arm_bad, _, _ = _http_call(
                    f"{base}/api/vision/arm",
                    method="POST",
                    body={"arming_mode": "vacation"},
                )
                self.assertEqual(st_arm_bad, 400)

                # Vision ask reuses VoiceIntentAgent
                ctrl.agent.handle_text = lambda q: IntentResult(
                    handled=True, reply=f"环境问答:{q}", mode="llm"
                )
                st_ask, _, ask_raw = _http_call(
                    f"{base}/api/vision/ask",
                    method="POST",
                    body={"question": "沙发上有猫吗"},
                )
                self.assertEqual(st_ask, 200)
                ask_json = json.loads(ask_raw.decode("utf-8"))
                self.assertTrue(ask_json["ok"])
                self.assertEqual(ask_json["reply"], "环境问答:沙发上有猫吗")
                self.assertIn("cloud_upload_allowed", ask_json)
                st_ask_bad, _, _ = _http_call(
                    f"{base}/api/vision/ask", method="POST", body={"question": ""}
                )
                self.assertEqual(st_ask_bad, 400)

                # LLM probe_vision sends a tiny synthetic image payload
                st_probe, _, probe_raw = _http_call(
                    f"{base}/api/test/llm",
                    method="POST",
                    body={"probe_vision": True},
                )
                self.assertEqual(st_probe, 200)
                probe_json = json.loads(probe_raw.decode("utf-8"))
                self.assertTrue(probe_json["ok"])
                self.assertTrue(probe_json["vision_probe"])
                self.assertGreater(probe_json["probe_image_bytes"], 100)
                self.assertNotIn("ai-vision-key-777", probe_raw.decode("utf-8"))
                last_post = fake_sess.post_calls[-1]["json"]
                content = last_post["messages"][0]["content"]
                self.assertIsInstance(content, list)
                self.assertTrue(any(p.get("type") == "image_url" for p in content))

                # Config save with new Phase 1 fields keeps base config.yaml untouched
                base_before = (root / "config.yaml").read_text(encoding="utf-8")
                st_cfg, _, cfg_raw = _http_call(f"{base}/api/config")
                self.assertEqual(st_cfg, 200)
                edited = json.loads(cfg_raw.decode("utf-8"))["config"]
                edited["ai"]["capabilities"]["max_frames"] = 2
                edited["ai"]["budget_reserve_pct"] = 25
                edited["vision"]["privacy"]["cloud_upload_policy"] = "by_mode"
                edited["vision"]["privacy"]["mode_upload_policy"]["home"] = "ask_only"
                edited["vision"]["storage"]["save_snapshots"] = True
                edited["alerts"]["ha_notify_min_severity"] = "alert"
                st_save, _, save_raw = _http_call(
                    f"{base}/api/config", method="POST", body={"config": edited}
                )
                self.assertEqual(st_save, 200)
                self.assertTrue(json.loads(save_raw.decode("utf-8"))["ok"])
                self.assertEqual((root / "config.yaml").read_text(encoding="utf-8"), base_before)
                self.assertTrue((root / "config.local.yaml").is_file())
                self.assertIn("max_frames: 2", (root / "config.local.yaml").read_text(encoding="utf-8"))
                self.assertEqual(ctrl.vlm.capabilities["max_frames"], 2)
                self.assertEqual(ctrl.vlm.budget_reserve_pct, 25)
                self.assertFalse(ctrl.cfg["vision"]["storage"]["save_snapshots"])
                self.assertEqual(ctrl.cfg["alerts"]["ha_notify_min_severity"], "alert")

                # With auth token configured: privacy blocks snapshot, otherwise sanitized JPEG returns.
                srv.auth_token = "media-pass-9"
                auth_headers = {"X-Pinea-Token": "media-pass-9"}
                ctrl.store.set_privacy_mode(True)
                st_priv, _, _ = _http_call(f"{base}/api/vision/snapshot", headers=auth_headers)
                self.assertEqual(st_priv, 403)
                ctrl.store.set_privacy_mode(False)
                ctrl.vision._latest_frame = Image.new("RGB", (80, 60), (180, 180, 180))
                st_ok_snap, hdrs, jpeg = _http_call(f"{base}/api/vision/snapshot", headers=auth_headers)
                self.assertEqual(st_ok_snap, 200)
                self.assertIn("image/jpeg", hdrs.get("content-type", ""))
                self.assertEqual(jpeg[:2], b"\xff\xd8")
            finally:
                srv.stop()
                ctrl.close()

    def test_csrf_origin_content_type_and_vision_ask_policy_end_to_end(self) -> None:
        from unittest.mock import MagicMock

        def raw_call(url: str, method: str, body: bytes | None, headers: dict[str, str]):
            req = Request(url, data=body, method=method)
            for k, v in headers.items():
                req.add_header(k, v)
            try:
                with urlopen(req, timeout=5) as resp:
                    return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
            except HTTPError as err:
                try:
                    return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()
                finally:
                    err.close()

        with tempfile.TemporaryDirectory() as tmp:
            root = self._make_temp_cfg_dir(
                tmp,
                {
                    "ai": {
                        "protocol": "chat_completions",
                        "model": "MiniCPM-V-4.7-35B-A3B",
                        "api_base": "https://api.example.com/v1",
                        "api_key": "ai-csrf-key-321",
                    },
                    "vision": {"privacy": {"cloud_upload_policy": "off"}},
                    "home_assistant": {"token": "ha-csrf-tok-321"},
                },
            )
            cfg = load_config(root, picoclaw_dir=None, modelbest_dir=None)
            ctrl = PineaHomeController(cfg, base_dir=root)
            fake_sess = _FakeDiagSession()
            srv = WebAdminServer(
                ctrl,
                base_dir=root,
                host="127.0.0.1",
                port=0,
                picoclaw_dir=None,
                modelbest_dir=None,
                diag_session=fake_sess,
            )
            port = srv.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # Non-JSON write request rejected with 415.
                st_ctype, _, _ = raw_call(
                    f"{base}/api/vision/arm",
                    "POST",
                    b'{"arming_mode":"away"}',
                    {"Content-Type": "text/plain"},
                )
                self.assertEqual(st_ctype, 415)

                # Cross-site Origin rejected with 403.
                st_origin, _, _ = _http_call(
                    f"{base}/api/vision/arm",
                    method="POST",
                    body={"arming_mode": "away"},
                    headers={"Origin": "http://evil.example"},
                )
                self.assertEqual(st_origin, 403)
                self.assertEqual(ctrl.store.snapshot()["vision_status"]["arming_mode"], "home")

                # Same-origin Origin and JSON charset suffix are accepted.
                st_same, _, _ = _http_call(
                    f"{base}/api/vision/arm",
                    method="POST",
                    body={"arming_mode": "night"},
                    headers={"Origin": f"http://127.0.0.1:{port}"},
                )
                self.assertEqual(st_same, 200)
                self.assertEqual(ctrl.store.snapshot()["vision_status"]["arming_mode"], "night")
                st_charset, _, _ = raw_call(
                    f"{base}/api/vision/arm",
                    "POST",
                    b'{"arming_mode":"away"}',
                    {"Content-Type": "application/json; charset=utf-8"},
                )
                self.assertEqual(st_charset, 200)
                self.assertEqual(ctrl.store.snapshot()["vision_status"]["arming_mode"], "away")

                # /api/vision/ask end-to-end obeys cloud_upload_policy=off (no JPEG attached).
                llm_resp = MagicMock()
                llm_resp.status_code = 200
                llm_resp.raise_for_status.return_value = None
                llm_resp.json.return_value = {
                    "choices": [{"message": {"content": "仅文字状态：客厅正常"}}]
                }
                agent_sess = MagicMock()
                agent_sess.post.return_value = llm_resp
                ctrl.agent.session = agent_sess
                capture_spy = MagicMock(return_value=b"\xff\xd8should-not-send")
                ctrl.vision.capture_jpeg_bytes = capture_spy
                ctrl.vision._latest_frame = Image.new("RGB", (80, 60), (120, 120, 120))

                st_ask, _, ask_raw = _http_call(
                    f"{base}/api/vision/ask",
                    method="POST",
                    body={"question": "沙发上有猫吗"},
                )
                self.assertEqual(st_ask, 200)
                ask_json = json.loads(ask_raw.decode("utf-8"))
                self.assertTrue(ask_json["ok"])
                self.assertFalse(ask_json["cloud_upload_allowed"])
                self.assertEqual(ask_json["cloud_policy_reason"], "policy_off")
                self.assertEqual(ask_json["reply"], "仅文字状态：客厅正常")
                capture_spy.assert_not_called()
                self.assertEqual(ctrl.vlm.calls_today(), 0)
                payload = agent_sess.post.call_args[1]["json"]
                self.assertEqual(payload["messages"][1]["content"], "沙发上有猫吗")
                self.assertNotIn("image_url", str(payload))

                # probe_vision follows ai.capabilities (custom token field, null temperature).
                st_probe, _, probe_raw = _http_call(
                    f"{base}/api/test/llm",
                    method="POST",
                    body={
                        "probe_vision": True,
                        "capabilities": {
                            "max_tokens": 64,
                            "max_tokens_field": "max_completion_tokens",
                            "temperature": None,
                        },
                    },
                )
                self.assertEqual(st_probe, 200)
                self.assertTrue(json.loads(probe_raw.decode("utf-8"))["vision_probe"])
                probe_payload = fake_sess.post_calls[-1]["json"]
                self.assertEqual(probe_payload["max_completion_tokens"], 64)
                self.assertNotIn("max_tokens", probe_payload)
                self.assertNotIn("temperature", probe_payload)
                self.assertTrue(
                    any(
                        part.get("type") == "image_url"
                        for part in probe_payload["messages"][0]["content"]
                    )
                )
            finally:
                srv.stop()
                ctrl.close()

    def test_auto_leave_config_save_validation_and_vision_status_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._make_temp_cfg_dir(tmp, {"home_assistant": {"token": "ha-al-tok"}})
            cfg = load_config(root, picoclaw_dir=None, modelbest_dir=None)
            ctrl = PineaHomeController(cfg, base_dir=root)
            srv = WebAdminServer(
                ctrl,
                base_dir=root,
                host="127.0.0.1",
                port=0,
                picoclaw_dir=None,
                modelbest_dir=None,
                diag_session=_FakeDiagSession(),
            )
            port = srv.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # Status and vision context/status endpoints expose live hysteresis fields.
                for endpoint in ("/api/vision/context", "/api/vision/status"):
                    st, _, raw = _http_call(f"{base}{endpoint}")
                    self.assertEqual(st, 200)
                    payload = json.loads(raw.decode("utf-8"))
                    self.assertIn("away_pending", payload)
                    self.assertIn("no_person_elapsed_s", payload)
                    self.assertIn("auto_leave_remaining_s", payload)
                    self.assertIn("auto_leave_paused_reason", payload)
                    self.assertEqual(payload["auto_leave_threshold_s"], 300.0)

                st_status, _, raw_status = _http_call(f"{base}/api/status")
                self.assertEqual(st_status, 200)
                vis_status = json.loads(raw_status.decode("utf-8"))["vision"]
                self.assertIn("away_pending", vis_status)
                self.assertIn("no_person_elapsed_s", vis_status)
                self.assertIn("auto_leave_remaining_s", vis_status)

                # Invalid auto_leave threshold (< 30 and <= absence_threshold_s) rejected with 400.
                st_cfg, _, cfg_raw = _http_call(f"{base}/api/config")
                self.assertEqual(st_cfg, 200)
                base_cfg = json.loads(cfg_raw.decode("utf-8"))["config"]
                self.assertTrue(base_cfg["vision"]["rules"]["welcome_home"]["only_turn_on_from_away"])
                self.assertEqual(base_cfg["vision"]["rules"]["auto_leave"]["threshold_s"], 300)

                bad_low = json.loads(json.dumps(base_cfg))
                bad_low["vision"]["rules"]["auto_leave"]["threshold_s"] = 10
                st_low, _, _ = _http_call(f"{base}/api/config", method="POST", body={"config": bad_low})
                self.assertEqual(st_low, 400)

                bad_order = json.loads(json.dumps(base_cfg))
                bad_order["vision"]["rules"]["auto_leave"]["threshold_s"] = 180
                st_order, _, _ = _http_call(f"{base}/api/config", method="POST", body={"config": bad_order})
                self.assertEqual(st_order, 400)

                # Valid update (e.g. 1800s and disabling pre-off warning + toggling only_turn_on_from_away) hot-reloads.
                good = json.loads(json.dumps(base_cfg))
                good["vision"]["rules"]["auto_leave"]["threshold_s"] = 1800
                good["vision"]["rules"]["auto_leave"]["pre_off_warn_s"] = 0
                good["vision"]["rules"]["auto_leave"]["ignore_pets"] = False
                good["vision"]["rules"]["welcome_home"]["only_turn_on_from_away"] = False
                st_ok, _, ok_raw = _http_call(f"{base}/api/config", method="POST", body={"config": good})
                self.assertEqual(st_ok, 200)
                saved = json.loads(ok_raw.decode("utf-8"))["config"]
                self.assertEqual(saved["vision"]["rules"]["auto_leave"]["threshold_s"], 1800.0)
                self.assertEqual(saved["vision"]["rules"]["auto_leave"]["pre_off_warn_s"], 0.0)
                self.assertFalse(saved["vision"]["rules"]["auto_leave"]["ignore_pets"])
                self.assertFalse(saved["vision"]["rules"]["welcome_home"]["only_turn_on_from_away"])
                self.assertEqual(ctrl.rules.rules_cfg["auto_leave"]["threshold_s"], 1800.0)
                self.assertFalse(ctrl.rules.rules_cfg["welcome_home"]["only_turn_on_from_away"])
            finally:
                srv.stop()
                ctrl.close()

    def test_reload_config_preserves_runtime_arming_mode_without_state_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._make_temp_cfg_dir(tmp, {"home_assistant": {"token": "ha-al-tok"}})
            cfg = load_config(root, picoclaw_dir=None, modelbest_dir=None)
            ctrl = PineaHomeController(cfg, base_dir=root)
            srv = WebAdminServer(
                ctrl,
                base_dir=root,
                host="127.0.0.1",
                port=0,
                picoclaw_dir=None,
                modelbest_dir=None,
                diag_session=_FakeDiagSession(),
            )
            port = srv.start()
            base = f"http://127.0.0.1:{port}"
            try:
                ctrl.set_arming_mode("away", source="manual")
                st_cfg, _, cfg_raw = _http_call(f"{base}/api/config")
                self.assertEqual(st_cfg, 200)
                draft = json.loads(cfg_raw.decode("utf-8"))["config"]
                # Simulate stale browser draft carrying arming_mode="home".
                draft["vision"]["monitor"]["arming_mode"] = "home"
                draft["vision"]["rules"]["auto_leave"]["threshold_s"] = 1200

                st_save, _, _ = _http_call(f"{base}/api/config", method="POST", body={"config": draft})
                self.assertEqual(st_save, 200)
                self.assertEqual(ctrl.store.arming_mode, "away")
                self.assertEqual(ctrl.cfg["vision"]["monitor"]["arming_mode"], "away")
                self.assertEqual(ctrl.rules._last_arming_mode, "away")
                persisted = ctrl.event_store.get_runtime_state("arming_mode")
                self.assertIsNotNone(persisted)
                self.assertEqual(persisted["value"]["mode"], "away")
                self.assertEqual(ctrl.rules.rules_cfg["auto_leave"]["threshold_s"], 1200.0)

                # Explicit apply_arming_mode=True synchronizes store, cfg, rules, and DB atomically.
                ctrl.reload_config(draft, apply_arming_mode=True)
                self.assertEqual(ctrl.store.arming_mode, "home")
                self.assertEqual(ctrl.cfg["vision"]["monitor"]["arming_mode"], "home")
                self.assertEqual(ctrl.rules._last_arming_mode, "home")
                persisted2 = ctrl.event_store.get_runtime_state("arming_mode")
                self.assertIsNotNone(persisted2)
                self.assertEqual(persisted2["value"]["mode"], "home")

                # Standalone /api/status vision payload includes auto_leave_enabled & threshold_s.
                standalone = WebAdminServer(
                    controller=None,
                    base_dir=root,
                    host="127.0.0.1",
                    port=0,
                    picoclaw_dir=None,
                    modelbest_dir=None,
                )
                svis = standalone.get_status()["vision"]
                self.assertIn("auto_leave_enabled", svis)
                self.assertIn("auto_leave_threshold_s", svis)
            finally:
                srv.stop()
                ctrl.close()


if __name__ == "__main__":
    unittest.main()
