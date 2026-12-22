"""Stdlib-only SQLite store for text-only vision events (never persists images)."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS vision_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    event_type TEXT,
    rule_id TEXT,
    arming_mode TEXT,
    severity TEXT,
    title TEXT,
    summary TEXT,
    vlm_used INTEGER DEFAULT 0,
    vlm_confirmed INTEGER DEFAULT 0,
    degraded INTEGER DEFAULT 0,
    detections_json TEXT,
    notified_channels TEXT
)
"""
_INDEX_SQL = "CREATE INDEX IF NOT EXISTS idx_vision_events_ts ON vision_events(ts DESC)"
_STATE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runtime_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at REAL NOT NULL
)
"""


class VisionEventStore:
    """Thread-safe WAL SQLite event timeline. Stores text metadata only, no images."""

    def __init__(
        self,
        db_path: str | Path = "data/events.db",
        max_events: int = 500,
        retention_days: int = 7,
    ) -> None:
        self.db_path = str(db_path)
        self.max_events = max(1, int(max_events))
        self.retention_days = max(0, int(retention_days))
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._is_memory = self.db_path == ":memory:"

    def _ensure_conn(self) -> sqlite3.Connection:
        with self._lock:
            if self._conn is not None:
                return self._conn
            if not self._is_memory:
                parent = Path(self.db_path).expanduser().resolve().parent
                parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=5.0)
            conn.row_factory = sqlite3.Row
            try:
                try:
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute("PRAGMA synchronous=NORMAL")
                except sqlite3.DatabaseError:
                    pass
                conn.execute(_SCHEMA_SQL)
                conn.execute(_INDEX_SQL)
                conn.execute(_STATE_SCHEMA_SQL)
                conn.commit()
                self._conn = conn
                return conn
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
                self._conn = None
                raise

    def apply_config(self, max_events: int | None = None, retention_days: int | None = None) -> None:
        with self._lock:
            if max_events is not None:
                self.max_events = max(1, int(max_events))
            if retention_days is not None:
                self.retention_days = max(0, int(retention_days))

    def _prune_locked(self, conn: sqlite3.Connection, now: float) -> int:
        deleted = 0
        if self.retention_days > 0:
            cutoff = now - self.retention_days * 86400.0
            cur = conn.execute("DELETE FROM vision_events WHERE ts < ?", (cutoff,))
            deleted += max(0, cur.rowcount or 0)
        cur = conn.execute(
            "DELETE FROM vision_events WHERE id NOT IN "
            "(SELECT id FROM vision_events ORDER BY ts DESC, id DESC LIMIT ?)",
            (self.max_events,),
        )
        deleted += max(0, cur.rowcount or 0)
        return deleted

    def record_event(
        self,
        event_type: str = "",
        rule_id: str = "",
        severity: str = "info",
        title: str = "",
        summary: str = "",
        *,
        ts: float | None = None,
        arming_mode: str = "home",
        vlm_used: bool = False,
        vlm_confirmed: bool = False,
        degraded: bool = False,
        detections: Any = None,
        detections_json: str | None = None,
        notified_channels: list[str] | tuple[str, ...] | str | None = None,
    ) -> int:
        now = time.time() if ts is None else float(ts)
        if detections_json is not None:
            det_json = str(detections_json)
        elif detections is not None:
            det_json = detections if isinstance(detections, str) else json.dumps(
                detections, ensure_ascii=False, default=str
            )
        else:
            det_json = ""
        if notified_channels is None:
            channels_list: list[str] = []
        elif isinstance(notified_channels, str):
            channels_list = [notified_channels] if notified_channels else []
        else:
            channels_list = [str(c) for c in notified_channels]
        channels_json = json.dumps(channels_list, ensure_ascii=False)
        with self._lock:
            conn = self._ensure_conn()
            cur = conn.execute(
                """
                INSERT INTO vision_events (
                    ts, event_type, rule_id, arming_mode, severity, title, summary,
                    vlm_used, vlm_confirmed, degraded, detections_json, notified_channels
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    str(event_type or ""),
                    str(rule_id or ""),
                    str(arming_mode or "home"),
                    str(severity or "info"),
                    str(title or ""),
                    str(summary or ""),
                    1 if vlm_used else 0,
                    1 if vlm_confirmed else 0,
                    1 if degraded else 0,
                    det_json,
                    channels_json,
                ),
            )
            self._prune_locked(conn, now)
            conn.commit()
            return int(cur.lastrowid)

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        raw_channels = d.get("notified_channels") or "[]"
        try:
            parsed = json.loads(raw_channels)
            if isinstance(parsed, list):
                d["notified_channels"] = [str(x) for x in parsed]
            else:
                d["notified_channels"] = [str(parsed)]
        except (TypeError, ValueError):
            d["notified_channels"] = [raw_channels] if raw_channels else []
        raw_det = d.get("detections_json") or ""
        if raw_det:
            try:
                d["detections"] = json.loads(raw_det)
            except (TypeError, ValueError):
                d["detections"] = raw_det
        else:
            d["detections"] = None
        d["vlm_used"] = bool(d.get("vlm_used"))
        d["vlm_confirmed"] = bool(d.get("vlm_confirmed"))
        d["degraded"] = bool(d.get("degraded"))
        return d

    def list_events(
        self,
        limit: int = 30,
        offset: int = 0,
        severity: str | None = None,
        rule_id: str | None = None,
    ) -> list[dict[str, Any]]:
        lim = max(1, min(500, int(limit)))
        off = max(0, int(offset))
        clauses: list[str] = []
        params: list[Any] = []
        sev = str(severity or "").strip().lower()
        if sev:
            clauses.append("LOWER(severity) = ?")
            params.append(sev)
        rid = str(rule_id or "").strip()
        if rid:
            clauses.append("rule_id = ?")
            params.append(rid)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM vision_events{where} ORDER BY ts DESC, id DESC LIMIT ? OFFSET ?"
        params.extend([lim, off])
        with self._lock:
            conn = self._ensure_conn()
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def recent_text_timeline(
        self,
        limit: int = 6,
        max_age_s: float = 1800.0,
        now: float | None = None,
    ) -> list[str]:
        now_ts = time.time() if now is None else float(now)
        cutoff = now_ts - max(0.0, float(max_age_s))
        lim = max(1, int(limit))
        with self._lock:
            conn = self._ensure_conn()
            rows = conn.execute(
                "SELECT * FROM vision_events WHERE ts >= ? ORDER BY ts DESC, id DESC LIMIT ?",
                (cutoff, lim),
            ).fetchall()
        lines: list[str] = []
        for row in reversed(rows):
            ts_val = float(row["ts"] or 0.0)
            hhmm = time.strftime("%H:%M", time.localtime(ts_val))
            title = str(row["title"] or row["event_type"] or "事件").strip()
            summary = str(row["summary"] or "").strip()
            line = f"[{hhmm}] {title}"
            if summary:
                line += f": {summary}"
            lines.append(line)
        return lines

    def set_runtime_state(
        self,
        key: str,
        value: Any,
        *,
        updated_at: float | None = None,
    ) -> None:
        """Persist a low-frequency JSON runtime state entry in the existing SQLite DB."""
        ts = time.time() if updated_at is None else float(updated_at)
        encoded = json.dumps(value, ensure_ascii=False, default=str)
        with self._lock:
            conn = self._ensure_conn()
            try:
                conn.execute(
                    """
                    INSERT INTO runtime_state (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                    """,
                    (str(key), encoded, ts),
                )
                conn.commit()
            except Exception:
                if getattr(conn, "in_transaction", False):
                    try:
                        conn.rollback()
                    except Exception:
                        pass
                raise

    def get_runtime_state(self, key: str) -> dict[str, Any] | None:
        """Read a persisted runtime state entry without creating a DB file if absent."""
        with self._lock:
            if not self._is_memory and self._conn is None and not Path(self.db_path).expanduser().exists():
                return None
            conn = self._ensure_conn()
            row = conn.execute(
                "SELECT value, updated_at FROM runtime_state WHERE key = ?",
                (str(key),),
            ).fetchone()
            if row is None:
                return None
            raw_val = row["value"]
            try:
                parsed = json.loads(raw_val)
            except (TypeError, ValueError):
                parsed = raw_val
            return {"value": parsed, "updated_at": float(row["updated_at"] or 0.0)}

    def prune(self, now: float | None = None) -> int:
        now_ts = time.time() if now is None else float(now)
        with self._lock:
            conn = self._ensure_conn()
            deleted = self._prune_locked(conn, now_ts)
            conn.commit()
            return deleted

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.commit()
                except Exception:
                    pass
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
