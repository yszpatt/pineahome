"""Deterministic L1 spatial perception rule engine (ROI, dwell, cooldown, leave-home audit)."""
from dataclasses import dataclass, field
import time
from typing import Any

PET_LABELS = frozenset({"cat", "dog", "pet"})
PERSON_LABELS = frozenset({"person", "human"})
_PERSON_CONFIRM_GAP_GRACE_S = 0.6
_PERSON_FRAME_MAX_GAP_S = 2.2


@dataclass(frozen=True)
class Detection:
    """Normalized [0..1] detection bounding box (x1, y1, x2, y2)."""

    label: str
    confidence: float
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class RuleTrigger:
    """Actionable event emitted when an L1 spatial rule matches."""

    rule_id: str
    title: str
    reason: str
    severity: str
    require_vlm: bool
    vlm_prompt: str
    speech: str
    scene_id: str | None = None
    prompt_id: str = ""
    actions: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


def rect_overlap_ratio(
    box: tuple[float, float, float, float],
    roi: tuple[float, float, float, float] | list[float],
) -> float:
    """Return intersection area divided by `box` area in [0.0, 1.0]."""
    bx1, by1, bx2, by2 = box
    rx1, ry1, rx2, ry2 = roi
    b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if b_area <= 0.0:
        return 0.0
    ix1 = max(bx1, rx1)
    iy1 = max(by1, ry1)
    ix2 = min(bx2, rx2)
    iy2 = min(by2, ry2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / b_area


def center_in_roi(
    box: tuple[float, float, float, float],
    roi: tuple[float, float, float, float] | list[float],
) -> bool:
    cx = (box[0] + box[2]) * 0.5
    cy = (box[1] + box[3]) * 0.5
    return roi[0] <= cx <= roi[2] and roi[1] <= cy <= roi[3]


def audit_leave_home(
    entities: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
) -> list[dict[str, str]]:
    """Inspect configured entities for forgotten lights/switches/open windows on leave."""
    rules_cfg = cfg.get("vision", {}).get("rules", {})
    audit_cfg = rules_cfg.get("leave_audit", {})
    if not audit_cfg.get("enabled", True):
        return []

    check_ids = list(audit_cfg.get("check_entities", []))
    forgotten: list[dict[str, str]] = []
    for eid in check_ids:
        st = entities.get(eid)
        if not st:
            continue
        state_val = str(st.get("state", "")).lower()
        domain = eid.split(".", 1)[0] if "." in eid else ""
        friendly = str(st.get("attributes", {}).get("friendly_name") or eid)
        if domain in ("light", "switch", "fan") and state_val == "on":
            forgotten.append({"entity_id": eid, "name": friendly, "state": "未关闭"})
        elif domain == "binary_sensor" and state_val == "on":
            forgotten.append({"entity_id": eid, "name": friendly, "state": "处于打开/触发状态"})
        elif domain == "cover" and state_val == "open":
            forgotten.append({"entity_id": eid, "name": friendly, "state": "未关闭"})
    return forgotten


class SpatialRuleEngine:
    """Stateful L1 detection evaluator with dwell filtering and per-rule cooldowns."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        vision_cfg = cfg.get("vision", {})
        self.conf_threshold = float(vision_cfg.get("confidence_threshold", 0.45))
        self.rois: dict[str, list[float]] = dict(vision_cfg.get("rois", {}))
        self.rules_cfg: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in vision_cfg.get("rules", {}).items()
        }

        self._absent_since: float | None = None
        self._pet_sofa_since: float | None = None
        self._fall_since: float | None = None
        self._last_triggered: dict[str, float] = {}
        # Set when pet_on_sofa fires so welcome_home is re-armed after the room returns to idle.
        self._welcome_rearmed: bool = False

        # Two-stage hysteresis auto-leave state
        self._no_person_since: float | None = None
        self._person_candidate_since: float | None = None
        self._person_last_seen_ts: float | None = None
        self._person_missed_since: float | None = None
        self._person_confirmed: bool = False
        self._away_entered_at: float | None = None
        self._away_welcome_dispatched: bool = False
        self._pre_off_warned: bool = False
        self._away_pending: bool = False
        self._last_eval_ts: float | None = None
        self._last_arming_mode: str = str(
            (cfg.get("vision", {}).get("monitor", {}) or {}).get("arming_mode", "home") or "home"
        ).strip().lower()
        self._last_quiet_hours: bool = False

    def apply_config(self, cfg: dict[str, Any]) -> None:
        """Hot-reload spatial rule thresholds, ROIs, and per-rule parameters."""
        self.cfg = cfg
        vision_cfg = cfg.get("vision", {})
        self.conf_threshold = float(vision_cfg.get("confidence_threshold", 0.45))
        self.rois = dict(vision_cfg.get("rois", {}))
        self.rules_cfg = {
            k: dict(v) for k, v in vision_cfg.get("rules", {}).items()
        }

    def set_rule_enabled(self, rule_id: str, enabled: bool) -> None:
        if rule_id in self.rules_cfg:
            self.rules_cfg[rule_id]["enabled"] = bool(enabled)

    def is_rule_enabled(self, rule_id: str) -> bool:
        return bool(self.rules_cfg.get(rule_id, {}).get("enabled", False))

    def _cooldown_ready(self, rule_id: str, now: float) -> bool:
        cd = float(self.rules_cfg.get(rule_id, {}).get("cooldown_s", 60.0))
        last = self._last_triggered.get(rule_id)
        if last is None:
            return True
        return (now - last) >= cd

    def mark_triggered(self, rule_id: str, now: float | None = None) -> None:
        self._last_triggered[rule_id] = time.monotonic() if now is None else float(now)

    def record_activity(self, now: float | None = None) -> None:
        """Record human interaction heartbeat to reset auto-leave countdown."""
        ts = time.monotonic() if now is None else float(now)
        self._no_person_since = ts
        self._pre_off_warned = False
        self._away_pending = False

    def on_arming_mode_changed(
        self,
        mode: str,
        now: float | None = None,
        source: str = "",
    ) -> None:
        """Sync hysteresis timers when arming_mode changes manually or automatically."""
        del source
        ts = time.monotonic() if now is None else float(now)
        norm = str(mode or "").strip().lower()
        if norm:
            self._last_arming_mode = norm
        self._person_candidate_since = None
        self._person_last_seen_ts = None
        self._person_missed_since = None
        self._person_confirmed = False
        self._pre_off_warned = False
        self._away_pending = False
        if norm == "away":
            self._away_entered_at = ts
            self._away_welcome_dispatched = False
            self._no_person_since = None
        else:
            self._away_entered_at = None
            self._away_welcome_dispatched = False
            self._no_person_since = ts

    def _clear_person_candidate(self) -> None:
        self._person_candidate_since = None
        self._person_last_seen_ts = None
        self._person_missed_since = None
        self._person_confirmed = False

    def _handle_time_rollback(self, ts: float) -> None:
        """Safely re-anchor monotonic timers when time jumps backwards."""
        self._clear_person_candidate()
        self._absent_since = None
        self._pet_sofa_since = None
        self._fall_since = None
        if self._no_person_since is not None and self._no_person_since > ts:
            self._no_person_since = ts
            self._pre_off_warned = False
            self._away_pending = False
        if self._away_entered_at is not None and self._away_entered_at > ts:
            self._away_entered_at = ts
        for rule_id in [k for k, v in self._last_triggered.items() if v > ts]:
            del self._last_triggered[rule_id]
        self._last_eval_ts = ts

    def reset_tracking_after_gap(
        self,
        now: float | None = None,
        *,
        reason: str = "",
    ) -> None:
        """Clear transient detectors and re-anchor absence timer after stream/privacy blind spots."""
        del reason
        ts = time.monotonic() if now is None else float(now)
        self._clear_person_candidate()
        self._pet_sofa_since = None
        self._fall_since = None
        if self._last_arming_mode != "away":
            self._no_person_since = ts
            self._pre_off_warned = False
            self._away_pending = False
        self._last_eval_ts = ts

    def on_privacy_resumed(self, now: float | None = None) -> None:
        """Reset tracking state when exiting privacy mode."""
        self.reset_tracking_after_gap(now=now, reason="privacy_resumed")

    def _eval_absence_countdown(
        self,
        ts: float,
        wh_cfg: dict[str, Any],
        al_cfg: dict[str, Any],
        *,
        is_quiet_hours: bool,
        allow_away_pending: bool,
        person_pending: bool = False,
    ) -> list[RuleTrigger]:
        triggers: list[RuleTrigger] = []
        pause_in_quiet = bool(al_cfg.get("pause_in_quiet_hours", True))
        if pause_in_quiet and is_quiet_hours:
            self._no_person_since = ts
            self._pre_off_warned = False
            self._away_pending = False
            return triggers

        if self._no_person_since is None:
            self._no_person_since = ts
        elapsed = max(0.0, ts - self._no_person_since)
        wh_abs = float(wh_cfg.get("absence_threshold_s", 180.0))
        if allow_away_pending and wh_abs > 0.0 and elapsed >= wh_abs:
            self._away_pending = True

        if person_pending or not al_cfg.get("enabled", False):
            return triggers

        al_threshold_s = float(al_cfg.get("threshold_s", 300.0))
        al_cd = float(al_cfg.get("cooldown_s", 600.0))
        pre_off_warn_s = float(al_cfg.get("pre_off_warn_s", 60.0))
        last_al = self._last_triggered.get("auto_leave")
        ready_at = max(
            self._no_person_since + al_threshold_s,
            (last_al + al_cd) if last_al is not None else 0.0,
        )
        remaining = max(0.0, ready_at - ts)

        if elapsed >= al_threshold_s and self._cooldown_ready("auto_leave", ts):
            self.mark_triggered("auto_leave", ts)
            self._away_entered_at = ts
            self._away_welcome_dispatched = False
            self._pre_off_warned = False
            self._away_pending = False
            self._no_person_since = None
            self._clear_person_candidate()
            triggers.append(
                RuleTrigger(
                    rule_id="auto_leave",
                    title="自动离家模式",
                    reason=f"客厅连续 {int(elapsed)} 秒未检测到人员，自动切换离家模式",
                    severity="info",
                    require_vlm=False,
                    vlm_prompt="",
                    speech=str(
                        al_cfg["speech"]
                        if "speech" in al_cfg and al_cfg.get("speech") is not None
                        else "已进入离家守护模式"
                    ),
                    scene_id=str(al_cfg.get("scene_id", "scene.leave_home") or "").strip() or None,
                    prompt_id="auto_leave",
                    meta={"elapsed_s": round(elapsed, 1), "threshold_s": al_threshold_s},
                )
            )
        elif (
            pre_off_warn_s > 0.0
            and al_threshold_s > pre_off_warn_s
            and not self._pre_off_warned
            and remaining <= pre_off_warn_s
        ):
            self._pre_off_warned = True
            rem_int = max(0, int(round(remaining)))
            triggers.append(
                RuleTrigger(
                    rule_id="auto_leave_warning",
                    title="即将自动离家",
                    reason=f"客厅持续无人，约 {rem_int} 秒后将自动切换离家模式并关灯",
                    severity="info",
                    require_vlm=False,
                    vlm_prompt="",
                    speech=str(
                        al_cfg["warn_speech"]
                        if "warn_speech" in al_cfg and al_cfg.get("warn_speech") is not None
                        else "客厅无人，即将进入离家守护模式"
                    ),
                    scene_id=None,
                    prompt_id="auto_leave_warning",
                    meta={
                        "remaining_s": rem_int,
                        "elapsed_s": round(elapsed, 1),
                        "threshold_s": al_threshold_s,
                    },
                )
            )
        return triggers

    def status_snapshot(
        self,
        now: float | None = None,
        *,
        arming_mode: str | None = None,
        is_quiet_hours: bool | None = None,
    ) -> dict[str, Any]:
        """Return read-only hysteresis countdown metrics for Web/UI telemetry."""
        ts = time.monotonic() if now is None else float(now)
        mode = (
            str(arming_mode).strip().lower()
            if arming_mode is not None
            else self._last_arming_mode
        ) or "home"
        if mode not in ("home", "away", "night"):
            mode = "home"
        quiet = self._last_quiet_hours if is_quiet_hours is None else bool(is_quiet_hours)

        al_cfg = self.rules_cfg.get("auto_leave", {})
        al_enabled = bool(al_cfg.get("enabled", False))
        al_threshold_s = float(al_cfg.get("threshold_s", 300.0))
        post_leave_guard_s = float(al_cfg.get("post_leave_guard_s", 20.0))
        al_cd = float(al_cfg.get("cooldown_s", 600.0))
        pause_in_night = bool(al_cfg.get("pause_in_night", True))
        pause_in_quiet = bool(al_cfg.get("pause_in_quiet_hours", True))

        guard_rem = 0.0
        if mode == "away" and self._away_entered_at is not None:
            guard_elapsed = max(0.0, ts - self._away_entered_at)
            guard_rem = min(post_leave_guard_s, max(0.0, post_leave_guard_s - guard_elapsed))

        elapsed = 0.0
        remaining: float | None = None
        paused_reason = ""
        if not al_enabled:
            paused_reason = "disabled"
        elif mode == "away":
            paused_reason = "already_away"
        elif mode == "night" and pause_in_night:
            paused_reason = "night"
        elif pause_in_quiet and quiet:
            paused_reason = "quiet_hours"
        elif self._no_person_since is None:
            paused_reason = "person_present"
        else:
            anchor = self._no_person_since if self._no_person_since <= ts else ts
            elapsed = max(0.0, ts - anchor)
            last_al = self._last_triggered.get("auto_leave")
            valid_last_al = last_al if (last_al is not None and last_al <= ts) else None
            ready_at = max(
                anchor + al_threshold_s,
                (valid_last_al + al_cd) if valid_last_al is not None else 0.0,
            )
            remaining = max(0.0, ready_at - ts)

        return {
            "away_pending": bool(self._away_pending),
            "no_person_elapsed_s": round(elapsed, 1),
            "auto_leave_remaining_s": round(remaining, 1) if remaining is not None else None,
            "auto_leave_enabled": al_enabled,
            "auto_leave_threshold_s": al_threshold_s,
            "auto_leave_paused_reason": paused_reason,
            "post_leave_guard_remaining_s": round(guard_rem, 1),
            "pre_off_warned": bool(self._pre_off_warned),
        }

    def evaluate(
        self,
        detections: list[Detection],
        now: float | None = None,
        *,
        arming_mode: str | None = None,
        is_quiet_hours: bool = False,
    ) -> list[RuleTrigger]:
        """Evaluate one frame of detections and return newly fired RuleTrigger items."""
        ts = time.monotonic() if now is None else float(now)
        valid = [d for d in detections if d.confidence >= self.conf_threshold]
        persons = [d for d in valid if d.label.lower() in PERSON_LABELS]
        pets = [d for d in valid if d.label.lower() in PET_LABELS]

        triggers: list[RuleTrigger] = []
        wh_cfg = self.rules_cfg.get("welcome_home", {})

        if arming_mode is None:
            # Legacy compatibility branch (preserves historical welcome_home behavior).
            if persons and not pets:
                if (
                    wh_cfg.get("enabled", False)
                    and self._absent_since is not None
                    and (ts - self._absent_since) >= float(wh_cfg.get("absence_threshold_s", 180.0))
                    and (self._welcome_rearmed or self._cooldown_ready("welcome_home", ts))
                ):
                    self.mark_triggered("welcome_home", ts)
                    self._welcome_rearmed = False
                    triggers.append(
                        RuleTrigger(
                            rule_id="welcome_home",
                            title="客厅迎宾联动",
                            reason="长时间无人后检测到家庭成员回到客厅",
                            severity="info",
                            require_vlm=bool(wh_cfg.get("require_vlm", False)),
                            vlm_prompt=str(wh_cfg.get("vlm_prompt", "")),
                            speech=str(wh_cfg.get("speech", "欢迎回家")),
                            scene_id=wh_cfg.get("scene_id") or None,
                            prompt_id="welcome_home",
                        )
                    )
                self._absent_since = None
            elif persons or pets:
                # Pet present (with or without a person): the room is not idle, restart idle timer.
                self._absent_since = None
            else:
                if self._absent_since is None:
                    self._absent_since = ts
        else:
            # Two-stage hysteresis mode (home / away / night).
            mode = str(arming_mode).strip().lower()
            if mode not in ("home", "away", "night"):
                mode = "home"
            if (
                (self._last_eval_ts is not None and ts < self._last_eval_ts)
                or (self._away_entered_at is not None and ts < self._away_entered_at)
                or (self._no_person_since is not None and ts < self._no_person_since)
            ):
                self._handle_time_rollback(ts)
            self._last_eval_ts = ts
            self._last_arming_mode = mode
            self._last_quiet_hours = bool(is_quiet_hours)

            al_cfg = self.rules_cfg.get("auto_leave", {})
            wh_enabled = bool(wh_cfg.get("enabled", False))
            wh_absence_s = float(wh_cfg.get("absence_threshold_s", 180.0))
            only_turn_on_from_away = bool(wh_cfg.get("only_turn_on_from_away", True))
            person_confirm_s = float(al_cfg.get("person_confirm_s", 2.0))
            post_leave_guard_s = float(al_cfg.get("post_leave_guard_s", 20.0))
            ignore_pets = bool(al_cfg.get("ignore_pets", True))
            pause_in_night = bool(al_cfg.get("pause_in_night", True))

            in_post_leave_guard = (
                mode == "away"
                and self._away_entered_at is not None
                and (ts - self._away_entered_at) < post_leave_guard_s
            )

            # Person confirmation debounce with short dropout grace.
            if in_post_leave_guard:
                self._clear_person_candidate()
                person_confirmed_now = False
            elif persons:
                if self._person_candidate_since is not None and self._person_last_seen_ts is not None:
                    person_gap = ts - self._person_last_seen_ts
                    if person_gap > (_PERSON_FRAME_MAX_GAP_S + 1e-9) or (
                        self._person_missed_since is not None
                        and person_gap > (_PERSON_CONFIRM_GAP_GRACE_S + 1e-9)
                    ):
                        self._person_candidate_since = None
                self._person_missed_since = None
                if self._person_candidate_since is None:
                    self._person_candidate_since = ts
                self._person_last_seen_ts = ts
                person_confirmed_now = (
                    person_confirm_s <= 0.0
                    or (ts - self._person_candidate_since) >= person_confirm_s
                )
                self._person_confirmed = person_confirmed_now
            else:
                if self._person_missed_since is None:
                    self._person_missed_since = ts
                if (
                    self._person_last_seen_ts is None
                    or (ts - self._person_last_seen_ts) > (_PERSON_CONFIRM_GAP_GRACE_S + 1e-9)
                ):
                    self._clear_person_candidate()
                person_confirmed_now = False

            if mode == "away":
                self._away_pending = False
                self._pre_off_warned = False
                self._no_person_since = None
                if not persons and self._person_candidate_since is None:
                    self._away_welcome_dispatched = False
                if (
                    not in_post_leave_guard
                    and wh_enabled
                    and person_confirmed_now
                    and not self._away_welcome_dispatched
                ):
                    self.mark_triggered("welcome_home", ts)
                    self._welcome_rearmed = False
                    self._away_welcome_dispatched = True
                    triggers.append(
                        RuleTrigger(
                            rule_id="welcome_home",
                            title="客厅迎宾联动",
                            reason="离家后检测到家庭成员回到客厅",
                            severity="info",
                            require_vlm=bool(wh_cfg.get("require_vlm", False)),
                            vlm_prompt=str(wh_cfg.get("vlm_prompt", "")),
                            speech=str(wh_cfg.get("speech", "欢迎回家")),
                            scene_id=wh_cfg.get("scene_id") or None,
                            prompt_id="welcome_home",
                            meta={"from_away": True, "turn_on_light": True},
                        )
                    )
            elif mode == "night":
                if pause_in_night:
                    self._no_person_since = ts
                    self._away_pending = False
                    self._pre_off_warned = False
                else:
                    occupant_confirmed = (
                        person_confirmed_now if ignore_pets else (person_confirmed_now or bool(pets))
                    )
                    if occupant_confirmed:
                        self._no_person_since = None
                        self._pre_off_warned = False
                        self._away_pending = False
                        self._absent_since = None
                    else:
                        triggers.extend(
                            self._eval_absence_countdown(
                                ts,
                                wh_cfg,
                                al_cfg,
                                is_quiet_hours=bool(is_quiet_hours),
                                allow_away_pending=False,
                                person_pending=bool(persons),
                            )
                        )
            else:
                occupant_confirmed = (
                    person_confirmed_now if ignore_pets else (person_confirmed_now or bool(pets))
                )
                was_away_pending = self._away_pending
                elapsed_before = (
                    max(0.0, ts - self._no_person_since)
                    if self._no_person_since is not None
                    else 0.0
                )
                if person_confirmed_now and wh_enabled and (was_away_pending or elapsed_before >= wh_absence_s):
                    if only_turn_on_from_away:
                        if self._welcome_rearmed or self._cooldown_ready("welcome_home", ts):
                            self.mark_triggered("welcome_home", ts)
                            self._welcome_rearmed = False
                            triggers.append(
                                RuleTrigger(
                                    rule_id="welcome_home",
                                    title="客厅迎宾联动",
                                    reason="短时离场后检测到家庭成员回到客厅",
                                    severity="info",
                                    require_vlm=bool(wh_cfg.get("require_vlm", False)),
                                    vlm_prompt=str(wh_cfg.get("vlm_prompt", "")),
                                    speech=str(wh_cfg.get("speech", "欢迎回家")),
                                    scene_id=None,
                                    prompt_id="welcome_home",
                                    meta={"from_away": False, "turn_on_light": False},
                                )
                            )
                    elif self._cooldown_ready("welcome_home", ts):
                        self.mark_triggered("welcome_home", ts)
                        self._welcome_rearmed = False
                        triggers.append(
                            RuleTrigger(
                                rule_id="welcome_home",
                                title="客厅迎宾联动",
                                reason="短时离场后检测到家庭成员回到客厅",
                                severity="info",
                                require_vlm=bool(wh_cfg.get("require_vlm", False)),
                                vlm_prompt=str(wh_cfg.get("vlm_prompt", "")),
                                speech=str(wh_cfg.get("speech", "欢迎回家")),
                                scene_id=wh_cfg.get("scene_id") or None,
                                prompt_id="welcome_home",
                                meta={"from_away": False, "turn_on_light": True},
                            )
                        )

                if occupant_confirmed:
                    self._no_person_since = None
                    self._pre_off_warned = False
                    self._away_pending = False
                    self._absent_since = None
                else:
                    triggers.extend(
                        self._eval_absence_countdown(
                            ts,
                            wh_cfg,
                            al_cfg,
                            is_quiet_hours=bool(is_quiet_hours),
                            allow_away_pending=True,
                            person_pending=bool(persons),
                        )
                    )

        # 2. Pet on sofa: requires sustained dwell inside sofa ROI
        pet_cfg = self.rules_cfg.get("pet_on_sofa", {})
        sofa_roi = self.rois.get(str(pet_cfg.get("roi", "sofa")))
        pet_in_sofa = False
        if sofa_roi and pets:
            for p in pets:
                if rect_overlap_ratio(p.bbox, sofa_roi) >= 0.25 or center_in_roi(p.bbox, sofa_roi):
                    pet_in_sofa = True
                    break

        if pet_cfg.get("enabled", False) and pet_in_sofa:
            if self._pet_sofa_since is None:
                self._pet_sofa_since = ts
            elif (ts - self._pet_sofa_since) >= float(pet_cfg.get("dwell_s", 1.5)):
                if self._cooldown_ready("pet_on_sofa", ts):
                    self.mark_triggered("pet_on_sofa", ts)
                    # Re-arm welcome_home so a return to idle after a pet episode can fire again
                    # even if the previous welcome_home cooldown has not expired yet.
                    self._welcome_rearmed = True
                    triggers.append(
                        RuleTrigger(
                            rule_id="pet_on_sofa",
                            title="宠物上沙发提醒",
                            reason="检测到宠物停留在客厅沙发区域",
                            severity="warning",
                            require_vlm=bool(pet_cfg.get("require_vlm", True)),
                            vlm_prompt=str(pet_cfg.get("vlm_prompt", "")),
                            speech=str(pet_cfg.get("speech", "检测到宠物上沙发，请注意哦")),
                            prompt_id="pet_on_sofa",
                        )
                    )
                self._pet_sofa_since = None
        else:
            self._pet_sofa_since = None

        # 3. Fall guard: wide aspect ratio near bottom of frame sustained over dwell_s
        fall_cfg = self.rules_cfg.get("fall_guard", {})
        ar_thresh = float(fall_cfg.get("aspect_ratio_threshold", 1.35))
        min_bottom_y = float(fall_cfg.get("min_bottom_y", 0.65))
        fall_candidate = False
        if fall_cfg.get("enabled", False) and persons:
            for per in persons:
                x1, y1, x2, y2 = per.bbox
                w = max(1e-4, x2 - x1)
                h = max(1e-4, y2 - y1)
                if (w / h) >= ar_thresh and y2 >= min_bottom_y:
                    fall_candidate = True
                    break

        if fall_candidate:
            if self._fall_since is None:
                self._fall_since = ts
            elif (ts - self._fall_since) >= float(fall_cfg.get("dwell_s", 2.5)):
                if self._cooldown_ready("fall_guard", ts):
                    self.mark_triggered("fall_guard", ts)
                    triggers.append(
                        RuleTrigger(
                            rule_id="fall_guard",
                            title="疑似跌倒看护告警",
                            reason="检测到人员处于低矮横卧姿态",
                            severity="alert",
                            require_vlm=bool(fall_cfg.get("require_vlm", True)),
                            vlm_prompt=str(fall_cfg.get("vlm_prompt", "")),
                            speech=str(fall_cfg.get("speech", "检测到客厅可能有人员跌倒，请问您还好吗？")),
                            prompt_id="fall_guard",
                        )
                    )
                self._fall_since = None
        else:
            self._fall_since = None

        return triggers
