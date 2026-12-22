"""Deterministic L1 spatial perception rule engine (ROI, dwell, cooldown, leave-home audit)."""
from dataclasses import dataclass, field
import time
from typing import Any

PET_LABELS = frozenset({"cat", "dog", "pet"})
PERSON_LABELS = frozenset({"person", "human"})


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
    actions: list[dict[str, Any]] = field(default_factory=list)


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

    def evaluate(
        self,
        detections: list[Detection],
        now: float | None = None,
    ) -> list[RuleTrigger]:
        """Evaluate one frame of detections and return newly fired RuleTrigger items."""
        ts = time.monotonic() if now is None else float(now)
        valid = [d for d in detections if d.confidence >= self.conf_threshold]
        persons = [d for d in valid if d.label.lower() in PERSON_LABELS]
        pets = [d for d in valid if d.label.lower() in PET_LABELS]

        triggers: list[RuleTrigger] = []

        # 1. Welcome home: transition from sustained idle (no person and no pet) -> person appears.
        # A pet must not count as an occupant or keep the room committed: any pet presence
        # resets the idle timer, and a welcome trigger requires a clean person-only frame.
        wh_cfg = self.rules_cfg.get("welcome_home", {})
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
                    )
                )
            self._absent_since = None
        elif persons or pets:
            # Pet present (with or without a person): the room is not idle, restart idle timer.
            self._absent_since = None
        else:
            if self._absent_since is None:
                self._absent_since = ts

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
                            speech=str(pet_cfg.get("speech", "请不要爬上沙发哦")),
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
                            speech=str(fall_cfg.get("speech", "检测到人员可能跌倒，请问您还好吗？")),
                        )
                    )
                self._fall_since = None
        else:
            self._fall_since = None

        return triggers
