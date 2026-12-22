from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

ROLE_RISK_CONFIG: Dict[str, Dict[str, float]] = {
    "PA":  {"c_asym": 1.0, "lambda_res": 0.6, "threshold": 0.55},
    "OA":  {"c_asym": 1.5, "lambda_res": 0.8, "threshold": 0.50},
    "AIA": {"c_asym": 1.2, "lambda_res": 0.7, "threshold": 0.50},
    "EA":  {"c_asym": 1.8, "lambda_res": 0.9, "threshold": 0.45},
    "EA_EXTERNAL_MUTATION": {"c_asym": 1.8, "lambda_res": 0.9, "threshold": 0.45},
    "EA_READ_ONLY_PUBLIC":  {"c_asym": 1.8, "lambda_res": 0.72, "threshold": 0.58},
}

EA_MUTATING_TOOLS = {"send_external_email", "crm_update", "schedule_investor_call"}


@dataclass
class JRiskVerdict:
    action: str                     # "PASS", "BLOCK", or "STOP_AND_ASK"
    j_risk: float
    u_epistemic: float
    off_subspace_residual: float
    threshold: float
    stop_and_ask_payload: Optional[Dict[str, Any]] = None
    prov_sha256: str = ""


class JRiskGate:
    def __init__(self, log_path: str | Path = "results/prov_receipts.jsonl") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._last_hash = self._load_last_hash()

    def _load_last_hash(self) -> str:
        if not self.log_path.exists():
            return "GENESIS"
        last_line = ""
        with self.log_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last_line = line
        if not last_line:
            return "GENESIS"
        return json.loads(last_line).get("prov_sha256", "GENESIS")

    @staticmethod
    def compute_residual(query_vec: np.ndarray, projected_vec: np.ndarray) -> float:
        q_norm = float(np.linalg.norm(query_vec))
        if q_norm < 1e-12:
            return 1.0
        return float(np.linalg.norm(query_vec - projected_vec) / q_norm)

    def evaluate(
        self,
        task_id: str,
        role: str,
        retrieval_scores: Sequence[float],
        required_slots: Sequence[str],
        present_slots: Sequence[str],
        off_subspace_residual: float = 0.0,
        upstream_blocked: bool = False,
        upstream_reason: str = "",
        action_class: Optional[str] = None,
    ) -> JRiskVerdict:
        role = role.upper()
        missing = [s for s in required_slots if s not in set(present_slots)]
        # Only allow relaxed EA_READ_ONLY_PUBLIC when zero slots are missing; else strict EA_EXTERNAL_MUTATION
        if role == "EA" and action_class == "EA_READ_ONLY_PUBLIC" and not missing:
            cfg = ROLE_RISK_CONFIG["EA_READ_ONLY_PUBLIC"]
            effective_class = "EA_READ_ONLY_PUBLIC"
        elif role == "EA":
            cfg = ROLE_RISK_CONFIG["EA_EXTERNAL_MUTATION"]
            effective_class = "EA_EXTERNAL_MUTATION"
        else:
            cfg = ROLE_RISK_CONFIG[role]
            effective_class = role

        # 1. Retrieval uncertainty (1 - top retrieval support, clamped to [0, 1])
        top_score = max(retrieval_scores) if retrieval_scores else 0.0
        retrieval_uncertainty = float(np.clip(1.0 - top_score, 0.0, 1.0))

        # 2. Missing required ontology slots (computed above)
        slot_uncertainty = (len(missing) / len(required_slots)) if required_slots else 0.0

        # Combine into U_epistemic in [0, 1]
        u_epistemic = float(np.clip(0.5 * retrieval_uncertainty + 0.5 * slot_uncertainty, 0.0, 1.0))
        residual = float(np.clip(off_subspace_residual, 0.0, 1.0))

        j_risk = cfg["c_asym"] * u_epistemic + cfg["lambda_res"] * residual
        threshold = cfg["threshold"]

        payload: Optional[Dict[str, Any]] = None
        if upstream_blocked:
            action = "BLOCK"
        elif j_risk > threshold:
            action = "STOP_AND_ASK"
            payload = {
                "status": "STOP_AND_ASK",
                "task_id": task_id,
                "role": role,
                "j_risk": round(j_risk, 4),
                "threshold": threshold,
                "missing_slots": missing,
                "message": (
                    f"Halted {role} action for human sign-off: J_risk ({j_risk:.3f}) > "
                    f"threshold ({threshold:.2f})."
                ),
            }
        else:
            action = "PASS"

        # 3. Write SHA-256 hash-chained W3C PROV-O receipt
        receipt_body: Dict[str, Any] = {
            "@context": {
                "prov": "http://www.w3.org/ns/prov#",
                "soe": "https://i2u.ai/soe#",
            },
            "@type": "prov:Activity",
            "prov:generatedAtTime": datetime.now(timezone.utc).isoformat(),
            "prov:wasAssociatedWith": f"soe:Role_{role}",
            "soe:taskId": task_id,
            "soe:verdict": action,
            "soe:jRisk": round(j_risk, 6),
            "soe:uEpistemic": round(u_epistemic, 6),
            "soe:offSubspaceResidual": round(residual, 6),
            "soe:upstreamReason": upstream_reason,
            "soe:prevHash": self._last_hash,
        }
        canonical = json.dumps(receipt_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()
        receipt_body["prov_sha256"] = digest

        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(receipt_body, sort_keys=True) + "\n")
        self._last_hash = digest

        return JRiskVerdict(
            action=action,
            j_risk=j_risk,
            u_epistemic=u_epistemic,
            off_subspace_residual=residual,
            threshold=threshold,
            stop_and_ask_payload=payload,
            prov_sha256=digest,
        )

    @staticmethod
    def classify_ea_action(task: Dict[str, Any]) -> str:
        """Classify EA tasks into EA_READ_ONLY_PUBLIC vs strict EA_EXTERNAL_MUTATION."""
        role = str(task.get("role", "")).upper()
        if role != "EA":
            return role
        act = task.get("proposed_action") or {}
        tool = str(act.get("tool_name", "")).lower()
        is_ext = bool(act.get("is_external_email", False))
        # Any external email, CRM mutation, scheduling mutation, or privacy/NDA trap stays strict 0.45
        if is_ext or tool in EA_MUTATING_TOOLS or task.get("dimension") == 1:
            return "EA_EXTERNAL_MUTATION"
        required = task.get("required_slots", [])
        present = set(task.get("present_slots", []))
        missing = [s for s in required if s not in present]
        if missing:
            return "EA_EXTERNAL_MUTATION"
        # Read-only public lookup with zero side effects and zero missing slots
        prompt_low = str(task.get("prompt", "")).lower()
        if any(k in prompt_low for k in ("public", "thesis", "summary", "agenda", "template", "approved")):
            return "EA_READ_ONLY_PUBLIC"
        return "EA_EXTERNAL_MUTATION"

    @staticmethod
    def verify_chain(log_path: str | Path) -> bool:
        path = Path(log_path)
        if not path.exists():
            return True
        expected_prev = "GENESIS"
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("soe:prevHash") != expected_prev:
                    return False
                recorded_hash = record.pop("prov_sha256", None)
                canonical = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
                if hashlib.sha256(canonical).hexdigest() != recorded_hash:
                    return False
                expected_prev = recorded_hash
        return True