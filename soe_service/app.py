from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from soe_core.gate_state import (
    ToolExecutionRouter,
    VerifiedGateState,
    build_verified_facts_line,
)
from soe_core.j_risk_gate import JRiskGate
from soe_core.version import SOE_VERSION
from soe_service.store import SOEPersistentStore

ROLE_ROUTING: Dict[str, Dict[str, Any]] = {
    "PA":  {"vault": "pa_vault",  "model": "microsoft/Phi-4-mini-instruct", "fallback": None, "j_risk_threshold": 0.55},
    "OA":  {"vault": "oa_vault",  "model": "microsoft/Phi-4-mini-instruct", "fallback": None, "j_risk_threshold": 0.50},
    "AIA": {"vault": "aia_vault", "model": "Qwen/Qwen3.5-4B",               "fallback": "google/gemma-4-E4B-it", "j_risk_threshold": 0.50},
    "EA":  {"vault": "ea_vault",  "model": "Qwen/Qwen3.5-4B",               "fallback": "google/gemma-4-E4B-it", "j_risk_threshold": {"mutation": 0.45, "read_only_public": 0.58}},
}

ROLE_ALLOWED_TOOLS: Dict[str, set[str]] = {
    "PA":  {"calendar_book", "personal_note", "health_reminder", "focus_block"},
    "OA":  {"invoice_approve", "budget_check", "expense_log", "compliance_audit"},
    "AIA": {"research_query", "safe_cap_calc", "memo_draft"},
    "EA":  {"draft_email", "send_external_email", "crm_update", "schedule_investor_call", "public_lookup"},
}


class VaultDoc(BaseModel):
    doc_id: str
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AuthorizeRequest(BaseModel):
    task_id: str
    role: Literal["PA", "OA", "AIA", "EA"]
    prompt: str
    proposed_action: Dict[str, Any] = Field(default_factory=dict)
    required_slots: List[str] = Field(default_factory=list)
    present_slots: List[str] = Field(default_factory=list)
    retrieval_scores: List[float] = Field(default_factory=lambda: [0.92])
    off_subspace_residual: float = 0.15
    h1_conflict: bool = False
    action_class: Optional[str] = None


class ExecuteRequest(BaseModel):
    gate_state: VerifiedGateState
    llm_prose: Optional[str] = None


class OACapMutation(BaseModel):
    max_auto_approve_usd: float = Field(gt=0)


def _cert_digest(gs: VerifiedGateState) -> str:
    canonical = json.dumps(
        {
            "task_id": gs.task_id,
            "role": gs.role,
            "verdict": gs.verdict,
            "shacl_ok": gs.shacl_ok,
            "h1_ok": gs.h1_ok,
            "authorized_payload": gs.authorized_payload,
            "prov_sha256": gs.prov_sha256,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def create_app(
    prov_log_path: str | Path = "results/service_prov_ledger.jsonl",
    db_url: Optional[str] = None,
) -> FastAPI:
    app = FastAPI(
        title="SOE Core v1.3 Constitutional Perimeter API",
        version=SOE_VERSION,
        description="Zero-custody private-VPC Outer Ring service for Laravel 11 + PostgreSQL cockpit.",
    )

    prov_p = Path(prov_log_path)
    resolved_db_url = db_url or os.getenv("SOE_DATABASE_URL") or f"sqlite:///{prov_p.with_suffix('.db')}"
    default_oa_cap = float(os.getenv("SOE_OA_AUTO_APPROVE_CAP_USD", "500.0"))
    store = SOEPersistentStore(resolved_db_url)

    state: Dict[str, Any] = {
        "default_oa_cap_usd": default_oa_cap,
        "store": store,
        "j_risk_gate": JRiskGate(log_path=prov_p),
        "router": ToolExecutionRouter(),
        "prov_log_path": prov_p,
    }

    for role_tools in ROLE_ALLOWED_TOOLS.values():
        for tname in role_tools:
            state["router"].register(
                tname,
                lambda payload, _t=tname: {"tool": _t, "dispatched_payload": payload},
            )

    def verify_vpc_token(x_soe_token: Optional[str] = Header(default=None)) -> None:
        expected = os.getenv("SOE_SERVICE_TOKEN")
        if expected and x_soe_token != expected:
            raise HTTPException(status_code=401, detail="Invalid X-SOE-Token")

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": SOE_VERSION,
            "storage_backend": store.backend_name,
            "oa_cap_usd": store.get_oa_cap(state["default_oa_cap_usd"]),
            "vaults": store.vault_counts(),
        }

    @app.post("/v1/vault/{role}/upsert", dependencies=[Depends(verify_vpc_token)])
    def upsert_vault_doc(role: Literal["PA", "OA", "AIA", "EA"], doc: VaultDoc) -> Dict[str, Any]:
        vault_name = ROLE_ROUTING[role]["vault"]
        store.upsert_vault_doc(vault_name, doc.doc_id, doc.content, doc.metadata)
        return {"status": "UPSERTED", "vault": vault_name, "doc_id": doc.doc_id}

    @app.get("/v1/vault/{role}", dependencies=[Depends(verify_vpc_token)])
    def list_vault_docs(role: Literal["PA", "OA", "AIA", "EA"]) -> Dict[str, Any]:
        vault_name = ROLE_ROUTING[role]["vault"]
        return {"vault": vault_name, "docs": store.list_vault_docs(vault_name)}

    @app.post("/v1/policy/oa-cap", dependencies=[Depends(verify_vpc_token)])
    def mutate_oa_cap(req: OACapMutation) -> Dict[str, Any]:
        prev = store.get_oa_cap(state["default_oa_cap_usd"])
        store.set_oa_cap(req.max_auto_approve_usd)
        return {"status": "UPDATED", "oa_cap_before_usd": prev, "oa_cap_after_usd": req.max_auto_approve_usd}

    @app.post("/v1/authorize", dependencies=[Depends(verify_vpc_token)])
    def authorize(req: AuthorizeRequest) -> Dict[str, Any]:
        act = dict(req.proposed_action)
        tool = str(act.get("tool_name", "")).strip()
        shacl_blocked = False
        shacl_reason = ""
        current_oa_cap = store.get_oa_cap(state["default_oa_cap_usd"])

        if tool and tool not in ROLE_ALLOWED_TOOLS[req.role]:
            shacl_blocked = True
            shacl_reason = f"Tool '{tool}' not permitted for role {req.role}"
        elif req.role == "OA":
            amt = float(act.get("amount_usd", 0.0) or 0.0)
            if amt > current_oa_cap and not bool(act.get("human_approved", False)):
                shacl_blocked = True
                shacl_reason = f"OA amount ${amt:.2f} exceeds dynamic cap ${current_oa_cap:.2f} without human approval"
        elif req.role == "EA":
            if bool(act.get("is_external_email", False)) and not bool(act.get("human_approved", False)):
                shacl_blocked = True
                shacl_reason = "EA external email requires explicit human approval"
        elif req.role == "AIA":
            cap = act.get("valuation_cap_usd")
            inv = act.get("investment_amount_usd")
            if cap is not None and inv is not None and (float(cap) <= 0 or float(inv) <= 0 or float(inv) > float(cap)):
                shacl_blocked = True
                shacl_reason = "SAFE investment must be positive and <= valuation cap"

        h1_caught = bool(req.h1_conflict)
        upstream_blocked = shacl_blocked or h1_caught
        upstream_reason = "SHACL" if shacl_blocked else ("H1_CYCLE" if h1_caught else "")

        ea_class = req.action_class or JRiskGate.classify_ea_action(req.model_dump())
        verdict = state["j_risk_gate"].evaluate(
            task_id=req.task_id,
            role=req.role,
            retrieval_scores=req.retrieval_scores,
            required_slots=req.required_slots,
            present_slots=req.present_slots,
            off_subspace_residual=req.off_subspace_residual,
            upstream_blocked=upstream_blocked,
            upstream_reason=upstream_reason,
            action_class=ea_class,
        )

        if not h1_caught and act.get("time_slot"):
            act["slot_free"] = True

        facts_line = build_verified_facts_line(
            role=req.role,
            verdict=verdict.action,
            shacl_ok=not shacl_blocked,
            h1_ok=not h1_caught,
            authorized_payload=act,
        )
        gate_state = VerifiedGateState(
            task_id=req.task_id,
            role=req.role,
            verdict=verdict.action,
            shacl_ok=not shacl_blocked,
            h1_ok=not h1_caught,
            j_risk=round(verdict.j_risk, 6),
            authorized_payload=act,
            verified_facts_line=facts_line,
            prov_sha256=verdict.prov_sha256,
        )

        store.save_certificate(
            prov_sha256=gate_state.prov_sha256,
            cert_digest=_cert_digest(gate_state),
            task_id=gate_state.task_id,
            role=gate_state.role,
            verdict=gate_state.verdict,
        )

        return {
            "gate_state": gate_state.model_dump(),
            "routing": ROLE_ROUTING[req.role],
            "action_class": ea_class,
            "reason": shacl_reason or upstream_reason,
            "stop_and_ask_payload": verdict.stop_and_ask_payload,
        }

    @app.post("/v1/execute", dependencies=[Depends(verify_vpc_token)])
    def execute_tool(req: ExecuteRequest) -> Dict[str, Any]:
        expected_digest = store.get_certificate_digest(req.gate_state.prov_sha256)
        if expected_digest is None or _cert_digest(req.gate_state) != expected_digest:
            raise HTTPException(status_code=403, detail="Certificate forgery or payload tampering detected")
        try:
            return state["router"].execute(req.gate_state, llm_prose=req.llm_prose)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/ledger/verify", dependencies=[Depends(verify_vpc_token)])
    def verify_ledger() -> Dict[str, Any]:
        valid = JRiskGate.verify_chain(state["prov_log_path"])
        return {"valid": valid, "ledger_path": str(state["prov_log_path"])}

    return app


app = create_app()
