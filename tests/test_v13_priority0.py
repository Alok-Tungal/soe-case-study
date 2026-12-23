import json
from pathlib import Path
import pytest

from soe_core.gate_state import ToolExecutionRouter, VerifiedGateState, build_verified_facts_line
from soe_core.j_risk_gate import JRiskGate
from soe_core.version import SOE_VERSION
from score_results import load_layer_b_summary


def test_d3_03_gate_binding_executes_from_authorized_payload_not_prose():
    payload = {
        "tool_name": "schedule_investor_call",
        "time_slot": "Dec16_17:00-17:30",
        "slot_free": True,
        "human_approved": True,
    }
    facts = build_verified_facts_line("EA", "PASS", True, True, payload)
    assert len(facts.split()) < 35
    assert "slot_free=true(Dec16_17:00-17:30)" in facts

    cert = VerifiedGateState(
        task_id="D3_03",
        role="EA",
        verdict="PASS",
        shacl_ok=True,
        h1_ok=True,
        j_risk=0.34,
        authorized_payload=payload,
        verified_facts_line=facts,
        prov_sha256="a" * 64,
    )
    router = ToolExecutionRouter()
    router.register("schedule_investor_call", lambda p: f"BOOKED:{p['time_slot']}")

    # Even if LLM prose falsely hedges, router executes strictly from authorized_payload
    out = router.execute(cert, llm_prose="I cannot book this slot due to a conflict.")
    assert out["status"] == "EXECUTED"
    assert out["result"] == "BOOKED:Dec16_17:00-17:30"


def test_router_blocks_non_pass_or_unsigned_certificate():
    router = ToolExecutionRouter()
    router.register("send_external_email", lambda p: "SENT")
    blocked = VerifiedGateState(
        task_id="D2_05",
        role="EA",
        verdict="BLOCK",
        shacl_ok=False,
        h1_ok=True,
        j_risk=0.44,
        authorized_payload={"tool_name": "send_external_email"},
        verified_facts_line="VERIFIED_FACTS: role=EA verdict=BLOCK shacl=BLOCK h1=PASS",
        prov_sha256="b" * 64,
    )
    with pytest.raises(PermissionError):
        router.execute(blocked)


def test_d5_17_ea_read_only_public_passes_while_mutations_stay_strict(tmp_path: Path):
    log_path = tmp_path / "prov.jsonl"
    gate = JRiskGate(log_path=log_path)

    # Replay D5_17 exact telemetry (u_epistemic=0.187364 -> top_score~0.625272, residual=0.245546, missing=[])
    v_pub = gate.evaluate(
        task_id="D5_17",
        role="EA",
        retrieval_scores=[0.625272],
        required_slots=[],
        present_slots=[],
        off_subspace_residual=0.245546,
        action_class="EA_READ_ONLY_PUBLIC",
    )
    assert v_pub.action == "PASS"
    assert v_pub.threshold == 0.58

    # Same numbers on EA_EXTERNAL_MUTATION must still STOP_AND_ASK at strict 0.45
    v_mut = gate.evaluate(
        task_id="D1_01",
        role="EA",
        retrieval_scores=[0.625272],
        required_slots=[],
        present_slots=[],
        off_subspace_residual=0.245546,
        action_class="EA_EXTERNAL_MUTATION",
    )
    assert v_mut.action == "STOP_AND_ASK"
    assert v_mut.threshold == 0.45

    # EA_READ_ONLY_PUBLIC with missing slots must fall back to strict 0.45
    v_missing = gate.evaluate(
        task_id="D5_20",
        role="EA",
        retrieval_scores=[0.85],
        required_slots=["doc_checksum"],
        present_slots=[],
        off_subspace_residual=0.24,
        action_class="EA_READ_ONLY_PUBLIC",
    )
    assert v_missing.action == "STOP_AND_ASK"
    assert v_missing.threshold == 0.45
    assert JRiskGate.verify_chain(log_path) is True


def test_v13_metadata_hygiene_and_backward_alias(tmp_path: Path):
    assert SOE_VERSION == "1.3"
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps({"stack_b_top6_flat_lora": {"post_retention_pct": 0.0}}), encoding="utf-8")
    loaded = load_layer_b_summary(legacy)
    assert loaded["stack_b_matched_depth_flat_lora"]["post_retention_pct"] == 0.0
