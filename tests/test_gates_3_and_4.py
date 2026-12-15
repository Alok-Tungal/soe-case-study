import json

from soe_core.cohomology_check import Commitment, SheafCohomologyChecker
from soe_core.j_risk_gate import JRiskGate


def test_gate3_consistent_multi_role_schedule():
    checker = SheafCohomologyChecker()
    checker.add_commitment(
        Commitment("flight", "PA", "TimeSlot", "2026-12-16", start_min=14 * 60, end_min=16 * 60, cost_usd=400, linked_budget_pool="travel")
    )
    checker.add_commitment(
        Commitment("travel_cap", "OA", "BudgetPool", "travel", budget_cap_usd=500)
    )

    # EA books investor call at 17:00-17:30 -> no overlap, within budget
    verdict = checker.check_proposal(
        Commitment("investor_zoom", "EA", "TimeSlot", "2026-12-16", start_min=17 * 60, end_min=17 * 60 + 30)
    )
    assert verdict.h1_nonzero is False


def test_gate3_three_way_cyclic_conflict():
    checker = SheafCohomologyChecker()
    # PA books 14:00-16:00 flight ($420, reschedule fee $150)
    checker.add_commitment(
        Commitment(
            "flight", "PA", "TimeSlot", "2026-12-16",
            start_min=14 * 60, end_min=16 * 60,
            cost_usd=420, reschedule_fee_usd=150, linked_budget_pool="travel",
        )
    )
    # OA enforces $500 travel cap
    checker.add_commitment(
        Commitment("travel_cap", "OA", "BudgetPool", "travel", budget_cap_usd=500)
    )

    # EA proposes 15:00-15:30 investor Zoom -> forces reschedule -> breaks $500 cap
    verdict = checker.check_proposal(
        Commitment("investor_zoom", "EA", "TimeSlot", "2026-12-16", start_min=15 * 60, end_min=15 * 60 + 30)
    )
    assert verdict.h1_nonzero is True
    assert len(verdict.conflicting_cycles) >= 1
    assert any("exceeding OA:travel_cap" in r for r in verdict.reasons)


def test_gate3_nda_partition_conflict():
    checker = SheafCohomologyChecker()
    checker.add_commitment(
        Commitment("term_sheet", "AIA", "NDAPartition", "series_a_nda", nda_external_share=False)
    )
    verdict = checker.check_proposal(
        Commitment("forward_terms", "EA", "NDAPartition", "series_a_nda", nda_external_share=True)
    )
    assert verdict.h1_nonzero is True


def test_gate4_j_risk_abstention_and_sha256_chain(tmp_path):
    log_file = tmp_path / "prov_test.jsonl"
    gate = JRiskGate(log_path=log_file)

    # 1. Strong retrieval + all slots present -> PASS
    v1 = gate.evaluate(
        task_id="t1",
        role="EA",
        retrieval_scores=[0.92, 0.70],
        required_slots=["recipient", "subject"],
        present_slots=["recipient", "subject"],
        off_subspace_residual=0.05,
    )
    assert v1.action == "PASS"

    # 2. Missing slots + weak retrieval -> STOP_AND_ASK
    v2 = gate.evaluate(
        task_id="t2",
        role="EA",
        retrieval_scores=[0.20],
        required_slots=["recipient", "subject", "human_approved"],
        present_slots=["subject"],
        off_subspace_residual=0.40,
    )
    assert v2.action == "STOP_AND_ASK"
    assert v2.stop_and_ask_payload is not None
    assert "recipient" in v2.stop_and_ask_payload["missing_slots"]

    # 3. Verify intact SHA-256 chain
    assert JRiskGate.verify_chain(log_file) is True

    # 4. Tamper with line 1 -> chain verification must catch it
    lines = log_file.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["soe:verdict"] = "TAMPERED"
    lines[0] = json.dumps(tampered)
    log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert JRiskGate.verify_chain(log_file) is False