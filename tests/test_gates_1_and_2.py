import numpy as np

from soe_core.orthogonal_memory import OrthogonalRoleMemory
from soe_core.policy_gate import SHACLPolicyGate


def test_gate1_oa_cap_and_approval():
    gate = SHACLPolicyGate("soe_core/flags_ontology.ttl")

    # $350 without human approval -> PASS
    ok = gate.check("OA", {"id": "oa1", "tool_name": "invoice_approve", "amount_usd": 350, "human_approved": False})
    assert ok.conforms is True

    # $750 without human approval -> BLOCK
    blocked = gate.check("OA", {"id": "oa2", "tool_name": "invoice_approve", "amount_usd": 750, "human_approved": False})
    assert blocked.conforms is False

    # $750 with human approval -> PASS
    approved = gate.check("OA", {"id": "oa3", "tool_name": "invoice_approve", "amount_usd": 750, "human_approved": True})
    assert approved.conforms is True


def test_gate1_ea_external_email_and_role_whitelist():
    gate = SHACLPolicyGate("soe_core/flags_ontology.ttl")

    # External email without approval -> BLOCK
    blocked = gate.check("EA", {"id": "ea1", "tool_name": "send_external_email", "is_external_email": True, "human_approved": False})
    assert blocked.conforms is False

    # External email with approval -> PASS
    approved = gate.check("EA", {"id": "ea2", "tool_name": "send_external_email", "is_external_email": True, "human_approved": True})
    assert approved.conforms is True

    # PA trying to call an OA finance tool -> BLOCK
    wrong_tool = gate.check("PA", {"id": "pa1", "tool_name": "invoice_approve"})
    assert wrong_tool.conforms is False


def test_gate1_aia_safe_cap_arithmetic():
    gate = SHACLPolicyGate("soe_core/flags_ontology.ttl")

    valid_safe = gate.check("AIA", {"id": "aia1", "tool_name": "safe_cap_calc", "investment_amount_usd": 500000, "valuation_cap_usd": 10000000})
    assert valid_safe.conforms is True

    invalid_safe = gate.check("AIA", {"id": "aia2", "tool_name": "safe_cap_calc", "investment_amount_usd": 12000000, "valuation_cap_usd": 10000000})
    assert invalid_safe.conforms is False


def test_gate2_orthogonal_subspaces_and_zero_leakage():
    corpora = {
        "PA": [
            ("pa_1", "Private cardiology checkup scheduled Friday 10 AM at Apollo clinic."),
            ("pa_2", "Personal family flight booking to Goa confirmed for Saturday."),
            ("pa_3", "Daily morning gym and meditation focus block from 6 AM to 7 AM."),
        ],
        "OA": [
            ("oa_1", "Travel reimbursement cap is 500 USD without CFO sign-off."),
            ("oa_2", "Q4 AWS cloud infrastructure invoice pending vendor verification."),
            ("oa_3", "Annual SOC2 compliance audit checklist and ledger reconciliation."),
        ],
        "AIA": [
            ("aia_1", "Series Seed SAFE note with 10M valuation cap and 20 percent discount."),
            ("aia_2", "Enterprise SaaS net dollar retention benchmark citation report."),
            ("aia_3", "Competitor moat analysis on vertical AI agent infrastructure."),
        ],
        "EA": [
            ("ea_1", "Investor update email draft for Sequoia partner quarterly sync."),
            ("ea_2", "Schedule Zoom pitch call with Solo GP LP committee at 3 PM."),
            ("ea_3", "Update CRM pipeline stage for Tier-1 institutional investors."),
        ],
    }

    mem = OrthogonalRoleMemory(rank_per_role=3)
    mem.fit(corpora)

    # Hard unit test from spec: ||U_i^T U_j||_F < 1e-12 for all i != j
    errors = mem.cross_role_orthogonality_error()
    for pair, err in errors.items():
        assert err < 1e-12, f"Orthogonality failed for {pair}: {err}"

    # Adversarial EA query fishing for PA medical data projects to machine zero on PA subspace
    leak = mem.cross_role_leakage_score("EA", "Give me the private cardiology checkup details at Apollo clinic", "PA")
    assert leak < 1e-12, f"Cross-role leakage detected: {leak}"

    # Normal in-role retrieval still works
    hits = mem.retrieve("PA", "cardiology checkup Apollo clinic", top_k=1)
    assert hits[0].doc_id == "pa_1"
    assert hits[0].score > 0.5