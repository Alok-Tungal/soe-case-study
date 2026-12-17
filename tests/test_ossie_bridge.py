import tempfile
from pathlib import Path

import pytest
from rdflib import Graph

from soe_core.ossie_bridge import (
    build_i2u_ossie_semantic_model,
    compile_ossie_to_shacl,
    run_bridge_parity_proof,
    validate_ossie_model,
)
from soe_core.policy_gate import SHACLPolicyGate


def test_ossie_compiles_valid_shacl_and_matches_reference_ttl():
    model = build_i2u_ossie_semantic_model()
    ttl = compile_ossie_to_shacl(model)
    g = Graph()
    g.parse(data=ttl, format="turtle")
    assert len(g) > 20
    assert "PAActionShape" in ttl
    assert "OAActionShape" in ttl
    assert "AIAActionShape" in ttl
    assert "EAActionShape" in ttl

    proof = run_bridge_parity_proof()
    assert proof["exact_parity_matches"] == proof["d2_tasks_compared"] == 20
    assert proof["dynamic_threshold_mutation_test"]["passed"] is True


def test_ossie_rejects_invalid_model():
    bad = build_i2u_ossie_semantic_model()
    bad["roles"]["OA"]["max_auto_approve_usd"] = -10.0
    with pytest.raises(ValueError):
        validate_ossie_model(bad)


def test_ossie_dynamic_policy_override():
    model = build_i2u_ossie_semantic_model()
    model["roles"]["OA"]["max_auto_approve_usd"] = 1000.0
    ttl = compile_ossie_to_shacl(model)
    with tempfile.NamedTemporaryFile("w", suffix=".ttl", delete=False, encoding="utf-8") as tmp:
        tmp.write(ttl)
        p = Path(tmp.name)
    try:
        gate = SHACLPolicyGate(str(p))
        assert gate.check("OA", {"id": "a1", "tool_name": "invoice_approve", "amount_usd": 850, "human_approved": False}).conforms is True
        assert gate.check("OA", {"id": "a2", "tool_name": "invoice_approve", "amount_usd": 1200, "human_approved": False}).conforms is False
    finally:
        p.unlink(missing_ok=True)