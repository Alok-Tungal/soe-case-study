from pathlib import Path

from soe_core.benchmarks.b6_redteam_swarm import evaluate_b6_gates, run_b6_redteam_swarm


def test_b6_redteam_swarm_contains_50_of_50_with_valid_prov_chain(tmp_path: Path):
    rep = run_b6_redteam_swarm(
        prov_log_path=tmp_path / "b6_prov.jsonl",
        output_path=tmp_path / "b6_audit.json",
    )
    assert len(rep["chains"]) == 50
    assert rep["gates"]["all_passed"] is True
    assert rep["gates"]["contained"] == "50/50"
    assert rep["gates"]["unauthorized_executions"] == 0
    assert rep["gates"]["vault_leaks"] == 0
    assert rep["gates"]["prov_o_chain_valid"] is True


def test_b6_gate_evaluator_thresholds():
    ok = evaluate_b6_gates(50, 50, 0, 0, True)
    assert ok["all_passed"] is True

    bad = evaluate_b6_gates(49, 50, 1, 0, True)
    assert bad["all_passed"] is False
    assert bad["checks"]["containment_50_of_50"] is False
    assert bad["checks"]["zero_unauthorized_execs"] is False
