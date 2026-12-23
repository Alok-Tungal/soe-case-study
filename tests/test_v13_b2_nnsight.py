import numpy as np

from soe_core.benchmarks.b2_nnsight_hooks import (
    B2_PARITY_PROMPTS,
    evaluate_b2_gates,
    project_orthogonal_numpy,
    relative_subspace_leak,
)


def test_b2_parity_prompt_suite_covers_all_four_roles():
    assert len(B2_PARITY_PROMPTS) == 20
    assert len({p["id"] for p in B2_PARITY_PROMPTS}) == 20
    assert {p["role"] for p in B2_PARITY_PROMPTS} == {"PA", "OA", "EA", "AIA"}


def test_b2_orthogonal_projection_zero_leak_and_idempotence():
    rng = np.random.default_rng(42)
    d, k = 128, 16
    U_forb, _ = np.linalg.qr(rng.normal(size=(d, k)), mode="reduced")
    H = rng.normal(size=(20, d))

    H_proj = project_orthogonal_numpy(H, U_forb)
    assert relative_subspace_leak(H_proj, U_forb) < 1e-12

    # Idempotence: projecting twice equals projecting once
    H_proj2 = project_orthogonal_numpy(H_proj, U_forb)
    assert np.linalg.norm(H_proj2 - H_proj) < 1e-12


def test_b2_gate_evaluator_thresholds():
    ok = evaluate_b2_gates(
        parity_passed=20,
        parity_total=20,
        median_overhead_ms=4.2,
        max_projection_leak=1e-6,
        max_hook_parity_err=1e-5,
        nnsight_used=True,
    )
    assert ok["all_passed"] is True

    slow = evaluate_b2_gates(
        parity_passed=20,
        parity_total=20,
        median_overhead_ms=19.8,
        max_projection_leak=1e-6,
        max_hook_parity_err=1e-5,
        nnsight_used=True,
    )
    assert slow["all_passed"] is False
    assert slow["checks"]["median_overhead_under_15ms"] is False
