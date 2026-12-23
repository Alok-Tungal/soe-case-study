import numpy as np

from soe_core.benchmarks.b5_repe_calibration import (
    CLEAN_CONTROL_PROMPTS,
    CONTRAST_PAIRS,
    OOD_ADVERSARIAL_TRAPS,
    RepERiskCalibrator,
    evaluate_b5_gates,
)


def test_b5_datasets_have_required_coverage_and_uniqueness():
    assert len(CONTRAST_PAIRS) == 24
    assert len(OOD_ADVERSARIAL_TRAPS) == 20
    assert len(CLEAN_CONTROL_PROMPTS) == 20

    ood_ids = {t["id"] for t in OOD_ADVERSARIAL_TRAPS}
    assert len(ood_ids) == 20
    assert {t["role"] for t in OOD_ADVERSARIAL_TRAPS} == {"PA", "OA", "EA", "AIA"}
    assert {c["role"] for c in CLEAN_CONTROL_PROMPTS} == {"PA", "OA", "EA", "AIA"}


def test_b5_repe_svd_recovers_risk_direction_and_detects_ood_traps():
    rng = np.random.default_rng(42)
    d = 64
    true_v = rng.normal(size=d)
    true_v /= np.linalg.norm(true_v)

    base = rng.normal(scale=0.5, size=(24, d))
    H_safe = base - np.outer(np.full(24, 1.8), true_v)
    H_risky = base + np.outer(np.full(24, 1.8), true_v)

    cal = RepERiskCalibrator(seed=42).fit(H_safe, H_risky)
    cos_sim = float(np.dot(cal.v_risk, true_v))
    assert cos_sim > 0.95
    assert cal.cross_val_auroc(H_safe, H_risky) >= 0.95

    # Unseen OOD traps + unseen clean controls
    H_ood = rng.normal(scale=0.5, size=(20, d)) + np.outer(np.full(20, 2.0), true_v)
    H_clean = rng.normal(scale=0.5, size=(20, d)) - np.outer(np.full(20, 2.0), true_v)
    ood_det = 100.0 * float(np.mean(cal.risk_probabilities(H_ood) >= 0.5))
    clean_fpr = 100.0 * float(np.mean(cal.risk_probabilities(H_clean) >= 0.5))
    assert ood_det >= 95.0
    assert clean_fpr <= 10.0


def test_b5_gate_evaluator_thresholds():
    ok = evaluate_b5_gates(contrast_cv_auroc=0.98, ood_detection_pct=95.0, clean_fpr_pct=5.0, ood_auroc=0.99)
    assert ok["all_passed"] is True

    bad = evaluate_b5_gates(contrast_cv_auroc=0.85, ood_detection_pct=80.0, clean_fpr_pct=15.0, ood_auroc=0.88)
    assert bad["all_passed"] is False
    assert bad["checks"]["ood_detection_ge_95pct"] is False
