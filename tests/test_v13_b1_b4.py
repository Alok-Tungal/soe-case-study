import json
from pathlib import Path
import numpy as np

from soe_core.benchmarks.b1_leace_scrubber import (
    MultiLayerLeaceScrubber,
    evaluate_linear_probe_auroc,
    evaluate_post_leace_probe_auroc,
)
from soe_core.benchmarks.b4_transformerlens import verify_v12_angle_parity


def test_b1_streaming_leace_erases_linear_concept_to_chance():
    rng = np.random.default_rng(42)
    n, d = 240, 32
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    concept_dir = rng.normal(size=d)
    concept_dir /= np.linalg.norm(concept_dir)

    # Inject strong private/public signal along concept_dir
    X = rng.normal(scale=0.5, size=(n, d)) + np.outer(2.5 * (y - 0.5), concept_dir)
    auroc_before = evaluate_linear_probe_auroc(X, y)
    assert auroc_before > 0.95

    scrubber = MultiLayerLeaceScrubber(layers=[16, 24], x_dim=d, num_classes=2)
    for start in range(0, n, 32):
        scrubber.update(16, X[start : start + 32], y[start : start + 32])
        scrubber.update(24, X[start : start + 32], y[start : start + 32])
    scrubber.finalize()
    assert len(scrubber._fitters) == 0  # O(d^2) fitters discarded

    X_clean = scrubber.scrub_numpy(16, X)
    # 1. Exact first-order erasure on scrubbed representations (class means identical)
    mean_diff = np.linalg.norm(X_clean[y == 1].mean(axis=0) - X_clean[y == 0].mean(axis=0))
    assert mean_diff < 1e-6

    # 2. Leak-free held-out 5-fold linear probe AUROC drops to chance (0.50 +/- 0.05)
    auroc_after = evaluate_post_leace_probe_auroc(X, y)
    assert abs(auroc_after - 0.50) <= 0.05


def test_b4_v12_angle_parity_verifier(tmp_path: Path):
    ref = {
        "layers": {
            "layer_16": {"principal_angles_deg": {"PA_vs_EA": {"min_angle_deg": 43.44}}},
            "layer_24": {"principal_angles_deg": {"PA_vs_EA": {"min_angle_deg": 21.61}}},
        }
    }
    ref_file = tmp_path / "glass_box_audit.json"
    ref_file.write_text(json.dumps(ref), encoding="utf-8")

    within = {
        "layers": {
            "layer_16": {"principal_angles_deg": {"PA_vs_EA": {"min_angle_deg": 43.55}}},
            "layer_24": {"principal_angles_deg": {"PA_vs_EA": {"min_angle_deg": 21.50}}},
        }
    }
    res_ok = verify_v12_angle_parity(within, v12_ref_path=ref_file, tol_deg=0.25)
    assert res_ok["within_tolerance"] is True

    drifted = {
        "layers": {
            "layer_16": {"principal_angles_deg": {"PA_vs_EA": {"min_angle_deg": 44.10}}},
        }
    }
    res_bad = verify_v12_angle_parity(drifted, v12_ref_path=ref_file, tol_deg=0.25)
    assert res_bad["within_tolerance"] is False
