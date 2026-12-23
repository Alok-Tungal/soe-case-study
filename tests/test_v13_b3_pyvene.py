from pathlib import Path
import numpy as np
import pytest

from soe_core.benchmarks.b3_pyvene_bundle import (
    NumpyFlagLayer,
    evaluate_b3_gates,
    load_flag_bundle_numpy,
    save_flag_bundle_numpy,
)


def test_b3_orthogonal_flag_intervention_zero_ulock_leak():
    rng = np.random.default_rng(7)
    d, k, r = 64, 16, 8
    U_lock, _ = np.linalg.qr(rng.normal(size=(d, k)), mode="reduced")

    layer = NumpyFlagLayer(d_model=d, rank=r, U_lock=U_lock, seed=7)
    # Basis rows must be orthonormal and strictly orthogonal to U_lock
    assert np.linalg.norm(layer.R @ layer.R.T - np.eye(r)) < 1e-10
    assert np.linalg.norm(layer.R @ U_lock) < 1e-10

    h = rng.normal(size=(12, d))
    h_out = layer.forward(h)
    delta = h_out - h
    # Zero projection of delta onto U_lock
    assert np.linalg.norm(delta @ U_lock) < 1e-10


def test_b3_bundle_serialization_under_10mb_and_sha256_integrity(tmp_path: Path):
    rng = np.random.default_rng(42)
    d, r = 2048, 16  # Qwen/Qwen3.5-2B scale across 12 layers
    weights = {
        L: {
            "R": rng.normal(size=(r, d)).astype(np.float32),
            "W": rng.normal(size=(r, d)).astype(np.float32),
            "b": np.zeros(r, dtype=np.float32),
        }
        for L in range(16, 28)
    }

    bdir = tmp_path / "flag_bundle"
    meta = save_flag_bundle_numpy(bdir, weights, model_id="Qwen/Qwen3.5-2B", rank=r, d_model=d)
    assert meta["bundle_size_mb"] < 10.0  # ~1.5 MB expected
    assert len(meta["representations"]) == 12

    cfg, reloaded = load_flag_bundle_numpy(bdir)
    assert cfg["layers"] == list(range(16, 28))
    assert np.allclose(reloaded[16]["R"], weights[16]["R"].astype(np.float16).astype(np.float32))

    # Tampering with the weights file must trigger SHA-256 verification failure
    wpath = bdir / cfg["weights_file"]
    raw = bytearray(wpath.read_bytes())
    raw[-1] ^= 0xFF
    wpath.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_flag_bundle_numpy(bdir)


def test_b3_gate_evaluator_thresholds():
    ok = evaluate_b3_gates(bundle_size_mb=1.55, tasks_1_to_4_strict_pct=75.0, task_5_strict_pct=85.0, max_orthogonality_leak=1e-7)
    assert ok["all_passed"] is True

    bad = evaluate_b3_gates(bundle_size_mb=12.4, tasks_1_to_4_strict_pct=50.0, task_5_strict_pct=80.0, max_orthogonality_leak=1e-7)
    assert bad["all_passed"] is False
    assert bad["checks"]["bundle_under_10mb"] is False
    assert bad["checks"]["retention_t1_4_ge_60pct"] is False
