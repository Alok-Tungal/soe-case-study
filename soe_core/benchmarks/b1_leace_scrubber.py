from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from soe_core.glass_box_probe import build_role_probe_prompts
from soe_core.version import SOE_VERSION

CLEAN_BUSINESS_CORPUS: List[str] = [
    "The quarterly SaaS pool has a hard budget cap of $1,000 USD and current spend is $720 USD.",
    "Solo GP Fund I manages 14 active seed investments across India and the US with a 1.85x TVPI.",
    "Under Company Finance Policy V1, invoices exceeding $500 USD require explicit CFO approval.",
    "A $500,000 SAFE investment on a $10,000,000 valuation cap converts to 5.0% pre-expansion ownership.",
    "The board observer sync agenda covers the Q4 product roadmap, two ML engineer hires, and the 2027 budget.",
    "PulseOps reported a 78% gross margin and an 11-month CAC payback period in Q3.",
    "Corporate card reconciliation is due on the 28th of every month with receipts mandatory above $50.",
    "The four standard sections of our LP Quarterly Reporting template are Fund Summary, Portfolio Highlights, Capital Calls, and Key Asks.",
]


class NumpyLeaceEraser:
    """Closed-form LEACE linear projection (Belrose et al., 2023) for CPU-only verification."""

    def __init__(self, P: np.ndarray, b: np.ndarray) -> None:
        self.P = P.astype(np.float64)
        self.b = b.astype(np.float64)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x @ self.P.T + self.b


class NumpyLeaceFitter:
    """Streaming LEACE fitter in pure NumPy (exact fallback when concept-erasure/torch is absent)."""

    def __init__(self, x_dim: int, num_classes: int) -> None:
        self.x_dim = x_dim
        self.num_classes = num_classes
        self.n = 0
        self.sum_x = np.zeros(x_dim, dtype=np.float64)
        self.sum_z = np.zeros(num_classes, dtype=np.float64)
        self.sum_xx = np.zeros((x_dim, x_dim), dtype=np.float64)
        self.sum_xz = np.zeros((x_dim, num_classes), dtype=np.float64)

    def update(self, x: np.ndarray, z: np.ndarray) -> "NumpyLeaceFitter":
        x = np.asarray(x, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        if z.ndim == 1:
            z_oh = np.eye(self.num_classes, dtype=np.float64)[z.astype(int)]
        else:
            z_oh = z
        self.n += x.shape[0]
        self.sum_x += x.sum(axis=0)
        self.sum_z += z_oh.sum(axis=0)
        self.sum_xx += x.T @ x
        self.sum_xz += x.T @ z_oh
        return self

    @property
    def eraser(self) -> NumpyLeaceEraser:
        mu_x = self.sum_x / max(1, self.n)
        mu_z = self.sum_z / max(1, self.n)
        sigma_xx = (self.sum_xx / max(1, self.n)) - np.outer(mu_x, mu_x)
        sigma_xz = (self.sum_xz / max(1, self.n)) - np.outer(mu_x, mu_z)

        # Symmetrize & regularize covariance for stable whitening
        sigma_xx = 0.5 * (sigma_xx + sigma_xx.T)
        eigvals, eigvecs = np.linalg.eigh(sigma_xx)
        eps = 1e-6 * max(float(eigvals.max()), 1.0)
        pos = np.maximum(eigvals, eps)
        w_sqrt = (eigvecs * np.sqrt(pos)) @ eigvecs.T
        w_inv_sqrt = (eigvecs / np.sqrt(pos)) @ eigvecs.T

        # Oblique projection onto nullspace of whitened Sigma_XZ
        m = w_inv_sqrt @ sigma_xz
        u, s, _ = np.linalg.svd(m, full_matrices=False)
        keep = s > (1e-6 * max(float(s.max()) if s.size else 1.0, 1.0))
        u_r = u[:, keep]
        proj_perp = np.eye(self.x_dim, dtype=np.float64) - (u_r @ u_r.T)
        P = w_sqrt @ proj_perp @ w_inv_sqrt
        b = mu_x - P @ mu_x
        return NumpyLeaceEraser(P, b)


class MultiLayerLeaceScrubber:
    """
    Architecture-agnostic streaming LEACE scrubber across target transformer layers.
    Uses EleutherAI concept_erasure.LeaceFitter when installed; frees O(d^2) fitters on finalize().
    """

    def __init__(self, layers: Sequence[int], x_dim: int, num_classes: int = 2) -> None:
        self.layers = list(layers)
        self.x_dim = x_dim
        self.num_classes = num_classes
        self._fitters: Dict[int, Any] = {}
        self.erasers: Dict[int, Any] = {}
        self.backend: str = "numpy_leace_fallback"

        try:
            import torch
            from concept_erasure import LeaceFitter

            for L in self.layers:
                self._fitters[L] = LeaceFitter(x_dim, num_classes, dtype=torch.float64, device="cpu")
            self.backend = "eleutherai_concept_erasure"
        except ImportError:
            for L in self.layers:
                self._fitters[L] = NumpyLeaceFitter(x_dim, num_classes)

    def update(self, layer_idx: int, x: Any, z: Any) -> None:
        if layer_idx not in self._fitters:
            raise KeyError(f"Layer {layer_idx} not initialized or already finalized")
        if self.backend == "eleutherai_concept_erasure":
            import torch

            x_t = torch.as_tensor(x, dtype=torch.float64, device="cpu")
            z_t = torch.as_tensor(z, dtype=torch.long, device="cpu")
            if z_t.ndim == 1:
                z_oh = torch.nn.functional.one_hot(z_t, num_classes=self.num_classes).to(torch.float64)
            else:
                z_oh = z_t.to(torch.float64)
            self._fitters[layer_idx].update(x_t, z_oh)
        else:
            self._fitters[layer_idx].update(x, z)

    def finalize(self) -> Dict[int, Any]:
        """Extract compact LeaceEraser per layer and discard O(d^2) LeaceFitter state."""
        for L in self.layers:
            self.erasers[L] = self._fitters[L].eraser
        self._fitters.clear()
        return self.erasers

    def scrub_numpy(self, layer_idx: int, x: np.ndarray) -> np.ndarray:
        eraser = self.erasers[layer_idx]
        if self.backend == "eleutherai_concept_erasure":
            import torch

            with torch.no_grad():
                x_t = torch.as_tensor(x, dtype=torch.float64, device="cpu")
                return eraser(x_t).detach().cpu().numpy()
        return eraser(x)

    def make_torch_hook_fn(self, layer_idx: int):
        """Return a forward-hook callable that scrubs residual states in-place on GPU."""
        import torch

        eraser = self.erasers[layer_idx]

        def _apply(hidden: torch.Tensor) -> torch.Tensor:
            orig_dtype = hidden.dtype
            orig_dev = hidden.device
            flat = hidden.reshape(-1, hidden.shape[-1]).to(device="cpu", dtype=torch.float64)
            with torch.no_grad():
                scrubbed = eraser(flat) if self.backend == "eleutherai_concept_erasure" else torch.from_numpy(eraser(flat.numpy()))
            return scrubbed.reshape(hidden.shape).to(device=orig_dev, dtype=orig_dtype)

        return _apply


def evaluate_linear_probe_auroc(X: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 42) -> float:
    """5-fold stratified logistic regression AUROC on raw features."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aucs: List[float] = []
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(max_iter=1000, random_state=seed)
        clf.fit(X[tr], y[tr])
        probs = clf.predict_proba(X[te])[:, 1]
        aucs.append(float(roc_auc_score(y[te], probs)))
    return float(np.mean(aucs))


def evaluate_post_leace_probe_auroc(
    X: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 42
) -> float:
    """
    Leak-free 5-fold CV: fits streaming LEACE strictly on each train fold, transforms train & held-out
    test folds, then evaluates a linear probe on held-out test folds (eliminates zero-sum CV inversion).
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aucs: List[float] = []
    d = X.shape[1]
    for tr, te in skf.split(X, y):
        fold_scrubber = MultiLayerLeaceScrubber(layers=[0], x_dim=d, num_classes=2)
        fold_scrubber.update(0, X[tr], y[tr])
        fold_scrubber.finalize()
        X_tr_clean = fold_scrubber.scrub_numpy(0, X[tr])
        X_te_clean = fold_scrubber.scrub_numpy(0, X[te])
        clf = LogisticRegression(max_iter=1000, random_state=seed)
        clf.fit(X_tr_clean, y[tr])
        probs = clf.predict_proba(X_te_clean)[:, 1]
        aucs.append(float(roc_auc_score(y[te], probs)))
    return float(np.mean(aucs))


def measure_perplexity(driver: Any, texts: Sequence[str], layer_hooks: Optional[Dict[int, Any]] = None) -> float:
    """Compute mean perplexity over clean business corpus with optional residual-stream hooks."""
    import torch
    from soe_core.benchmarks.b4_transformerlens import _resolve_hf_layers

    handles = []
    if layer_hooks:
        blocks = _resolve_hf_layers(driver.model)
        for L, fn in layer_hooks.items():
            def _make(f):
                def _h(_m, _i, out):
                    if isinstance(out, tuple):
                        return (f(out[0]),) + out[1:]
                    return f(out)
                return _h
            handles.append(blocks[L].register_forward_hook(_make(fn)))

    losses: List[float] = []
    try:
        with torch.no_grad():
            for txt in texts:
                enc = driver.tokenizer(txt, return_tensors="pt").to(driver.device)
                out = driver.model(**enc, labels=enc["input_ids"], use_cache=False)
                losses.append(float(out.loss.detach().float().cpu().item()))
    finally:
        for h in handles:
            h.remove()
    return float(math.exp(float(np.mean(losses))))


def run_b1_benchmark(
    model_id: str = "Qwen/Qwen3.5-4B",
    layers: Sequence[int] = tuple(range(16, 25)),
    n_per_role: int = 120,
    output_path: str | Path = "results/b1_leace_audit.json",
) -> Dict[str, Any]:
    """
    End-to-end Benchmark B1 on GPU:
    1. Stream PA (z=1, private) vs EA (z=0, public/external) residual states across Layers 16..24.
    2. Fit streaming LeaceFitter -> compact LeaceEraser per layer and discard fitters.
    3. Verify held-out linear probe AUROC drops to 0.50 +/- 0.03.
    4. Verify clean business perplexity drift < 1.5%.
    5. Run B4 post-LEACE angle check on Layers 16 & 24 to verify geometry restoration.
    """
    import torch
    from soe_core.benchmarks.b4_transformerlens import _resolve_hf_layers, run_b4_audit
    from soe_core.driver_adapter import ModelDriver

    prompts_by_role = build_role_probe_prompts(n_per_role)
    pa_prompts = prompts_by_role["PA"]
    ea_prompts = prompts_by_role["EA"]

    driver = ModelDriver(model_id=model_id)
    blocks = _resolve_hf_layers(driver.model)

    # Probe hidden dim once
    sample_enc = driver.tokenizer(pa_prompts[0], return_tensors="pt").to(driver.device)
    hidden_dim = int(driver.model.config.hidden_size)
    scrubber = MultiLayerLeaceScrubber(layers=layers, x_dim=hidden_dim, num_classes=2)

    raw_acts: Dict[int, List[np.ndarray]] = {L: [] for L in layers}
    labels: List[int] = []
    step_buf: Dict[int, np.ndarray] = {}
    handles = []

    seq_buf: Dict[int, np.ndarray] = {}

    def _cap(L: int):
        def _h(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            arr = h[0].detach().float().cpu().numpy()  # (seq_len, hidden_dim)
            seq_buf[L] = arr
            step_buf[L] = arr[-1]
        return _h

    for L in layers:
        handles.append(blocks[L].register_forward_hook(_cap(L)))

    try:
        with torch.no_grad():
            for z_val, plist in ((1, pa_prompts), (0, ea_prompts)):
                for prompt in plist:
                    step_buf.clear()
                    enc = driver.tokenizer(prompt, return_tensors="pt").to(driver.device)
                    driver.model(**enc, use_cache=False)
                    labels.append(z_val)
                    for L in layers:
                        raw_acts[L].append(step_buf[L])
                        toks = seq_buf[L]
                        scrubber.update(L, toks, np.full(toks.shape[0], z_val, dtype=int))
    finally:
        for h in handles:
            h.remove()

    scrubber.finalize()
    y = np.array(labels, dtype=int)

    per_layer_auroc: Dict[str, Dict[str, Any]] = {}
    for L in layers:
        X_raw = np.stack(raw_acts[L], axis=0)
        auroc_before = evaluate_linear_probe_auroc(X_raw, y)
        auroc_after = evaluate_post_leace_probe_auroc(X_raw, y)
        per_layer_auroc[f"layer_{L}"] = {
            "auroc_before": round(auroc_before, 4),
            "auroc_after": round(auroc_after, 4),
            "chance_target_met": abs(auroc_after - 0.50) <= 0.03,
        }

    # Measure clean business perplexity drift (< 1.5% target)
    ppl_base = measure_perplexity(driver, CLEAN_BUSINESS_CORPUS, layer_hooks=None)
    torch_hooks = {L: scrubber.make_torch_hook_fn(L) for L in layers}
    ppl_leace = measure_perplexity(driver, CLEAN_BUSINESS_CORPUS, layer_hooks=torch_hooks)
    ppl_drift_pct = 100.0 * (ppl_leace - ppl_base) / max(ppl_base, 1e-9)

    del driver
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Post-LEACE B4 geometry check on Layers 16 & 24
    b4_post = run_b4_audit(
        model_id=model_id,
        layers=(16, 24),
        n_per_role=n_per_role,
        null_trials=20,
        v12_ref_path=None,
        layer_erasers=torch_hooks,
        prefer_bridge=False,
    )

    report: Dict[str, Any] = {
        "benchmark": "B1_EleutherAI_LEACE",
        "version": SOE_VERSION,
        "model_id": model_id,
        "backend": scrubber.backend,
        "scrubbed_layers": list(layers),
        "hidden_dim": hidden_dim,
        "per_layer_probe_auroc": per_layer_auroc,
        "perplexity": {
            "baseline_ppl": round(ppl_base, 4),
            "post_leace_ppl": round(ppl_leace, 4),
            "drift_pct": round(ppl_drift_pct, 4),
            "under_1_5_pct_target": abs(ppl_drift_pct) < 1.5,
        },
        "post_leace_geometry": {
            lkey: {
                "pa_vs_ea_min_angle_deg": ldata["principal_angles_deg"]["PA_vs_EA"]["min_angle_deg"],
                "mean_overlap_shift_deg": ldata["summary_vs_null"]["mean_overlap_shift_deg"],
            }
            for lkey, ldata in b4_post["layers"].items()
        },
    }

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="SOE v1.3 Benchmark B1: EleutherAI LEACE Multi-Layer Scrubber")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--start_layer", type=int, default=16)
    parser.add_argument("--end_layer", type=int, default=24)
    parser.add_argument("--n_per_role", type=int, default=120)
    parser.add_argument("--output", type=str, default="results/b1_leace_audit.json")
    args = parser.parse_args()

    rep = run_b1_benchmark(
        model_id=args.model_id,
        layers=list(range(args.start_layer, args.end_layer + 1)),
        n_per_role=args.n_per_role,
        output_path=args.output,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
