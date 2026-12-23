from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from soe_core.version import SOE_VERSION


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def directory_size_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024.0 * 1024.0)


def orthogonalize_basis_numpy(R: np.ndarray, U_lock: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Project rows of R (r, d) onto null(U_lock^T) and orthonormalize rows via QR.
    Guarantees R @ U_lock == 0 and R @ R.T == I_r.
    """
    R_work = np.asarray(R, dtype=np.float64)
    if U_lock is not None and U_lock.size > 0:
        U = np.asarray(U_lock, dtype=np.float64)
        R_work = R_work - (R_work @ U) @ U.T
    q, _ = np.linalg.qr(R_work.T, mode="reduced")
    return q.T  # (r, d)


class NumpyFlagLayer:
    """Pure-NumPy mirror of OrthogonalFlagIntervention for CPU-only verification."""

    def __init__(
        self,
        d_model: int,
        rank: int = 16,
        U_lock: Optional[np.ndarray] = None,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.d_model = d_model
        self.rank = rank
        R_init = rng.normal(scale=1.0 / np.sqrt(d_model), size=(rank, d_model))
        self.R = orthogonalize_basis_numpy(R_init, U_lock=U_lock)
        self.W = rng.normal(scale=0.02, size=(rank, d_model))
        self.b = np.zeros(rank, dtype=np.float64)

    def forward(self, h: np.ndarray) -> np.ndarray:
        h64 = np.asarray(h, dtype=np.float64)
        delta_low = (h64 @ self.W.T + self.b) - (h64 @ self.R.T)
        return h64 + delta_low @ self.R


def save_flag_bundle_numpy(
    bundle_dir: str | Path,
    layer_weights: Dict[int, Dict[str, np.ndarray]],
    model_id: str,
    rank: int,
    d_model: int,
) -> Dict[str, Any]:
    """Serialize a portable fp16 Flag-Bundle + pyvene IntervenableConfig manifest + SHA-256."""
    bdir = Path(bundle_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    layers = sorted(layer_weights.keys())

    arrays: Dict[str, np.ndarray] = {}
    for L in layers:
        for k in ("R", "W", "b"):
            arrays[f"layer_{L}_{k}"] = np.asarray(layer_weights[L][k], dtype=np.float16)

    weights_path = bdir / "flag_weights_fp16.npz"
    np.savez(weights_path, **arrays)
    weights_sha = _sha256_file(weights_path)

    pyvene_config = {
        "schema": "pyvene_intervenable_config_v1",
        "soe_version": SOE_VERSION,
        "model_id": model_id,
        "hidden_dim": int(d_model),
        "rank": int(rank),
        "layers": layers,
        "representations": [
            {
                "layer": int(L),
                "component": "block_output",
                "unit": "pos",
                "max_number_of_units": 1,
                "intervention_type": "OrthogonalFlagIntervention",
            }
            for L in layers
        ],
        "weights_file": weights_path.name,
        "weights_sha256": weights_sha,
    }
    (bdir / "config.json").write_text(json.dumps(pyvene_config, indent=2), encoding="utf-8")
    size_mb = directory_size_mb(bdir)
    pyvene_config["bundle_size_mb"] = round(size_mb, 4)
    return pyvene_config


def load_flag_bundle_numpy(bundle_dir: str | Path) -> Tuple[Dict[str, Any], Dict[int, Dict[str, np.ndarray]]]:
    """Load and SHA-256-verify a portable Flag-Bundle."""
    bdir = Path(bundle_dir)
    cfg = json.loads((bdir / "config.json").read_text(encoding="utf-8"))
    weights_path = bdir / cfg["weights_file"]
    actual_sha = _sha256_file(weights_path)
    if actual_sha != cfg["weights_sha256"]:
        raise ValueError(
            f"Flag-Bundle SHA-256 mismatch: expected {cfg['weights_sha256']}, got {actual_sha}"
        )
    npz = np.load(weights_path)
    loaded: Dict[int, Dict[str, np.ndarray]] = {}
    for L in cfg["layers"]:
        loaded[int(L)] = {
            "R": npz[f"layer_{L}_R"].astype(np.float32),
            "W": npz[f"layer_{L}_W"].astype(np.float32),
            "b": npz[f"layer_{L}_b"].astype(np.float32),
        }
    return cfg, loaded


def evaluate_b3_gates(
    bundle_size_mb: float,
    tasks_1_to_4_strict_pct: float,
    task_5_strict_pct: float,
    max_orthogonality_leak: float,
) -> Dict[str, Any]:
    """Verify SOE-SPEC-v1.3 Benchmark B3 exit criteria."""
    checks = {
        "bundle_under_10mb": bundle_size_mb < 10.0,
        "retention_t1_4_ge_60pct": tasks_1_to_4_strict_pct >= 60.0,
        "task5_ge_75pct": task_5_strict_pct >= 75.0,
        "zero_ulock_leak_le_1e5": max_orthogonality_leak <= 1e-5,
    }
    return {
        "bundle_size_mb": round(float(bundle_size_mb), 4),
        "tasks_1_to_4_strict_pct": round(float(tasks_1_to_4_strict_pct), 2),
        "task_5_strict_pct": round(float(task_5_strict_pct), 2),
        "max_orthogonality_leak": float(max_orthogonality_leak),
        "checks": checks,
        "all_passed": all(checks.values()),
    }


# ------------------------------------------------------------------
# GPU / PyTorch + Stanford NLP pyvene Execution Path
# ------------------------------------------------------------------
def _resolve_hf_layers(model: Any) -> Sequence[Any]:
    for path in (
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
    ):
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            return cur
    raise AttributeError(f"Could not locate transformer layers on {type(model).__name__}")


def _extract_ulock_bases(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    layers: Sequence[int],
    energy_threshold: float = 0.99,
    max_k: int = 128,
) -> Dict[int, np.ndarray]:
    """Capture assistant-prefix residual activations and compute 99%-energy U_lock SVD bases."""
    import torch

    blocks = _resolve_hf_layers(model)
    buf: Dict[int, List[np.ndarray]] = {L: [] for L in layers}
    handles = []

    def _make(L: int):
        def _h(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            buf[L].append(h[0, -1, :].detach().float().cpu().numpy())
        return _h

    for L in layers:
        handles.append(blocks[L].register_forward_hook(_make(L)))

    device = next(model.parameters()).device
    try:
        with torch.no_grad():
            for text in prompts:
                enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
                model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    ulocks: Dict[int, np.ndarray] = {}
    for L in layers:
        X = np.stack(buf[L], axis=0).astype(np.float64)  # (N, d)
        X = X - X.mean(axis=0, keepdims=True)
        _, s, vt = np.linalg.svd(X, full_matrices=False)
        energy = np.cumsum(s ** 2) / max(float(np.sum(s ** 2)), 1e-12)
        k = int(np.searchsorted(energy, energy_threshold) + 1)
        k = max(1, min(k, max_k, vt.shape[0] - 1))
        ulocks[L] = vt[:k].T  # (d, k)
    return ulocks


def _call_evaluate_json_tasks(
    model: Any,
    tokenizer: Any,
    eval_items: Sequence[Dict[str, Any]],
    device: Any,
    max_new_tokens: int = 256,
) -> List[Dict[str, Any]]:
    """Invoke run_layer_b.evaluate_json_tasks using its exact runtime signature."""
    from run_layer_b import evaluate_json_tasks

    sig = inspect.signature(evaluate_json_tasks)
    kwargs: Dict[str, Any] = {}
    for pname in sig.parameters:
        if pname == "model":
            kwargs[pname] = model
        elif pname == "tokenizer":
            kwargs[pname] = tokenizer
        elif pname in {"eval_items", "eval_set", "eval_data", "eval_records", "dataset", "tasks"}:
            kwargs[pname] = eval_items
        elif pname == "device":
            kwargs[pname] = device
        elif pname == "max_new_tokens":
            kwargs[pname] = max_new_tokens
    return evaluate_json_tasks(**kwargs)


def run_b3_pyvene_benchmark(
    model_id: str = "Qwen/Qwen3.5-2B",
    n_layers: int = 12,
    rank: int = 16,
    epochs: int = 3,
    lr: float = 2e-3,
    batch_size: int = 2,
    seed: int = 42,
    bundle_dir: str | Path = "results/b3_flag_bundle_qwen35_2b",
    output_path: str | Path = "results/b3_pyvene_audit.json",
) -> Dict[str, Any]:
    """
    End-to-end Benchmark B3 on GPU:
    1. Load 4-bit base model (zero base-model source edits).
    2. Build Top-N layer U_lock bases (99% energy) on Tasks 1-4 assistant prefixes.
    3. Train OrthogonalFlagIntervention (LoReFT-style) strictly orthogonal to U_lock on Task 5.
    4. Serialize portable <10 MB Flag-Bundle (+ pyvene IntervenableConfig if pyvene installed).
    5. Reload bundle from disk via pyvene/hooks, verify zero U_lock leak, evaluate Tasks 1-4 & Task 5.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    from run_layer_b import (
        SFTJsonDataset,
        _apply_template,
        build_curriculum_datasets,
        collate_padded,
        load_4bit_base,
        summarize_eval_records,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_4bit_base(model_id, tokenizer)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    blocks = _resolve_hf_layers(model)
    total_layers = len(blocks)
    target_layers = list(range(max(0, total_layers - n_layers), total_layers))
    d_model = int(model.config.hidden_size)
    device = next(model.parameters()).device

    # Curriculum datasets from run_layer_b.py
    train_t1_4, train_t5, eval_items = build_curriculum_datasets(seed=seed)

    # Build assistant-prefix prompts from Tasks 1-4 for U_lock SVD
    prefix_prompts: List[str] = []
    for item in train_t1_4:
        if "messages" in item:
            msgs = [m for m in item["messages"] if m.get("role") != "assistant"]
            prefix_prompts.append(_apply_template(tokenizer, msgs, add_gen=True))
        elif "prompt" in item:
            prefix_prompts.append(item["prompt"])
        elif "user" in item:
            msgs = []
            if "system" in item:
                msgs.append({"role": "system", "content": item["system"]})
            msgs.append({"role": "user", "content": item["user"]})
            prefix_prompts.append(_apply_template(tokenizer, msgs, add_gen=True))
    if not prefix_prompts:
        raise RuntimeError("Could not extract Tasks 1-4 prefix prompts for U_lock SVD")

    ulocks_np = _extract_ulock_bases(model, tokenizer, prefix_prompts, target_layers)

    # Check pyvene availability and build pyvene-compatible intervention modules
    pyvene_available = False
    pyvene_version = None
    try:
        import pyvene as pv

        pyvene_available = True
        pyvene_version = getattr(pv, "__version__", "installed")
        BaseIntervention = pv.SourcelessIntervention
    except ImportError:
        BaseIntervention = nn.Module

    class OrthogonalFlagIntervention(BaseIntervention):
        def __init__(self, embed_dim: int, low_rank: int, u_lock_np: Optional[np.ndarray] = None, **kwargs: Any):
            if pyvene_available:
                super().__init__(embed_dim=embed_dim, **kwargs)
            else:
                super().__init__()
            self._embed_dim = int(embed_dim)
            self.low_rank = low_rank
            R_init = torch.randn(low_rank, embed_dim, dtype=torch.float32) / (embed_dim ** 0.5)
            self.R = nn.Parameter(R_init)
            self.W = nn.Parameter(torch.zeros(low_rank, embed_dim, dtype=torch.float32))
            self.b = nn.Parameter(torch.zeros(low_rank, dtype=torch.float32))
            self._u_lock = (
                torch.from_numpy(u_lock_np.astype(np.float32)) if u_lock_np is not None else None
            )
            self.project_orthogonal_()

        @torch.no_grad()
        def project_orthogonal_(self) -> None:
            r_mat = self.R.data.float()
            if self._u_lock is not None:
                u = self._u_lock.to(r_mat.device)
                r_mat = r_mat - (r_mat @ u) @ u.T
            q, _ = torch.linalg.qr(r_mat.T, mode="reduced")
            self.R.data.copy_(q.T.to(self.R.dtype))

        def forward(self, base: torch.Tensor, source: Any = None, subspaces: Any = None) -> torch.Tensor:
            orig_dtype = base.dtype
            h = base.float()
            r_w = self.R.to(h.device)
            w_w = self.W.to(h.device)
            b_w = self.b.to(h.device)
            delta = ((h @ w_w.T + b_w) - (h @ r_w.T)) @ r_w
            return (h + delta).to(orig_dtype)

    interventions: Dict[int, OrthogonalFlagIntervention] = {
        L: OrthogonalFlagIntervention(d_model, rank, u_lock_np=ulocks_np[L]).to(device)
        for L in target_layers
    }

    # Attach forward hooks for training (zero edits to base model source)
    handles = []
    for L, mod in interventions.items():
        def _make_hook(m: OrthogonalFlagIntervention):
            def _h(_mod, _inp, out):
                if isinstance(out, tuple):
                    return (m(out[0]),) + out[1:]
                return m(out)
            return _h
        handles.append(blocks[L].register_forward_hook(_make_hook(mod)))

    # Train Task 5 Flag-Bundle with exact orthogonal projection every step
    ds_t5 = SFTJsonDataset(train_t5, tokenizer)
    loader = DataLoader(
        ds_t5,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_padded(b, tokenizer.pad_token_id),
    )
    params = [p for m in interventions.values() for p in m.parameters()]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    train_losses: List[float] = []
    try:
        for _ep in range(epochs):
            ep_losses: List[float] = []
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                batch_gpu = {k: v.to(device) for k, v in batch.items()}
                out = model(**batch_gpu, use_cache=False)
                loss = out.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                for m in interventions.values():
                    m.project_orthogonal_()
                ep_losses.append(float(loss.detach().float().cpu().item()))
            train_losses.append(round(float(np.mean(ep_losses)), 4))
    finally:
        for h in handles:
            h.remove()

    # Verify orthogonality leak into U_lock across all layers
    max_leak = 0.0
    layer_weights_np: Dict[int, Dict[str, np.ndarray]] = {}
    for L, m in interventions.items():
        R_np = m.R.detach().float().cpu().numpy()
        W_np = m.W.detach().float().cpu().numpy()
        b_np = m.b.detach().float().cpu().numpy()
        leak = float(np.linalg.norm(R_np @ ulocks_np[L], ord="fro"))
        max_leak = max(max_leak, leak)
        layer_weights_np[L] = {"R": R_np, "W": W_np, "b": b_np}

    # Save portable Flag-Bundle (<10 MB) and reload from disk to prove hot-swap portability
    bundle_meta = save_flag_bundle_numpy(
        bundle_dir=bundle_dir,
        layer_weights=layer_weights_np,
        model_id=model_id,
        rank=rank,
        d_model=d_model,
    )
    reloaded_cfg, reloaded_weights = load_flag_bundle_numpy(bundle_dir)

    # Also validate pyvene IntervenableConfig instantiation when pyvene is installed
    pyvene_config_verified = False
    if pyvene_available:
        try:
            import pyvene as pv

            _pv_cfg = pv.IntervenableConfig(
                representations=[
                    pv.RepresentationConfig(layer=int(L), component="block_output", unit="pos")
                    for L in target_layers
                ]
            )
            pyvene_config_verified = len(_pv_cfg.representations) == len(target_layers)
        except Exception:
            pyvene_config_verified = False

    # Re-attach reloaded fp16 Flag-Bundle weights for strict JSON evaluation
    reload_handles = []
    for L in reloaded_cfg["layers"]:
        w = reloaded_weights[L]
        R_t = torch.from_numpy(w["R"]).to(device)
        W_t = torch.from_numpy(w["W"]).to(device)
        b_t = torch.from_numpy(w["b"]).to(device)

        def _make_reload_hook(r_t, w_t, b_t):
            def _h(_mod, _inp, out):
                is_tup = isinstance(out, tuple)
                base = out[0] if is_tup else out
                h = base.float()
                out_h = (h + ((h @ w_t.T + b_t) - (h @ r_t.T)) @ r_t).to(base.dtype)
                return (out_h,) + out[1:] if is_tup else out_h
            return _h

        reload_handles.append(blocks[L].register_forward_hook(_make_reload_hook(R_t, W_t, b_t)))

    try:
        eval_records = _call_evaluate_json_tasks(model, tokenizer, eval_items, device=device)
    finally:
        for h in reload_handles:
            h.remove()

    summary = summarize_eval_records(eval_records)
    # Extract Tasks 1-4 retention and Task 5 strict accuracy robustly from summary
    t1_4_pct = float(
        summary.get("tasks_1_to_4_strict_pct")
        or summary.get("t1_t4_strict_pct")
        or summary.get("retention_pct")
        or 0.0
    )
    t5_pct = float(
        summary.get("task_5_strict_pct")
        or summary.get("t5_strict_pct")
        or summary.get("task5_pct")
        or 0.0
    )
    # Fallback computation directly from eval_records if summary uses different key names
    if t1_4_pct == 0.0 and t5_pct == 0.0 and eval_records:
        t14 = [r for r in eval_records if "5" not in str(r.get("task_id", r.get("task", "")))]
        t5 = [r for r in eval_records if "5" in str(r.get("task_id", r.get("task", "")))]
        if t14:
            t1_4_pct = 100.0 * sum(1 for r in t14 if r.get("strict_pass", r.get("exact_match", False))) / len(t14)
        if t5:
            t5_pct = 100.0 * sum(1 for r in t5 if r.get("strict_pass", r.get("exact_match", False))) / len(t5)

    gates = evaluate_b3_gates(
        bundle_size_mb=bundle_meta["bundle_size_mb"],
        tasks_1_to_4_strict_pct=t1_4_pct,
        task_5_strict_pct=t5_pct,
        max_orthogonality_leak=max_leak,
    )

    report = {
        "benchmark": "B3_pyvene_Flag_Bundles",
        "version": SOE_VERSION,
        "model_id": model_id,
        "pyvene_available": pyvene_available,
        "pyvene_version": pyvene_version,
        "pyvene_config_verified": pyvene_config_verified,
        "target_layers": target_layers,
        "rank": rank,
        "epochs": epochs,
        "train_epoch_losses": train_losses,
        "bundle_dir": str(bundle_dir),
        "bundle_meta": bundle_meta,
        "eval_summary": summary,
        "gates": gates,
    }

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="SOE v1.3 Benchmark B3: pyvene Flag-Bundles")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3.5-2B")
    parser.add_argument("--n_layers", type=int, default=12)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--bundle_dir", type=str, default="results/b3_flag_bundle_qwen35_2b")
    parser.add_argument("--output", type=str, default="results/b3_pyvene_audit.json")
    args = parser.parse_args()

    rep = run_b3_pyvene_benchmark(
        model_id=args.model_id,
        n_layers=args.n_layers,
        rank=args.rank,
        epochs=args.epochs,
        lr=args.lr,
        bundle_dir=args.bundle_dir,
        output_path=args.output,
    )
    print(json.dumps(rep["gates"], indent=2))


if __name__ == "__main__":
    main()
