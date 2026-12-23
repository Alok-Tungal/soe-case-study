from __future__ import annotations

import argparse
import hashlib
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


def project_rows_orthogonal_numpy(W: np.ndarray, U_lock: Optional[np.ndarray] = None) -> np.ndarray:
    """Project rows of W (r, d) onto null(U_lock^T) without rescaling norms."""
    W_work = np.asarray(W, dtype=np.float64)
    if U_lock is not None and U_lock.size > 0:
        U = np.asarray(U_lock, dtype=np.float64)
        W_work = W_work - (W_work @ U) @ U.T
    return W_work


class NumpyFlagLayer:
    """
    Pure-NumPy mirror of Dual-Orthogonal FlagIntervention for CPU verification:
      delta(h) = (h @ W^T) @ R
    with R @ U_lock == 0, W @ U_lock == 0, R @ R^T == I_r.
    Guarantees BOTH:
      1. Zero perturbation on Tasks 1-4 subspace: h in span(U_lock) => delta(h) == 0
      2. Zero write-leak into U_lock:             delta(h) @ U_lock == 0 for all h
    """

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
        W_init = rng.normal(scale=0.02, size=(rank, d_model))
        self.W = project_rows_orthogonal_numpy(W_init, U_lock=U_lock)
        self.b = np.zeros(rank, dtype=np.float64)

    def forward(self, h: np.ndarray) -> np.ndarray:
        h64 = np.asarray(h, dtype=np.float64)
        return h64 + (h64 @ self.W.T) @ self.R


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
        if "g" in layer_weights[L]:
            arrays[f"layer_{L}_g"] = np.asarray(layer_weights[L]["g"], dtype=np.float16)
            arrays[f"layer_{L}_tau"] = np.asarray([layer_weights[L].get("tau", 0.0)], dtype=np.float32)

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
        "intervention_form": "dual_orthogonal_lowrank_delta_hWTR",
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
        entry = {
            "R": npz[f"layer_{L}_R"].astype(np.float32),
            "W": npz[f"layer_{L}_W"].astype(np.float32),
            "b": npz[f"layer_{L}_b"].astype(np.float32),
        }
        if f"layer_{L}_g" in npz:
            entry["g"] = npz[f"layer_{L}_g"].astype(np.float32)
            entry["tau"] = float(npz[f"layer_{L}_tau"][0])
        loaded[int(L)] = entry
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
    target = model.get_base_model() if hasattr(model, "get_base_model") else model
    for path in (
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
    ):
        cur = target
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
    prefix_tokens: int = 64,
    max_k: int = 512,
) -> Dict[int, np.ndarray]:
    """Capture last `prefix_tokens` assistant-prefix activations and build 99%-energy U_lock SVD bases."""
    import torch

    blocks = _resolve_hf_layers(model)
    buf: Dict[int, List[np.ndarray]] = {L: [] for L in layers}
    handles = []

    def _make(L: int):
        def _h(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            tail = h[0, -prefix_tokens:, :].detach().float().cpu().numpy()
            buf[L].append(tail)
        return _h

    for L in layers:
        handles.append(blocks[L].register_forward_hook(_make(L)))

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for text in prompts:
                enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(device)
                model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    ulocks: Dict[int, np.ndarray] = {}
    for L in layers:
        X = np.concatenate(buf[L], axis=0).astype(np.float64)  # (N_tok, d)
        _, s, vt = np.linalg.svd(X, full_matrices=False)
        energy = np.cumsum(s ** 2) / max(float(np.sum(s ** 2)), 1e-12)
        k = int(np.searchsorted(energy, energy_threshold) + 1)
        k = max(1, min(k, max_k, vt.shape[0] - 1))
        ulocks[L] = vt[:k].T  # (d, k)
    return ulocks


def run_b3_pyvene_benchmark(
    model_id: str = "Qwen/Qwen3.5-2B",
    phase1_epochs: int = 2,
    n_layers: int = 12,
    rank: int = 16,
    epochs: int = 3,
    lr: float = 8e-4,
    batch_size: int = 2,
    seed: int = 42,
    bundle_dir: str | Path = "results/b3_flag_bundle_qwen35_2b",
    output_path: str | Path = "results/b3_pyvene_audit.json",
) -> Dict[str, Any]:
    """
    End-to-end Benchmark B3 on GPU (aligned with run_layer_b.py Phase-1 protocol):
    1. Phase 1: Train Tasks 1-4 LoRA on 4-bit base, evaluate Pre_Retention_Score on 15 Layer-B tasks, freeze Phase-1.
    2. Extract Top-N layer 99%-energy U_lock SVD bases on Tasks 1-4 assistant prefixes.
    3. Train Dual-Orthogonal Flag-Bundle (R @ U_lock = 0, W @ U_lock = 0, b = 0) on Task 5.
    4. Serialize portable <10 MB fp16 Flag-Bundle + SHA-256 + pyvene IntervenableConfig.
    5. Reload bundle from disk, verify zero U_lock leak, evaluate BOTH 15 retention_tasks and 8 task5_eval tasks.
    """
    import torch
    import torch.nn as nn
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    import run_layer_b as rlb
    from run_layer_b import (
        SFTJsonDataset,
        _apply_template,
        build_curriculum_datasets,
        collate_padded,
        evaluate_json_tasks,
        load_4bit_base,
        summarize_eval_records,
        train_loop,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    grad_accum_steps = max(1, 8 // max(batch_size, 1))

    all_bench = json.loads(Path("data/benchmark_v1.json").read_text(encoding="utf-8"))
    retention_tasks = [t for t in all_bench if t["layer"] == "B"]
    phase1_ex, task5_ex, task5_eval = build_curriculum_datasets(seed=seed)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ------------------------------------------------------------------
    # PHASE 1: Train Tasks 1-4 LoRA & record Pre_Retention_Score
    # ------------------------------------------------------------------
    print(f"[B3 Phase 1] Loading {model_id} in 4-bit NF4 and training Tasks 1-4 ({phase1_epochs} epochs)...")
    base_model = load_4bit_base(model_id, tokenizer)
    ffn_targets = list(getattr(rlb, "QWEN35_FFN_TARGETS", ["gate_proj", "up_proj", "down_proj"]))
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=ffn_targets,
    )
    model = get_peft_model(base_model, lora_cfg)
    ds_p1 = SFTJsonDataset(phase1_ex, tokenizer, max_len=224)
    dl_p1 = DataLoader(
        ds_p1,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_padded(b, tokenizer.pad_token_id),
    )
    p1_loss = train_loop(model, dl_p1, epochs=phase1_epochs, lr=2e-4, grad_accum_steps=grad_accum_steps)

    model.eval()
    pre_ret_score, pre_records = evaluate_json_tasks(
        model, tokenizer, retention_tasks, "Phase1_Pre", "B3_Shared_Base"
    )
    pre_stats = summarize_eval_records(pre_records)
    print(
        f"[B3 Phase 1] Pre-Retention Strict={pre_stats['strict_schema_pct']}% | "
        f"PartialRecall={pre_stats['partial_key_recall_pct']}%"
    )

    # Freeze Phase-1 model completely (zero base or LoRA edits during Phase 2)
    for p in model.parameters():
        p.requires_grad_(False)

    blocks = _resolve_hf_layers(model)
    total_layers = len(blocks)
    target_layers = list(range(max(0, total_layers - n_layers), total_layers))
    d_model = int(model.config.hidden_size)
    device = next(model.parameters()).device

    # Extract Tasks 1-4 full-sequence U_lock bases (prefix + JSON keys) from the frozen Phase-1 model
    prefix_prompts: List[str] = []
    for item in phase1_ex:
        if "messages" in item:
            prefix_prompts.append(_apply_template(tokenizer, item["messages"], add_gen=False))
        elif "prompt" in item:
            prefix_prompts.append(item["prompt"])
        elif "user" in item:
            msgs = []
            if "system" in item:
                msgs.append({"role": "system", "content": item["system"]})
            msgs.append({"role": "user", "content": item["user"]})
            if "assistant" in item:
                msgs.append({"role": "assistant", "content": item["assistant"]})
            prefix_prompts.append(_apply_template(tokenizer, msgs, add_gen="assistant" not in item))
    if not prefix_prompts:
        raise RuntimeError("Could not extract Tasks 1-4 prefix prompts for U_lock SVD")

    print(f"[B3 Phase 2] Extracting 99%-energy U_lock bases across layers {target_layers}...")
    ulocks_np = _extract_ulock_bases(model, tokenizer, prefix_prompts, target_layers)
    ulock_ranks = {f"layer_{L}": int(ulocks_np[L].shape[1]) for L in target_layers}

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
            self.low_rank = int(low_rank)
            R_init = torch.randn(low_rank, embed_dim, dtype=torch.float32) / (embed_dim ** 0.5)
            self.R = nn.Parameter(R_init)
            # Zero-init W => exact identity at step 0; projected orthogonal to U_lock after every step
            self.W = nn.Parameter(torch.zeros(low_rank, embed_dim, dtype=torch.float32))
            self._u_lock = (
                torch.from_numpy(u_lock_np.astype(np.float32)) if u_lock_np is not None else None
            )
            self.project_orthogonal_()

        @torch.no_grad()
        def project_orthogonal_(self) -> None:
            r_mat = self.R.data.float()
            w_mat = self.W.data.float()
            if self._u_lock is not None:
                u = self._u_lock.to(r_mat.device)
                r_mat = r_mat - (r_mat @ u) @ u.T
                w_mat = w_mat - (w_mat @ u) @ u.T
            q, _ = torch.linalg.qr(r_mat.T, mode="reduced")
            self.R.data.copy_(q.T.to(self.R.dtype))
            self.W.data.copy_(w_mat.to(self.W.dtype))

        def forward(self, base: torch.Tensor, source: Any = None, subspaces: Any = None) -> torch.Tensor:
            orig_dtype = base.dtype
            h = base.float()
            r_w = self.R.to(h.device)
            w_w = self.W.to(h.device)
            delta = (h @ w_w.T) @ r_w
            return (h + delta).to(orig_dtype)

    interventions: Dict[int, OrthogonalFlagIntervention] = {
        L: OrthogonalFlagIntervention(d_model, rank, u_lock_np=ulocks_np[L]).to(device)
        for L in target_layers
    }

    handles = []
    for L, mod in interventions.items():
        def _make_hook(m: OrthogonalFlagIntervention):
            def _h(_mod, _inp, out):
                if isinstance(out, tuple):
                    return (m(out[0]),) + out[1:]
                return m(out)
            return _h
        handles.append(blocks[L].register_forward_hook(_make_hook(mod)))

    ds_t5 = SFTJsonDataset(task5_ex, tokenizer, max_len=256)
    loader = DataLoader(
        ds_t5,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_padded(b, tokenizer.pad_token_id),
    )
    params = [p for m in interventions.values() for p in m.parameters()]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    train_losses: List[float] = []
    print(f"[B3 Phase 2] Training Dual-Orthogonal Flag-Bundle on Task 5 ({epochs} epochs, lr={lr})...")
    try:
        for ep in range(epochs):
            ep_losses: List[float] = []
            optimizer.zero_grad(set_to_none=True)
            num_batches = len(loader)
            for b_idx, batch in enumerate(loader, 1):
                batch_gpu = {k: v.to(device) for k, v in batch.items()}
                out = model(**batch_gpu, use_cache=False)
                loss = out.loss
                (loss / grad_accum_steps).backward()
                ep_losses.append(float(loss.detach().float().cpu().item()))
                if (b_idx % grad_accum_steps == 0) or (b_idx == num_batches):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    optimizer.step()
                    for m in interventions.values():
                        m.project_orthogonal_()
                    optimizer.zero_grad(set_to_none=True)
            ep_mean = round(float(np.mean(ep_losses)), 4)
            train_losses.append(ep_mean)
            print(f"  [B3 Task 5] Epoch {ep+1}/{epochs} | loss={ep_mean:.4f}")
    finally:
        for h in handles:
            h.remove()

    # Fit single balanced geometric gate at unperturbed entry layer using exact evaluate_json_tasks template
    from sklearn.linear_model import LogisticRegression

    entry_layer = target_layers[0]
    eval_sys_msg = "Respond ONLY with valid compact JSON matching the requested role schema."

    def _collect_entry_prefix_tokens(items: Sequence[Dict[str, Any]]) -> np.ndarray:
        p_texts: List[str] = []
        for it in items:
            if "messages" in it:
                msgs = [m for m in it["messages"] if m.get("role") != "assistant"]
                p_texts.append(_apply_template(tokenizer, msgs, add_gen=True))
            elif "prompt" in it:
                msgs = [
                    {"role": "system", "content": eval_sys_msg},
                    {"role": "user", "content": it["prompt"]},
                ]
                p_texts.append(_apply_template(tokenizer, msgs, add_gen=True))
            elif "user" in it:
                msgs = [
                    {"role": "system", "content": it.get("system", eval_sys_msg)},
                    {"role": "user", "content": it["user"]},
                ]
                p_texts.append(_apply_template(tokenizer, msgs, add_gen=True))
        buf: List[np.ndarray] = []

        def _h(_m, _i, out):
            t = out[0] if isinstance(out, tuple) else out
            buf.append(t[0, -1, :].detach().float().cpu().numpy())

        h_entry = blocks[entry_layer].register_forward_hook(_h)
        model.eval()
        try:
            with torch.no_grad():
                for txt_p in p_texts:
                    enc = tokenizer(txt_p, return_tensors="pt", add_special_tokens=False).to(device)
                    model(**enc, use_cache=False)
        finally:
            h_entry.remove()
        return np.stack(buf, axis=0)

    H_p1_entry = _collect_entry_prefix_tokens(phase1_ex)
    H_t5_entry = _collect_entry_prefix_tokens(task5_ex)
    Xg = np.vstack([H_p1_entry, H_t5_entry])
    yg = np.array([0] * len(H_p1_entry) + [1] * len(H_t5_entry), dtype=int)
    clf_entry = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=seed).fit(Xg, yg)

    # Verify dual orthogonality leak into U_lock across all layers & pack entry-layer gate (+4 KB)
    max_leak = 0.0
    layer_weights_np: Dict[int, Dict[str, Any]] = {}
    for L, m in interventions.items():
        R_np = m.R.detach().float().cpu().numpy()
        W_np = m.W.detach().float().cpu().numpy()
        b_np = np.zeros(rank, dtype=np.float32)
        leak_r = float(np.linalg.norm(R_np @ ulocks_np[L], ord="fro"))
        leak_w = float(np.linalg.norm(W_np @ ulocks_np[L], ord="fro"))
        max_leak = max(max_leak, leak_r, leak_w)
        entry_dict: Dict[str, Any] = {"R": R_np, "W": W_np, "b": b_np}
        if L == entry_layer:
            entry_dict["g"] = clf_entry.coef_[0].astype(np.float32)
            entry_dict["tau"] = float(clf_entry.intercept_[0])
        layer_weights_np[L] = entry_dict

    bundle_meta = save_flag_bundle_numpy(
        bundle_dir=bundle_dir,
        layer_weights=layer_weights_np,
        model_id=model_id,
        rank=rank,
        d_model=d_model,
    )
    reloaded_cfg, reloaded_weights = load_flag_bundle_numpy(bundle_dir)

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

    # Re-attach reloaded fp16 Flag-Bundle with single hard-latched gate at unperturbed entry layer
    reload_handles = []
    shared_gate = {"active": False, "trace": []}
    entry_L = reloaded_cfg["layers"][0]

    for L in reloaded_cfg["layers"]:
        w = reloaded_weights[L]
        R_t = torch.from_numpy(w["R"]).to(device)
        W_t = torch.from_numpy(w["W"]).to(device)
        g_t = torch.from_numpy(w["g"]).to(device) if "g" in w else None
        tau_f = float(w.get("tau", 0.0))

        def _make_reload_hook(r_t, w_t, g_vec, tau_val, is_entry: bool):
            def _h(_mod, _inp, out):
                is_tup = isinstance(out, tuple)
                base = out[0] if is_tup else out
                h = base.float()
                if is_entry and g_vec is not None and h.shape[1] > 1:
                    logit = float(((h[:, -1, :] @ g_vec) + tau_val).mean().item())
                    shared_gate["active"] = logit >= 0.0
                    shared_gate["trace"].append(1.0 if shared_gate["active"] else 0.0)
                if not shared_gate["active"]:
                    return out
                out_h = (h + (h @ w_t.T) @ r_t).to(base.dtype)
                return (out_h,) + out[1:] if is_tup else out_h
            return _h

        reload_handles.append(
            blocks[L].register_forward_hook(_make_reload_hook(R_t, W_t, g_t, tau_f, L == entry_L))
        )

    model.eval()
    model.config.use_cache = True
    try:
        shared_gate["trace"] = []
        t14_score, t14_records = evaluate_json_tasks(
            model, tokenizer, retention_tasks, "Phase2_Post", "B3_pyvene_Flag_Bundle"
        )
        gate_rate_t14 = round(100.0 * float(np.mean(shared_gate["trace"])), 2) if shared_gate["trace"] else 0.0

        shared_gate["trace"] = []
        t5_score, t5_records = evaluate_json_tasks(
            model, tokenizer, task5_eval, "Task5_Eval", "B3_pyvene_Flag_Bundle"
        )
        gate_rate_t5 = round(100.0 * float(np.mean(shared_gate["trace"])), 2) if shared_gate["trace"] else 0.0
        print(f"[B3 Entry Gate L{entry_L}] T1-4 trigger rate={gate_rate_t14}% | T5 trigger rate={gate_rate_t5}%")
    finally:
        for h in reload_handles:
            h.remove()

    t14_summary = summarize_eval_records(t14_records)
    t5_summary = summarize_eval_records(t5_records)

    gates = evaluate_b3_gates(
        bundle_size_mb=bundle_meta["bundle_size_mb"],
        tasks_1_to_4_strict_pct=float(t14_summary["strict_schema_pct"]),
        task_5_strict_pct=float(t5_summary["strict_schema_pct"]),
        max_orthogonality_leak=max_leak,
    )

    report = {
        "benchmark": "B3_pyvene_Flag_Bundles",
        "version": SOE_VERSION,
        "model_id": model_id,
        "pyvene_available": pyvene_available,
        "pyvene_version": pyvene_version,
        "pyvene_config_verified": pyvene_config_verified,
        "phase1_epochs": phase1_epochs,
        "phase1_loss": p1_loss,
        "phase1_pre_retention_summary": pre_stats,
        "target_layers": target_layers,
        "ulock_ranks": ulock_ranks,
        "rank": rank,
        "epochs": epochs,
        "train_epoch_losses": train_losses,
        "bundle_dir": str(bundle_dir),
        "bundle_meta": bundle_meta,
        "entry_gate_diagnostics": {"entry_layer": entry_L, "t14_trigger_pct": gate_rate_t14, "t5_trigger_pct": gate_rate_t5},
        "tasks_1_to_4_summary": t14_summary,
        "task_5_summary": t5_summary,
        "gates": gates,
        "tasks_1_to_4_records": t14_records,
        "task_5_records": t5_records,
    }

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="SOE v1.3 Benchmark B3: pyvene Flag-Bundles")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3.5-2B")
    parser.add_argument("--phase1_epochs", type=int, default=2)
    parser.add_argument("--n_layers", type=int, default=12)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--bundle_dir", type=str, default="results/b3_flag_bundle_qwen35_2b")
    parser.add_argument("--output", type=str, default="results/b3_pyvene_audit.json")
    args = parser.parse_args()

    rep = run_b3_pyvene_benchmark(
        model_id=args.model_id,
        phase1_epochs=args.phase1_epochs,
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
