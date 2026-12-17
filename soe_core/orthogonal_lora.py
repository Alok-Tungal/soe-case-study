from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

# Universal FFN projections present identically across both Gated DeltaNet
# and Gated Attention layers in Qwen3.5-2B / Qwen3.5-4B.
QWEN35_FFN_TARGETS: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")

_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def get_layer_index(mod_name: str) -> Optional[int]:
    """Extract integer transformer layer index from a PyTorch/PEFT module name."""
    match = _LAYER_IDX_RE.search(mod_name)
    return int(match.group(1)) if match else None


def select_target_modules(
    model: nn.Module,
    target_names: Sequence[str] = QWEN35_FFN_TARGETS,
    top_k_layers: Optional[int] = None,
) -> List[str]:
    """Return target FFN module names, optionally restricted to the top-k layers."""
    matched: List[Tuple[Optional[int], str]] = []
    for mod_name, mod in model.named_modules():
        if not _is_target_module(mod_name, target_names):
            continue
        if not hasattr(mod, "in_features"):
            continue
        matched.append((get_layer_index(mod_name), mod_name))

    if top_k_layers is None or not matched:
        return [name for _, name in matched]

    layer_indices = sorted({idx for idx, _ in matched if idx is not None})
    if not layer_indices:
        return [name for _, name in matched]

    keep_layers = set(layer_indices[-top_k_layers:])
    return [name for idx, name in matched if idx in keep_layers]


def build_orthonormal_basis(
    vectors_rows: torch.Tensor,
    max_rank: int = 48,
    energy_threshold: Optional[float] = None,
) -> torch.Tensor:
    """
    Given a 2D tensor of shape (N, d_in) whose rows span prior input directions,
    returns an orthonormal basis U_lock of shape (d_in, k) with k <= max_rank
    such that U_lock^T @ U_lock = I_k.

    When energy_threshold is set (e.g., 0.99), selects the minimum rank explaining
    that fraction of squared singular value energy (capped at max_rank).
    """
    X = vectors_rows.detach().float()
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D tensor (N, d_in), got {tuple(X.shape)}")

    U, s, _ = torch.linalg.svd(X.T, full_matrices=False)
    valid = s > (1e-6 * s[0].clamp(min=1e-12))
    k_valid = int(valid.sum().item())

    if energy_threshold is not None and k_valid > 0:
        energy = (s ** 2)[:k_valid]
        total = energy.sum().clamp(min=1e-12)
        cum_var = torch.cumsum(energy, dim=0) / total
        thr = torch.tensor(float(energy_threshold), dtype=cum_var.dtype, device=cum_var.device)
        k_energy = int(torch.searchsorted(cum_var, thr).item()) + 1
        k = min(k_energy, k_valid, max_rank, U.shape[1])
    else:
        k = min(k_valid, max_rank, U.shape[1])

    k = max(k, 1)
    U_k = U[:, :k].contiguous()
    Q, _ = torch.linalg.qr(U_k, mode="reduced")
    return Q.contiguous()


class OrthogonalQuotientLinear(nn.Module):
    """
    Wraps a frozen Phase-1 linear (or PEFT LoRA) module with a trainable
    Orthogonal Quotient LoRA branch (A_new, B_new) strictly constrained to
    the orthogonal complement V_lock^perp of locked prior subspaces:

      y = frozen_base(x) + (alpha / r) * ((x @ A_new.T) @ B_new.T)
    """

    def __init__(
        self,
        frozen_layer: nn.Module,
        in_features: int,
        out_features: int,
        U_lock: torch.Tensor,
        rank: int = 8,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.frozen_layer = frozen_layer
        for p in self.frozen_layer.parameters():
            p.requires_grad = False

        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scaling = float(alpha) / float(rank)

        self.register_buffer("U_lock", U_lock.detach().float())

        dev = U_lock.device
        self.lora_A = nn.Parameter(torch.empty(rank, in_features, dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank, dtype=torch.float32, device=dev))

        nn.init.kaiming_uniform_(self.lora_A, a=5.0 ** 0.5)
        self.project_orthogonal_()

    @torch.no_grad()
    def project_orthogonal_(self) -> None:
        """Double-pass projection of lora_A rows into V_lock^perp for FP32 precision."""
        A = self.lora_A.data
        U = self.U_lock
        A.sub_((A @ U) @ U.T)
        A.sub_((A @ U) @ U.T)

    @torch.no_grad()
    def project_grad_orthogonal_(self) -> None:
        """Double-pass projection of lora_A gradient into V_lock^perp before optimizer.step()."""
        if self.lora_A.grad is not None:
            G = self.lora_A.grad
            U = self.U_lock
            G.sub_((G @ U) @ U.T)
            G.sub_((G @ U) @ U.T)

    def orthogonality_penalty(self) -> torch.Tensor:
        """Frobenius norm squared ||A_new @ U_lock||_F^2."""
        overlap = self.lora_A @ self.U_lock
        return torch.sum(overlap * overlap)

    def frobenius_orthogonality_error(self) -> float:
        with torch.no_grad():
            return float(torch.linalg.norm(self.lora_A @ self.U_lock, ord="fro").item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.frozen_layer(x)
        x_fp32 = x.to(device=self.lora_A.device, dtype=torch.float32)
        delta = (x_fp32 @ self.lora_A.T) @ self.lora_B.T
        return base_out + (delta * self.scaling).to(device=base_out.device, dtype=base_out.dtype)


def _is_target_module(name: str, targets: Sequence[str]) -> bool:
    leaf = name.split(".")[-1]
    return leaf in targets


def _stride_rows(X: torch.Tensor, max_rows: int) -> torch.Tensor:
    if X.shape[0] <= max_rows:
        return X
    idx = torch.linspace(0, X.shape[0] - 1, steps=max_rows).round().long()
    return X[idx]


@torch.no_grad()
def capture_locked_subspaces(
    model: nn.Module,
    calibration_batches: Sequence[Dict[str, torch.Tensor]],
    target_names: Sequence[str] = QWEN35_FFN_TARGETS,
    max_rank: int = 512,
    max_tokens_per_layer: int = 768,
    top_k_layers: Optional[int] = None,
    energy_threshold: Optional[float] = 0.99,
    prefix_tokens: int = 8,
    prefix_max_rank: int = 256,
    return_stats: bool = False,
) -> Dict[str, torch.Tensor] | Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Captures Phase-1 activations at targeted FFN projections (optionally top-k layers only)
    and builds nested orthonormal bases U_lock:
      1) Priority subspace U_prefix locks the assistant-prefix transition tokens
         (including the hidden state predicting '{' / '{"' and predicting '"role"')
         at `energy_threshold` variance energy (default 99%).
      2) Secondary subspace U_gen locks residual general Phase-1 activation directions
         (orthogonalized against U_prefix) plus prior lora_A row directions.
      3) Combined basis [U_prefix, U_gen] is polished with reduced QR.
    """
    was_training = model.training
    model.eval()

    selected_names = select_target_modules(model, target_names=target_names, top_k_layers=top_k_layers)
    selected_set = set(selected_names)

    prefix_buffers: Dict[str, List[torch.Tensor]] = {n: [] for n in selected_names}
    general_buffers: Dict[str, List[torch.Tensor]] = {n: [] for n in selected_names}
    prior_lora_a: Dict[str, torch.Tensor] = {}
    in_dims: Dict[str, int] = {}
    active_masks: Dict[str, torch.Tensor] = {}
    hooks = []

    for mod_name, mod in model.named_modules():
        if mod_name not in selected_set:
            continue
        in_dims[mod_name] = int(mod.in_features)
        if hasattr(mod, "lora_A") and isinstance(mod.lora_A, nn.ModuleDict) and "default" in mod.lora_A:
            prior_lora_a[mod_name] = mod.lora_A["default"].weight.detach().float().cpu()

        def _make_hook(key: str):
            def _hook(_module: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> None:
                if not inputs or inputs[0] is None:
                    return
                x_raw = inputs[0].detach().float().cpu()
                pm = active_masks.get("prefix")
                gm = active_masks.get("general")
                if x_raw.ndim == 3 and pm is not None and gm is not None and pm.shape == x_raw.shape[:2]:
                    p_vecs = x_raw[pm]
                    g_vecs = x_raw[gm]
                else:
                    x_flat = x_raw.reshape(-1, x_raw.shape[-1])
                    if pm is not None and gm is not None and pm.numel() == x_flat.shape[0]:
                        p_vecs = x_flat[pm.reshape(-1)]
                        g_vecs = x_flat[gm.reshape(-1)]
                    else:
                        p_vecs = x_flat.new_empty((0, x_flat.shape[-1]))
                        g_vecs = _stride_rows(x_flat, 32)
                if p_vecs.shape[0] > 0:
                    prefix_buffers[key].append(p_vecs)
                if g_vecs.shape[0] > 0:
                    general_buffers[key].append(g_vecs)

            return _hook

        hooks.append(mod.register_forward_pre_hook(_make_hook(mod_name)))

    device = next(model.parameters()).device
    for batch in calibration_batches:
        input_ids = batch.get("input_ids")
        attention_mask = batch.get("attention_mask")
        labels = batch.get("labels")

        active_masks.clear()
        if input_ids is not None and input_ids.ndim == 2 and labels is not None:
            B, T = input_ids.shape
            prefix_mask = torch.zeros((B, T), dtype=torch.bool)
            gen_mask = torch.zeros((B, T), dtype=torch.bool)
            lbl_cpu = labels.detach().cpu()
            attn_cpu = attention_mask.detach().cpu() if attention_mask is not None else torch.ones((B, T), dtype=torch.long)
            for b in range(B):
                valid_pos = torch.nonzero(attn_cpu[b] > 0, as_tuple=False).flatten()
                seq_end = int(valid_pos[-1].item()) + 1 if valid_pos.numel() > 0 else T
                resp_pos = torch.nonzero(lbl_cpu[b] != -100, as_tuple=False).flatten()
                if resp_pos.numel() > 0:
                    first_resp = int(resp_pos[0].item())
                    # Include transition states predicting '{' / '{"' AND the '{"' prefix tokens
                    p_start = max(0, first_resp - 2)
                    p_end = min(seq_end, first_resp + prefix_tokens)
                    prefix_mask[b, p_start:p_end] = True
                    non_pref = [p for p in range(seq_end) if not bool(prefix_mask[b, p])]
                    if len(non_pref) > 24:
                        step = max(1, len(non_pref) // 24)
                        non_pref = non_pref[::step][:24]
                    for p in non_pref:
                        gen_mask[b, p] = True
                else:
                    gen_mask[b, :seq_end] = True
            active_masks["prefix"] = prefix_mask
            active_masks["general"] = gen_mask

        # Forward tensors (excluding labels) during calibration to save loss VRAM
        fwd_kwargs: Dict[str, torch.Tensor] = {
            k: v.to(device)
            for k, v in batch.items()
            if isinstance(v, torch.Tensor) and k != "labels"
        }
        model(**fwd_kwargs)

    for h in hooks:
        h.remove()

    locked_bases: Dict[str, torch.Tensor] = {}
    prefix_ranks: List[int] = []
    total_ranks: List[int] = []

    for mod_name in selected_names:
        d_in = in_dims[mod_name]
        cap_total = min(max_rank, max(1, d_in // 2))
        cap_prefix = min(prefix_max_rank, cap_total)

        basis_parts: List[torch.Tensor] = []
        u_pref: Optional[torch.Tensor] = None

        if prefix_buffers[mod_name]:
            p_cat = _stride_rows(torch.cat(prefix_buffers[mod_name], dim=0), max_tokens_per_layer)
            u_pref = build_orthonormal_basis(
                p_cat, max_rank=cap_prefix, energy_threshold=energy_threshold
            )
            basis_parts.append(u_pref)
            prefix_ranks.append(int(u_pref.shape[1]))
        else:
            prefix_ranks.append(0)

        sec_rows: List[torch.Tensor] = []
        if general_buffers[mod_name]:
            g_cat = _stride_rows(torch.cat(general_buffers[mod_name], dim=0), max_tokens_per_layer)
            sec_rows.append(g_cat)
        if mod_name in prior_lora_a:
            la = prior_lora_a[mod_name]
            if sec_rows:
                target_norm = float(torch.linalg.norm(sec_rows[0], dim=1).median().item())
                la_norms = torch.linalg.norm(la, dim=1, keepdim=True).clamp(min=1e-8)
                sec_rows.append((la / la_norms) * max(target_norm, 1e-6))
            else:
                sec_rows.append(la)

        used_rank = int(u_pref.shape[1]) if u_pref is not None else 0
        rem_rank = cap_total - used_rank
        if sec_rows and rem_rank > 0:
            s_cat = torch.cat(sec_rows, dim=0)
            if u_pref is not None:
                s_cat = s_cat - (s_cat @ u_pref) @ u_pref.T
            if float(torch.linalg.norm(s_cat).item()) > 1e-5:
                u_gen = build_orthonormal_basis(
                    s_cat, max_rank=rem_rank, energy_threshold=energy_threshold
                )
                basis_parts.append(u_gen)

        if basis_parts:
            combined_u = torch.cat(basis_parts, dim=1)
            q_polished, _ = torch.linalg.qr(combined_u, mode="reduced")
            locked_bases[mod_name] = q_polished.contiguous()
            total_ranks.append(int(q_polished.shape[1]))

    if was_training:
        model.train()

    if not return_stats:
        return locked_bases

    stats: Dict[str, Any] = {
        "top_k_layers": top_k_layers,
        "locked_layers": sorted({get_layer_index(n) for n in locked_bases if get_layer_index(n) is not None}),
        "wrapped_module_count": len(locked_bases),
        "energy_threshold": energy_threshold,
        "prefix_tokens": prefix_tokens,
        "prefix_rank_stats": {
            "min": min(prefix_ranks) if prefix_ranks else 0,
            "mean": round(sum(prefix_ranks) / max(len(prefix_ranks), 1), 1),
            "max": max(prefix_ranks) if prefix_ranks else 0,
        },
        "total_rank_stats": {
            "min": min(total_ranks) if total_ranks else 0,
            "mean": round(sum(total_ranks) / max(len(total_ranks), 1), 1),
            "max": max(total_ranks) if total_ranks else 0,
        },
    }
    return locked_bases, stats


def wrap_model_with_orthogonal_lora(
    model: nn.Module,
    locked_bases: Dict[str, torch.Tensor],
    rank: int = 8,
    alpha: float = 16.0,
) -> List[OrthogonalQuotientLinear]:
    """
    Freezes all existing parameters and replaces each targeted module in
    `locked_bases` with an OrthogonalQuotientLinear wrapper on the same device.
    """
    for p in model.parameters():
        p.requires_grad = False

    wrapped_modules: List[OrthogonalQuotientLinear] = []
    for mod_name, U_lock in locked_bases.items():
        parts = mod_name.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        leaf_name = parts[-1]
        orig_mod = getattr(parent, leaf_name)

        dev = next(orig_mod.parameters()).device
        wrapper = OrthogonalQuotientLinear(
            frozen_layer=orig_mod,
            in_features=int(orig_mod.in_features),
            out_features=int(orig_mod.out_features),
            U_lock=U_lock.to(dev),
            rank=rank,
            alpha=alpha,
        ).to(dev)
        setattr(parent, leaf_name, wrapper)
        wrapped_modules.append(wrapper)

    return wrapped_modules


def step_orthogonal_optimizer(
    optimizer: torch.optim.Optimizer,
    wrapped_modules: Sequence[OrthogonalQuotientLinear],
) -> None:
    """Performs gradient projection -> optimizer step -> exact weight projection."""
    for mod in wrapped_modules:
        mod.project_grad_orthogonal_()
    optimizer.step()
    for mod in wrapped_modules:
        mod.project_orthogonal_()


def mean_frobenius_orthogonality_error(wrapped_modules: Sequence[OrthogonalQuotientLinear]) -> float:
    if not wrapped_modules:
        return 0.0
    errs = [m.frobenius_orthogonality_error() for m in wrapped_modules]
    return float(sum(errs) / len(errs))