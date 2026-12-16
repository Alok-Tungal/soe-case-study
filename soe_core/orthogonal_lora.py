from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

# Universal FFN projections present identically across both Gated DeltaNet
# and Gated Attention layers in Qwen3.5-2B / Qwen3.5-4B.
QWEN35_FFN_TARGETS: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")


def build_orthonormal_basis(vectors_rows: torch.Tensor, max_rank: int = 48) -> torch.Tensor:
    """
    Given a 2D tensor of shape (N, d_in) whose rows span prior input directions,
    returns an orthonormal basis U_lock of shape (d_in, k) with k <= max_rank
    such that U_lock^T @ U_lock = I_k.
    """
    X = vectors_rows.detach().float()
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D tensor (N, d_in), got {tuple(X.shape)}")

    # Thin SVD on X^T (d_in, N) gives left singular vectors spanning the row space of X
    U, s, _ = torch.linalg.svd(X.T, full_matrices=False)
    valid = s > (1e-6 * s[0].clamp(min=1e-12))
    k = min(int(valid.sum().item()), max_rank, U.shape[1])
    k = max(k, 1)
    U_k = U[:, :k].contiguous()
    # Final reduced QR polish for numerical conditioning
    Q, _ = torch.linalg.qr(U_k, mode="reduced")
    return Q.contiguous()


class OrthogonalQuotientLinear(nn.Module):
    """
    Wraps a frozen Phase-1 linear (or PEFT LoRA) module with a trainable
    Orthogonal Quotient LoRA branch (A_new, B_new) strictly constrained to
    the orthogonal complement V_lock^perp of locked prior subspaces:

      y = frozen_base(x) + (alpha / r) * ((x @ A_new.T) @ B_new.T)

    Guarantees:
      1. A_new @ U_lock == 0  (exact subspace orthogonality)
      2. For any prior activation x in span(U_lock), DeltaW_new @ x == 0
      3. Zero 4-bit bitsandbytes merge degradation (frozen_base stays untouched)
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

        # Register locked orthonormal basis (d_in, k_lock) as non-trainable buffer
        self.register_buffer("U_lock", U_lock.detach().float())

        # Trainable Task-5 factors in FP32 for high-precision projection stability
        dev = U_lock.device
        self.lora_A = nn.Parameter(torch.empty(rank, in_features, dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank, dtype=torch.float32, device=dev))

        nn.init.kaiming_uniform_(self.lora_A, a=5.0 ** 0.5)
        self.project_orthogonal_()

    @torch.no_grad()
    def project_orthogonal_(self) -> None:
        """Projects rows of lora_A strictly into V_lock^perp (double-pass for FP32 precision)."""
        A = self.lora_A.data
        U = self.U_lock
        A.sub_((A @ U) @ U.T)
        A.sub_((A @ U) @ U.T)

    @torch.no_grad()
    def project_grad_orthogonal_(self) -> None:
        """Projects gradient wrt lora_A into V_lock^perp before optimizer.step()."""
        if self.lora_A.grad is not None:
            G = self.lora_A.grad
            U = self.U_lock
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


@torch.no_grad()
def capture_locked_subspaces(
    model: nn.Module,
    calibration_batches: Sequence[Dict[str, torch.Tensor]],
    target_names: Sequence[str] = QWEN35_FFN_TARGETS,
    max_rank: int = 48,
    max_tokens_per_layer: int = 512,
) -> Dict[str, torch.Tensor]:
    """
    Runs a forward calibration pass over Tasks 1-4 examples, captures input
    activations at each targeted FFN projection, combines them with prior
    lora_A row vectors, and builds per-module U_lock bases.
    """
    was_training = model.training
    model.eval()

    act_buffers: Dict[str, List[torch.Tensor]] = {}
    prior_lora_a: Dict[str, torch.Tensor] = {}
    hooks = []

    for mod_name, mod in model.named_modules():
        if not _is_target_module(mod_name, target_names):
            continue
        if not hasattr(mod, "in_features"):
            continue

        act_buffers[mod_name] = []
        if hasattr(mod, "lora_A") and isinstance(mod.lora_A, nn.ModuleDict) and "default" in mod.lora_A:
            prior_lora_a[mod_name] = mod.lora_A["default"].weight.detach().float().cpu()

        def _make_hook(key: str):
            def _hook(_module: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> None:
                if not inputs or inputs[0] is None:
                    return
                x = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1]).cpu()
                if x.shape[0] > 64:
                    step = max(1, x.shape[0] // 64)
                    x = x[::step][:64]
                act_buffers[key].append(x)

            return _hook

        hooks.append(mod.register_forward_pre_hook(_make_hook(mod_name)))

    device = next(model.parameters()).device
    for batch in calibration_batches:
        batch_dev = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
        model(**batch_dev)

    for h in hooks:
        h.remove()

    locked_bases: Dict[str, torch.Tensor] = {}
    for mod_name, chunks in act_buffers.items():
        rows_list: List[torch.Tensor] = []
        if chunks:
            cat = torch.cat(chunks, dim=0)
            if cat.shape[0] > max_tokens_per_layer:
                cat = cat[:max_tokens_per_layer]
            # Row-normalize activations so scale differences don't skew SVD
            norms = torch.linalg.norm(cat, dim=1, keepdim=True).clamp(min=1e-8)
            rows_list.append(cat / norms)
        if mod_name in prior_lora_a:
            la = prior_lora_a[mod_name]
            norms = torch.linalg.norm(la, dim=1, keepdim=True).clamp(min=1e-8)
            rows_list.append(la / norms)

        if rows_list:
            combined = torch.cat(rows_list, dim=0)
            locked_bases[mod_name] = build_orthonormal_basis(combined, max_rank=max_rank)

    if was_training:
        model.train()
    return locked_bases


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