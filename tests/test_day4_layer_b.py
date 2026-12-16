import torch
import torch.nn as nn

from run_layer_b import build_curriculum_datasets
from soe_core.orthogonal_lora import (
    OrthogonalQuotientLinear,
    build_orthonormal_basis,
    capture_locked_subspaces,
    step_orthogonal_optimizer,
    wrap_model_with_orthogonal_lora,
)


def test_orthonormal_basis_and_zero_interference_after_training():
    torch.manual_seed(42)
    d_in, d_out = 64, 32

    # Prior task activations spanning a 6-dim subspace
    true_dirs = torch.randn(6, d_in)
    coeffs = torch.randn(40, 6)
    prior_acts = coeffs @ true_dirs

    U_lock = build_orthonormal_basis(prior_acts, max_rank=12)
    eye = torch.eye(U_lock.shape[1])
    assert torch.linalg.norm(U_lock.T @ U_lock - eye, ord="fro").item() < 1e-6

    frozen_base = nn.Linear(d_in, d_out, bias=False)
    orth_lin = OrthogonalQuotientLinear(
        frozen_layer=frozen_base,
        in_features=d_in,
        out_features=d_out,
        U_lock=U_lock,
        rank=4,
        alpha=8.0,
    )

    # Check initial orthogonality: ||A_new @ U_lock||_F < 1e-6
    assert orth_lin.frobenius_orthogonality_error() < 1e-6

    # Train on Task 5 inputs living in V_lock^perp
    x_task5 = torch.randn(20, d_in)
    x_task5 = x_task5 - (x_task5 @ U_lock) @ U_lock.T
    y_target = torch.randn(20, d_out)

    opt = torch.optim.AdamW([orth_lin.lora_A, orth_lin.lora_B], lr=1e-2)
    for _ in range(15):
        opt.zero_grad()
        pred = orth_lin(x_task5)
        loss = torch.mean((pred - y_target) ** 2) + 0.1 * orth_lin.orthogonality_penalty()
        loss.backward()
        step_orthogonal_optimizer(opt, [orth_lin])

    # Post-training Frobenius orthogonality error must remain at FP32 machine precision
    assert orth_lin.frobenius_orthogonality_error() < 1e-6

    # Prior-task outputs must remain untouched: ||orth_lin(prior_acts) - frozen_base(prior_acts)|| < 1e-5
    with torch.no_grad():
        diff = torch.linalg.norm(orth_lin(prior_acts) - frozen_base(prior_acts)).item()
    assert diff < 1e-5


def test_hook_capture_and_curriculum_builder():
    class TinyFFNBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(16, 32, bias=False)
            self.up_proj = nn.Linear(16, 32, bias=False)
            self.down_proj = nn.Linear(32, 16, bias=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            x = input_ids.float()
            h = torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)
            return self.down_proj(h)

    model = TinyFFNBlock()
    calib = [{"input_ids": torch.randn(4, 8, 16)}]
    bases = capture_locked_subspaces(model, calib, max_rank=6)
    assert set(bases.keys()) == {"gate_proj", "up_proj", "down_proj"}

    wrapped = wrap_model_with_orthogonal_lora(model, bases, rank=2, alpha=4.0)
    assert len(wrapped) == 3

    p1, t5, t5_eval = build_curriculum_datasets(seed=42)
    assert len(p1) == 160
    assert len(t5) == 160
    assert len(t5_eval) == 8