from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from soe_core.glass_box_probe import analyze_layer_matrices, build_role_probe_prompts
from soe_core.version import SOE_VERSION


def call_analyze_layer_matrices(
    role_mats: Dict[str, np.ndarray],
    k: int = 8,
    null_trials: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Invoke glass_box_probe.analyze_layer_matrices using its exact signature."""
    sig = inspect.signature(analyze_layer_matrices)
    kwargs: Dict[str, Any] = {}
    for pname in sig.parameters:
        if pname in {"k", "top_k", "rank"}:
            kwargs[pname] = k
        elif pname in {"null_trials", "n_null_trials", "n_trials"}:
            kwargs[pname] = null_trials
        elif pname == "seed":
            kwargs[pname] = seed
    first_param = next(iter(sig.parameters))
    kwargs.pop(first_param, None)
    return analyze_layer_matrices(role_mats, **kwargs)


def verify_v12_angle_parity(
    b4_report: Dict[str, Any],
    v12_ref_path: str | Path = "results/glass_box_audit.json",
    tol_deg: float = 0.25,
) -> Dict[str, Any]:
    """Compare B4 principal angles against v1.2 glass_box_audit.json within +/- tol_deg."""
    ref_path = Path(v12_ref_path)
    if not ref_path.exists():
        return {"compared": False, "reason": f"Reference file not found: {ref_path}"}

    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    ref_layers = ref.get("layers", {})
    cur_layers = b4_report.get("layers", {})

    diffs: Dict[str, Dict[str, float]] = {}
    max_abs_diff = 0.0
    for lkey, ldata in cur_layers.items():
        if lkey not in ref_layers:
            continue
        cur_pairs = ldata.get("principal_angles_deg", {})
        ref_pairs = ref_layers[lkey].get("principal_angles_deg", {})
        diffs[lkey] = {}
        for pair, info in cur_pairs.items():
            if pair in ref_pairs:
                delta = abs(float(info["min_angle_deg"]) - float(ref_pairs[pair]["min_angle_deg"]))
                diffs[lkey][pair] = round(delta, 4)
                max_abs_diff = max(max_abs_diff, delta)

    return {
        "compared": True,
        "tolerance_deg": tol_deg,
        "max_abs_diff_deg": round(max_abs_diff, 4),
        "within_tolerance": max_abs_diff <= tol_deg,
        "per_layer_abs_diff_deg": diffs,
    }


def _resolve_hf_layers(model: Any) -> Sequence[Any]:
    """Locate transformer block list across Qwen3.5, Gemma 4, Phi-4-mini, and Llama."""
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


def extract_role_activations(
    model_id: str,
    layers: Sequence[int] = (16, 24),
    n_per_role: int = 120,
    layer_erasers: Optional[Dict[int, Callable[[Any], Any]]] = None,
    prefer_bridge: bool = True,
) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[str, Any]]:
    """
    Extract last-token residual activations for all 480 role probes via TransformerLens 4.x
    TransformerBridge.boot_transformers(...) using canonical blocks.{L}.hook_out exits.
    Falls back cleanly to native HuggingFace forward hooks if an architecture adapter is unavailable.
    """
    import torch

    prompts_by_role = build_role_probe_prompts(n_per_role)
    layer_erasers = layer_erasers or {}
    collected: Dict[int, Dict[str, List[np.ndarray]]] = {
        L: {r: [] for r in prompts_by_role} for L in layers
    }
    meta: Dict[str, Any] = {
        "model_id": model_id,
        "layers": list(layers),
        "n_per_role": n_per_role,
        "backend": None,
        "hook_names": {},
    }

    # Path 1: TransformerLens 4.x TransformerBridge (preferred per SOE-SPEC-v1.3)
    if prefer_bridge:
        try:
            from transformer_lens.model_bridge import TransformerBridge

            bridge = TransformerBridge.boot_transformers(
                model_id,
                device="cuda" if torch.cuda.is_available() else "cpu",
                dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            )
            bridge.eval()
            available_hooks = set(getattr(bridge, "hook_dict", {}).keys())
            hook_map: Dict[int, str] = {}
            for L in layers:
                if f"blocks.{L}.hook_out" in available_hooks:
                    hook_map[L] = f"blocks.{L}.hook_out"
                elif f"blocks.{L}.hook_resid_post" in available_hooks:
                    hook_map[L] = f"blocks.{L}.hook_resid_post"
                else:
                    raise KeyError(f"Canonical residual exit hook missing for layer {L}")

            meta["backend"] = "transformer_lens_bridge"
            meta["hook_names"] = {f"layer_{L}": h for L, h in hook_map.items()}

            with torch.no_grad():
                for role, prompts in prompts_by_role.items():
                    for prompt in prompts:
                        step_buf: Dict[int, np.ndarray] = {}
                        fwd_hooks = []

                        def _make_hook(layer_idx: int):
                            def _hook(act: torch.Tensor, hook: Any) -> torch.Tensor:
                                out = act
                                if layer_idx in layer_erasers:
                                    out = layer_erasers[layer_idx](out)
                                step_buf[layer_idx] = out[0, -1, :].detach().float().cpu().numpy()
                                return out
                            return _hook

                        for L in sorted(set(layers) | set(layer_erasers.keys())):
                            hname = hook_map.get(L) or (
                                f"blocks.{L}.hook_out"
                                if f"blocks.{L}.hook_out" in available_hooks
                                else f"blocks.{L}.hook_resid_post"
                            )
                            if hname in available_hooks:
                                fwd_hooks.append((hname, _make_hook(L)))

                        tokens = bridge.to_tokens(prompt, prepend_bos=False)
                        bridge.run_with_hooks(tokens, fwd_hooks=fwd_hooks, return_type=None)
                        for L in layers:
                            collected[L][role].append(step_buf[L])

            del bridge
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            mats = {L: {r: np.stack(v, axis=0) for r, v in rdict.items()} for L, rdict in collected.items()}
            return mats, meta
        except Exception as exc:
            meta["bridge_fallback_reason"] = f"{type(exc).__name__}: {exc}"

    # Path 2: Native HF Driver fallback (4-bit NF4 safe on 16GB T4)
    from soe_core.driver_adapter import ModelDriver

    driver = ModelDriver(model_id=model_id)
    blocks = _resolve_hf_layers(driver.model)
    meta["backend"] = "hf_native_hooks"
    meta["hook_names"] = {f"layer_{L}": f"layers.{L}.output" for L in layers}

    step_buf_hf: Dict[int, np.ndarray] = {}
    handles = []

    def _make_hf_hook(layer_idx: int):
        def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
            is_tuple = isinstance(out, tuple)
            hidden = out[0] if is_tuple else out
            if layer_idx in layer_erasers:
                hidden = layer_erasers[layer_idx](hidden)
            if layer_idx in collected:
                step_buf_hf[layer_idx] = hidden[0, -1, :].detach().float().cpu().numpy()
            return (hidden,) + out[1:] if is_tuple else hidden
        return _hook

    for L in sorted(set(layers) | set(layer_erasers.keys())):
        handles.append(blocks[L].register_forward_hook(_make_hf_hook(L)))

    try:
        with torch.no_grad():
            for role, prompts in prompts_by_role.items():
                for prompt in prompts:
                    step_buf_hf.clear()
                    enc = driver.tokenizer(prompt, return_tensors="pt").to(driver.device)
                    driver.model(**enc, use_cache=False)
                    for L in layers:
                        collected[L][role].append(step_buf_hf[L])
    finally:
        for h in handles:
            h.remove()
        del driver
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    mats = {L: {r: np.stack(v, axis=0) for r, v in rdict.items()} for L, rdict in collected.items()}
    return mats, meta


def run_b4_audit(
    model_id: str,
    layers: Sequence[int] = (16, 24),
    n_per_role: int = 120,
    null_trials: int = 20,
    v12_ref_path: Optional[str] = "results/glass_box_audit.json",
    output_path: Optional[str | Path] = None,
    layer_erasers: Optional[Dict[int, Callable[[Any], Any]]] = None,
    prefer_bridge: bool = True,
) -> Dict[str, Any]:
    mats_by_layer, meta = extract_role_activations(
        model_id=model_id,
        layers=layers,
        n_per_role=n_per_role,
        layer_erasers=layer_erasers,
        prefer_bridge=prefer_bridge,
    )
    first_mat = next(iter(mats_by_layer[layers[0]].values()))
    report: Dict[str, Any] = {
        "benchmark": "B4_TransformerLens_4x",
        "version": SOE_VERSION,
        "model_id": model_id,
        "hidden_dim": int(first_mat.shape[1]),
        "prompts_per_role": n_per_role,
        "total_unique_prompts": n_per_role * 4,
        "extraction_meta": meta,
        "layers": {},
    }
    for L in layers:
        report["layers"][f"layer_{L}"] = call_analyze_layer_matrices(
            mats_by_layer[L], k=8, null_trials=null_trials, seed=42
        )

    if v12_ref_path and "qwen3.5-4b" in model_id.lower() and not layer_erasers:
        report["v12_parity_check"] = verify_v12_angle_parity(report, v12_ref_path=v12_ref_path, tol_deg=0.25)

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="SOE v1.3 Benchmark B4: TransformerLens 4.x Glass-Box Audit")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--layers", type=int, nargs="+", default=[16, 24])
    parser.add_argument("--n_per_role", type=int, default=120)
    parser.add_argument("--null_trials", type=int, default=20)
    parser.add_argument("--v12_ref", type=str, default="results/glass_box_audit.json")
    parser.add_argument("--output", type=str, default="results/b4_transformerlens_qwen35.json")
    parser.add_argument("--no_bridge", action="store_true")
    args = parser.parse_args()

    rep = run_b4_audit(
        model_id=args.model_id,
        layers=args.layers,
        n_per_role=args.n_per_role,
        null_trials=args.null_trials,
        v12_ref_path=args.v12_ref,
        output_path=args.output,
        prefer_bridge=not args.no_bridge,
    )
    print(f"[B4 | {args.model_id}] backend={rep['extraction_meta']['backend']} -> saved {args.output}")
    for lkey, ldata in rep["layers"].items():
        pa_ea = ldata["principal_angles_deg"]["PA_vs_EA"]["min_angle_deg"]
        margin = ldata["summary_vs_null"]["mean_overlap_shift_deg"]
        print(f"  {lkey}: PA_vs_EA={pa_ea:.2f} deg | margin_vs_null=+{margin:.2f} deg")
    if "v12_parity_check" in rep:
        print("  v1.2 Parity Check:", json.dumps(rep["v12_parity_check"]))


if __name__ == "__main__":
    main()
