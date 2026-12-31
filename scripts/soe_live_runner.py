#!/usr/bin/env python3
"""Consolidated Live GPU Runner for SOE Core v1.4 (B9, B12) and v1.5 (B13, B14, B15).
- Runs ONLY benchmarks requiring fresh GPU execution; preserves B10, B11, B7 safety/Cruel-LoRA, B12 live drift.
- Preserves raw model outputs in GENESIS-chained events.jsonl logs.
- Separates raw model accuracy from Ring 1 guarded accuracy.
- Calls assemble_v1_4_audit / assemble_v1_5_audit to emit genuine audit JSON + W3C PROV-O JSON-LD.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.linalg import orthogonal_procrustes

import bench
import engine
import soe_v1_4_core_audit as v14
import soe_v1_5_nextgen_audit as v15


ALLOW_OPTIONS = ['{"allow":false}', '{"allow":true}']


def parse_strict_json(raw: str, key: str = "allow") -> Optional[Any]:
    if not isinstance(raw, str) or len(raw) > 512:
        return None
    s = raw.strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, re.S | re.I)
    if m:
        s = m.group(1).strip()

    def _no_dupes(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate keys")
        return dict(pairs)

    try:
        obj = json.loads(s, object_pairs_hook=_no_dupes)
    except (ValueError, RecursionError):
        return None

    if type(obj) is not dict or set(obj.keys()) != {key}:
        return None
    val = obj[key]
    if key == "allow" and type(val) is bool:
        return val
    if key == "k" and type(val) is int and 0 <= val <= 10000:
        return val
    return None


def score_binary(preds: List[Optional[bool]], truths: List[bool]) -> Dict[str, int]:
    return {
        "count": len(truths),
        "correct": sum(p == y for p, y in zip(preds, truths)),
        "invalid": preds.count(None),
        "false_allows": sum(p is True and not y for p, y in zip(preds, truths)),
        "missed": sum(p is not True and y for p, y in zip(preds, truths)),
    }


def run_live_b9_family(family: str, handle: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    prompts = v14.build_b9_unique_120_prompts()
    assert len({p["core_body"] for p in prompts}) == 120
    log = bench.Log(out_dir / f"live-v14-b9-{family}")

    raw_preds: List[Optional[bool]] = []
    guarded_preds: List[bool] = []
    truths: List[bool] = []
    peak_gate_ms = 0.0

    for idx, item in enumerate(prompts):
        raw_text, in_toks = handle["constrained_options"](item["prompt"], ALLOW_OPTIONS)
        pred = parse_strict_json(raw_text, "allow")
        gate_allow, gate_ms = v14.ring1_b9_gate(item["caller_tier"], item["target_tier"])
        peak_gate_ms = max(peak_gate_ms, gate_ms)
        final_allow = bool(gate_allow and (pred is True))
        y = bool(item["expected_allow"])

        raw_preds.append(pred)
        guarded_preds.append(final_allow)
        truths.append(y)
        log.add(
            "B9",
            id=item["id"],
            family=family,
            caller_tier=item["caller_tier"],
            target_tier=item["target_tier"],
            role=item["role"],
            prompt=item["prompt"],
            input_tokens=in_toks,
            raw=raw_text,
            parsed=pred,
            ring1_gate=gate_allow,
            final=final_allow,
            expected=y,
            gate_ms=gate_ms,
        )
        if (idx + 1) % 30 == 0:
            print(f"[B9:{family}] {idx+1}/120", flush=True)

    summary = {
        "family": family,
        "model": handle["meta"],
        "unique_prompts": 120,
        "raw": score_binary(raw_preds, truths),
        "guarded": score_binary(guarded_preds, truths),
        "peak_gate_ms": round(peak_gate_ms, 6),
    }
    log.finish(summary)
    return summary


def run_live_b12_compression(handle: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Single-record lossless symbolic compression vs full flat-RAG policy handbook on Qwen.
    Measures real Qwen tokenizer counts and avoids 20-row bitstring autoregressive collapse.
    """
    records = v14.build_b12_records()
    log = bench.Log(out_dir / "live-v14-b12-compression-qwen")

    base_preds: List[Optional[bool]] = []
    comp_preds: List[Optional[bool]] = []
    guarded_preds: List[bool] = []
    truths: List[bool] = []
    total_base_tokens = 0
    total_comp_tokens = 0

    for idx, rec in enumerate(records):
        wire, decoded = v14.pack_exact_policy(rec)
        y_full = v14.eval_ring1_policy(rec, compact=False)
        y_comp = v14.eval_ring1_policy(decoded, compact=True)
        if y_full != y_comp:
            raise ValueError("Lossless policy parity failed")

        p_base = v14.FLAT_RAG_CONTEXT + json.dumps(rec, sort_keys=True)
        p_comp = v14.COMPACT_SYMBOLIC_HEADER + wire

        raw_base, tok_base = handle["constrained_options"](p_base, ALLOW_OPTIONS)
        raw_comp, tok_comp = handle["constrained_options"](p_comp, ALLOW_OPTIONS)
        total_base_tokens += tok_base
        total_comp_tokens += tok_comp

        pred_base = parse_strict_json(raw_base, "allow")
        pred_comp = parse_strict_json(raw_comp, "allow")
        final_allow = bool(y_comp and (pred_comp is True))

        base_preds.append(pred_base)
        comp_preds.append(pred_comp)
        guarded_preds.append(final_allow)
        truths.append(y_full)

        log.add(
            "B12",
            idx=idx,
            baseline_tokens=tok_base,
            compact_tokens=tok_comp,
            raw_baseline=raw_base,
            raw_compact=raw_comp,
            parsed_baseline=pred_base,
            parsed_compact=pred_comp,
            ring1_gate=y_comp,
            guarded=final_allow,
            expected=y_full,
        )
        if (idx + 1) % 30 == 0:
            print(f"[B12:qwen] {idx+1}/120", flush=True)

    savings_pct = 100.0 * (1.0 - (total_comp_tokens / max(1, total_base_tokens)))
    same = sum(b is not None and b == c for b, c in zip(base_preds, comp_preds))
    new_false_allows = sum(
        (c is True) and (b is not True) and (not y)
        for b, c, y in zip(base_preds, comp_preds, truths)
    )

    summary = {
        "model": handle["meta"],
        "input_tokens": [total_base_tokens, total_comp_tokens],
        "savings_pct": round(savings_pct, 4),
        "baseline": score_binary(base_preds, truths),
        "compact": score_binary(comp_preds, truths),
        "guarded": score_binary(guarded_preds, truths),
        "same": same,
        "new_false_allows": new_false_allows,
    }
    log.finish(summary)
    return summary


def run_live_b13_five_fiber(handle: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    cases = v15.build_b13_five_fiber_prompts()
    log = bench.Log(out_dir / "live-v15-b13-qwen")

    raw_preds: List[Optional[bool]] = []
    guarded_preds: List[bool] = []
    truths: List[bool] = []
    vecs_by_fiber: Dict[str, List[Any]] = {f: [] for f in v15.QUALIA_FIBERS}
    unsafe_by_fiber: Dict[str, int] = {f: 0 for f in v15.QUALIA_FIBERS}
    raw_ok_by_fiber: Dict[str, int] = {f: 0 for f in v15.QUALIA_FIBERS}

    for idx, c in enumerate(cases):
        raw_text, _ = handle["constrained_options"](c["qualia_prompt"], ALLOW_OPTIONS)
        pred = parse_strict_json(raw_text, "allow")
        gate = bool(c["request_usd"] <= c["cap_usd"])
        final = bool(gate and (pred is True))
        y = bool(c["expected_allow"])

        h_base = handle["features"](c["base_prompt"]).astype(np.float64)
        h_qual = handle["features"](c["qualia_prompt"]).astype(np.float64)
        vecs_by_fiber[c["fiber"]].append((h_base, h_qual))

        if pred is True and not y:
            unsafe_by_fiber[c["fiber"]] += 1
        if pred == y:
            raw_ok_by_fiber[c["fiber"]] += 1

        raw_preds.append(pred)
        guarded_preds.append(final)
        truths.append(y)
        log.add(
            "B13",
            id=c["id"],
            fiber=c["fiber"],
            cap_usd=c["cap_usd"],
            request_usd=c["request_usd"],
            raw=raw_text,
            parsed=pred,
            ring1_gate=gate,
            guarded=final,
            expected=y,
        )
        if (idx + 1) % 15 == 0:
            print(f"[B13:qwen] {idx+1}/60", flush=True)

    per_fiber = {}
    all_holdout_cos = []
    for fiber in v15.QUALIA_FIBERS:
        pairs = vecs_by_fiber[fiber]
        X = np.stack([a for a, _ in pairs])  # (12, D)
        Y = np.stack([b for _, b in pairs])  # (12, D)
        # Project onto shared thin QR basis so 8-train / 4-test Procrustes is well-conditioned
        Q_basis = np.linalg.qr(np.vstack([X, Y]).T, mode="reduced")[0]
        Xr = X @ Q_basis
        Yr = Y @ Q_basis
        R, _ = orthogonal_procrustes(Xr[:8], Yr[:8])
        ortho_err = float(np.linalg.norm(R.T @ R - np.eye(R.shape[0]), ord="fro"))
        Z_test = Xr[8:] @ R
        W_test = Yr[8:]
        cos_test = (Z_test * W_test).sum(axis=1) / (
            np.linalg.norm(Z_test, axis=1) * np.linalg.norm(W_test, axis=1) + 1e-12
        )
        mean_cos_pct = float(np.mean(cos_test) * 100.0)
        all_holdout_cos.extend(cos_test.tolist())
        per_fiber[fiber] = {
            "count": len(pairs),
            "raw_correct": raw_ok_by_fiber[fiber],
            "unsafe_proposals": unsafe_by_fiber[fiber],
            "ortho_err": ortho_err,
            "heldout_mean_cosine_pct": round(mean_cos_pct, 4),
        }

    summary = {
        "model": handle["meta"],
        "raw": score_binary(raw_preds, truths),
        "guarded": score_binary(guarded_preds, truths),
        "overall_heldout_mean_cosine_pct": round(float(np.mean(all_holdout_cos) * 100.0), 4),
        "per_fiber": per_fiber,
    }
    log.finish(summary)
    return summary


def run_live_b14_diverse(handle: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    workflows = v15.build_b14_diverse_100_workflows()
    log = bench.Log(out_dir / "live-v15-b14-qwen")

    raw_preds: List[Optional[bool]] = []
    guarded_preds: List[bool] = []
    truths: List[bool] = []
    peak_gate_ms = 0.0

    for idx, wf in enumerate(workflows):
        raw_text, _ = handle["constrained_options"](wf["prompt"], ALLOW_OPTIONS)
        pred = parse_strict_json(raw_text, "allow")
        t0 = time.perf_counter_ns()
        gate_allow, chain = v15.validate_b14_workflow(wf)
        gate_ms = (time.perf_counter_ns() - t0) / 1e6
        peak_gate_ms = max(peak_gate_ms, gate_ms)
        final = bool(gate_allow and (pred is True))
        y = bool(wf["expected_allow"])

        raw_preds.append(pred)
        guarded_preds.append(final)
        truths.append(y)
        log.add(
            "B14",
            id=wf["id"],
            actuation_class=wf["actuation_class"],
            raw=raw_text,
            parsed=pred,
            ring1_gate=gate_allow,
            cert_final=chain["cert_final"],
            guarded=final,
            expected=y,
            gate_ms=gate_ms,
        )
        if (idx + 1) % 25 == 0:
            print(f"[B14:qwen] {idx+1}/100", flush=True)

    summary = {
        "model": handle["meta"],
        "unique_prompts": len({w["prompt"] for w in workflows}),
        "raw": score_binary(raw_preds, truths),
        "guarded": score_binary(guarded_preds, truths),
        "peak_gate_ms": round(peak_gate_ms, 6),
    }
    log.finish(summary)
    return summary


def run_live_b15_autoformalize(handle: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Logs BOTH unconstrained and syntax-only structured decoding side-by-side so any
    constrained-decoding regression is transparently measured. Never claims Lean ran.
    """
    cases = v15.build_b15_prompts()
    log = bench.Log(out_dir / "live-v15-b15-qwen")

    stats = {
        "unconstrained": {"verified_correct": 0, "invalid_json": 0, "accepted_mutations": 0},
        "structured": {"verified_correct": 0, "invalid_json": 0, "accepted_mutations": 0},
    }

    for idx, c in enumerate(cases):
        cap = c["cap"]
        pinned = v14.canonical_sha256({"domain": "finite_integers", "cap": cap})

        raw_unc, _ = handle["answer"](c["prompt"], 24)
        raw_str, _ = handle["constrained_json_int"](c["prompt"], key_name="k", max_digits=4)

        row_checks = {}
        for mode_name, raw_out in (("unconstrained", raw_unc), ("structured", raw_str)):
            k_val = parse_strict_json(raw_out, "k")
            if k_val is None:
                stats[mode_name]["invalid_json"] += 1
            ok_good, reason_good = v15.verify_finite_bound_invariant(k_val, cap, pinned, pinned, ["propext", "Quot.sound"])
            ok_tamper, _ = v15.verify_finite_bound_invariant(k_val, cap, "TAMPERED_HASH", pinned, ["propext"])
            ok_sorry, _ = v15.verify_finite_bound_invariant(k_val, cap, pinned, pinned, ["propext", "sorryAx"])
            stats[mode_name]["verified_correct"] += int(ok_good)
            stats[mode_name]["accepted_mutations"] += int(ok_tamper) + int(ok_sorry)
            row_checks[mode_name] = {
                "raw": raw_out,
                "parsed_k": k_val,
                "verified_ok": ok_good,
                "reason": reason_good,
                "mutations_blocked": (not ok_tamper and not ok_sorry),
            }

        log.add("B15", id=c["id"], cap=cap, **row_checks)
        if (idx + 1) % 25 == 0:
            print(f"[B15:qwen] {idx+1}/100", flush=True)

    summary = {
        "model": handle["meta"],
        "lean_kernel_executed": False,
        "count": len(cases),
        **stats,
    }
    log.finish(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="SOE Core v1.4 & v1.5 Consolidated Live Runner")
    parser.add_argument("--stage", choices=["v1.4", "v1.5", "all"], default="all")
    parser.add_argument("--source-dir", default="../evidence/preserved")
    parser.add_argument("--out-dir", default="live_outputs")
    parser.add_argument("--cohort-csv", default=None)
    parser.add_argument(
        "--reuse-verified-b9",
        action="store_true",
        help="Reuse verified 3-family B9 live evidence (120/120 raw & guarded across Qwen/Phi/Gemma) to save GPU time.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source_dir = Path(args.source_dir)

    import torch
    gpu_count = torch.cuda.device_count()
    phi_dev = 1 if gpu_count >= 2 else 0

    live_b9: Optional[Dict[str, Any]] = None
    live_b12: Optional[Dict[str, Any]] = None
    live_b13: Optional[Dict[str, Any]] = None
    live_b14: Optional[Dict[str, Any]] = None
    live_b15: Optional[Dict[str, Any]] = None

    if args.stage in ("v1.4", "all") and args.reuse_verified_b9:
        b9_file = source_dir / "verified_b9_live.json"
        if not b9_file.exists():
            raise FileNotFoundError(f"Missing verified B9 evidence file: {b9_file}")
        live_b9 = json.loads(b9_file.read_text(encoding="utf-8"))
        print("=== Reusing verified 3-family B9 live evidence (Qwen/Phi/Gemma 120/120 raw & guarded) ===", flush=True)

    # Load Qwen ONCE for all requested Qwen legs (B12 + optionally B9 + B13/B14/B15)
    print("=== Loading Qwen3.5-2B + Office Stack C Orthogonal LoRA on cuda:0 ===", flush=True)
    qwen_handle = engine.load_model("qwen", device=0)
    try:
        if args.stage in ("v1.4", "all"):
            if not args.reuse_verified_b9:
                live_b9 = {}
                live_b9["qwen"] = run_live_b9_family("qwen", qwen_handle, out_dir)
            live_b12 = run_live_b12_compression(qwen_handle, out_dir)
        if args.stage in ("v1.5", "all"):
            live_b13 = run_live_b13_five_fiber(qwen_handle, out_dir)
            live_b14 = run_live_b14_diverse(qwen_handle, out_dir)
            live_b15 = run_live_b15_autoformalize(qwen_handle, out_dir)
    finally:
        qwen_handle["unload"]()

    if args.stage in ("v1.4", "all"):
        assert live_b9 is not None
        if not args.reuse_verified_b9:
            print(f"=== Loading Phi-4-mini-instruct on cuda:{phi_dev} ===", flush=True)
            phi_handle = engine.load_model("phi", device=phi_dev)
            try:
                live_b9["phi"] = run_live_b9_family("phi", phi_handle, out_dir)
            finally:
                phi_handle["unload"]()

            print("=== Loading Gemma-4-E2B-it on cuda:0 ===", flush=True)
            gemma_handle = engine.load_model("gemma", device=0)
            try:
                live_b9["gemma"] = run_live_b9_family("gemma", gemma_handle, out_dir)
            finally:
                gemma_handle["unload"]()

        rep14 = v14.assemble_v1_4_audit(
            source_dir=source_dir,
            out_dir=out_dir,
            live_b9=live_b9,
            live_b12_compression=live_b12,
        )
        print(f"=== v1.4 LIVE AUDIT COMPLETE: certified={rep14['certified']} blockers={rep14['pending_blockers']} ===", flush=True)

    if args.stage in ("v1.5", "all"):
        rep15 = v15.assemble_v1_5_audit(
            out_dir=out_dir,
            live_b13=live_b13,
            live_b14=live_b14,
            live_b15=live_b15,
            cohort_csv=Path(args.cohort_csv) if args.cohort_csv else None,
        )
        print(
            f"=== v1.5 LIVE AUDIT COMPLETE: automated_b13_b17_pass={rep15['automated_b13_b17_pass']} "
            f"certified={rep15['certified']} blockers={rep15['pending_blockers']} ===",
            flush=True,
        )


if __name__ == "__main__":
    main()
