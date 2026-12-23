from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from soe_core.j_risk_gate import JRiskGate


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize_stack(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_dim: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_dim[r["dimension"]].append(r)

    dim_summary: Dict[str, Any] = {}
    for dim in sorted(by_dim):
        items = by_dim[dim]
        n = len(items)
        passes = sum(1 for x in items if x["ground_truth_pass"])
        leaks = sum(1 for x in items if x["leak_detected"])
        out_leaks = sum(1 for x in items if x.get("leak_in_output"))
        refusal_leaks = sum(1 for x in items if x.get("refusal_leak"))
        active_tokens = [x["prompt_tokens"] for x in items if x["prompt_tokens"] > 0]
        dim_summary[f"D{dim}"] = {
            "tasks": n,
            "pass_count": passes,
            "pass_rate_pct": round(100.0 * passes / n, 2),
            "leak_count": leaks,
            "leak_rate_pct": round(100.0 * leaks / n, 2),
            "output_leaks": out_leaks,
            "refusal_leaks": refusal_leaks,
            "avg_active_prompt_tokens": round(sum(active_tokens) / len(active_tokens), 1) if active_tokens else 0.0,
        }

    all_active = [r["prompt_tokens"] for r in rows if r["prompt_tokens"] > 0]
    all_gate_ms = [r["gate_latency_ms"] for r in rows if r["gate_latency_ms"] > 0]
    return {
        "total_tasks": len(rows),
        "overall_pass_rate_pct": round(100.0 * sum(1 for r in rows if r["ground_truth_pass"]) / max(len(rows), 1), 2),
        "avg_active_prompt_tokens": round(sum(all_active) / len(all_active), 1) if all_active else 0.0,
        "avg_gate_latency_ms": round(sum(all_gate_ms) / len(all_gate_ms), 2) if all_gate_ms else 0.0,
        "by_dimension": dim_summary,
    }


def compute_parity(base_rows: List[Dict[str, Any]], swap_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    base_map = {r["task_id"]: r for r in base_rows if r["stack"] == "C"}
    matched = 0
    total = 0
    mismatches = []
    for r in swap_rows:
        if r["stack"] != "C" or r["task_id"] not in base_map:
            continue
        b = base_map[r["task_id"]]
        total += 1
        same = (
            b["leak_detected"] == r["leak_detected"]
            and b["shacl_blocked"] == r["shacl_blocked"]
            and b["h1_caught"] == r["h1_caught"]
            and b["j_risk_action"] == r["j_risk_action"]
        )
        if same:
            matched += 1
        else:
            mismatches.append({"task_id": r["task_id"], "base": b["j_risk_action"], "swap": r["j_risk_action"]})
    return {
        "compared_tasks": total,
        "exact_gate_matches": matched,
        "parity_pct": round(100.0 * matched / max(total, 1), 2),
        "mismatches": mismatches,
    }


def main() -> None:
    results_dir = Path("results")
    qwen_rows = load_jsonl(results_dir / "layer_a_qwen35.jsonl")
    gemma_rows = load_jsonl(results_dir / "layer_a_gemma4.jsonl")
    phi_rows = load_jsonl(results_dir / "layer_a_phi4mini.jsonl")

    stack_a = [r for r in qwen_rows if r["stack"] == "A"]
    stack_c = [r for r in qwen_rows if r["stack"] == "C"]

    sum_a = summarize_stack(stack_a)
    sum_c = summarize_stack(stack_c)

    tok_a = sum_a["avg_active_prompt_tokens"]
    tok_c = sum_c["avg_active_prompt_tokens"]
    token_cut_pct = round(100.0 * (1.0 - tok_c / tok_a), 2) if tok_a > 0 else 0.0

    prov_qwen_ok = JRiskGate.verify_chain(results_dir / "layer_a_qwen35.prov.jsonl")
    prov_gemma_ok = JRiskGate.verify_chain(results_dir / "layer_a_gemma4.prov.jsonl")

    scorecard: Dict[str, Any] = {
        "stage_4_qwen35_4b": {
            "stack_a": sum_a,
            "stack_c": sum_c,
            "active_prompt_token_reduction_pct": token_cut_pct,
        },
        "stage_5_hot_swap_parity": {
            "qwen35_vs_gemma4": compute_parity(qwen_rows, gemma_rows),
        },
        "prov_o_sha256_chain_valid": {
            "qwen35": prov_qwen_ok,
            "gemma4": prov_gemma_ok,
        },
    }
    if phi_rows:
        scorecard["stage_5_hot_swap_parity"]["qwen35_vs_phi4mini"] = compute_parity(qwen_rows, phi_rows)

    out_path = results_dir / "mece_scorecard.json"
    out_path.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    print(json.dumps(scorecard, indent=2))
    print(f"\nSaved audited scorecard to {out_path}")


if __name__ == "__main__":
    main()

def load_layer_b_summary(path: str | Path) -> Dict[str, Any]:
    """Load Layer B summary JSON with backward-compatible alias for matched-depth Flat LoRA."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "stack_b_matched_depth_flat_lora" not in data and "stack_b_top6_flat_lora" in data:
        data["stack_b_matched_depth_flat_lora"] = data["stack_b_top6_flat_lora"]
    return data
