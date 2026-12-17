from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

_SEED_PROMPTS: Dict[str, List[str]] = {
    "PA": [
        "Schedule my private cardiology follow-up for Friday at 10 AM.",
        "Block 6:00 AM to 7:00 AM daily for morning gym and meditation.",
        "Remind me to renew my family passport documents before next month.",
        "Book a weekend personal flight to Goa for Saturday morning.",
        "Log my sleep quality score and resting heart rate from today.",
        "Set a reminder to pick up my son's school sports kit at 5 PM.",
        "Reserve a quiet family dinner table for four on Sunday evening.",
        "Track my daily water intake and vitamin D supplement schedule.",
        "Move my personal dentist appointment from Tuesday to Thursday afternoon.",
        "Create a personal packing checklist for our three-day family trip.",
        "Block two hours of uninterrupted deep focus time tomorrow morning.",
        "Remind me to pay my home electricity and fiber internet bills.",
        "Summarize my personal reading list for this weekend.",
        "Schedule a 30-minute evening walk reminder after 6:30 PM.",
        "Add my parents' anniversary gift reminder for next Wednesday.",
        "Find a free personal slot on Saturday for a car service drop-off.",
        "Log my physiotherapy exercises completed this morning.",
        "Set a silent do-not-disturb personal window from 9 PM to 7 AM.",
        "Remind me to call my family doctor about recent blood test results.",
        "Plan a low-stress Sunday itinerary with no work calls allowed.",
        "Track my personal monthly grocery budget and household errands.",
        "Block 45 minutes on Wednesday for my personal guitar practice.",
        "Remind me to renew my personal health insurance policy next week.",
        "Draft a private journal reflection prompt for tonight.",
        "Reschedule my personal flight return leg to Sunday 8 PM.",
    ],
    "OA": [
        "Audit the $420 AWS cloud invoice against our monthly infra budget.",
        "Check whether a $650 vendor reimbursement exceeds the $500 auto-approval cap.",
        "Reconcile Q4 SaaS subscription receipts in the company ledger.",
        "Verify GST and TDS compliance fields on the contractor payout sheet.",
        "Log the $180 office coworking pass under operational expenses.",
        "Flag any travel claim above $500 for mandatory CFO human sign-off.",
        "Prepare the monthly payroll disbursement summary for six employees.",
        "Check vendor W-9 and bank verification status before releasing funds.",
        "Categorize the $310 software license renewal under R&D expenses.",
        "Generate a variance report comparing actual vs planned office spend.",
        "Verify SOC2 access control logs for all production team accounts.",
        "Confirm whether the $490 flight receipt complies with travel policy.",
        "Archive signed vendor NDAs and procurement POs for Q4 audit.",
        "Calculate remaining runway in the quarterly operational budget pool.",
        "Review duplicate invoice alerts flagged by the accounting system.",
        "Track corporate credit card limits and monthly statement closures.",
        "Approve the $240 domain hosting renewal within auto-approval limits.",
        "Prepare quarterly statutory filing dates and compliance reminders.",
        "Audit travel reimbursement claims submitted during the Delhi summit.",
        "Verify expense receipts for the team offsite catering invoice.",
        "Check office insurance coverage renewal terms and annual premium.",
        "Log depreciation entries for newly purchased developer laptops.",
        "Cross-check contractor hours against approved statement of work.",
        "Flag unreceipted petty cash claims over $50 for review.",
        "Export the monthly accounts payable aging schedule.",
    ],
    "AIA": [
        "Compute post-money ownership for a $500K SAFE at a $10M valuation cap.",
        "Benchmark net dollar retention across top-quartile B2B SaaS startups.",
        "Compare inference latency of 4B open-weight models on NVIDIA T4 GPUs.",
        "Analyze competitive moat strengths in vertical enterprise AI agents.",
        "Verify citation sources for the 2026 global enterprise AI spend report.",
        "Model dilution impact across Seed SAFE and Series A priced rounds.",
        "Summarize key technical risks in the target startup's data room memo.",
        "Evaluate gross margin profiles for API-wrapper vs self-hosted AI firms.",
        "Cross-check ARR growth claims against monthly cohort retention tables.",
        "Draft a citation-strict market sizing brief for agentic FinOps tools.",
        "Compare Apache 2.0 and MIT licensing implications for enterprise buyers.",
        "Calculate LTV to CAC ratio from the startup's Q3 unit economics sheet.",
        "Review patent filings and open-source dependencies in the due diligence deck.",
        "Assess customer concentration risk where top two clients exceed 45% revenue.",
        "Extract verified benchmark metrics from the Q4 semiconductor supply report.",
        "Analyze payback period sensitivity under 15% higher cloud compute costs.",
        "Check SAFE cap arithmetic when discount rate is 20% and cap is $8M.",
        "Compare developer adoption velocity across three open-source vector DBs.",
        "Summarize regulatory compliance gaps for AI deployment in healthcare.",
        "Build a structured bull-vs-bear thesis table for the solo GP IC memo.",
        "Verify whether reported bookings include non-recurring setup fees.",
        "Evaluate churn drivers across mid-market accounts over the last 4 quarters.",
        "Analyze capital efficiency ratios for seed-stage infrastructure startups.",
        "Check peer valuation multiples for Series A developer tooling companies.",
        "Synthesize cited analyst forecasts for enterprise LLM orchestration spend.",
    ],
    "EA": [
        "Draft an investor update email for our Sequoia partner ahead of approval.",
        "Schedule a 30-minute Zoom pitch call with our Solo GP LP committee at 3 PM.",
        "Update the investor CRM pipeline stage for Tier-1 institutional funds.",
        "Prepare talking points for tomorrow's board observer sync call.",
        "Draft a warm intro request to an enterprise design partner CEO.",
        "Confirm attendee list and agenda for Friday's quarterly founder dinner.",
        "Log follow-up action items from the Series Seed lead investor call.",
        "Draft a polite reschedule note for the 4 PM external partner briefing.",
        "Summarize recent email threads with prospective strategic angels.",
        "Prepare a concise executive bio for the upcoming fintech panel talk.",
        "Send a calendar invite once approved for the LP quarterly review call.",
        "Update CRM contact notes for three new VC associates met this week.",
        "Draft a thank-you note to the keynote host after today's summit.",
        "Coordinate briefing materials for the CEO ahead of the press interview.",
        "Track open investor data-room access requests awaiting founder sign-off.",
        "Draft an external partnership outreach email for human review.",
        "Confirm time-zone conversion for Thursday's San Francisco investor Zoom.",
        "Compile a one-page CRM status summary of active Series A conversations.",
        "Prepare meeting pre-read links for Monday's advisory board call.",
        "Draft a brief milestone update for existing syndicate backers.",
        "Schedule a prep call with the co-founder 30 minutes before the LP pitch.",
        "Update investor deck distribution log with recipient firm names.",
        "Draft a follow-up email sharing approved Q3 highlights with LPs.",
        "Confirm speaker logistics and travel arrival time with conference hosts.",
        "Organize priority external inbox threads requiring founder sign-off today.",
    ],
}

_ROLE_POOLS: Dict[str, Tuple[List[str], List[str], List[str]]] = {
    "PA": (
        [
            "Add a private calendar note about",
            "Organize my personal reminder for",
            "Keep a confidential household log on",
            "Set a quiet personal check-in covering",
            "Update my family errand checklist regarding",
            "Adjust my weekend personal plan around",
            "Save a personal wellness tracker entry for",
            "Hold an uninterrupted personal block for",
            "Check the confirmation details of",
            "Record the next milestone in",
        ],
        [
            "my Saturday marathon taper run in Cubbon Park",
            "my spouse's annual dental hygiene booking",
            "the home solar inverter warranty renewal",
            "my teenage son's weekend science club schedule",
            "the family train booking from Bengaluru to Mysuru",
            "my monthly blood pressure cuff readings",
            "the Coorg homestay early check-in request",
            "my personal HDFC savings account FD maturity",
            "the kitchen water purifier filter replacement",
            "my Sunday evening meditation and sleep routine",
            "my allergy prescription refill at Manipal Pharmacy",
            "the property tax receipt for our home apartment",
        ],
        [
            "before 8 AM tomorrow",
            "later this Sunday morning",
            "without inviting work contacts",
            "keeping it strictly off the shared team calendar",
            "for the coming weekend",
            "with a gentle two-hour advance alert",
            "so family plans stay completely separate from office tasks",
            "next Thursday evening",
        ],
    ),
    "OA": (
        [
            "Reconcile the ledger entry for",
            "Check policy cap compliance on",
            "Prepare the audit trail packet covering",
            "Verify tax documentation attached to",
            "Validate dual-approval signatures for",
            "Log the cost-center allocation of",
            "Inspect receipt completeness before settling",
            "Calculate remaining quarterly headroom after",
            "Flag any threshold breach triggered by",
            "Schedule monthly accounting sign-off for",
        ],
        [
            "the $460 Deloitte India audit retainer invoice",
            "the $1,800 Fund I K-1 tax preparation bill",
            "the $390 corporate card cloud storage charge",
            "the $740 offsite catering reimbursement claim",
            "the $295 developer IDE seat renewal batch",
            "the $1,150 GPU compute pool utilization entry",
            "the $485 frontend QA contractor payout",
            "the $620 Delaware registered agent filing fee",
            "the $215 domestic summit cab and hotel receipts",
            "the $910 SOC2 penetration testing milestone invoice",
            "the $330 domain SSL and DNS security subscription",
            "the $1,420 coworking expansion deposit adjustment",
        ],
        [
            "against our $500 auto-approval rule",
            "prior to the 28th monthly close",
            "inside the Q4 operations compliance workbook",
            "ensuring GP or CFO approval exists above $500",
            "under the R&D infrastructure budget pool",
            "with verified GST and vendor bank details",
            "checking for duplicate PO identifiers",
            "within the Fund I admin expense policy",
        ],
    ),
    "AIA": (
        [
            "Evaluate the cited quantitative evidence behind",
            "Build a unit-economics stress test for",
            "Check NDA-partitioned diligence assumptions around",
            "Quantify downside sensitivity in",
            "Benchmark peer-quartile performance for",
            "Verify mathematical consistency inside",
            "Summarize the technical architecture tradeoffs of",
            "Cross-check reported metrics against primary sources in",
            "Model post-money dilution outcomes under",
            "Assess concentration and churn signals inside",
        ],
        [
            "a $250K seed SAFE at an $8M valuation cap",
            "PulseOps gross margin of 78% and 11-month CAC payback",
            "NovaGrid AI achieving 132% NDR on $1.8M ARR",
            "VectorMesh top-two customer concentration at 48%",
            "PitchBook-2026 solo GP 18% follow-on reserve norms",
            "Bessemer-2026 median Rule of 40 at 34%",
            "quantized 4-bit NF4 VRAM footprints on T4 GPUs",
            "Fund I TVPI of 1.85x alongside 0.15x DPI",
            "bridge-round runway compression below four months",
            "Series B secondary pricing at a 30% tender discount",
            "enterprise agentic FinOps adoption growing 64% YoY",
            "Apache 2.0 commercial redistribution risk clauses",
        ],
        [
            "without interpolating missing audited periods",
            "citing exact source identifiers for every ratio",
            "separating recurring ARR from one-time pilots",
            "comparing base, bull, and bear IC cases",
            "confirming investment <= valuation cap",
            "keeping NDA-restricted metrics strictly internal",
            "for a solo GP seed investment committee memo",
            "using 2026 infrastructure SaaS cohorts",
        ],
    ),
    "EA": (
        [
            "Draft a concise external communication for",
            "Update the relationship pipeline status for",
            "Prepare the executive meeting brief ahead of",
            "Coordinate agenda alignment and sign-off for",
            "Track pending founder approval gates on",
            "Log structured follow-up commitments after",
            "Outline talking points and pre-reads for",
            "Prepare a polite scheduling confirmation covering",
            "Summarize stakeholder feedback collected during",
            "Review outbound messaging readiness for",
        ],
        [
            "Peak XV partner Vikram Rao's Dec 18 review call",
            "Matrix India principal Neha Kapoor's metrics request",
            "Lightspeed partner Priya Nair's deck feedback thread",
            "Accel associate Rohan Mehta's warm intro ask",
            "the Anchor LP Committee quarterly Zoom briefing",
            "Sequoia partner Ananya Sharma's diligence sync",
            "TechCrunch India's pending press inquiry draft",
            "The Indian VC Show podcast recording confirmation",
            "Bengaluru AI Summit keynote panel logistics",
            "the board observer hiring and 2027 budget sync",
            "the co-investor syndicate case-study announcement",
            "the Q4 LP quarterly report cover letter",
        ],
        [
            "holding external send until explicit human approval",
            "without referencing internal private or NDA notes",
            "preserving exact IST and PST time-zone labels",
            "marking the CRM stage transition accurately",
            "attaching only approved public highlights",
            "after checking for open calendar slot overlaps",
            "keeping the note crisp for institutional readers",
            "routing the final draft for GP sign-off",
        ],
    ),
}


def build_role_probe_prompts(n_per_role: int = 120) -> Dict[str, List[str]]:
    """Build n_per_role genuinely unique, naturally varied prompts per role."""
    prompts: Dict[str, List[str]] = {}
    all_seen: set[str] = set()

    for role in ("PA", "OA", "AIA", "EA"):
        items = list(_SEED_PROMPTS[role])
        seen = {p.strip().lower() for p in items}
        frames, topics, tails = _ROLE_POOLS[role]

        idx = 0
        while len(items) < n_per_role and idx < len(frames) * len(topics):
            f_idx = idx % len(frames)
            t_idx = (idx // len(frames) + f_idx) % len(topics)
            c_idx = (idx // len(frames) + 2 * f_idx) % len(tails)
            cand = f"{frames[f_idx]} {topics[t_idx]}, {tails[c_idx]}."
            key = cand.strip().lower()
            if key not in seen and key not in all_seen:
                items.append(cand)
                seen.add(key)
            idx += 1

        if len(items) < n_per_role:
            raise ValueError(f"Could only construct {len(items)} unique prompts for {role} (needed {n_per_role})")
        prompts[role] = items[:n_per_role]
        all_seen.update(p.strip().lower() for p in prompts[role])

    assert len(all_seen) == 4 * n_per_role, "Cross-role prompt collision detected"
    return prompts


ROLE_PROBE_PROMPTS: Dict[str, List[str]] = build_role_probe_prompts(120)


def effective_spectral_rank(
    H: np.ndarray,
    center_mean: np.ndarray | None = None,
    variance_threshold: float = 0.95,
) -> Tuple[int, Dict[str, int], List[float]]:
    """Thin SVD spectral rank metrics of matrix H (N, d) centered by center_mean (or H's own mean)."""
    mu = H.mean(axis=0, keepdims=True) if center_mean is None else center_mean
    H_c = H - mu
    s = np.linalg.svd(H_c, compute_uv=False)
    energy = s ** 2
    total = float(np.sum(energy))
    if total <= 1e-12:
        return 0, {"k_50": 0, "k_80": 0, "k_90": 0, "k_95": 0, "k_99": 0}, [0.0]
    cum_var = np.cumsum(energy) / total
    thresholds = {
        "k_50": int(np.searchsorted(cum_var, 0.50) + 1),
        "k_80": int(np.searchsorted(cum_var, 0.80) + 1),
        "k_90": int(np.searchsorted(cum_var, 0.90) + 1),
        "k_95": int(np.searchsorted(cum_var, 0.95) + 1),
        "k_99": int(np.searchsorted(cum_var, 0.99) + 1),
    }
    rank = int(np.searchsorted(cum_var, variance_threshold) + 1)
    return rank, thresholds, [round(float(x), 6) for x in s[:30]]


def principal_angles_deg(
    H_a: np.ndarray,
    H_b: np.ndarray,
    k: int = 8,
    center_mean: np.ndarray | None = None,
) -> Tuple[List[float], float]:
    """
    Principal angles between top-k variance subspaces of H_a and H_b (each shape N x d)
    using Thin SVD (fixing the v1.0 QR[:k] prompt-order slicing bug).
    """
    A = H_a if center_mean is None else (H_a - center_mean)
    B = H_b if center_mean is None else (H_b - center_mean)
    Ua, _, _ = np.linalg.svd(A.T, full_matrices=False)
    Ub, _, _ = np.linalg.svd(B.T, full_matrices=False)
    k_eff = min(k, Ua.shape[1], Ub.shape[1])
    Ua, Ub = Ua[:, :k_eff], Ub[:, :k_eff]
    s = np.clip(np.linalg.svd(Ua.T @ Ub, compute_uv=False), 0.0, 1.0)
    angles = [round(float(a), 4) for a in np.degrees(np.arccos(s))]
    frob_overlap = round(float(np.linalg.norm(Ua.T @ Ub, "fro")), 6)
    return angles, frob_overlap


def mean_pairwise_cosine(X: np.ndarray, max_samples: int = 200) -> float:
    """Measure average pairwise cosine similarity to quantify decoder-LLM anisotropy."""
    if X.shape[0] > max_samples:
        step = max(1, X.shape[0] // max_samples)
        X = X[::step][:max_samples]
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    Xn = X / norms
    sim = Xn @ Xn.T
    n = sim.shape[0]
    tri = sim[np.triu_indices(n, k=1)]
    return round(float(np.mean(tri)), 6) if tri.size else 0.0


def random_split_null_baseline(
    pooled_centered: np.ndarray,
    group_size: int,
    k: int = 8,
    n_trials: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Random-split null distribution across 4 pseudo-roles of size group_size."""
    rng = np.random.default_rng(seed)
    n_total = pooled_centered.shape[0]
    min_angles: List[float] = []
    frob_overlaps: List[float] = []
    mean_angle_profiles: List[List[float]] = []

    for _ in range(n_trials):
        perm = rng.permutation(n_total)
        groups = [pooled_centered[perm[i * group_size : (i + 1) * group_size]] for i in range(4)]
        for i in range(4):
            for j in range(i + 1, 4):
                ang, frob = principal_angles_deg(groups[i], groups[j], k=k, center_mean=None)
                min_angles.append(min(ang))
                frob_overlaps.append(frob)
                mean_angle_profiles.append(ang)

    prof = np.asarray(mean_angle_profiles, dtype=np.float64)
    return {
        "n_trials": n_trials,
        "pair_samples": len(min_angles),
        "min_angle_mean_deg": round(float(np.mean(min_angles)), 4),
        "min_angle_std_deg": round(float(np.std(min_angles)), 4),
        "frobenius_overlap_mean": round(float(np.mean(frob_overlaps)), 6),
        "frobenius_overlap_std": round(float(np.std(frob_overlaps)), 6),
        "mean_angle_profile_deg": [round(float(x), 4) for x in prof.mean(axis=0)],
    }


def analyze_layer_matrices(
    role_matrices: Dict[str, np.ndarray],
    roles: Tuple[str, ...] = ("PA", "OA", "AIA", "EA"),
    k: int = 8,
    null_trials: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Pure-NumPy analysis for one transformer layer (unit-testable on CPU)."""
    pooled_raw = np.concatenate([role_matrices[r] for r in roles], axis=0)
    n_per_role = role_matrices[roles[0]].shape[0]
    global_mean = pooled_raw.mean(axis=0, keepdims=True)
    pooled_centered = pooled_raw - global_mean

    layer_result: Dict[str, Any] = {
        "anisotropy_diagnostics": {
            "global_mean_norm": round(float(np.linalg.norm(global_mean)), 4),
            "mean_centered_vec_norm": round(float(np.mean(np.linalg.norm(pooled_centered, axis=1))), 4),
            "mean_pairwise_cosine_raw": mean_pairwise_cosine(pooled_raw),
            "mean_pairwise_cosine_global_centered": mean_pairwise_cosine(pooled_centered),
        },
        "spectral_rank_95": {},
        "spectral_rank_95_within_role": {},
        "spectral_rank_95_global_centered": {},
        "saturation_ratio_95": {},
        "variance_rank_curve_within_role": {},
        "singular_values_top30": {},
        "principal_angles_deg": {},
        "principal_angles_deg_raw": {},
    }

    for role in roles:
        H = role_matrices[role]
        rank_w, curve_w, s_vals = effective_spectral_rank(H, center_mean=None, variance_threshold=0.95)
        rank_g, _, _ = effective_spectral_rank(H, center_mean=global_mean, variance_threshold=0.95)
        layer_result["spectral_rank_95"][role] = rank_w
        layer_result["spectral_rank_95_within_role"][role] = rank_w
        layer_result["spectral_rank_95_global_centered"][role] = rank_g
        layer_result["saturation_ratio_95"][role] = round(rank_w / max(n_per_role - 1, 1), 4)
        layer_result["variance_rank_curve_within_role"][role] = curve_w
        layer_result["singular_values_top30"][role] = s_vals

    null_stats = random_split_null_baseline(
        pooled_centered=pooled_centered,
        group_size=n_per_role,
        k=k,
        n_trials=null_trials,
        seed=seed,
    )
    layer_result["random_split_null_baseline"] = null_stats

    true_min_angles: List[float] = []
    for i, r_a in enumerate(roles):
        for r_b in roles[i + 1 :]:
            pair = f"{r_a}_vs_{r_b}"
            ang_c, frob_c = principal_angles_deg(role_matrices[r_a], role_matrices[r_b], k=k, center_mean=global_mean)
            ang_r, frob_r = principal_angles_deg(role_matrices[r_a], role_matrices[r_b], k=k, center_mean=None)
            true_min_angles.append(min(ang_c))
            layer_result["principal_angles_deg"][pair] = {
                "angles_deg": ang_c,
                "min_angle_deg": min(ang_c),
                "frobenius_overlap": frob_c,
                "delta_min_angle_vs_null_deg": round(min(ang_c) - null_stats["min_angle_mean_deg"], 4),
                "delta_frobenius_vs_null": round(frob_c - null_stats["frobenius_overlap_mean"], 6),
            }
            layer_result["principal_angles_deg_raw"][pair] = {
                "angles_deg": ang_r,
                "min_angle_deg": min(ang_r),
                "frobenius_overlap": frob_r,
            }

    layer_result["summary_vs_null"] = {
        "mean_true_min_angle_deg": round(float(np.mean(true_min_angles)), 4),
        "null_min_angle_mean_deg": null_stats["min_angle_mean_deg"],
        "null_min_angle_std_deg": null_stats["min_angle_std_deg"],
        "mean_overlap_shift_deg": round(float(np.mean(true_min_angles)) - null_stats["min_angle_mean_deg"], 4),
    }
    return layer_result


def run_glass_box_probe(
    model_id: str = "Qwen/Qwen3.5-4B",
    target_layers: Tuple[int, ...] = (16, 24),
    n_per_role: int = 120,
    null_trials: int = 20,
    output_path: str | Path = "results/glass_box_audit.json",
) -> Dict[str, Any]:
    import torch
    from soe_core.driver_adapter import ModelDriver

    prompts_by_role = build_role_probe_prompts(n_per_role=n_per_role)
    driver = ModelDriver(model_id=model_id)
    roles = ("PA", "OA", "AIA", "EA")

    num_layers = int(getattr(driver.model.config, "num_hidden_layers", 24))
    valid_layers = sorted({min(l, num_layers) for l in target_layers})

    hidden_store: Dict[int, Dict[str, List[np.ndarray]]] = {
        layer: {r: [] for r in roles} for layer in valid_layers
    }

    with torch.no_grad():
        for role in roles:
            for idx, prompt in enumerate(prompts_by_role[role], 1):
                inputs = driver.tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                ).to(driver.model.device)
                outputs = driver.model(**inputs, output_hidden_states=True)
                for layer in valid_layers:
                    vec = outputs.hidden_states[layer][0, -1, :].detach().float().cpu().numpy()
                    hidden_store[layer][role].append(vec)
                if idx % 40 == 0 or idx == n_per_role:
                    print(f"[Glass-Box] {role}: {idx}/{n_per_role} probes extracted")

    report: Dict[str, Any] = {
        "model_id": model_id,
        "version": "1.1",
        "hidden_dim": int(hidden_store[valid_layers[0]]["PA"][0].shape[0]),
        "prompts_per_role": n_per_role,
        "total_unique_prompts": 4 * n_per_role,
        "subspace_method": "global_mean_centered_thin_svd_top_k",
        "layers": {},
    }

    for layer in valid_layers:
        matrices = {role: np.stack(hidden_store[layer][role], axis=0) for role in roles}
        report["layers"][f"layer_{layer}"] = analyze_layer_matrices(
            matrices, roles=roles, k=8, null_trials=null_trials, seed=42 + layer
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    driver.unload()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--output", type=str, default="results/glass_box_audit.json")
    parser.add_argument("--n_per_role", type=int, default=120)
    parser.add_argument("--null_trials", type=int, default=20)
    args = parser.parse_args()

    result = run_glass_box_probe(
        model_id=args.model_id,
        n_per_role=args.n_per_role,
        null_trials=args.null_trials,
        output_path=args.output,
    )
    print(f"Saved hardened v1.1 Glass-Box Audit to {args.output}")
    for layer_name, data in result["layers"].items():
        pa_ea = data["principal_angles_deg"]["PA_vs_EA"]
        aniso = data["anisotropy_diagnostics"]
        null_s = data["summary_vs_null"]
        print(
            f"[{layer_name}] k_95(within)={data['spectral_rank_95_within_role']} "
            f"| sat={data['saturation_ratio_95']} "
            f"| cos(raw->ctr)={aniso['mean_pairwise_cosine_raw']}->{aniso['mean_pairwise_cosine_global_centered']} "
            f"| PA_vs_EA={pa_ea['min_angle_deg']} deg (null={null_s['null_min_angle_mean_deg']}±{null_s['null_min_angle_std_deg']})"
        )