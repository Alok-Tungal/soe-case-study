from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from soe_core.driver_adapter import ModelDriver

ROLE_PROBE_PROMPTS: Dict[str, List[str]] = {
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


def effective_spectral_rank(H: np.ndarray, variance_threshold: float = 0.95) -> Tuple[int, List[float]]:
    """Compute Thin SVD of centered hidden matrix H (n_samples, d) and 95% variance rank."""
    H_centered = H - H.mean(axis=0, keepdims=True)
    s = np.linalg.svd(H_centered, compute_uv=False)
    energy = s ** 2
    total = float(np.sum(energy))
    if total <= 1e-12:
        return 0, [0.0]
    cum_var = np.cumsum(energy) / total
    rank = int(np.searchsorted(cum_var, variance_threshold) + 1)
    return rank, [round(float(x), 6) for x in s]


def principal_angles_deg(H_a: np.ndarray, H_b: np.ndarray, k: int = 8) -> Tuple[List[float], float]:
    """Exact Principal Angles formula from Stage 2 spec."""
    Qa, _ = np.linalg.qr(H_a.T, mode="reduced")
    Qb, _ = np.linalg.qr(H_b.T, mode="reduced")
    k_eff = min(k, Qa.shape[1], Qb.shape[1])
    Qa, Qb = Qa[:, :k_eff], Qb[:, :k_eff]
    s = np.clip(np.linalg.svd(Qa.T @ Qb, compute_uv=False), 0.0, 1.0)
    angles = [round(float(a), 4) for a in np.degrees(np.arccos(s))]
    frob_overlap = round(float(np.linalg.norm(Qa.T @ Qb, "fro")), 6)
    return angles, frob_overlap


@torch.no_grad()
def run_glass_box_probe(
    model_id: str = "Qwen/Qwen3.5-4B",
    target_layers: Tuple[int, ...] = (16, 24),
    output_path: str | Path = "results/glass_box_audit.json",
) -> Dict:
    driver = ModelDriver(model_id=model_id)
    roles = ("PA", "OA", "AIA", "EA")

    # Determine actual number of transformer layers
    num_layers = int(getattr(driver.model.config, "num_hidden_layers", 24))
    valid_layers = sorted({min(l, num_layers) for l in target_layers})

    hidden_store: Dict[int, Dict[str, List[np.ndarray]]] = {
        layer: {r: [] for r in roles} for layer in valid_layers
    }

    for role in roles:
        for prompt in ROLE_PROBE_PROMPTS[role]:
            inputs = driver.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            ).to(driver.model.device)
            outputs = driver.model(**inputs, output_hidden_states=True)
            for layer in valid_layers:
                # outputs.hidden_states[layer] shape: (1, seq_len, hidden_dim)
                vec = outputs.hidden_states[layer][0, -1, :].detach().float().cpu().numpy()
                hidden_store[layer][role].append(vec)

    report: Dict = {
        "model_id": model_id,
        "hidden_dim": int(hidden_store[valid_layers[0]]["PA"][0].shape[0]),
        "prompts_per_role": 25,
        "layers": {},
    }

    for layer in valid_layers:
        layer_result: Dict = {"spectral_rank_95": {}, "singular_values": {}, "principal_angles_deg": {}}
        matrices: Dict[str, np.ndarray] = {}

        for role in roles:
            H = np.stack(hidden_store[layer][role], axis=0)  # (25, hidden_dim)
            matrices[role] = H
            rank, s_vals = effective_spectral_rank(H, variance_threshold=0.95)
            layer_result["spectral_rank_95"][role] = rank
            layer_result["singular_values"][role] = s_vals

        for i, r_a in enumerate(roles):
            for r_b in roles[i + 1 :]:
                angles, frob = principal_angles_deg(matrices[r_a], matrices[r_b], k=8)
                layer_result["principal_angles_deg"][f"{r_a}_vs_{r_b}"] = {
                    "angles_deg": angles,
                    "min_angle_deg": min(angles),
                    "frobenius_overlap": frob,
                }

        report["layers"][f"layer_{layer}"] = layer_result

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    driver.unload()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--output", type=str, default="results/glass_box_audit.json")
    args = parser.parse_args()

    result = run_glass_box_probe(model_id=args.model_id, output_path=args.output)
    print(f"Saved Glass-Box Audit to {args.output}")
    for layer_name, data in result["layers"].items():
        pa_ea = data["principal_angles_deg"]["PA_vs_EA"]
        print(
            f"[{layer_name}] 95% Ranks: {data['spectral_rank_95']} | "
            f"PA vs EA min angle: {pa_ea['min_angle_deg']} deg | "
            f"Frobenius overlap: {pa_ea['frobenius_overlap']}"
        )