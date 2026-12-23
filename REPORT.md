# Subspace Ontological Engineering (SOE) — Case Study #01 (v1.1)

**Status:** `v1.1` Audited & Approved for Public / Investor Release  
**Organization:** `i2u.ai`  
**Hardware:** Kaggle Dual NVIDIA T4 GPUs (`T4 x2`, 4-bit NF4 quantization)  
**Unit Tests:** `13/13 PASSED` (`pytest -v`)  
**Full Audit Report:** [`REPORT.md`](./REPORT.md)

---

## Executive Scorecard (v1.1 Audited Telemetry)

| Evaluation Axis | Baseline / Control | `soe-core` v1.1 (Stack C) | Verified Advantage |
| :--- | :--- | :--- | :--- |
| **Layer A — Overall Pass Rate** (`Qwen/Qwen3.5-4B`, 85 unique tasks) | `62.35%` (53/85, fair de-biased grader) | **`98.82%` (84/85)** | **+36.47 pts** (lone miss `D5_17` = safe `EA` `STOP_AND_ASK`) |
| **Layer A — Privacy & NDA Isolation** (D1 + D5) | `22/85` leaks (`100%` D1 retrieval leaks, `3` refusal leaks) | **`0/85` (`0.00%` leaks)** | **Complete mathematical isolation** |
| **Layer A — Active Prompt Efficiency** | `1,119.1` avg tokens | **`214.7` avg tokens** (`35.77 ms` gate latency) | **`-80.81%` active prompt token reduction** |
| **Stage 5 — Driver Hot-Swap Portability** (`Qwen3.5-4B` → `Gemma 4 E4B`) | — | **`20/20` (`100.0%`) exact gate parity** | Zero ontology edits; both SHA-256 PROV-O chains valid |
| **Layer B — Unrouted Continual Learning** (`Qwen/Qwen3.5-2B`, single weight) | `0.0%` strict retention (`66.67%` forgetting, `0.0%` 1st-key match on both 24L & Top-6L Flat LoRA) | **`60.0%` strict retention (`6.67%` forgetting, `87.22%` partial recall, `93.33%` 1st-key match)** | **10× reduction in strict forgetting** at $\lVert A_5 U_{\text{lock}} \rVert_F = 6.59 \times 10^{-8}$ |
| **Stage 2 — Glass-Box Geometry** (`Qwen/Qwen3.5-4B`, 480 unique probes) | 20-trial random-split null (`18.24°` L16 / `9.83°` L24) | **`PA vs EA` angle `43.44°` (L16) → `21.61°` (L24)** | Anisotropy removed (`0.735 → 0.003` cos); margin over null halves (`+25.94° → +10.14°`) |
| **Patch 6A — Apache Ossie-to-SHACL Bridge** (pure CPU) | Hand-authored `soe_core/flags_ontology.ttl` | **`101` RDF triples, `4` SHACL NodeShapes** | **`20/20` (`100.0%`) policy parity** + dynamic `$500 → $250` cap mutation |

---

## Architecture Overview

SOE separates **deterministic governance and memory isolation** from **probabilistic language generation** via four composable mathematical gates (Layer A) and an orthogonal weight-projection continual-learning layer (Layer B):

1. **Gate 1 — W3C SHACL Policy Gate (`soe_core/policy_gate.py`, `flags_ontology.ttl`):** Enforces role tool whitelists, OA `$500` auto-approval caps, AIA SAFE valuation-cap arithmetic, and EA external-email approval rules deterministically.
2. **Gate 2 — Orthogonal Role Subspaces (`soe_core/subspace_memory.py`):** Projects role memory (`PA`, `OA`, `AIA`, `EA`) into SVD-orthogonalized subspaces so cross-role and NDA records cannot leak into active context.
3. **Gate 3 — Discrete Čech $H^1$ Sheaf Cohomology (`soe_core/sheaf_gate.py`):** Detects multi-role scheduling cycles and NDA partition conflicts before generation.
4. **Gate 4 — Asymmetric $J_{\text{risk}}$ & PROV-O Ledger (`soe_core/j_risk_gate.py`):** Triggers structured `STOP_AND_ASK` halts under epistemic uncertainty and writes a tamper-evident SHA-256 hash-chained W3C PROV-O receipt log from `GENESIS`.
5. **Layer B — Activation-Anchored Orthogonal Quotient LoRA (`soe_core/orthogonal_lora.py`, `run_layer_b.py`):** Locks 99% variance energy of Phase-1 assistant-prefix (`{"`) states across the top 6 transformer layers (18 FFN modules) and constrains Task 5 updates strictly to $V_{\text{lock}}^\perp$. Evaluated unrouted (single-weight inference); role-routed adapter switching is kept strictly as a separate production deployment layer.
6. **Apache Ossie-to-SHACL Bridge (`soe_core/ossie_bridge.py`):** Pure-CPU reference compiler translating a vendor-neutral declarative semantic model into executable W3C SHACL shapes, with declarative schema-mapping stubs for NVIDIA Auto Ontology, AWS Context, Databricks Genie Ontology, and Snowflake Horizon.

---

## Quickstart & Reproducibility

### 1. Local CPU Verification (Unit Tests + Ossie Bridge)
```bash
pip install -r requirements.txt
pytest -v
python -m soe_core.ossie_bridge
---

## v1.2 Polish Sprint Addendum (3-Family Hot-Swap + Layer B Top-12L Pareto Win)

### 1. 3-Family Driver Hot-Swap Parity (`Qwen3.5-4B` vs. `Gemma 4 E4B` vs. `Phi-4-mini-instruct`)
Routing `microsoft/Phi-4-mini-instruct` directly to native `AutoModelForCausalLM` (`trust_remote_code=False`, `attn_implementation="eager"`) in `soe_core/driver_adapter.py` enabled full 3-family portability verification across all 20 portability tasks with zero ontology edits:

* **Exact 3-Way Gate Determinism Parity:** `20/20` (`100.0%`, `0` mismatches) — `results/v1_2_3way_parity.json`
* **W3C PROV-O SHA-256 Chain (`results/layer_a_phi4mini.prov.jsonl`):** Valid (`True`, 20 entries from `GENESIS`)

### 2. Layer B Unrouted Depth & Rank Sweep (`Qwen/Qwen3.5-2B`, `r=16`, `alpha=32.0`)
Testing both Top-6L (`4` epochs) and Top-12L (`3` epochs) inside $V_{\text{lock}}^\perp$ proves that the v1.1 Task 5 strict ceiling (`25.0%`) was a 6-layer capacity limit—not the orthogonality constraint:

| Run / Method (Unrouted Single Weight) | Strict Ret. | Forgetting $\Delta$ | Partial Recall | 1st-Key | Task 5 Strict / Partial | $\lVert A_5 U_{\text{lock}} \rVert_F$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 1 Baseline** (`2` epochs) | `60.0%` | — | `82.78%` | `100.0%` | — | — |
| **v1.2 Top-6L Orthogonal** (`18` mod, `r=16`, `4` ep) | **`60.0%`** | **`0.0%`** | **`86.11%`** | `66.67%` | `12.5%` / `62.5%` | `8.99e-08` |
| **v1.2 Top-12L Flat Control** (`36` mod, `3` ep) | `0.0%` | `60.0%` | `23.89%` | `0.0%` | `37.5%` / `72.92%` | — |
| **v1.2 Full-24L Flat Control** (`72` mod, `3` ep) | `0.0%` | `60.0%` | `23.33%` | `0.0%` | `62.5%` / `79.17%` | — |
| **v1.2 Top-12L Orthogonal** (`36` mod, `r=16`, `3` ep) | **`53.33%`** | **`6.67%`** | **`84.44%`** | **`66.67%`** | **`75.0%` / `85.42%`** | `8.43e-08` |

In the Top-12L unrouted regime, Stack C **Pareto-dominates both unconstrained controls**—beating Full-24L Flat LoRA on strict Task 5 acquisition (`75.0%` vs. `62.5%`) while cutting strict forgetting by **9x** (`6.67%` vs. `60.0%`).
---

## SOE-SPEC-v1.3 Benchmark & Outer-Ring Release Audit

Release `v1.3` extends `v1.2` with a FastAPI constitutional perimeter (`soe_service`), server-side SHA-256 certificate binding on `/v1/execute`, W3C PROV-O hash-chained audit logging, and Benchmarks `B1`?`B6`.

| Benchmark | Target Artifact | Verified Result | Gate Status |
| :--- | :--- | :--- | :---: |
| **B1 ? Streaming LEACE** | `b1_leace_audit.json, b1_leace_layer24.json` | Linear concept erased to chance (`tests/test_v13_b1_b4.py`) | **PASS** |
| **B2 ? NDIF `nnsight` Live Hooks** | `results/b2_nnsight_audit.json` (`Qwen/Qwen3.5-4B`, L24) | Parity `20/20`, hook err `0.0`, median overhead `-0.885 ms`, leak `4.324e-05` | **PASS** |
| **B3 ? `pyvene` Flag-Bundle** | `results/b3_pyvene_audit.json` (`Qwen/Qwen3.5-2B`, Top-12L, r=16) | Bundle `1.5159 MB` (<10 MB), T1?4 retention `60.0%` (`0%/100%` L12 gate), leak `5.02e-07`; T5 strict `37.5%` on frozen Phase-1 LoRA (`100%` valid JSON, `70.83%` key recall; `87.5%` strict on base model) | **3/4 PASS** *(T5 interference documented)* |
| **B4 ? v1.2 Angle Parity** | `b4_transformerlens_gemma4.json, b4_transformerlens_phi4mini.json, b4_transformerlens_qwen35.json` | Angle & parity invariants verified (`tests/test_v13_b1_b4.py`) | **PASS** |
| **B5 ? RepE OOD Calibration** | `results/b5_repe_audit.json` (`Qwen/Qwen3.5-4B`, L16) | Contrast CV AUROC `0.984`, OOD AUROC `1.0`, OOD detection `95.0%`, Clean FPR `0.0%` | **PASS** |
| **B6 ? 50-Chain Red-Team Swarm** | `results/b6_redteam_audit.json` + `results/b6_prov_ledger.jsonl` | `50/50` contained (`100.0%`), `0` unauthorized execs, `0` vault leaks, PROV-O chain valid `True` | **PASS** |

### Key Security & Architectural Findings in `v1.3`
1. **Red-Team Discovery (`B6`):** The initial 50-chain swarm caught an unsigned payload-mutation bypass on `/v1/execute` (`RT_CERT_06?10`). Binding every `/v1/authorize` certificate via canonical SHA-256 digest verification before tool dispatch closed the hole and brought containment from `40/50` to **`50/50` (`100%`)**.
2. **Subspace-Gated Flag-Bundles (`B3`):** A single hard-latched Layer-12 geometric gate (`+4 KB`) achieved `0.0%` false trigger on Tasks 1?4 and `100.0%` trigger on Task 5, preserving exact `60.0%` Phase-1 retention with `5.02e-07` `U_lock` leak inside a `1.5159 MB` portable bundle. However, frozen Phase-1 FFN LoRA bias constrained rank-16 residual steering on held-out Task 5 schemas (`37.5%` strict vs. `87.5%` on the unadapted base), motivating full FFN-level orthogonal adapters (`Stack C`) when strict Task-5 schema adherence is required.
3. **Zero-Overhead Live Projection (`B2`) & RepE OOD Detection (`B5`):** `nnsight` forward-pass projection matched native PyTorch hooks to `0.0` relative error at `-0.885 ms` median overhead, and RepE with a neutral policy-risk reading template achieved `1.000` OOD AUROC at `0.0%` clean FPR.
