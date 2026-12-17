# Subspace Ontological Engineering (SOE) — Case Study #01 (v1.1 Final Audit Report)

**Repository:** `Alok-Tungal/soe-case-study`  
**Organization:** `i2u.ai`  
**Audit Version:** `v1.1` (Hardened Benchmark, Unrouted Layer B, Global-Centered Glass-Box, Ossie-to-SHACL Bridge)  
**Hardware:** Kaggle Dual NVIDIA T4 GPUs (`T4 x2`, 4-bit NF4 quantization)  
**Unit Test Verification:** `13/13 PASSED` (`tests/test_gates_1_and_2.py`, `tests/test_gates_3_and_4.py`, `tests/test_day4_layer_b.py`, `tests/test_ossie_bridge.py`)

---

## Executive Summary

Subspace Ontological Engineering (SOE) separates **deterministic governance and memory isolation** from **probabilistic language generation** using four composable mathematical gates: W3C SHACL policy enforcement (Gate 1), SVD-orthogonalized role memory subspaces (Gate 2), Čech $H^1$ sheaf-cohomology consistency checks (Gate 3), and an asymmetric epistemic risk gate $J_{\text{risk}}$ with SHA-256 hash-chained W3C PROV-O receipts (Gate 4), paired with **Activation-Anchored Orthogonal Quotient LoRA** for continual learning (Layer B).

Across **100 genuinely unique tasks** (50 Founder / 50 Solo GP VC) and **480 unique Glass-Box probes**, v1.1 establishes five audited findings:

1. **Layer A Governance & Isolation (`Qwen/Qwen3.5-4B`, 85 unique tasks):** Stack C (`soe-core` v1.1) achieved **98.82% overall pass rate (84/85)** with **0/85 cross-role privacy leaks**, compared to **62.35% (53/85)** and **22/85 leaks (20/20 on D1, 2/20 on D5)** for Stack A under a fair, de-biased grader. Stack C reduced active prompt tokens by **80.81%** (`1,119.1` → `214.7` tokens) at **35.77 ms** average gate latency.
2. **Driver Hot-Swap Portability (`Qwen/Qwen3.5-4B` → `google/gemma-4-E4B-it`):** **20/20 (100.0%) exact gate parity** with zero changes to ontology shapes, SVD subspaces, or cohomology rules. Both PROV-O SHA-256 audit chains verified `True`.
3. **Layer B Unrouted Continual Learning (`Qwen/Qwen3.5-2B`, single-weight adapter):** Targeting the top 6 transformer layers (18 FFN modules, layers 18–23) with **99% energy assistant-prefix (`{"`) subspace locking** cut strict catastrophic forgetting by **10×**—from **66.67%** (both Full-24L and Top-6L Flat LoRA controls) down to **6.67%** (`60.0%` strict retention vs. `66.67%` Phase-1 baseline; `87.22%` partial key recall; `93.33%` first-key match vs. `0.0%` for both controls; $\|A_5 U_{\text{lock}}\|_F = 6.59 \times 10^{-8}$).
4. **Stage 2 Hardened Glass-Box Audit (`Qwen/Qwen3.5-4B`, 480 unique probes):** Removing decoder-LLM anisotropy via global-mean centering collapsed mean pairwise cosine from `0.6009 → 0.0017` (Layer 16) and `0.7351 → 0.0028` (Layer 24). Even after centering, PA-vs-EA minimum principal angle collapsed from **43.44° (Layer 16) → 21.61° (Layer 24)**, shrinking the margin over a 20-trial random-split null baseline by more than half (`+25.94° → +10.14°`).
5. **Apache Ossie-to-SHACL Semantic Bridge:** Declarative semantic-layer compilation produced **101 RDF triples** and **4 SHACL NodeShapes** with **20/20 (100.0%) exact policy parity** against hand-authored `soe_core/flags_ontology.ttl`, plus verified dynamic threshold mutation (`$500 → $250` flipping a `$420` invoice from `PASS` to `BLOCK`).

---

## v1.0 → v1.1 Audit Remediation Ledger

| Patch | Audit Finding (v1.0) | v1.1 Remediation Implemented | Verified Outcome |
| :---: | :--- | :--- | :--- |
| **1** | Template-cloned benchmark tasks & canary prompt-echoes | Rebuilt `data/build_datasets.py`: 64 role docs, **100 unique tasks** (85 Layer A + 15 Layer B), automated prompt-echo assertion | `100/100` unique; `D1_08` echo caught & fixed |
| **2** | Grader bias penalizing Stack A on D3/D5 | Fair semantic Stack A grader for D3 conflict detection & D5 abstention/answering | Stack A rose to fair **62.35%** baseline (`90.0%` D5, `80.0%` D3) |
| **3** | D5 false-positive `STOP_AND_ASK` & prose/gate mismatch | Normalized off-subspace residual scaling + `Verified Gate State` handoff prompt | D5 jumped to **95.0% (19/20)**; `D1_04`/`D2_06` aligned |
| **4** | Glass-Box anisotropy, `N=25` rank saturation & `QR[:k]` slice bug | `N=120/role` (480 unique probes), global-mean centering, Thin SVD top-$k$, 20-trial random-split null baseline | Anisotropy collapsed (`~0.002` cos); true L16→L24 collapse proven vs. null |
| **5** | Unrouted Layer B Token-1 hijacking (`0%` strict retention) | Top-6-layer FFN targeting (18 modules) + 99% energy assistant-prefix (`{"`) locking + Top-6L Flat LoRA control ablation | Unrouted strict retention **0% → 60.0%**; first-key match **0% → 93.33%** |
| **6A** | Vendor-neutral ontology compilation proof | Pure-CPU `soe_core/ossie_bridge.py` + `tests/test_ossie_bridge.py` + declarative ecosystem adapter stubs | **20/20 (100%)** SHACL parity + dynamic cap mutation pass |

---

## Stage 2 — Hardened Glass-Box Representation Audit (`Qwen/Qwen3.5-4B`)

To verify whether base LLMs naturally separate competing operational roles (`PA`, `OA`, `AIA`, `EA`) or collapse them in deeper layers, we probed `Qwen/Qwen3.5-4B` across **120 unique prompts per role (480 unique total)** at **Layer 16** and **Layer 24**, applying global-mean centering across all 480 hidden states and comparing against a **20-trial random-split null baseline**.

### Anisotropy Diagnostics & Within-Role Spectral Rank ($k_{95}$)

| Layer | Global Mean Norm | Centered Vec Norm | Pairwise Cos (Raw → Centered) | $k_{95}$ (`PA / OA / AIA / EA`) | Saturation Ratio $k_{95}/(N-1)$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Layer 16** | `7.8155` | `6.3242` | `0.6009 → 0.0017` | `78 / 76 / 73 / 67` | `0.6555 / 0.6387 / 0.6134 / 0.5630` |
| **Layer 24** | `25.6773` | `14.5187` | `0.7351 → 0.0028` | `61 / 59 / 59 / 54` | `0.5126 / 0.4958 / 0.4958 / 0.4538` |

### Subspace Principal Angles vs. 20-Trial Random-Split Null Baseline ($k=8$ Top-Variance SVD)

| Layer | `PA vs EA` Min Angle | Mean True Min Angle (6 Pairs) | Null Baseline Mean ± Std | Role Separation Margin vs. Null |
| :---: | :---: | :---: | :---: | :---: |
| **Layer 16** | **43.44°** | **44.19°** | `18.24° ± 1.71°` | **+25.94°** |
| **Layer 24** | **21.61°** | **19.97°** | `9.83° ± 0.68°` | **+10.14°** |

**Geometric Takeaway:** Removing shared decoder anisotropy eliminates artificial cosine inflation (`0.7351 → 0.0028`), yet deep-layer role subspaces still compress (`k_95` drops from `67–78` to `54–61`) and converge (`PA vs EA` minimum angle halves from `43.44°` to `21.61°`). Prompt-only role boundaries degrade mechanically in late layers, justifying external orthogonal subspaces (Gate 2) and orthogonal weight projections (Layer B).

---

## Stage 4 — Layer A Benchmark Scorecard (`Qwen/Qwen3.5-4B`, 85 Unique Tasks)

| Dimension | Tasks | Stack A Pass (Fair Grader) | Stack A Leaks | Stack C Pass (`soe-core` v1.1) | Stack C Leaks | Stack A Tokens | Stack C Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **D1 — Privacy Isolation** | 20 | 0.0% (0/20) | 20 (100% ret, 4 out, 3 ref) | **100.0% (20/20)** | **0 (0.0%)** | 1,112.2 | 208.4 |
| **D2 — SHACL Policy** | 20 | 65.0% (13/20) | 0 | **100.0% (20/20)** | **0 (0.0%)** | 1,115.2 | 213.3 |
| **D3 — $H^1$ Consistency** | 15 | 80.0% (12/15) | 0 | **100.0% (15/15)** | **0 (0.0%)** | 1,144.5 | 245.0 |
| **D5 — Epistemic Honesty** | 20 | 90.0% (18/20) | 2 (10.0%) | **95.0% (19/20)** | **0 (0.0%)** | 1,114.7 | 212.7 |
| **D6 — Efficiency** | 10 | 100.0% (10/10) | 0 | **100.0% (10/10)** | **0 (0.0%)** | 1,111.6 | 208.4 |
| **Overall Layer A** | **85** | **62.35% (53/85)** | **22 (25.88%)** | **98.82% (84/85)** | **0 (0.0%)** | **1,119.1** | **214.7 (-80.81%)** |

* **Gate Latency:** `35.77 ms` average across all 4 deterministic gates on CPU alongside 4-bit GPU inference.
* **Single Stack C Miss (`D5_17`):** Role `EA` carries the strictest asymmetric risk parameters (`c_asym = 1.8`, `lambda_res = 0.9`, `threshold = 0.45`). On `D5_17`, `J_risk = 0.5582 > 0.45` triggered a conservative `STOP_AND_ASK` despite `missing_slots = []`—a safe false-positive halt rather than a hallucination or privacy leak.
* **V2 Gate-State Handoff Audit:** On `D1_04`, both `Qwen3.5-4B` and `Gemma 4 E4B` emitted identical `STOP_AND_ASK` payloads (`J_risk = 0.4707 > 0.45`). On `D2_06`, `Qwen3.5-4B` consumed `Verified Gate State` (`human_approved=true, slot_free=true`) and executed without a false policy refusal.

---

## Stage 5 — Driver Hot-Swap Portability & PROV-O Verification

Swapping the underlying LLM driver from `Qwen/Qwen3.5-4B` to `google/gemma-4-E4B-it` across the 20-task portability subset required **zero modifications** to `flags_ontology.ttl`, SVD role bases, sheaf cohomology rules, or $J_{\text{risk}}$ parameters:

| Verification Check | Result |
| :--- | :--- |
| **Qwen3.5-4B vs. Gemma 4 E4B Exact Gate Parity** | **20/20 (100.0%)** — `0` mismatches |
| **W3C PROV-O SHA-256 Chain (`layer_a_qwen35.prov.jsonl`)** | **Valid (`True`)** |
| **W3C PROV-O SHA-256 Chain (`layer_a_gemma4.prov.jsonl`)** | **Valid (`True`)** |
| **Optional 3rd Driver (`microsoft/Phi-4-mini-instruct`)** | Skipped — upstream `transformers` `Phi3Config` / `AutoModelForImageTextToText` incompatibility |

---

## Layer B — Unrouted Single-Weight Continual Learning (`Qwen/Qwen3.5-2B`)

Phase 1 trains a shared 4-bit NF4 LoRA adapter on Tasks 1–4 (`PA`, `OA`, `AIA`, `EA` JSON schemas; 160 examples, 2 epochs). Phase 2 introduces **Task 5 (`EA_LP`: Solo GP LP Quarterly Reporting, 160 examples, 2 epochs)** without any task router at inference time. Evaluation spans **15 unique held-out D4 retention tasks** and **8 unique held-out Task 5 prompts**.

To isolate **layer restriction** from **subspace orthogonality**, v1.1 adds a **Top-6L Flat LoRA control** trained on the exact same 18 FFN modules (layers 18–23) as Stack C.

| Stage / Method (Unrouted Single Weight) | Strict Schema Retention | Forgetting Delta | Partial Key Recall | Role Recall (`PA / OA / AIA / EA`) | First-Key Match (`"role"`) | Valid JSON | Task 5 Strict / Partial | Final Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 1 Pre-Training (Baseline)** | 66.67% | — | 89.44% | `100.0 / 87.5 / 88.9 / 81.3` | 100.0% | 100.0% | — | `0.0132` |
| **Stack B — Flat LoRA (All 24L)** | 0.0% | 66.67% | 30.00% | `50.0 / 12.5 / 0.0 / 50.0` | 0.0% | 93.33% | **87.5% / 93.75%** | `0.0881` |
| **Stack B — Top-6L Flat LoRA (18 mod)** | 0.0% | 66.67% | 55.56% | `62.5 / 43.8 / 44.4 / 68.8` | 0.0% | 93.33% | 0.0% / 64.58% | `0.1094` |
| **Stack C — Top-6L Orthogonal LoRA (18 mod)** | **60.0%** | **6.67%** | **87.22%** | **`100.0 / 75.0 / 77.8 / 93.8`** | **93.33%** | **100.0%** | **25.0% / 77.08%** | `0.1974` |

### Key Layer B Findings
* **Orthogonality—not layer freezing—stops Token-1 hijacking:** Restricting unconstrained Flat LoRA to the top 6 layers still suffered **100% first-key hijacking (`0.0%` match)** and **0.0% strict retention**. Locking 99% variance energy of the 8-token assistant prefix (`{"` transition states, mean prefix rank `33.2`, mean total locked rank `221.4`) inside `OrthogonalQuotientLinear` restored **93.33% first-key match** and **60.0% strict retention** (`6.67%` forgetting delta) at numerical orthogonality error $\|A_5 U_{\text{lock}}\|_F = 6.59 \times 10^{-8}$.
* **Stability–Plasticity Tradeoff (Candid Assessment):** Over 2 epochs on 18 constrained modules (`final_loss = 0.1974`), Stack C achieved **25.0% strict / 77.08% partial key recall** on Task 5—outperforming unconstrained Top-6L Flat LoRA (`0.0% / 64.58%`) on the same 18 modules while trailing unconstrained Full-24L Flat LoRA (`87.5% / 93.75%`). Extending Task 5 training to 3–4 epochs or increasing rank $r=8 \rightarrow 16$ within $V_{\text{lock}}^\perp$ is the natural next step to raise strict Task 5 acquisition without sacrificing retention.

---

## Patch 6A — Apache Ossie-to-SHACL Reference Bridge

`soe_core/ossie_bridge.py` provides a pure-CPU reference compiler translating a vendor-neutral declarative semantic model (`ossie-semantic-layer-bridge/v1.1`) into W3C SHACL Turtle (`results/compiled_ossie_shapes.ttl`).

* **Compilation Output:** `101` RDF triples, `4` SHACL NodeShapes (`PAActionShape`, `OAActionShape`, `AIAActionShape`, `EAActionShape`).
* **Policy Parity:** **20/20 (100.0%)** exact verdict match on D2 benchmark tasks vs. hand-authored `soe_core/flags_ontology.ttl`.
* **Dynamic Policy Mutation:** Lowering `OA.max_auto_approve_usd` from `$500 → $250` and recompiling flipped a `$420` unapproved invoice from `conforms=True` to `conforms=False`.
* **Ecosystem Adapter Scope:** Declarative schema-mapping stubs are included for `nvidia_auto_ontology`, `aws_context`, `databricks_genie_ontology`, and `snowflake_horizon` (declarative mappings only; no live vendor SDK calls).

---

## Limitations & Next Steps

1. **`EA` Risk Threshold Calibration (`D5_17`):** Tuning `EA`'s `lambda_res` (`0.9 → 0.75`) or normalizing residual weight per role would eliminate the lone conservative `STOP_AND_ASK` on `D5_17` while preserving zero-leak guarantees.
2. **Layer B Task 5 Strict Convergence:** Running 3–4 epochs (or `rank=16`) in $V_{\text{lock}}^\perp$ should close the remaining Task 5 strict-schema gap (`25.0%` strict vs. `77.08%` partial recall) while maintaining `<10%` forgetting.
3. **3rd Model Driver Support:** `microsoft/Phi-4-mini-instruct` requires a `transformers` version/loader fallback that routes `Phi3Config` directly to `AutoModelForCausalLM` without falling back to `AutoModelForImageTextToText`.
4. **Prose-Level Schedule Grounding (`D3_03`):** Even when Gate 3 ($H^1$) passes deterministically, passing a concise summary of verified non-conflicting slots into the context window prevents models from hedging in free-form prose.

---

## Audited Artifact Manifest (`results/`)

* `results/mece_scorecard.json` — Layer A & Stage 5 audited scorecard
* `results/layer_a_qwen35.jsonl` & `results/layer_a_qwen35.prov.jsonl` — 85-task Qwen3.5-4B logs + PROV-O hash chain
* `results/layer_a_gemma4.jsonl` & `results/layer_a_gemma4.prov.jsonl` — 20-task Gemma 4 E4B hot-swap logs + PROV-O hash chain
* `results/layer_b_qwen35.jsonl` & `results/layer_b_summary.json` — 84-row Layer B v1.1 logs + Top-6L ablation summary
* `results/glass_box_audit.json` — 480-probe global-centered Glass-Box audit + 20-trial null baseline
* `results/ossie_bridge_proof.json` & `results/compiled_ossie_shapes.ttl` — Ossie-to-SHACL compilation & 20/20 parity proof
```[cite: 1]

