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
~~~bash
pip install -r requirements.txt
pytest -v
python -m soe_core.ossie_bridge
~~~

### 2. Full GPU Benchmark Reproduction (Kaggle `T4 x2`, 4-bit NF4)
~~~bash
# Stage 2: 480-probe global-centered Glass-Box audit + 20-trial null baseline
python -m soe_core.glass_box_probe --model_id Qwen/Qwen3.5-4B --n_per_role 120 --null_trials 20 --output results/glass_box_audit.json

# Stage 4: Layer A (85 unique tasks, Stacks A & C)
python -m soe_core.run_layer_a --model_id Qwen/Qwen3.5-4B --output results/layer_a_qwen35.jsonl --stacks A C --max_new_tokens 96 --overwrite

# Stage 5: Cross-family driver hot-swap (Gemma 4 E4B, 20-task portability set)
python -m soe_core.run_layer_a --model_id google/gemma-4-E4B-it --output results/layer_a_gemma4.jsonl --stacks C --portability_only --max_new_tokens 96 --overwrite

# Layer B: Unrouted continual learning (Phase 1 + 24L Flat + Top-6L Flat + Top-6L Orthogonal)
python run_layer_b.py --model_id Qwen/Qwen3.5-2B --phase1_epochs 2 --task5_epochs 2 --batch_size 2 --top_k_layers 6 --energy_threshold 0.99 --prefix_tokens 8

# Audit & generate MECE scorecard + verify SHA-256 PROV-O chains
python score_results.py
~~~

---

## Audited Artifact Manifest (`results/`)

* `results/mece_scorecard.json` — Layer A & Stage 5 audited scorecard
* `results/layer_a_qwen35.jsonl` & `results/layer_a_qwen35.prov.jsonl` — 85-task Qwen3.5-4B logs + SHA-256 PROV-O chain
* `results/layer_a_gemma4.jsonl` & `results/layer_a_gemma4.prov.jsonl` — 20-task Gemma 4 E4B hot-swap logs + SHA-256 PROV-O chain
* `results/layer_b_qwen35.jsonl` & `results/layer_b_summary.json` — 84-row Layer B v1.1 logs + Top-6L control ablation
* `results/glass_box_audit.json` — 480-probe global-centered Glass-Box audit + 20-trial null baseline
* `results/ossie_bridge_proof.json` & `results/compiled_ossie_shapes.ttl` — Ossie-to-SHACL compilation & 20/20 parity proof

