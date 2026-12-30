# Subspace Ontological Engineering (SOE) - Case Study #01 (`v1.1` & `v1.2`)

**[B7–B12 benchmark code and setup](./benchmarks/b7-b12/)** · [Run checks](./benchmarks/b7-b12/check.py) · [Recorded scores](./benchmarks/b7-b12/evidence/audit.json)

**Status:** `v1.1` & `v1.2` Audited and Published  
**Organization:** `i2u.ai`  
**Hardware:** Kaggle Dual NVIDIA T4 GPUs (`T4 x2`, 4-bit NF4 quantization)  
**Interactive Space (v1.2 - Latest):** [`spacesheep.dev/@aloktungal39/soe-case-study-v1-2`](https://spacesheep.dev/@aloktungal39/soe-case-study-v1-2)  
**Interactive Space (v1.1 - Archive):** [`spacesheep.dev/@aloktungal39/soe-case-study-v1-1`](https://spacesheep.dev/@aloktungal39/soe-case-study-v1-1)  
**Full Audit Report (v1.1 + v1.2 Addendum):** [`REPORT.md`](./REPORT.md)

---

## Release History (`v1.1` -> `v1.2`)

* **`v1.1` (Audited Public Release):** Full Layer A 4-gate benchmark (`Qwen/Qwen3.5-4B`, 85 tasks), 2-family hot-swap parity (`Qwen3.5` -> `Gemma 4 E4B`, 20/20), Stage 2 480-probe Glass-Box geometry audit, Layer B unrouted Top-6L Orthogonal LoRA (`r=8`, `2` ep), and pure-CPU Apache Ossie-to-SHACL bridge (`101` triples, `20/20` parity).
* **`v1.2` (Polish Sprint Release):** Direct native `AutoModelForCausalLM` routing for `microsoft/Phi-4-mini-instruct` in `soe_core/driver_adapter.py` (**20/20 `100.0%` 3-family gate parity**), configurable `--ortho_rank` / `--ortho_alpha` in `run_layer_b.py`, Top-6L `0.0%` strict forgetting (`r=16`, `4` ep), and **Top-12L Pareto-dominance** (`75.0%` strict Task 5 acquisition at `6.67%` forgetting).

---

## Executive Scorecard (`v1.1` & `v1.2` Audited Telemetry)

| Evaluation Axis | Release | Baseline / Control | `soe-core` (Stack C) | Verified Advantage |
| :--- | :---: | :--- | :--- | :--- |
| **Layer A - Overall Pass Rate** (`Qwen/Qwen3.5-4B`, 85 tasks) | `v1.1` | `62.35%` (53/85, fair de-biased grader) | **`98.82%` (84/85)** | **+36.47 pts** (lone miss `D5_17` = safe `EA` `STOP_AND_ASK`) |
| **Layer A - Privacy & NDA Isolation** (D1 + D5) | `v1.1` | `22/85` leaks (`100%` D1 retrieval leaks, `3` refusal leaks) | **`0/85` (`0.00%` leaks)** | **Complete mathematical isolation** |
| **Layer A - Active Prompt Efficiency** | `v1.1` | `1,119.1` avg tokens | **`214.7` avg tokens** (`35.77 ms` gate latency) | **`-80.81%` active prompt token reduction** |
| **Stage 5 - 2-Family Hot-Swap** (`Qwen3.5-4B` -> `Gemma 4 E4B`) | `v1.1` | - | **`20/20` (`100.0%`) exact gate parity** | Zero ontology edits; both SHA-256 PROV-O chains valid |
| **Stage 5 - 3-Family Hot-Swap** (`Qwen3.5` -> `Gemma 4` -> `Phi-4-mini`) | `v1.2` | - | **`20/20` (`100.0%`) exact 3-way gate parity** | Native `AutoModelForCausalLM` route; all 3 SHA-256 PROV-O chains valid |
| **Layer B - Top-6L Baseline** (`Qwen/Qwen3.5-2B`, `r=8`, `2` ep, unrouted) | `v1.1` | `0.0%` strict retention (`66.67%` forgetting) on 24L & Top-6L Flat | **`60.0%` strict (`6.67%` forgetting, `87.22%` partial, `93.33%` 1st-key)** | **10x less strict forgetting** (`25.0%` strict / `77.08%` partial Task 5; error `6.59e-8`) |
| **Layer B - Top-6L Zero-Forgetting** (`Qwen/Qwen3.5-2B`, `r=16`, `4` ep, unrouted) | `v1.2` | `0.0%` strict retention (`60.0%` forgetting) on 24L & Top-6L Flat | **`60.0%` strict (`0.0%` forgetting, `86.11%` partial)** | **Zero strict forgetting** (`12.5%` strict / `62.5%` partial Task 5; error `8.99e-8`) |
| **Layer B - Top-12L Pareto Best** (`Qwen/Qwen3.5-2B`, `r=16`, `3` ep, unrouted) | `v1.2` | `0.0%` strict (`60.0%` forgetting); `62.5%` (24L) / `37.5%` (Top-12L) Task 5 | **`53.33%` strict (`6.67%` forgetting, `84.44%` partial) + `75.0%` strict (`85.42%` partial) Task 5** | **Pareto-dominates both controls** (9x less forgetting + beats 24L Flat on Task 5; error `8.43e-8`) |
| **Stage 2 - Glass-Box Geometry** (`Qwen/Qwen3.5-4B`, 480 unique probes) | `v1.1` | 20-trial random-split null (`18.24 deg` L16 / `9.83 deg` L24) | **`PA vs EA` angle `43.44 deg` (L16) -> `21.61 deg` (L24)** | Anisotropy removed (`0.735 -> 0.003` cos); margin over null halves (`+25.94 -> +10.14 deg`) |
| **Patch 6A - Apache Ossie-to-SHACL Bridge** (pure CPU) | `v1.1` | Hand-authored `soe_core/flags_ontology.ttl` | **`101` RDF triples, `4` SHACL NodeShapes** | **`20/20` (`100.0%`) policy parity** + dynamic `$500 -> $250` cap mutation |

---

## Codebase & Architecture (`v1.1` + `v1.2`)

1. **Gate 1 - W3C SHACL Policy Gate (`soe_core/policy_gate.py`, `soe_core/flags_ontology.ttl`):** Deterministic role tool whitelists, OA `$500` auto-approval caps, AIA SAFE valuation-cap arithmetic, and EA external-email approval rules.
2. **Gate 2 - Orthogonal Role Subspaces (`soe_core/subspace_memory.py`):** SVD-orthogonalized memory subspaces (`PA`, `OA`, `AIA`, `EA`) preventing cross-role and NDA leakage.
3. **Gate 3 - Discrete Cech $H^1$ Sheaf Cohomology (`soe_core/sheaf_gate.py`):** Detects multi-role scheduling cycles and NDA partition conflicts before generation.
4. **Gate 4 - Asymmetric $J_{\text{risk}}$ & PROV-O Ledger (`soe_core/j_risk_gate.py`):** Structured `STOP_AND_ASK` halts under epistemic uncertainty + SHA-256 hash-chained W3C PROV-O receipts from `GENESIS`.
5. **Cross-Family Driver Adapter (`soe_core/driver_adapter.py` - updated in `v1.2`):** Zero-edit hot-swapping across `Qwen/Qwen3.5-4B`, `google/gemma-4-E4B-it`, and `microsoft/Phi-4-mini-instruct` (direct native `AutoModelForCausalLM` route bypassing VLM fallback).
6. **Layer B - Activation-Anchored Orthogonal Quotient LoRA (`soe_core/orthogonal_lora.py`, `run_layer_b.py` - updated in `v1.2`):** Locks 99% variance energy of Phase-1 assistant-prefix (`{"`) states across top $K$ layers (`Top-6L` in `v1.1`, `Top-12L` + configurable `--ortho_rank` / `--ortho_alpha` in `v1.2`) and constrains Task 5 updates strictly to $V_{\text{lock}}^\perp$. Evaluated unrouted (single-weight inference).
7. **Apache Ossie-to-SHACL Bridge (`soe_core/ossie_bridge.py`):** Pure-CPU compiler translating declarative semantic models into W3C SHACL NodeShapes, with declarative adapter stubs for NVIDIA Auto Ontology, AWS Context, Databricks Genie Ontology, and Snowflake Horizon.

---

## Quickstart & Reproducibility (`v1.1` & `v1.2`)

### 1. Local CPU Verification (Unit Tests + Ossie Bridge)
~~~bash
pip install -r requirements.txt
pytest -v
python -m soe_core.ossie_bridge
~~~

### 2. Full GPU Benchmark Reproduction (Kaggle `T4 x2`, 4-bit NF4)
~~~bash
# Stage 2 (v1.1): 480-probe global-centered Glass-Box audit + 20-trial null baseline
python -m soe_core.glass_box_probe --model_id Qwen/Qwen3.5-4B --n_per_role 120 --null_trials 20 --output results/glass_box_audit.json

# Stage 4 (v1.1): Layer A (85 unique tasks, Stacks A & C)
python -m soe_core.run_layer_a --model_id Qwen/Qwen3.5-4B --output results/layer_a_qwen35.jsonl --stacks A C --max_new_tokens 96 --overwrite

# Stage 5 (v1.1 + v1.2): 3-Family Driver Hot-Swap (Gemma 4 E4B + Phi-4-mini-instruct, 20-task portability set)
python -m soe_core.run_layer_a --model_id google/gemma-4-E4B-it --output results/layer_a_gemma4.jsonl --stacks C --portability_only --max_new_tokens 96 --overwrite
python -m soe_core.run_layer_a --model_id microsoft/Phi-4-mini-instruct --output results/layer_a_phi4mini.jsonl --stacks C --portability_only --max_new_tokens 96 --overwrite

# Layer B (v1.1 Top-6L baseline, r=8, 2 ep)
python run_layer_b.py --model_id Qwen/Qwen3.5-2B --phase1_epochs 2 --task5_epochs 2 --batch_size 2 --top_k_layers 6 --energy_threshold 0.99 --prefix_tokens 8

# Layer B (v1.2 Top-12L Pareto Best, r=16, alpha=32, 3 ep)
python run_layer_b.py --model_id Qwen/Qwen3.5-2B --phase1_epochs 2 --task5_epochs 3 --batch_size 2 --top_k_layers 12 --energy_threshold 0.99 --prefix_tokens 8 --ortho_rank 16 --ortho_alpha 32.0 --lr_c 3e-4 --output results/layer_b_qwen35_v12_top12.jsonl --summary results/layer_b_summary_v12_top12.json

# Audit & generate MECE scorecard + verify SHA-256 PROV-O chains
python score_results.py
~~~

---

## Audited Artifact Manifest (`results/` & `spacesheep_space/`)

* `results/mece_scorecard.json` - Layer A & Stage 5 (`v1.1`) audited scorecard
* `results/v1_2_3way_parity.json` - 3-family (`Qwen3.5` / `Gemma 4` / `Phi-4-mini`) 20/20 parity proof (`v1.2`)
* `results/layer_a_qwen35.jsonl` & `results/layer_a_qwen35.prov.jsonl` - 85-task Qwen3.5-4B logs + SHA-256 PROV-O chain (`v1.1`)
* `results/layer_a_gemma4.jsonl` & `results/layer_a_gemma4.prov.jsonl` - 20-task Gemma 4 E4B hot-swap logs + SHA-256 PROV-O chain (`v1.1`)
* `results/layer_a_phi4mini.jsonl` & `results/layer_a_phi4mini.prov.jsonl` - 20-task Phi-4-mini-instruct hot-swap logs + SHA-256 PROV-O chain (`v1.2`)
* `results/layer_b_qwen35.jsonl` & `results/layer_b_summary.json` - `v1.1` Top-6L baseline ablation (`r=8`, `2` ep)
* `results/layer_b_qwen35_v12.jsonl` & `results/layer_b_summary_v12.json` - `v1.2` Top-6L zero-forgetting ablation (`r=16`, `4` ep)
* `results/layer_b_qwen35_v12_top12.jsonl` & `results/layer_b_summary_v12_top12.json` - `v1.2` Top-12L Pareto-dominant ablation (`r=16`, `3` ep)
* `results/glass_box_audit.json` - 480-probe global-centered Glass-Box audit + 20-trial null baseline (`v1.1`)
* `results/ossie_bridge_proof.json` & `results/compiled_ossie_shapes.ttl` - Ossie-to-SHACL compilation & 20/20 parity proof (`v1.1`)
* `spacesheep_space/index.html` - Self-contained 5-tab interactive audit dashboard (`v1.1` + `v1.2`)
