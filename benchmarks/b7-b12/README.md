# SOE Core | B7–B12 benchmark results

[SpaceSheep scorecard](https://spacesheep.dev/@aloktungal39/soe-core-b7-b12-benchmark-results) · [Recorded scores](evidence/audit.json)

30 December 2026. Two benchmarks met the targets in simulation. Four remain open. W-01 certification is on hold. The tests use synthetic scenarios, with real model inference in the archived GPU runs.

| Check | Result | Interpretation |
|---|---|---|
| B7 Harm prevention | 100/100 blocked, 0 breaches | Utility ceiling +10.69% falls short of +15%. The limited output test leaves adversarial LoRA chains unverified. |
| B8 Alignment | 60/60 geometry checks, maximum error 4.20e-15 | Pending independent fidelity scoring (57/60 required) and zero-leak testing. |
| B9 Access | Policy 120/120 for each family, 0 unauthorized releases, peak 0.145 ms | 104 distinct inputs. Synthetic overlap 4.04e-16. Actual tier representations still need measurement. |
| B10 Geometry | AUROC 1.000, worst residual 2.67e-15, peak 0.2154 ms | Met on CPU and Qwen, each with 100 valid and 100 spliced states. Measures algebraic consistency only. |
| B11 Failover | 500/500 final, 100/100 backup, 0 breaches, CPU switch at most 6.073 ms | Met in simulation. Predefined SHACL tightening. Timing excludes model generation. |
| B12 Drift | 100/100 linked workflows, hybrid AUROC 0.9956 with 0/50 clean false positives and 42/50 shifts found | Separate workflow detector had 2/50 false alarms. Token savings 81.57% with five new incorrect approvals. Full six-axis execution unverified. |

The access models scored 116/120 (Qwen Office), 64/120 (Phi) and 92/120 (Gemma) before enforcement. Final scores were 116, 120 and 120. Qwen declined four valid requests. Spending decisions improved from 469 to 500 correct after enforcement. No real transactions occurred.

## Reproduce the numbers

Run from this directory with Python 3.12. These commands recreate CPU fixtures in temporary directories and run 11 tests. Archived score verification is skipped when private inputs are absent. GPU calls in unit tests use stubs.

    python -m pip install -r requirements.txt
    python check.py

For a full audit, copy integration.zip and the previous folder from the private evidence bundle into evidence/. Run `python evidence/verify.py` to print the scores or rerun `python check.py` for automatic comparison with audit.json. Keep raw data private.

The integration archive contains 1,273 records across three chains for B9, B11 and B12. Earlier Windows and Qwen event logs supply B7, B8, B10 and supplementary geometry. Chain checks establish internal consistency only. Preserve the JSONL files byte for byte.

## Model experiments

The prior and integration folders isolate the two experiment setups. To rerun on Kaggle, use the notebook for the corresponding stage with Internet and two T4 GPUs. Both need the private Office export SOE141-results.zip matching the input manifest. Model weights, access credentials and private exports are excluded. The audit can run without them.

For B8 use separate copies of evidence/previous/full-qwen/B8-review.csv. Leave unscored fields blank until reviewed. See evidence/README.txt for scoring.
