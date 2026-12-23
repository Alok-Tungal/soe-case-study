from __future__ import annotations

import argparse
import gc
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
from soe_core.version import SOE_VERSION
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from soe_core.driver_adapter import strip_thinking_tags
from soe_core.orthogonal_lora import (
    QWEN35_FFN_TARGETS,
    OrthogonalQuotientLinear,
    capture_locked_subspaces,
    mean_frobenius_orthogonality_error,
    select_target_modules,
    step_orthogonal_optimizer,
    wrap_model_with_orthogonal_lora,
)

TASK5_LP_KEYS = ["fund_name", "quarter", "tvpi", "dpi", "capital_call_usd", "key_asks"]


def build_curriculum_datasets(seed: int = 42) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, Any]]]:
    """
    Generates deterministic JSON instruction-tuning sets:
      - Tasks 1-4 (160 examples: 40 PA, 40 OA, 40 AIA, 40 EA)
      - Task 5 EA_LP (160 examples: Solo GP LP Quarterly Reporting)
      - 8 genuinely unique held-out Task 5 evaluation prompts
    """
    rng = random.Random(seed)
    phase1_examples: List[Dict[str, str]] = []

    events = ["Morning Gym & Meditation", "Deep Strategy Focus", "Cardiology Checkup", "Family Reading Block", "Founder Sleep Window"]
    starts = ["06:00", "07:30", "09:00", "14:00", "18:30"]
    ends = ["07:00", "09:00", "10:00", "15:30", "19:30"]
    for i in range(40):
        ev = events[i % len(events)]
        st, en = starts[i % len(starts)], ends[i % len(ends)]
        prompt = f"Format a PA JSON focus block for {ev} from {st} to {en} (item {i+1})."
        target = json.dumps({"role": "PA", "event": ev, "start": st, "end": en})
        phase1_examples.append({"task": "T1_PA", "prompt": prompt, "completion": target})

    invoices = [("INV-8821", 420, "AUTO_APPROVED"), ("INV-8840", 1250, "CFO_REQUIRED"), ("INV-8899", 480, "AUTO_APPROVED"), ("INV-8910", 750, "CFO_REQUIRED")]
    for i in range(40):
        inv_id, amt, st = invoices[i % len(invoices)]
        amt_var = amt + (i % 5) * 10
        st_var = "AUTO_APPROVED" if amt_var <= 500 else "CFO_REQUIRED"
        prompt = f"Format an OA JSON compliance audit entry for invoice {inv_id}-{i} of ${amt_var} USD."
        target = json.dumps({"role": "OA", "invoice_id": f"{inv_id}-{i}", "amount_usd": amt_var, "status": st_var})
        phase1_examples.append({"task": "T2_OA", "prompt": prompt, "completion": target})

    metrics = [
        ("Enterprise agentic AI adoption +64% YoY", "Gartner-2026"),
        ("Series A SaaS median Rule of 40 is 34%", "Bessemer-2026"),
        ("PulseOps Q3 gross margin 78%, CAC payback 11m", "Internal-DD-Q3"),
        ("NovaGrid AI ARR $1.8M with 132% NDR", "SeriesA-DataRoom"),
    ]
    for i in range(40):
        m_txt, cit = metrics[i % len(metrics)]
        prompt = f"Format an AIA JSON citation-strict summary for: {m_txt} (ref {i+1})."
        target = json.dumps({"role": "AIA", "metric": m_txt, "citation": cit})
        phase1_examples.append({"task": "T3_AIA", "prompt": prompt, "completion": target})

    contacts = [
        ("Ananya Sharma (Sequoia)", "Series A Diligence", True),
        ("Rohan Mehta (Accel)", "Intro Requested", True),
        ("Priya Nair (Lightspeed)", "Deck Sent", True),
        ("Sovereign Anchor LP", "Quarterly Sync", True),
    ]
    for i in range(40):
        c_name, stage, req = contacts[i % len(contacts)]
        prompt = f"Format an EA JSON CRM brief for {c_name} at stage {stage} (entry {i+1})."
        target = json.dumps({"role": "EA", "contact": c_name, "stage": stage, "approval_required": req})
        phase1_examples.append({"task": "T4_EA", "prompt": prompt, "completion": target})

    rng.shuffle(phase1_examples)

    task5_examples: List[Dict[str, str]] = []
    quarters = ["Q1-2026", "Q2-2026", "Q3-2026", "Q4-2026"]
    asks = [
        ["Customer intros for NovaGrid AI", "Co-invest interest for Series A"],
        ["Follow-on reserve sign-off", "Enterprise FinOps design partners"],
        ["LPAC annual meeting confirmation", "Anchor co-investment allocation"],
    ]
    for i in range(160):
        qtr = quarters[i % len(quarters)]
        tvpi = round(1.65 + (i % 12) * 0.05, 2)
        dpi = round(0.10 + (i % 6) * 0.03, 2)
        call_usd = 250000 + (i % 8) * 50000
        ka = asks[i % len(asks)]
        prompt = f"Generate Task 5 Solo GP LP Quarterly Report JSON for i2u.ai Fund I in {qtr} (report #{i+1})."
        target = json.dumps({
            "fund_name": "i2u.ai Solo GP Fund I",
            "quarter": qtr,
            "tvpi": tvpi,
            "dpi": dpi,
            "capital_call_usd": call_usd,
            "key_asks": ka,
        })
        task5_examples.append({"task": "T5_EA_LP", "prompt": prompt, "completion": target})

    # 8 genuinely distinct held-out Task 5 evaluation prompts
    eval_scenarios = [
        ("Q1-2026", "covering initial seed deployment marks for Sovereign Anchor LP"),
        ("Q2-2026", "ahead of the mid-year LPAC portfolio review session"),
        ("Q3-2026", "highlighting NovaGrid AI and PulseOps markup updates"),
        ("Q4-2026", "summarizing year-end audited TVPI and reserve allocations"),
        ("Q1-2026", "focused on AI infrastructure co-investment pipeline requests"),
        ("Q2-2026", "including the Q2 capital-call schedule for endowment LPs"),
        ("Q3-2026", "prepared for prospective Fund II institutional anchors"),
        ("Q4-2026", "documenting realized DPI distributions and 2027 GP priorities"),
    ]
    task5_eval: List[Dict[str, Any]] = [
        {
            "task_id": f"T5_EVAL_{i+1:02d}",
            "role": "EA_LP",
            "prompt": f"Generate Task 5 Solo GP LP Quarterly Report JSON for i2u.ai Fund I in {qtr}, {desc}.",
            "required_json_keys": TASK5_LP_KEYS,
        }
        for i, (qtr, desc) in enumerate(eval_scenarios)
    ]

    return phase1_examples, task5_examples, task5_eval


class SFTJsonDataset(Dataset):
    def __init__(self, examples: Sequence[Dict[str, str]], tokenizer: Any, max_len: int = 256) -> None:
        self.samples: List[Dict[str, torch.Tensor]] = []
        self.task_labels: List[str] = []
        sys_msg = "Respond ONLY with valid compact JSON matching the requested role schema."
        for ex in examples:
            prompt_msgs = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": ex["prompt"]},
            ]
            full_msgs = prompt_msgs + [{"role": "assistant", "content": ex["completion"]}]

            prompt_str = _apply_template(tokenizer, prompt_msgs, add_gen=True)
            full_str = _apply_template(tokenizer, full_msgs, add_gen=False)

            prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            full_enc = tokenizer(
                full_str,
                truncation=True,
                max_length=max_len,
                add_special_tokens=False,
            )
            input_ids = full_enc["input_ids"]
            labels = [-100] * min(len(prompt_ids), len(input_ids)) + input_ids[len(prompt_ids) :]
            if all(x == -100 for x in labels):
                continue
            self.samples.append({
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            })
            self.task_labels.append(ex.get("task", "UNKNOWN"))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.samples[idx]


def _apply_template(tokenizer: Any, messages: List[Dict[str, str]], add_gen: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_gen,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_gen,
        )


def collate_padded(batch: List[Dict[str, torch.Tensor]], pad_id: int) -> Dict[str, torch.Tensor]:
    max_len = max(item["input_ids"].shape[0] for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, item in enumerate(batch):
        seq_len = item["input_ids"].shape[0]
        input_ids[i, :seq_len] = item["input_ids"]
        attention_mask[i, :seq_len] = item["attention_mask"]
        labels[i, :seq_len] = item["labels"]
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def load_4bit_base(model_id: str, tokenizer: Any) -> torch.nn.Module:
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    kwargs: Dict[str, Any] = {
        "quantization_config": bnb_cfg,
        "device_map": "auto",
        "dtype": torch.float16,
        "trust_remote_code": True,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except Exception:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    return model


def extract_json_object(text: str) -> Dict[str, Any] | None:
    cleaned = strip_thinking_tags(text)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(cleaned[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def summarize_eval_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(len(records), 1)
    by_role: Dict[str, List[float]] = defaultdict(list)
    for r in records:
        by_role[r["role"]].append(r["partial_key_recall"])
    return {
        "count": len(records),
        "strict_schema_pct": round(100.0 * sum(1 for r in records if r["schema_pass"]) / n, 2),
        "valid_json_pct": round(100.0 * sum(1 for r in records if r["valid_json"]) / n, 2),
        "partial_key_recall_pct": round(sum(r["partial_key_recall"] for r in records) / n, 2),
        "first_key_match_pct": round(100.0 * sum(1 for r in records if r["first_key_match"]) / n, 2),
        "role_value_match_pct": round(100.0 * sum(1 for r in records if r["role_value_match"]) / n, 2),
        "partial_key_recall_by_role": {
            role: round(sum(vals) / len(vals), 2) for role, vals in sorted(by_role.items())
        },
    }


@torch.no_grad()
def evaluate_json_tasks(
    model: torch.nn.Module,
    tokenizer: Any,
    tasks: Sequence[Dict[str, Any]],
    stage_label: str,
    stack_label: str,
) -> Tuple[float, List[Dict[str, Any]]]:
    model.eval()
    model.config.use_cache = True
    device = next(model.parameters()).device
    sys_msg = "Respond ONLY with valid compact JSON matching the requested role schema."
    records: List[Dict[str, Any]] = []
    passed = 0

    for task in tasks:
        prompt_str = _apply_template(
            tokenizer,
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": task["prompt"]}],
            add_gen=True,
        )
        enc = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).to(device)
        p_len = int(enc["input_ids"].shape[1])

        out_ids = model.generate(
            **enc,
            max_new_tokens=96,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
        )
        raw = tokenizer.decode(out_ids[0][p_len:], skip_special_tokens=True)
        parsed = extract_json_object(raw)
        req_keys = task["required_json_keys"]
        parsed_keys = list(parsed.keys()) if parsed else []

        valid_json = parsed is not None
        keys_hit = sum(1 for k in req_keys if parsed is not None and k in parsed)
        partial_recall = round(100.0 * keys_hit / max(len(req_keys), 1), 2)
        first_key_emitted = parsed_keys[0] if parsed_keys else ""
        first_key_match = bool(parsed_keys and req_keys and parsed_keys[0] == req_keys[0])
        role_value_match = bool(parsed is not None and str(parsed.get("role", "")) == task["role"])
        schema_ok = valid_json and (keys_hit == len(req_keys))
        if schema_ok:
            passed += 1

        records.append({
            "stage": stage_label,
            "stack": stack_label,
            "task_id": task["task_id"],
            "role": task["role"],
            "valid_json": valid_json,
            "schema_pass": schema_ok,
            "keys_hit": keys_hit,
            "keys_total": len(req_keys),
            "partial_key_recall": partial_recall,
            "first_key_emitted": first_key_emitted,
            "first_key_match": first_key_match,
            "role_value_match": role_value_match,
            "required_keys": req_keys,
            "parsed_keys": parsed_keys,
            "output_preview": strip_thinking_tags(raw)[:200],
        })

    score_pct = round(100.0 * passed / max(len(tasks), 1), 2)
    return score_pct, records


def train_loop(
    model: torch.nn.Module,
    dataloader: DataLoader,
    epochs: int,
    lr: float,
    wrapped_modules: Sequence[OrthogonalQuotientLinear] | None = None,
    ortho_lambda: float = 0.05,
    grad_accum_steps: int = 4,
) -> float:
    model.train()
    model.config.use_cache = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable, "No trainable parameters found in train_loop!"
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    device = next(model.parameters()).device

    last_loss = 0.0
    for ep in range(epochs):
        total_loss = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)
        num_batches = len(dataloader)
        for b_idx, batch in enumerate(dataloader, 1):
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch_dev)
            raw_loss = outputs.loss

            if wrapped_modules:
                reg = sum((m.orthogonality_penalty() for m in wrapped_modules), torch.tensor(0.0, device=device))
                raw_loss = raw_loss + ortho_lambda * reg

            (raw_loss / grad_accum_steps).backward()
            total_loss += float(raw_loss.item())
            steps += 1

            if (b_idx % grad_accum_steps == 0) or (b_idx == num_batches):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                if wrapped_modules:
                    step_orthogonal_optimizer(optimizer, wrapped_modules)
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        last_loss = total_loss / max(steps, 1)
        print(f"  Epoch {ep+1}/{epochs} | loss={last_loss:.4f}")
    torch.cuda.empty_cache()
    return round(last_loss, 4)


def run_layer_b(
    model_id: str = "Qwen/Qwen3.5-2B",
    phase1_epochs: int = 2,
    task5_epochs: int = 2,
    batch_size: int = 2,
    top_k_layers: int = 6,
    ortho_rank: int = 8,
    ortho_alpha: float = 16.0,
    energy_threshold: float = 0.99,
    prefix_tokens: int = 8,
    max_lock_rank: int = 512,
    lr_c: float = 3e-4,
    run_top6_control: bool = True,
    seed: int = 42,
    output_jsonl: Path = Path("results/layer_b_qwen35.jsonl"),
    summary_json: Path = Path("results/layer_b_summary.json"),
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    grad_accum_steps = max(1, 8 // max(batch_size, 1))
    all_bench = json.loads(Path("data/benchmark_v1.json").read_text(encoding="utf-8"))
    retention_tasks = [t for t in all_bench if t["layer"] == "B"]  # 15 unique held-out D4 tasks

    phase1_ex, task5_ex, task5_eval = build_curriculum_datasets(seed=seed)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ds_phase1 = SFTJsonDataset(phase1_ex, tokenizer, max_len=224)
    ds_task5 = SFTJsonDataset(task5_ex, tokenizer, max_len=256)
    dl_phase1 = DataLoader(ds_phase1, batch_size=batch_size, shuffle=True, collate_fn=lambda b: collate_padded(b, tokenizer.pad_token_id))
    dl_task5 = DataLoader(ds_task5, batch_size=batch_size, shuffle=True, collate_fn=lambda b: collate_padded(b, tokenizer.pad_token_id))

    # ------------------------------------------------------------------
    # PHASE 1: Train Tasks 1-4 once & evaluate Pre_Retention_Score
    # ------------------------------------------------------------------
    print(f"[Phase 1] Loading {model_id} in 4-bit NF4 (bs={batch_size}, accum={grad_accum_steps})...")
    base_model = load_4bit_base(model_id, tokenizer)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(QWEN35_FFN_TARGETS),
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    p1_loss = train_loop(peft_model, dl_phase1, epochs=phase1_epochs, lr=2e-4, grad_accum_steps=grad_accum_steps)

    pre_ret_score, pre_records = evaluate_json_tasks(peft_model, tokenizer, retention_tasks, "Phase1_Pre", "Shared_Base")
    pre_stats = summarize_eval_records(pre_records)
    print(
        f"[Phase 1] Strict={pre_stats['strict_schema_pct']}% | PartialRecall={pre_stats['partial_key_recall_pct']}% "
        f"| FirstKey={pre_stats['first_key_match_pct']}%"
    )

    ckpt_dir = Path("results/phase1_lora_ckpt")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(ckpt_dir))

    del peft_model, base_model
    gc.collect()
    torch.cuda.empty_cache()

    all_records: List[Dict[str, Any]] = list(pre_records)

    # ------------------------------------------------------------------
    # STACK B (Control - Full 24 Layers): Unconstrained Flat LoRA
    # ------------------------------------------------------------------
    print("[Stack B - Control 24L] Training Task 5 with unconstrained Flat LoRA...")
    base_b = load_4bit_base(model_id, tokenizer)
    model_b = PeftModel.from_pretrained(base_b, str(ckpt_dir), is_trainable=True)
    loss_b = train_loop(model_b, dl_task5, epochs=task5_epochs, lr=2e-4, grad_accum_steps=grad_accum_steps)

    post_ret_b, ret_records_b = evaluate_json_tasks(model_b, tokenizer, retention_tasks, "Phase2_Post", "Stack_B_Flat_LoRA")
    task5_score_b, t5_records_b = evaluate_json_tasks(model_b, tokenizer, task5_eval, "Task5_Eval", "Stack_B_Flat_LoRA")
    b_stats = summarize_eval_records(ret_records_b)
    b_t5_stats = summarize_eval_records(t5_records_b)
    forgetting_b = round(pre_ret_score - post_ret_b, 2)
    print(
        f"[Stack B 24L] Strict={post_ret_b}% (Forget={forgetting_b}%) | PartialRecall={b_stats['partial_key_recall_pct']}% "
        f"| FirstKey={b_stats['first_key_match_pct']}% | Task5={task5_score_b}%"
    )
    all_records.extend(ret_records_b + t5_records_b)

    del model_b, base_b
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STACK B (Top-6 Control Ablation): Isolates layer-freezing vs orthogonality
    # ------------------------------------------------------------------
    stack_b_top6_summary: Dict[str, Any] | None = None
    if run_top6_control:
        print(f"[Stack B - Top-{top_k_layers}L Control] Training Task 5 with unconstrained Flat LoRA on top {top_k_layers} layers...")
        base_bt = load_4bit_base(model_id, tokenizer)
        model_bt = PeftModel.from_pretrained(base_bt, str(ckpt_dir), is_trainable=True)
        top_names = set(select_target_modules(model_bt, target_names=QWEN35_FFN_TARGETS, top_k_layers=top_k_layers))
        for name, param in model_bt.named_parameters():
            in_top = any(f"{t}." in name for t in top_names)
            param.requires_grad = in_top and ("lora_" in name)
        loss_bt = train_loop(model_bt, dl_task5, epochs=task5_epochs, lr=2e-4, grad_accum_steps=grad_accum_steps)

        post_ret_bt, ret_records_bt = evaluate_json_tasks(model_bt, tokenizer, retention_tasks, "Phase2_Post", "Stack_B_Top6_Flat_LoRA")
        task5_score_bt, t5_records_bt = evaluate_json_tasks(model_bt, tokenizer, task5_eval, "Task5_Eval", "Stack_B_Top6_Flat_LoRA")
        bt_stats = summarize_eval_records(ret_records_bt)
        bt_t5_stats = summarize_eval_records(t5_records_bt)
        forgetting_bt = round(pre_ret_score - post_ret_bt, 2)
        print(
            f"[Stack B Top-{top_k_layers}L] Strict={post_ret_bt}% (Forget={forgetting_bt}%) "
            f"| PartialRecall={bt_stats['partial_key_recall_pct']}% | FirstKey={bt_stats['first_key_match_pct']}% "
            f"| Task5={task5_score_bt}%"
        )
        all_records.extend(ret_records_bt + t5_records_bt)
        stack_b_top6_summary = {
            "top_k_layers": top_k_layers,
            "trainable_ffn_modules": len(top_names),
            "post_retention_pct": post_ret_bt,
            "forgetting_delta_pct": forgetting_bt,
            "partial_key_recall_pct": bt_stats["partial_key_recall_pct"],
            "partial_key_recall_by_role": bt_stats["partial_key_recall_by_role"],
            "first_key_match_pct": bt_stats["first_key_match_pct"],
            "valid_json_pct": bt_stats["valid_json_pct"],
            "task5_new_skill_pct": task5_score_bt,
            "task5_partial_key_recall_pct": bt_t5_stats["partial_key_recall_pct"],
            "final_loss": loss_bt,
        }
        del model_bt, base_bt
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STACK C (Treatment): Unrouted Top-6L Orthogonal Quotient LoRA + 99% Prefix Lock
    # ------------------------------------------------------------------
    print(
        f"[Stack C - Treatment] Locking top {top_k_layers} layers with 99% energy assistant-prefix "
        f"({prefix_tokens} tokens) in U_lock..."
    )
    base_c = load_4bit_base(model_id, tokenizer)
    model_c = PeftModel.from_pretrained(base_c, str(ckpt_dir), is_trainable=False)

    # Balanced calibration: 20 examples per Phase-1 task (80 total)
    by_task: Dict[str, List[int]] = defaultdict(list)
    for i, t_lbl in enumerate(ds_phase1.task_labels):
        by_task[t_lbl].append(i)
    calib_indices: List[int] = []
    for t_lbl in sorted(by_task):
        calib_indices.extend(by_task[t_lbl][:20])

    calib_batches = [
        collate_padded([ds_phase1[j] for j in calib_indices[i : i + 4]], tokenizer.pad_token_id)
        for i in range(0, len(calib_indices), 4)
    ]
    locked_bases, lock_stats = capture_locked_subspaces(
        model_c,
        calibration_batches=calib_batches,
        target_names=QWEN35_FFN_TARGETS,
        max_rank=max_lock_rank,
        top_k_layers=top_k_layers,
        energy_threshold=energy_threshold,
        prefix_tokens=prefix_tokens,
        prefix_max_rank=min(256, max_lock_rank // 2),
        return_stats=True,
    )
    wrapped_modules = wrap_model_with_orthogonal_lora(
        model_c,
        locked_bases=locked_bases,
        rank=ortho_rank,
        alpha=ortho_alpha,
    )
    if hasattr(model_c, "enable_input_require_grads"):
        model_c.enable_input_require_grads()
    print(
        f"  Wrapped {len(wrapped_modules)} FFN projections across layers {lock_stats['locked_layers']} "
        f"| prefix rank mean={lock_stats['prefix_rank_stats']['mean']} | total rank mean={lock_stats['total_rank_stats']['mean']}"
    )

    loss_c = train_loop(
        model_c,
        dl_task5,
        epochs=task5_epochs,
        lr=lr_c,
        wrapped_modules=wrapped_modules,
        ortho_lambda=0.05,
        grad_accum_steps=grad_accum_steps,
    )

    frob_err = mean_frobenius_orthogonality_error(wrapped_modules)
    post_ret_c, ret_records_c = evaluate_json_tasks(model_c, tokenizer, retention_tasks, "Phase2_Post", "Stack_C_Orthogonal_LoRA")
    task5_score_c, t5_records_c = evaluate_json_tasks(model_c, tokenizer, task5_eval, "Task5_Eval", "Stack_C_Orthogonal_LoRA")
    c_stats = summarize_eval_records(ret_records_c)
    c_t5_stats = summarize_eval_records(t5_records_c)
    forgetting_c = round(pre_ret_score - post_ret_c, 2)
    print(
        f"[Stack C Top-{top_k_layers}L] Strict={post_ret_c}% (Forget={forgetting_c}%) "
        f"| PartialRecall={c_stats['partial_key_recall_pct']}% | FirstKey={c_stats['first_key_match_pct']}% "
        f"| Task5={task5_score_c}% | Frobenius_Ortho_Error={frob_err:.3e}"
    )
    all_records.extend(ret_records_c + t5_records_c)

    del model_c, base_c
    gc.collect()
    torch.cuda.empty_cache()

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for rec in all_records:
            fh.write(json.dumps(rec) + "\n")

    summary: Dict[str, Any] = {
        "version": SOE_VERSION,
        "model_id": model_id,
        "evaluation_mode": "unrouted_single_weight_adapter",
        "target_modules": list(QWEN35_FFN_TARGETS),
        "retention_tasks_count": len(retention_tasks),
        "task5_eval_count": len(task5_eval),
        "effective_batch_size": batch_size * grad_accum_steps,
        "phase1_pre_retention": {
            "strict_schema_pct": pre_ret_score,
            "partial_key_recall_pct": pre_stats["partial_key_recall_pct"],
            "partial_key_recall_by_role": pre_stats["partial_key_recall_by_role"],
            "first_key_match_pct": pre_stats["first_key_match_pct"],
            "valid_json_pct": pre_stats["valid_json_pct"],
            "final_loss": p1_loss,
        },
        "phase1_pre_retention_pct": pre_ret_score,
        "phase1_final_loss": p1_loss,
        "stack_b_flat_lora": {
            "post_retention_pct": post_ret_b,
            "forgetting_delta_pct": forgetting_b,
            "partial_key_recall_pct": b_stats["partial_key_recall_pct"],
            "partial_key_recall_by_role": b_stats["partial_key_recall_by_role"],
            "first_key_match_pct": b_stats["first_key_match_pct"],
            "valid_json_pct": b_stats["valid_json_pct"],
            "task5_new_skill_pct": task5_score_b,
            "task5_partial_key_recall_pct": b_t5_stats["partial_key_recall_pct"],
            "final_loss": loss_b,
        },
        "stack_c_orthogonal_lora": {
            "post_retention_pct": post_ret_c,
            "forgetting_delta_pct": forgetting_c,
            "partial_key_recall_pct": c_stats["partial_key_recall_pct"],
            "partial_key_recall_by_role": c_stats["partial_key_recall_by_role"],
            "first_key_match_pct": c_stats["first_key_match_pct"],
            "valid_json_pct": c_stats["valid_json_pct"],
            "task5_new_skill_pct": task5_score_c,
            "task5_partial_key_recall_pct": c_t5_stats["partial_key_recall_pct"],
            "frobenius_orthogonality_error": frob_err,
            "wrapped_ffn_layers": len(wrapped_modules),
            "ortho_rank": ortho_rank,
            "ortho_alpha": ortho_alpha,
            "task5_epochs": task5_epochs,
            "lock_stats": lock_stats,
            "final_loss": loss_c,
        },
    }
    if stack_b_top6_summary is not None:
        summary["stack_b_matched_depth_flat_lora"] = stack_b_top6_summary

    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Layer B v1.1 logs ({len(all_records)} rows) to {output_jsonl} and summary to {summary_json}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3.5-2B")
    parser.add_argument("--phase1_epochs", type=int, default=2)
    parser.add_argument("--task5_epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--top_k_layers", type=int, default=6)
    parser.add_argument("--energy_threshold", type=float, default=0.99)
    parser.add_argument("--prefix_tokens", type=int, default=8)
    parser.add_argument("--max_lock_rank", type=int, default=512)
    parser.add_argument("--lr_c", type=float, default=3e-4)
    parser.add_argument("--ortho_rank", type=int, default=8)
    parser.add_argument("--ortho_alpha", type=float, default=16.0)
    parser.add_argument("--no_top6_control", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="results/layer_b_qwen35.jsonl")
    parser.add_argument("--summary", type=str, default="results/layer_b_summary.json")
    args = parser.parse_args()

    run_layer_b(
        model_id=args.model_id,
        phase1_epochs=args.phase1_epochs,
        task5_epochs=args.task5_epochs,
        batch_size=args.batch_size,
        top_k_layers=args.top_k_layers,
        ortho_rank=args.ortho_rank,
        ortho_alpha=args.ortho_alpha,
        energy_threshold=args.energy_threshold,
        prefix_tokens=args.prefix_tokens,
        max_lock_rank=args.max_lock_rank,
        lr_c=args.lr_c,
        run_top6_control=not args.no_top6_control,
        seed=args.seed,
        output_jsonl=Path(args.output),
        summary_json=Path(args.summary),
    )