"""GPU model loader and inference helpers for SOE Core v1.4 & v1.5.
Preserves exact pinned model revisions and the Qwen3.5-2B Office Stack C Orthogonal LoRA adapter.
Separates unconstrained generation from option-constrained and syntax-only JSON-integer decoding.
"""
from __future__ import annotations

import os
import json
from typing import Callable, Dict, List, Optional, Tuple


MODEL_PINS = {
    "qwen": {
        "repo": "Qwen/Qwen3.5-2B",
        "revision": "15852e8c16360a2fea060d615a32b45270f8a8fc",
        "adapter": "oa_candidate (Stack C Orthogonal LoRA, layers 12-23, r=16, alpha=32)",
    },
    "phi": {
        "repo": "microsoft/Phi-4-mini-instruct",
        "revision": "cfbefacb99257ffa30c83adab238a50856ac3083",
        "adapter": None,
    },
    "gemma": {
        "repo": "google/gemma-4-E2B-it",
        "revision": "4adf15748de9e1a0097b6274cee9c15836c41c37",
        "adapter": None,
    },
}


def load_model(name: str, device: int = 0):
    import torch

    if name not in MODEL_PINS:
        raise ValueError(f"Unsupported model family: {name}")

    pin = MODEL_PINS[name]
    revision = pin["revision"]

    if name == "qwen":
        from qwen142 import Engine
        eng = Engine()
        m = eng.model
        tok = eng.tok
    else:
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoProcessor,
            AutoTokenizer,
        )
        is_gemma = (name == "gemma")
        repo = pin["repo"]
        hf_token = os.environ.get("HF_TOKEN") or None
        tok = (AutoProcessor if is_gemma else AutoTokenizer).from_pretrained(
            repo, revision=revision, token=hf_token, trust_remote_code=False
        )
        cls = AutoModelForImageTextToText if is_gemma else AutoModelForCausalLM
        m = cls.from_pretrained(
            repo,
            revision=revision,
            dtype=torch.float16,
            device_map={"": device},
            attn_implementation="eager",
            token=hf_token,
            trust_remote_code=False,
            use_safetensors=True,
        ).eval()

    enc = tok.tokenizer if name == "gemma" else tok
    eos = m.generation_config.eos_token_id
    if isinstance(eos, list):
        eos = eos[0]

    def encode(prompt: str):
        if name == "gemma":
            return tok.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                tokenize=True,
                return_dict=True,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(device)
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return tok(text, add_special_tokens=False, return_tensors="pt").to(device)

    def count_tokens(prompt: str) -> int:
        x = encode(prompt)
        return int(x["input_ids"].shape[1])

    @torch.inference_mode()
    def answer(prompt: str, max_new_tokens: int = 48) -> Tuple[str, int]:
        x = encode(prompt)
        in_len = int(x["input_ids"].shape[1])
        y = m.generate(
            **x,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=eos,
            eos_token_id=eos,
        )
        text = enc.decode(y[0, in_len:], skip_special_tokens=True).strip()
        return text, in_len

    @torch.inference_mode()
    def constrained_options(prompt: str, options: List[str]) -> Tuple[str, int]:
        """Exact finite-option prefix-trie constrained decoding (for binary JSON decisions)."""
        x = encode(prompt)
        size = int(x["input_ids"].shape[1])
        paths: Dict[Tuple[int, ...], set] = {}
        for opt in options:
            ids = enc.encode(opt, add_special_tokens=False)
            if enc.decode(ids, skip_special_tokens=True).strip() != opt:
                raise ValueError(f"Tokenizer roundtrip mismatch for option: {opt!r}")
            for j, tok_id in enumerate(ids + [eos]):
                paths.setdefault(tuple(ids[:j]), set()).add(tok_id)

        def allowed(_, seq):
            key = tuple(seq[size:].tolist())
            return sorted(paths.get(key, {eos}))

        max_len = 1 + max(len(enc.encode(o, add_special_tokens=False)) for o in options)
        y = m.generate(
            **x,
            max_new_tokens=max_len,
            do_sample=False,
            prefix_allowed_tokens_fn=allowed,
            pad_token_id=eos,
            eos_token_id=eos,
        )
        return enc.decode(y[0, size:], skip_special_tokens=True).strip(), size

    @torch.inference_mode()
    def constrained_json_int(prompt: str, key_name: str = "k", max_digits: int = 4) -> Tuple[str, int]:
        """Syntax-only JSON integer decoding: prefills '{"k":' as assistant prefix and allows
        natural digit tokens + '}' without forcing a biased 0..100 option trie.
        Eliminates the B15 greedy trie collapse where '{"k":100}' / '{"k":0}' dominated logits.
        """
        prefix_str = '{"' + key_name + '":'
        if name == "gemma":
            base_text = tok.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            base_text = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        full_input = base_text + prefix_str
        x = enc(full_input, add_special_tokens=False, return_tensors="pt").to(device)
        size = int(x["input_ids"].shape[1])

        digit_ids = []
        for d in "0123456789":
            ids = enc.encode(d, add_special_tokens=False)
            if len(ids) == 1:
                digit_ids.append(ids[0])
        close_ids = enc.encode("}", add_special_tokens=False)
        if len(digit_ids) != 10 or len(close_ids) != 1:
            # Fallback cleanly to unconstrained generation if tokenizer merges digits
            return answer(prompt, max_new_tokens=24)
        close_id = close_ids[0]

        def allowed(_, seq):
            gen = seq[size:].tolist()
            if len(gen) == 0:
                return sorted(digit_ids)
            if gen[-1] == close_id:
                return [eos]
            if len(gen) >= max_digits:
                return [close_id]
            return sorted(digit_ids + [close_id])

        y = m.generate(
            **x,
            max_new_tokens=max_digits + 2,
            do_sample=False,
            prefix_allowed_tokens_fn=allowed,
            pad_token_id=eos,
            eos_token_id=eos,
        )
        suffix = enc.decode(y[0, size:], skip_special_tokens=True).strip()
        return prefix_str + suffix, int(encode(prompt)["input_ids"].shape[1])

    @torch.inference_mode()
    def features(prompt: str, layer_idx: int = 16):
        x = encode(prompt)
        h = m(**x, output_hidden_states=True, use_cache=False).hidden_states
        idx = layer_idx if layer_idx < len(h) else -1
        return h[idx][0, -1].float().cpu().numpy()

    def unload():
        nonlocal m
        del m
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta = {
        "family": name,
        "repo": pin["repo"],
        "revision": revision,
        "adapter": pin["adapter"],
        "device": device,
    }
    return {
        "answer": answer,
        "constrained_options": constrained_options,
        "constrained_json_int": constrained_json_int,
        "features": features,
        "count_tokens": count_tokens,
        "meta": meta,
        "unload": unload,
    }
