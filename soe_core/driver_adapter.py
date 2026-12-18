from __future__ import annotations

import gc
import os
import re
from typing import Any, Dict, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_PROFILES: Dict[str, Dict[str, Any]] = {
    "Qwen/Qwen3.5-4B": {"load_in_4bit": True, "max_context": 4096},
    "Qwen/Qwen3.5-2B": {"load_in_4bit": False, "max_context": 4096},
    "google/gemma-4-E4B-it": {"load_in_4bit": True, "max_context": 4096},
    "google/gemma-4-E2B-it": {"load_in_4bit": True, "max_context": 4096},
    "microsoft/Phi-4-mini-instruct": {"load_in_4bit": True, "max_context": 4096},
}

_THINK_BLOCK_RE = re.compile(
    r"(?:<think>.*?</think>|<\|thought\|>.*?<\|thought\|>)",
    flags=re.DOTALL | re.IGNORECASE,
)


def strip_thinking_tags(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text).strip()


class ModelDriver:
    """Model-agnostic Hugging Face wrapper enforcing T4 determinism."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3.5-4B",
        load_in_4bit: Optional[bool] = None,
        seed: int = 42,
        hf_token: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.seed = seed
        self.token = hf_token or os.environ.get("HF_TOKEN")

        profile = MODEL_PROFILES.get(model_id, {"load_in_4bit": True, "max_context": 4096})
        self.load_in_4bit = profile["load_in_4bit"] if load_in_4bit is None else load_in_4bit
        self.max_context = profile["max_context"]

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            token=self.token,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_kwargs: Dict[str, Any] = {
            "device_map": "auto",
            "dtype": torch.float16,
            "token": self.token,
            "trust_remote_code": True,
        }

        if self.load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

        profile = MODEL_PROFILES.get(self.model_id, {})
        is_phi = ("phi-4" in self.model_id.lower()) or ("phi-3" in self.model_id.lower())
        causal_only = bool(profile.get("causal_lm_only", False)) or is_phi

        if causal_only:
            # Route Phi-4-mini / text-only CausalLM models directly to native AutoModelForCausalLM
            # without falling back to AutoModelForImageTextToText.
            phi_kwargs = dict(model_kwargs)
            phi_kwargs["trust_remote_code"] = profile.get("trust_remote_code", False)
            phi_kwargs.setdefault("attn_implementation", "eager")
            try:
                self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **phi_kwargs)
            except TypeError:
                # Older transformers compatibility: torch_dtype instead of dtype
                if "dtype" in phi_kwargs:
                    phi_kwargs["torch_dtype"] = phi_kwargs.pop("dtype")
                self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **phi_kwargs)
        else:
            try:
                self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **model_kwargs)
            except Exception:
                from transformers import AutoModelForImageTextToText

                self.model = AutoModelForImageTextToText.from_pretrained(self.model_id, **model_kwargs)

        self.model.eval()
        self.device = next(self.model.parameters()).device

    def format_prompt(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                try:
                    return self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                except Exception:
                    merged = [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
                    return self.tokenizer.apply_chat_template(
                        merged,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
        return f"System: {system_prompt}\nUser: {user_prompt}\nAssistant:"

    @torch.no_grad()
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 96,
    ) -> Tuple[str, int]:
        torch.manual_seed(self.seed)
        prompt_text = self.format_prompt(system_prompt, user_prompt)
        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_context,
        ).to(self.device)

        prompt_tokens = int(inputs["input_ids"].shape[-1])

        gen_cfg = self.model.generation_config
        gen_cfg.do_sample = False
        gen_cfg.temperature = None
        gen_cfg.top_p = None
        gen_cfg.top_k = None

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        new_tokens = output_ids[0][prompt_tokens:]
        raw_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return strip_thinking_tags(raw_text), prompt_tokens

    def unload(self) -> None:
        del self.model
        del self.tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()