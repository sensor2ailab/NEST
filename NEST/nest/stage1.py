"""Stage 1: the only neural component. A 1.5B SLM fine-tuned (QLoRA, 4-bit NF4) to emit the IR JSON.

Heavy imports (torch / transformers / peft) are lazy, so Stages 0/2/3 and the evaluator run
without a GPU stack installed.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Optional

from . import schema as S

DEFAULT_BASE = "Qwen/Qwen2.5-1.5B-Instruct"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def build_prompt(question: str, target: str = "ir", with_schema: bool = True) -> str:
    if target != "ir":
        raise ValueError("NEST requires IR targets")
    head = "Translate the question into the NEST intermediate representation (compact JSON)."
    schema = f"### Schema\n{S.schema_prompt()}\n" if with_schema else ""
    tail = "### IR\n"
    return f"{head}\n{schema}### Question\n{question.strip()}\n{tail}"


def ir_to_text(ir: dict) -> str:
    return json.dumps(ir, separators=(",", ":"), ensure_ascii=False)


def completion_for(rec: dict, target: str) -> Optional[str]:
    if target != "ir":
        raise ValueError("NEST requires IR targets")
    return ir_to_text(rec["ir"]) if rec.get("ir") else None


def extract_json(text: str):
    """First balanced {...} object in `text`, or None."""
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


# ----------------------------------------------------------------------------
# Training (QLoRA: 4-bit NF4, LoRA r=16, alpha=32, 3 epochs, single T4)
# ----------------------------------------------------------------------------
def train(records: list[dict], out_dir: str, base_model: str = DEFAULT_BASE, target: str = "ir",
          epochs: int = 3, lr: float = 2e-4, batch_size: int = 2, grad_accum: int = 8,
          max_len: int = 1792, lora_r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05,
          with_schema: bool = True, seed: int = 42):
    if target != "ir":
        raise ValueError("NEST requires IR targets")
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed)
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    class DS(torch.utils.data.Dataset):
        def __init__(self, items): self.items = items
        def __len__(self): return len(self.items)
        def __getitem__(self, i): return self.items[i]

    items, skipped = [], 0
    for r in records:
        comp = completion_for(r, target)
        if not comp:
            skipped += 1
            continue
        p = tok(build_prompt(r["question"], target, with_schema), add_special_tokens=False).input_ids
        c = tok(comp + tok.eos_token, add_special_tokens=False).input_ids
        if len(p) + len(c) > max_len:
            skipped += 1
            continue
        items.append({"input_ids": p + c, "attention_mask": [1] * (len(p) + len(c)),
                      "labels": [-100] * len(p) + c})            # loss on the completion only
    print(f"[train] {len(items)} examples ({skipped} skipped: unsupported SQL or too long)")

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)      # T4: no bf16
    model = AutoModelForCausalLM.from_pretrained(base_model, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    args = TrainingArguments(output_dir=out_dir, num_train_epochs=epochs, learning_rate=lr,
                             per_device_train_batch_size=batch_size, gradient_accumulation_steps=grad_accum,
                             lr_scheduler_type="cosine", warmup_ratio=0.03, logging_steps=10,
                             save_strategy="no", fp16=True, optim="paged_adamw_8bit",
                             gradient_checkpointing=True, report_to="none", remove_unused_columns=False,
                             seed=seed)
    Trainer(model=model, args=args, train_dataset=DS(items),
            data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)).train()
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    Path(out_dir, "nest_config.json").write_text(json.dumps(
        {"base_model": base_model, "target": target, "with_schema": with_schema}, indent=2))
    print(f"[train] adapter saved to {out_dir}")


def merge_adapter(adapter_dir: str, out_dir: str):
    """Merge LoRA into the base weights (fp16) -> then convert with llama.cpp to GGUF Q4_K_M (see README)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = json.loads(Path(adapter_dir, "nest_config.json").read_text())
    if cfg.get("target", "ir") != "ir":
        raise ValueError("NEST requires an IR checkpoint")
    base = AutoModelForCausalLM.from_pretrained(cfg["base_model"], torch_dtype=torch.float16)
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    merged.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(adapter_dir).save_pretrained(out_dir)


# ----------------------------------------------------------------------------
# Inference backends - every parser exposes .generate(question) -> raw model text
# ----------------------------------------------------------------------------
class HFParser:
    def __init__(self, adapter_or_merged: str, load_4bit: bool = True, max_new_tokens: int = 768):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        p = Path(adapter_or_merged)
        cfg = json.loads((p / "nest_config.json").read_text()) if (p / "nest_config.json").exists() else {}
        if cfg.get("target", "ir") != "ir":
            raise ValueError("NEST requires an IR checkpoint")
        self.target, self.with_schema = "ir", cfg.get("with_schema", True)
        self.max_new = max_new_tokens
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(adapter_or_merged)
        is_adapter = (p / "adapter_config.json").exists()
        base = cfg.get("base_model", DEFAULT_BASE) if is_adapter else adapter_or_merged
        kw = {}
        if torch.cuda.is_available():
            kw["device_map"] = "auto"
            if load_4bit:
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
            else:
                kw["torch_dtype"] = torch.float16
        model = AutoModelForCausalLM.from_pretrained(base, **kw)
        if is_adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_or_merged)
        self.model = model.eval()

    def generate(self, question: str) -> str:
        prompt = build_prompt(question, self.target, self.with_schema)
        ids = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=self.max_new, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


class LlamaCppParser:
    """GGUF Q4_K_M model via llama-cpp-python (the Raspberry-Pi deployment path)."""

    def __init__(self, gguf_path: str, target: str = "ir", with_schema: bool = True,
                 n_ctx: int = 2560, n_threads: int = 4, max_new_tokens: int = 768):
        if target != "ir":
            raise ValueError("NEST requires IR targets")
        from llama_cpp import Llama
        self.llm = Llama(model_path=gguf_path, n_ctx=n_ctx, n_threads=n_threads, verbose=False)
        self.target, self.with_schema, self.max_new = target, with_schema, max_new_tokens

    def generate(self, question: str) -> str:
        out = self.llm(build_prompt(question, self.target, self.with_schema),
                       max_tokens=self.max_new, temperature=0.0, stop=["###"])
        return out["choices"][0]["text"]


class MockParser:
    """Smoke-test only: returns the gold IR with random 'SLM-style' corruption (no model needed)."""

    def __init__(self, records: list[dict], noise: float = 0.5, seed: int = 0):
        self.gold = {r["question"]: r["ir"] for r in records if r.get("ir")}
        self.rng, self.noise = random.Random(seed), noise
        self.target = "ir"

    def generate(self, question: str) -> str:
        ir = json.loads(json.dumps(self.gold.get(question) or {}))
        if ir and self.rng.random() < self.noise:
            kind = self.rng.choice(["typo", "relations", "op", "having", "intent", "json", "limit"])
            if kind == "typo" and ir["projection"]:
                ir["projection"][0] = ir["projection"][0] + "S"
            elif kind == "relations":
                ir["relations"] = []
            elif kind == "op" and any("op" in f for f in ir["filters"]):
                f0 = next(f for f in ir["filters"] if "op" in f)
                f0["op"] = {"EQ": "=", "GTE": ">="}.get(f0["op"], f0["op"])
            elif kind == "having" and ir["having"]:
                ir["filters"] += ir["having"]
                ir["having"] = []
            elif kind == "intent":
                ir["intent"] = "SELCT"
            elif kind == "json":
                return "{" + ir_to_text(ir)[1:60]            # truncated JSON
            elif kind == "limit":
                ir["limit"] = None
        return ir_to_text(ir)


class CachedParser:
    """Wrap any parser: model output is generated once per question and stored in a JSON file, so ablations
    and re-evaluations (other databases, --no-stage2, ...) reuse the SAME Stage-1 predictions.
    Use one cache file per trained model."""

    def __init__(self, parser, path: str):
        self.parser, self.path = parser, Path(path)
        self.cache = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.target = getattr(parser, "target", "ir")

    def generate(self, question: str) -> str:
        if question not in self.cache:
            self.cache[question] = self.parser.generate(question)
            self.path.write_text(json.dumps(self.cache, ensure_ascii=False))
        return self.cache[question]
