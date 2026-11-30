"""Prompt format, SQL extraction and batched greedy generation."""
from __future__ import annotations

import json
import re

import torch

from .data import ROOT

BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
SCHEMA_SHORT = ("departments(id, name, city, budget)\n"
                "employees(id, name, dept_id, title, salary, hire_year)\n"
                "projects(id, name, dept_id, status, deadline_year)\n"
                "assignments(employee_id, project_id, hours)")


def load_split(name: str) -> list[dict]:
    return [json.loads(line) for line in (ROOT / "data" / f"{name}.jsonl").read_text().splitlines()]


def prompt(question: str, shots: list[dict] = ()) -> str:
    """Plain completion prompt (used for fine-tuning and few-shot)."""
    ex = "".join(f"Question: {s['question']}\nSQL: {s['sql']}\n\n" for s in shots)
    return f"SQLite tables:\n{SCHEMA_SHORT}\n\n{ex}Question: {question}\nSQL:"


def chat_prompt(tok, question: str) -> str:
    """Zero-shot instruction prompt via the model's own chat template."""
    msg = (f"Write one SQLite query that answers the question. Tables:\n{SCHEMA_SHORT}\n\nQuestion: {question}\n"
           "Reply with only the SQL.")
    return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)


def extract_sql(text: str) -> str:
    text = text.strip()
    m = re.search(r"```(?:sql)?\s*(.*?)(?:```|$)", text, re.S | re.I)
    if m:
        text = m.group(1)
    m = re.search(r"\bSELECT\b.*", text, re.S | re.I)
    if m:
        text = m.group(0)
    return text.split("\n\n")[0].split(";")[0].replace("\n", " ").strip()


@torch.inference_mode()
def generate(model, tok, prompts: list[str], max_new: int = 72, batch: int = 8) -> list[str]:
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    outs = []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id,
                             stop_strings=["\n\n", "Question:"], tokenizer=tok)
        outs += tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return outs


@torch.inference_mode()
def sample(model, tok, prompts: list[str], n: int = 8, temperature: float = 0.8, max_new: int = 72, batch: int = 4,
           seed: int = 0) -> list[list[str]]:
    """n sampled completions per prompt."""
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(seed)
    outs = []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=temperature, top_p=0.95,
                             num_return_sequences=n, pad_token_id=tok.pad_token_id, stop_strings=["\n\n", "Question:"],
                             tokenizer=tok)
        dec = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        outs += [dec[j * n:(j + 1) * n] for j in range(len(dec) // n)]
    return outs
