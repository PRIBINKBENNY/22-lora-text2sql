"""Fine-tune SmolLM2-135M-Instruct for text-to-SQL, with LoRA or fully, on CPU.

    python -m lorasql.train --name r8_qv --r 8 --targets q_proj v_proj
    python -m lorasql.train --name full --full

Loss is computed on the SQL tokens only (the prompt is masked). Saves adapters/<name>.pt (LoRA A/B matrices, or the full
state dict for --full) and docs/train_<name>.json (loss curve, trainable params, wall time).
"""
from __future__ import annotations

import argparse
import json
import random
import time

import torch

from .data import ROOT
from .lora import count_params, inject, lora_state
from .model import BASE, load_split, prompt


def encode(tok, ex):
    p = tok(prompt(ex["question"])).input_ids
    t = tok(" " + ex["sql"]).input_ids + [tok.eos_token_id]
    return p + t, [-100] * len(p) + t


def batches(tok, rows, bs, rng):
    rows = rows[:]
    rng.shuffle(rows)
    for i in range(0, len(rows) - bs + 1, bs):
        enc = [encode(tok, r) for r in rows[i:i + bs]]
        n = max(len(x) for x, _ in enc)
        ids = torch.full((bs, n), tok.pad_token_id or tok.eos_token_id)
        lab = torch.full((bs, n), -100)
        att = torch.zeros((bs, n), dtype=torch.long)
        for j, (x, y) in enumerate(enc):
            ids[j, :len(x)], lab[j, :len(y)], att[j, :len(x)] = torch.tensor(x), torch.tensor(y), 1
        yield ids, lab, att


def train(name, r=8, alpha=16, targets=("q_proj", "v_proj"), full=False, epochs=3, bs=8, lr=None, seed=0, base=BASE):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    rng = random.Random(seed)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    if full:
        lr = lr or 5e-5
        wrapped = []
    else:
        lr = lr or 1e-3
        wrapped = inject(model, targets, r, alpha)
    trainable, total = count_params(model)
    print(f"{name}: {trainable:,} trainable / {total:,} ({100 * trainable / total:.2f}%), {len(wrapped)} wrapped layers")
    rows = load_split("train")
    steps = epochs * (len(rows) // bs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / steps))
    model.train()
    log, step, t0 = [], 0, time.time()
    for ep in range(epochs):
        for ids, lab, att in batches(tok, rows, bs, rng):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            log.append(round(loss.item(), 4))
            step += 1
            if step % 10 == 0:
                print(f"  ep {ep} step {step}/{steps} loss {sum(log[-10:]) / 10:.3f}  {time.time() - t0:.0f}s", flush=True)
    model.eval()
    (ROOT / "adapters").mkdir(exist_ok=True)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()} if full else lora_state(model)
    torch.save({"config": {"r": r, "alpha": alpha, "targets": list(targets), "full": full, "base": base}, "state": state},
               ROOT / "adapters" / f"{name}.pt")
    info = {"name": name, "trainable": trainable, "total": total, "steps": step, "lr": lr, "epochs": epochs, "batch": bs,
            "seconds": round(time.time() - t0, 1), "loss": log, "config": {"r": r, "alpha": alpha, "targets": list(targets),
                                                                           "full": full}}
    (ROOT / "docs" / f"train_{name}.json").write_text(json.dumps(info))
    return model, tok, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--targets", nargs="+", default=["q_proj", "v_proj"])
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train(a.name, a.r, a.alpha or 2 * a.r, tuple(a.targets), a.full, a.epochs, lr=a.lr, seed=a.seed)
