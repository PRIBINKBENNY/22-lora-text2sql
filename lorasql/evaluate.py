"""Execution accuracy on the IID and held-out-template test sets.

    python -m lorasql.evaluate zero:HuggingFaceTB/SmolLM2-135M-Instruct few:HuggingFaceTB/SmolLM2-360M-Instruct lora:r8_qv

Each argument is <kind>:<what>. kinds: zero (chat-template zero-shot), few (3-shot completion prompt), lora / full (an
adapter from adapters/). Results are merged into docs/results.json; predictions go to docs/preds/<label>.jsonl.
"""
from __future__ import annotations

import json
import sys
import time

import torch

from .data import ROOT, build_db, run, same_result
from .lora import inject, load_lora
from .model import BASE, chat_prompt, extract_sql, generate, load_split, prompt, sample

SHOTS_IDX = (0, 21, 42)  # three fixed training examples (different templates)


def vote(con, greedy: str, candidates: list[str]) -> str:
    """Execution-guided self-consistency: run every candidate, drop errors and empty results, return a query whose result is the
    most common one. Falls back to the greedy query when nothing executes. The greedy query counts as one extra vote."""
    from collections import Counter

    from .data import _norm

    results = {}
    for q in [greedy, *candidates]:
        rows, err = run(con, q)
        if rows:
            results.setdefault(repr(sorted(map(repr, _norm(rows)))), []).append(q)
    if not results:
        return greedy
    best = Counter({k: len(v) for k, v in results.items()}).most_common(1)[0][0]
    qs = results[best]
    return greedy if greedy in qs else qs[0]


def load_model(kind: str, what: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kind = kind.replace("+vote", "")
    if kind in ("zero", "few"):
        return AutoModelForCausalLM.from_pretrained(what, dtype=torch.float32).eval(), AutoTokenizer.from_pretrained(what)
    ck = torch.load(ROOT / "adapters" / f"{what}.pt")
    cfg = ck["config"]
    model = AutoModelForCausalLM.from_pretrained(cfg["base"], dtype=torch.float32)
    if cfg["full"]:
        model.load_state_dict(ck["state"])
    else:
        inject(model, cfg["targets"], cfg["r"], cfg["alpha"], dropout=0.0)
        load_lora(model, ck["state"])
    return model.eval(), AutoTokenizer.from_pretrained(cfg["base"])


def evaluate(kind: str, what: str, splits=("test_iid", "test_ood")) -> dict:
    model, tok = load_model(kind, what)
    shots = [load_split("train")[i] for i in SHOTS_IDX]
    con = build_db()
    label = f"{kind}:{what.split('/')[-1]}"
    res, preds = {"label": label}, []
    for sp in splits:
        rows = load_split(sp)
        ps = [chat_prompt(tok, r["question"]) if kind == "zero" else prompt(r["question"], shots if kind == "few" else ())
              for r in rows]
        t = time.time()
        outs = generate(model, tok, ps)
        sqls = [extract_sql(o) for o in outs]
        if kind.endswith("+vote"):
            cands = sample(model, tok, ps)
            sqls = [vote(con, g, [extract_sql(c) for c in cs]) for g, cs in zip(sqls, cands)]
        ok = [same_result(con, s, r["sql"]) for s, r in zip(sqls, rows)]
        valid = [run(con, s)[0] is not None for s in sqls]
        per_t = {}
        for r, o in zip(rows, ok):
            per_t.setdefault(r["template"], []).append(o)
        res[sp] = {"exec_acc": sum(ok) / len(ok), "valid_sql": sum(valid) / len(valid), "n": len(ok),
                   "seconds": round(time.time() - t, 1), "per_template": {k: sum(v) / len(v) for k, v in per_t.items()}}
        preds += [{"split": sp, **r, "pred": s, "raw": o, "correct": c} for r, s, o, c in zip(rows, sqls, outs, ok)]
        print(f"{label:32s} {sp:9s} exec acc {100 * res[sp]['exec_acc']:5.1f}%   valid SQL {100 * res[sp]['valid_sql']:5.1f}%",
              flush=True)
    (ROOT / "docs" / "preds").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "preds" / f"{label.replace(':', '_')}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in preds))
    path = ROOT / "docs" / "results.json"
    allres = json.loads(path.read_text()) if path.exists() else {}
    allres[label] = res
    path.write_text(json.dumps(allres, indent=1))
    return res


if __name__ == "__main__":
    for arg in sys.argv[1:] or [f"zero:{BASE}"]:
        k, w = arg.split(":", 1)
        evaluate(k, w)
