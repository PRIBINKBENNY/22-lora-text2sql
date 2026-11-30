"""Merge an adapter into the base weights and check nothing changes:  python -m lorasql.merge_check r8_qv

Generates SQL for the IID test set with the adapter attached, merges B A into W, generates again, and compares predictions
and wall time. Writes docs/merge_<name>.json.
"""
from __future__ import annotations

import json
import sys
import time

import torch

from .data import ROOT
from .evaluate import load_model
from .lora import merge_all
from .model import extract_sql, generate, load_split, prompt


def main(name="r8_qv"):
    torch.manual_seed(0)
    model, tok = load_model("lora", name)
    rows = load_split("test_iid")
    ps = [prompt(r["question"]) for r in rows]
    t = time.time()
    a = [extract_sql(o) for o in generate(model, tok, ps)]
    t_adapter = time.time() - t
    n = merge_all(model)
    t = time.time()
    b = [extract_sql(o) for o in generate(model, tok, ps)]
    t_merged = time.time() - t
    out = {"adapter": name, "merged_layers": n, "identical": sum(x == y for x, y in zip(a, b)), "n": len(a),
           "seconds_adapter": round(t_adapter, 1), "seconds_merged": round(t_merged, 1)}
    print(out)
    (ROOT / "docs" / f"merge_{name}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main(*sys.argv[1:])
