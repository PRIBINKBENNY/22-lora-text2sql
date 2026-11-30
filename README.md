# 22 · lora-text2sql

**LoRA written from scratch, used to teach a 135M-parameter model to turn questions into SQL, trained on a laptop-class CPU
in 6 minutes. Every prediction is graded by running it against a real SQLite database.**

![results](docs/results.png)

**Status: v0.2, what to adapt: rank, layers, or everything?**

## The task

A small company database ([`data.py`](lorasql/data.py)): `departments`, `employees`, `projects`, `assignments` (10 departments,
120 people, 24 projects, 260 assignments). Questions come from 22 query templates, each with several paraphrases:

```
Q:  How many managers are in Marketing?
SQL: SELECT COUNT(*) FROM employees e JOIN departments d ON e.dept_id = d.id
     WHERE d.name = 'Marketing' AND e.title = 'manager'
```

Two test sets separate **memorising** from **generalising**:

| split | size | what's new compared with training |
|---|---|---|
| `train` | 268 | — (16 templates, 2 of their 3 paraphrases, 70% of slot values) |
| `test_iid` | 53 | the **unseen third paraphrase** and **unseen values** (other departments, titles, years…) |
| `test_ood` | 68 | **6 held-out query shapes** that recombine pieces training teaches (city filters through a join, `HAVING`, top-N within a department…) |

**Execution accuracy:** the predicted SQL is run; it's correct if it returns the same rows as the gold query (order matters only if
the gold has `ORDER BY`). Gold queries that return nothing are excluded, so an empty answer can't score by accident.

## LoRA from scratch ([`lora.py`](lorasql/lora.py))

```python
y = W x + (alpha / r) * B (A x)        # W frozen; A: r×in (Kaiming init), B: out×r (zeros)
```

* `B = 0` at init, so the adapted model *is* the base model at step 0 (tested exactly).
* Only `A` and `B` receive gradients (tested), and `merge()` folds `B A` into `W` so inference costs nothing extra (tested to 1e-5).
* Loss on SQL tokens only; the schema + question prompt is masked out.

## v0.1: prompting vs LoRA

All fine-tuning uses **SmolLM2-135M-Instruct**, LoRA r=8, alpha=16 on `q_proj` and `v_proj` (**460,800 trainable parameters,
0.34% of the model**, a 1.8 MB adapter in [`adapters/`](adapters/)), 3 epochs, batch 8, lr 1e-3. **6.2 minutes on 2 CPU threads.**

| method | seen templates (IID) | held-out shapes (OOD) | valid SQL (IID) |
|---|---|---|---|
| 135M zero-shot (chat template) | 0.0% | 4.4% | 3.8% |
| 135M 3-shot | 24.5% | 8.8% | 58.5% |
| 360M zero-shot | 11.3% | 13.2% | 52.8% |
| 360M 3-shot | 24.5% | 7.4% | 73.6% |
| **135M + LoRA r=8 (q, v)** | **58.5%** | **17.6%** | **88.7%** |

* **Six minutes of LoRA beats a model 2.7× bigger with examples in its prompt**, by 34 points on IID.
* **It learned the templates, not SQL.** Every error on IID was a *wording* it hadn't seen:
  * "How much does the **best-paid** person in Robotics make?" → `SUM(salary)` instead of `MAX`
  * "Which staff are **on the Pulse project**?" → `WHERE title = 'Pulse'` (it never saw "staff … on" mean a join)
  * "List the 4 best-paid staff, **highest first**" → `WHERE salary > ?`
* **Held-out query shapes are mostly out of reach (17.6%).** It can only produce `HAVING` or a city filter through a join if it
  composes pieces, and at r=8 on two projections it mostly falls back to the nearest memorised template.

```bash
pip install -e ".[dev]"
python -m lorasql.data                                   # regenerate the dataset (deterministic)
python -m lorasql.train --name r8_qv --r 8 --targets q_proj v_proj
python -m lorasql.evaluate lora:r8_qv few:HuggingFaceTB/SmolLM2-360M-Instruct
python -m lorasql.viz
pytest -q
```

## v0.2: rank, target layers, full fine-tuning

Same data, same 3 epochs, lr 1e-3 for LoRA and 5e-5 for full fine-tuning. The two most interesting settings were repeated with
different seeds (the error bars in the figure above show min–max).

| method | trainable params | final train loss | seen templates (IID) | held-out shapes (OOD) |
|---|---|---|---|---|
| LoRA r=2, q/v | 115k (0.09%) | 0.083 | 41.5% | 4.4% |
| **LoRA r=8, q/v** (3 seeds) | 461k (0.34%) | 0.020–0.028 | 54.7 / 58.5 / 60.4% | **17.6 / 17.6 / 19.1%** |
| LoRA r=8, all 7 projections | 2.4M (1.8%) | 0.009 | 54.7% | 1.5% |
| LoRA r=64, all 7 projections | 19.5M (12.7%) | 0.003 | **66.0%** | 10.3% |
| full fine-tune (2 seeds) | 134.5M (100%) | 0.002 | 52.8 / 62.3% | **0.0 / 0.0%** |

* **More trainable capacity → more memorisation of the query shapes it saw.** Full fine-tuning drives the training loss to 0.002 and
  scores **0% on held-out shapes with both seeds**; r=8 on q/v stops at a higher loss and is the only setting that composes anything
  new, consistently across 3 seeds (17.6–19.1%). Too little capacity (r=2) underfits everything.
* **Where LoRA goes matters as much as its rank.** At the same r=8, adapting all seven projections (5× the parameters) is no better on
  IID and collapses on OOD (1.5%). The MLP adapters let it memorise templates.
* **r=64 on everything has the best IID (66%)** but gives back half the OOD accuracy. If your traffic only ever looks like your training
  set, that's the one to ship; if users ask new kinds of questions, it isn't.
* **Seeds matter:** the same r=8 q/v config ranges 54.7–60.4% IID, and full fine-tuning 52.8–62.3%. Single-run differences of a few
  points on 53 test questions are noise.
* What collapse looks like: asked *"Which interns in Robotics were hired after 2017?"*, the all-projection adapter answers
  `SELECT name FROM employees WHERE hire_year > 2017`: the nearest memorised template, with two of the three conditions silently
  dropped.

**Merging works as advertised:** folding the r=8 adapter into the base weights ([`merge_check.py`](lorasql/merge_check.py)) gives
**53/53 identical predictions**, with no adapter overhead at inference.

![loss](docs/loss.png)

```bash
python -m lorasql.train --name r64_all --r 64 --targets q_proj k_proj v_proj o_proj gate_proj up_proj down_proj
python -m lorasql.train --name full --full
python -m lorasql.train --name r8_qv_s1 --r 8 --targets q_proj v_proj --seed 1
python -m lorasql.merge_check r8_qv
```
