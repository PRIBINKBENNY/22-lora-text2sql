import torch
from torch import nn

from lorasql.data import build_db, make, same_result
from lorasql.lora import LoRALinear, count_params, inject, lora_state, merge_all
from lorasql.model import extract_sql


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(16, 16)
        self.v_proj = nn.Linear(16, 8)
        self.out = nn.Linear(8, 4)

    def forward(self, x):
        return self.out(torch.relu(self.v_proj(torch.relu(self.q_proj(x)))))


def test_identity_at_init_and_only_adapters_train():
    torch.manual_seed(0)
    m = Tiny()
    x = torch.randn(5, 16)
    before = m(x)
    wrapped = inject(m, ("q_proj", "v_proj"), r=4, dropout=0.0)
    assert wrapped == [".q_proj", ".v_proj"]
    assert torch.equal(m(x), before)  # B = 0  ->  exactly the base model
    m(x).sum().backward()
    for n, p in m.named_parameters():
        assert (p.grad is not None) == n.endswith((".A", ".B")), n
    tr, tot = count_params(m)
    assert tr == 4 * 16 + 16 * 4 + 4 * 16 + 8 * 4


def test_merge_matches_unmerged():
    torch.manual_seed(1)
    m = Tiny()
    inject(m, ("q_proj", "v_proj"), r=4, dropout=0.0)
    for mod in m.modules():
        if isinstance(mod, LoRALinear):
            nn.init.normal_(mod.B, std=0.5)
    x = torch.randn(7, 16)
    y = m(x)
    assert len(lora_state(m)) == 4
    assert merge_all(m) == 2
    assert torch.allclose(m(x), y, atol=1e-5)


def test_dataset_and_exec_match():
    con = build_db()
    s = make()
    assert {r["template"] for r in s["train"]}.isdisjoint({r["template"] for r in s["test_ood"]})
    assert not ({r["question"] for r in s["train"]} & {r["question"] for r in s["test_iid"]})
    g = "SELECT name FROM departments WHERE city = 'London'"
    assert same_result(con, "SELECT d.name FROM departments d WHERE d.city='London' ORDER BY name", g)
    assert not same_result(con, "SELECT name FROM departments", g)
    assert not same_result(con, "SELEC nonsense", g)
    o = "SELECT name FROM employees ORDER BY salary DESC LIMIT 3"
    assert not same_result(con, "SELECT name FROM employees ORDER BY salary ASC LIMIT 3", o)


def test_extract_sql():
    assert extract_sql(" SELECT a FROM t;\nQuestion: x") == "SELECT a FROM t"
    assert extract_sql("Sure!\n```sql\nSELECT a\nFROM t\n```") == "SELECT a FROM t"


def test_vote_prefers_majority_executable_result():
    from lorasql.evaluate import vote
    con = build_db()
    good = "SELECT name FROM departments WHERE city = 'London'"
    same = "SELECT d.name FROM departments d WHERE d.city = 'London'"
    assert vote(con, "SELEC broken", [good, same, "SELECT name FROM departments WHERE city = 'Mars'"]) == good
    assert vote(con, "SELEC broken", ["also broken"]) == "SELEC broken"
    assert vote(con, same, [good, "SELECT name FROM departments"]) == same  # greedy wins ties with its own result
