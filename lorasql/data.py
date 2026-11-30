"""A small company database and a text-to-SQL dataset generated from it:  python -m lorasql.data

Every question comes from a template with several paraphrases. Splits are built to separate memorising from generalising:

* train      : 16 templates, paraphrases 0-1, slot values drawn from the train pool
* test_iid   : the same 16 templates, but an unseen paraphrase (2) and unseen slot values
* test_ood   : 6 held-out templates that recombine pieces the train set teaches (joins, GROUP BY, HAVING, ORDER BY)

Gold SQL is executed against the database; a prediction is correct if its result rows match (order-insensitive unless the
gold query has ORDER BY).
"""
from __future__ import annotations

import json
import random
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = """CREATE TABLE departments (id INTEGER PRIMARY KEY, name TEXT, city TEXT, budget INTEGER);
CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, dept_id INTEGER, title TEXT, salary INTEGER, hire_year INTEGER);
CREATE TABLE projects (id INTEGER PRIMARY KEY, name TEXT, dept_id INTEGER, status TEXT, deadline_year INTEGER);
CREATE TABLE assignments (employee_id INTEGER, project_id INTEGER, hours INTEGER);"""

DEPTS = [("Robotics", "Bengaluru"), ("Research", "London"), ("Sales", "Dubai"), ("Finance", "London"), ("Design", "Berlin"),
         ("Support", "Bengaluru"), ("Marketing", "Sydney"), ("Legal", "Berlin"), ("Platform", "Auckland"), ("Security", "Dubai")]
TITLES = ["engineer", "manager", "analyst", "designer", "intern", "director", "scientist", "technician"]
STATUSES = ["active", "paused", "done", "planned"]
FIRST = ["Asha", "Ben", "Chloe", "Dev", "Ema", "Farah", "Gio", "Hana", "Ivan", "Jia", "Kofi", "Lena", "Mo", "Nina", "Omar", "Priya",
         "Quinn", "Ravi", "Sara", "Tom", "Uma", "Vik", "Wen", "Xavi", "Yara", "Zoe"]
LAST = ["Shah", "Okafor", "Muller", "Rossi", "Tanaka", "Silva", "Novak", "Kumar", "Evans", "Haddad", "Lee", "Moreau"]
PROJ = ["Atlas", "Beacon", "Comet", "Delta", "Echo", "Falcon", "Granite", "Helix", "Ion", "Juno", "Kepler", "Lumen", "Mosaic",
        "Nimbus", "Orbit", "Pulse", "Quartz", "Raven", "Sierra", "Titan", "Umbra", "Vega", "Willow", "Zephyr"]


def build_db(path: str | Path = ":memory:", seed: int = 7) -> sqlite3.Connection:
    rng = random.Random(seed)
    con = sqlite3.connect(str(path))
    con.executescript(SCHEMA)
    for i, (n, c) in enumerate(DEPTS, 1):
        con.execute("INSERT INTO departments VALUES (?,?,?,?)", (i, n, c, rng.randrange(200, 2000) * 1000))
    names = rng.sample([f"{f} {l}" for f in FIRST for l in LAST], 120)
    for i, n in enumerate(names, 1):
        t = rng.choice(TITLES)
        base = {"intern": 25, "technician": 45, "analyst": 55, "designer": 60, "engineer": 75, "scientist": 85, "manager": 95,
                "director": 140}[t]
        con.execute("INSERT INTO employees VALUES (?,?,?,?,?,?)",
                    (i, n, rng.randrange(1, 11), t, (base + rng.randrange(-10, 25)) * 1000, rng.randrange(2012, 2026)))
    for i, n in enumerate(PROJ, 1):
        con.execute("INSERT INTO projects VALUES (?,?,?,?,?)", (i, n, rng.randrange(1, 11), rng.choice(STATUSES), rng.randrange(2025, 2030)))
    pairs = set()
    while len(pairs) < 260:
        pairs.add((rng.randrange(1, 121), rng.randrange(1, len(PROJ) + 1)))
    for e, p in sorted(pairs):
        con.execute("INSERT INTO assignments VALUES (?,?,?)", (e, p, rng.randrange(2, 40)))
    con.commit()
    return con


# (template id, [paraphrases], sql, slot kinds).  {slots} are filled in both question and SQL.
TRAIN_T = [
    ("count_dept", ["How many employees work in the {dept} department?", "Count the staff in {dept}.",
                    "What is the headcount of {dept}?"],
     "SELECT COUNT(*) FROM employees e JOIN departments d ON e.dept_id = d.id WHERE d.name = '{dept}'"),
    ("names_title", ["List the names of all {title}s.", "Who are the {title}s?", "Give me every employee whose title is {title}."],
     "SELECT name FROM employees WHERE title = '{title}'"),
    ("avg_salary_title", ["What is the average salary of {title}s?", "Average pay for a {title}?",
                          "On average, how much does a {title} earn?"],
     "SELECT AVG(salary) FROM employees WHERE title = '{title}'"),
    ("max_salary_dept", ["What is the highest salary in {dept}?", "Top salary in the {dept} department?",
                         "How much does the best-paid person in {dept} make?"],
     "SELECT MAX(salary) FROM employees e JOIN departments d ON e.dept_id = d.id WHERE d.name = '{dept}'"),
    ("hired_after", ["Which employees were hired after {year}?", "Names of people who joined after {year}.",
                     "List staff with a hire year later than {year}."],
     "SELECT name FROM employees WHERE hire_year > {year}"),
    ("salary_above", ["Who earns more than {amount}?", "List employees with a salary above {amount}.",
                      "Which staff are paid over {amount}?"],
     "SELECT name FROM employees WHERE salary > {amount}"),
    ("depts_city", ["Which departments are based in {city}?", "Name the departments located in {city}.",
                    "What departments does the {city} office have?"],
     "SELECT name FROM departments WHERE city = '{city}'"),
    ("projects_status", ["Which projects are {status}?", "List all {status} projects.", "Show the names of projects with status {status}."],
     "SELECT name FROM projects WHERE status = '{status}'"),
    ("count_per_dept", ["How many employees does each department have?", "Headcount per department.",
                        "For every department, count its employees."],
     "SELECT d.name, COUNT(*) FROM employees e JOIN departments d ON e.dept_id = d.id GROUP BY d.name"),
    ("avg_salary_per_title", ["What is the average salary for each title?", "Average pay by job title.",
                              "For each title, what do people earn on average?"],
     "SELECT title, AVG(salary) FROM employees GROUP BY title"),
    ("top_n_salary", ["Who are the {n} highest-paid employees?", "Top {n} earners.", "List the {n} best-paid staff, highest first."],
     "SELECT name FROM employees ORDER BY salary DESC LIMIT {n}"),
    ("projects_dept", ["Which projects belong to the {dept} department?", "List {dept}'s projects.",
                       "What projects is {dept} running?"],
     "SELECT p.name FROM projects p JOIN departments d ON p.dept_id = d.id WHERE d.name = '{dept}'"),
    ("emp_on_project", ["Who works on project {project}?", "List the employees assigned to {project}.",
                        "Which staff are on the {project} project?"],
     "SELECT e.name FROM employees e JOIN assignments a ON e.id = a.employee_id JOIN projects p ON a.project_id = p.id "
     "WHERE p.name = '{project}'"),
    ("hours_project", ["How many hours in total are logged on {project}?", "Total hours spent on project {project}?",
                       "Sum of assignment hours for {project}?"],
     "SELECT SUM(a.hours) FROM assignments a JOIN projects p ON a.project_id = p.id WHERE p.name = '{project}'"),
    ("depts_budget_above", ["Which departments have a budget over {budget}?", "Departments with budgets above {budget}.",
                            "List departments whose budget exceeds {budget}."],
     "SELECT name FROM departments WHERE budget > {budget}"),
    ("count_title_dept", ["How many {title}s are in {dept}?", "Number of {title}s in the {dept} department?",
                          "Count {dept}'s {title}s."],
     "SELECT COUNT(*) FROM employees e JOIN departments d ON e.dept_id = d.id WHERE d.name = '{dept}' AND e.title = '{title}'"),
]
OOD_T = [
    ("avg_salary_city", ["What is the average salary of employees based in {city}?", "Average pay in the {city} office?"],
     "SELECT AVG(e.salary) FROM employees e JOIN departments d ON e.dept_id = d.id WHERE d.city = '{city}'"),
    ("depts_more_than_n", ["Which departments have more than {n} employees?", "Departments with over {n} staff."],
     "SELECT d.name FROM employees e JOIN departments d ON e.dept_id = d.id GROUP BY d.name HAVING COUNT(*) > {n}"),
    ("titles_in_dept_hired_after", ["Which {title}s in {dept} were hired after {year}?",
                                   "List {dept}'s {title}s who joined after {year}."],
     "SELECT e.name FROM employees e JOIN departments d ON e.dept_id = d.id WHERE d.name = '{dept}' AND e.title = '{title}' "
     "AND e.hire_year > {year}"),
    ("projects_city", ["Which projects are run by departments in {city}?", "List projects owned by the {city} office."],
     "SELECT p.name FROM projects p JOIN departments d ON p.dept_id = d.id WHERE d.city = '{city}'"),
    ("top_n_dept", ["Who are the {n} highest-paid employees in {dept}?", "Top {n} earners in the {dept} department."],
     "SELECT e.name FROM employees e JOIN departments d ON e.dept_id = d.id WHERE d.name = '{dept}' ORDER BY e.salary DESC LIMIT {n}"),
    ("count_status_dept", ["How many {status} projects does {dept} have?", "Number of {dept} projects that are {status}?"],
     "SELECT COUNT(*) FROM projects p JOIN departments d ON p.dept_id = d.id WHERE d.name = '{dept}' AND p.status = '{status}'"),
]


def _pools(rng):
    """Split every slot's values into train / test pools so test questions use unseen values."""
    vals = {"dept": [d for d, _ in DEPTS], "city": sorted({c for _, c in DEPTS}), "title": TITLES, "status": STATUSES,
            "project": PROJ, "year": list(range(2014, 2025)), "amount": [k * 10000 for k in range(5, 15)],
            "budget": [k * 100000 for k in range(3, 18)], "n": [2, 3, 4, 5, 6, 7, 8, 10, 12, 15]}
    pools = {}
    for k, v in vals.items():
        v = v[:]
        rng.shuffle(v)
        cut = max(1, round(len(v) * 0.7)) if len(v) > 4 else len(v)  # tiny slots (cities, statuses) are shared
        pools[k] = (v[:cut], v[cut:] or v[:cut])
    return pools


def _fill(rng, tid, para, sql, pool_idx, pools):
    import string

    keys = {f for _, f, _, _ in string.Formatter().parse(sql + para) if f}
    slot = {k: rng.choice(pools[k][pool_idx]) for k in keys}
    fmt = {k: (f"{v:,}" if k in ("amount", "budget") else v) for k, v in slot.items()}
    return {"template": tid, "question": para.format(**fmt), "sql": sql.format(**slot)}


def make(seed: int = 0, n_train: int = 800, n_iid: int = 160, n_ood: int = 120) -> dict:
    rng = random.Random(seed)
    pools = _pools(rng)
    con = build_db()
    split = {"train": [], "test_iid": [], "test_ood": []}
    seen = set()

    def add(name, tid, para, sql, pool_idx):
        for _ in range(50):
            ex = _fill(rng, tid, para, sql, pool_idx, pools)
            if ex["question"] not in seen and run(con, ex["sql"])[0]:  # no empty golds: "nothing" would match by accident
                seen.add(ex["question"])
                split[name].append(ex)
                return

    for i in range(n_train):
        tid, paras, sql = TRAIN_T[i % len(TRAIN_T)]
        add("train", tid, paras[rng.randrange(2)], sql, 0)
    for i in range(n_iid):
        tid, paras, sql = TRAIN_T[i % len(TRAIN_T)]
        add("test_iid", tid, paras[2], sql, 1)
    for i in range(n_ood):
        tid, paras, sql = OOD_T[i % len(OOD_T)]
        add("test_ood", tid, paras[rng.randrange(len(paras))], sql, 1)
    return split


def run(con, sql: str):
    try:
        return con.execute(sql).fetchall(), None
    except Exception as e:  # noqa: BLE001  (any SQL error counts as wrong)
        return None, str(e)


def _norm(rows):
    return [tuple(round(x, 2) if isinstance(x, float) else x for x in r) for r in rows]


def same_result(con, pred: str, gold: str) -> bool:
    g, _ = run(con, gold)
    p, err = run(con, pred)
    if p is None:
        return False
    g, p = _norm(g), _norm(p)
    if "ORDER BY" in gold.upper():
        return p == g
    return sorted(map(repr, p)) == sorted(map(repr, g))


def main():
    con = build_db()
    s = make()
    for name, rows in s.items():
        empty = sum(1 for r in rows if not run(con, r["sql"])[0])
        (ROOT / "data" / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{name:9s} {len(rows):4d} examples, {len({r['template'] for r in rows})} templates, {empty} with empty results")


if __name__ == "__main__":
    main()
