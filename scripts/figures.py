"""Measures every simulated figure the pages quote, and writes it into them.

    python scripts/figures.py                 measure what is missing or out of date, then write (a few hours on 4 cores)
    python scripts/figures.py --only attack   measure one part again, then write
    python scripts/figures.py --share 0.25    the same, with a quarter of the backtest's counters: quicker and rougher
    python scripts/figures.py --write         write the pages from the measurements already in results/
    python scripts/figures.py --check         change nothing; fail if a page or a measurement is out of date
    python scripts/figures.py --same 1000     after a change that should not matter: simulate 1,000 of the backtest's saved
                                              sessions again. If all come out the same, the backtest is taken as up to date

Run it after any change to the score or the simulator, and before a release. A stopped run can be started again.

A figure in a page sits between two comments that GitHub does not show:
<!--fig solo_caught-->90%<!--/fig-->. To quote a new one, add it to its part's function and put its
name in the page. Figures from real films, and those measured on an older version, are typed
by hand and say so.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

# One thread for the maths in each process. The scripts already start a process per core, and more threads than cores made
# them two and a half times slower.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
RESULTS, MADE = ROOT / "results", ROOT / "results" / "figures.json"
PAGES = ("README.md", "docs/RESULTS.md", "docs/RED_TEAM.md", "docs/HOME_TESTING.md", "docs/ASSUMPTIONS.md")
SLOT = re.compile(r"<!--fig (\w+)-->(.*?)<!--/fig-->", re.S)

# Part: the command that measures it, what it leaves in results/, and what it measures with, apart from the score.
PARTS = {
    "backtest": (["scripts/evaluate.py"], "results.json", ()),
    "names": (["scripts/alert_names.py", "--out", "results/alert_names.json"], "alert_names.json", ("countwatch/edge.py", "scripts/evaluate.py")),
    "casefile": (["scripts/evaluate_casefile.py", "400"], "casefile.json", ()),
    "attack": (["redteam/attack.py", "--sessions", "200", "--out", "results/attack.json"], "attack.json", ("redteam/simulator.py", "redteam/disguises.json")),
    "bursts": (["scripts/burst_sim.py", "--out", "results/bursts.json"], "bursts.json", ()),
    "home": (["scripts/home_sim.py", "--out", "results/home.json"], "home.json", ("scripts/bet_card.py",)),
    "demo": (["scripts/demo_odds.py", "--out", "results/demo_odds.json"], "demo_odds.json", ()),
}
# Screens, typing and real sessions. They show or store the score but can't change a simulated one. Every other file in
# countwatch/ counts, also one that is added later. simulated.json is written by this script. edge.py names an alert that the
# score has already raised, so it only counts for the part that measures the names.
NOT_MEASURED = ("edge.py", "__init__.py", "__main__.py", "dashboard.py", "manual.py", "trials.py", "vision.py", "simulated.json")


def made_with(part: str) -> str:
    """Changes when the score, the simulator or the script that measures this part does."""
    files = [f for f in (ROOT / "countwatch").glob("*") if f.suffix in (".py", ".npz", ".json") and f.name not in NOT_MEASURED]
    command, _, more = PARTS[part]
    h = hashlib.sha256()
    for f in sorted(files) + [ROOT / name for name in (command[0], *more)]:
        data = f.read_bytes()
        h.update(f.name.encode() + b"\0" + (data if f.suffix == ".npz" else data.replace(b"\r\n", b"\n")))
    return h.hexdigest()[:12]


def pct(x: float, digits: int = 0) -> str:
    return f"{x:.{digits}%}"


def span(values, digits: int = 0) -> str:
    lo, hi = pct(min(values), digits), pct(max(values), digits)
    return lo if lo == hi else f"{lo} to {hi}"


def out_of_ten(x: float) -> str:
    return f"{round(10 * x)} in 10"


def backtest() -> tuple[dict, dict]:
    """Figures from the main backtest, and the summary the results view shows."""
    import report as R
    run = json.loads((RESULTS / "results.json").read_text())
    parts = run["parts"]
    R.main()
    o, memory = parts["ordinary"], parts["card_memory"]
    by_kind = {k: [r for r in parts["typical"] if r["kind"] == k] for k in R.LABEL}
    solo = [r for k, rows in by_kind.items() if k != "team_big_player" for r in rows]
    share = lambda rows, key="alert": R.hit(rows, key) / len(rows)
    noticed = lambda rows: R.noticed(rows) / len(rows)
    counters = lambda rows: [r for r in rows if "counter" in r["kind"]]
    others = lambda rows: [r for r in rows if "counter" not in r["kind"]]
    opens = ("counter_1_4", "counter_1_8", "counter_1_12")
    middle = {k: R.median_hands([r for r in parts["long"] if r["kind"] == k]) for k in R.LABEL if k != "team_big_player"}
    grid = {n: r for n, r in parts.items() if n.startswith("errors|") and "worst" not in n}
    some = [r for n, r in grid.items() if float(n.split("|")[1]) >= 0.02]
    worst, tens = parts["errors|worst"], parts["faults|tens read as sevens"]
    drift = [r for n, r in parts.items() if n.startswith("faults|")]
    right = lambda n, key: share(solo, key) / (share(solo, key) + share(o, key) * (n - 1))
    recent = memory + [r for r in o if r["kind"] == "card_memory"]
    two = [r for r in recent if "2d" in r["preset"]]
    shoe = [r for r in recent if "2d" not in r["preset"]]
    f = {
        "share": "all of them" if run["share"] == 1 else f"every ordinary session, and {pct(run['share'])} of the rest to save time",
        "sessions": f"{sum(map(len, parts.values())):,}",
        "solo_caught": pct(share(solo)), "solo_strong": pct(share(solo, "strong")), "solo_noticed": pct(noticed(solo)),
        "false_alarms": pct(share(o), 1), "false_strong": pct(share(o, "strong"), 2), "false_noticed": pct(noticed(o), 2), "false_exact": pct(share(o), 2),
        "open_caught": span([share(by_kind[k]) for k in opens]),
        "open_hands": " to ".join(dict.fromkeys(str(end(middle[k] for k in opens)) for end in (min, max))),
        "hands_1_8": str(middle["counter_1_8"]),
        "memory_flagged": pct(share(recent)), "memory_two_deck": pct(share(two)), "memory_shoe": pct(share(shoe)),
        "back_caught": pct(share(by_kind["back_counter"])), "back_noticed": pct(noticed(by_kind["back_counter"])),
        "team_caught": pct(share(by_kind["team_big_player"])), "team_noticed": pct(noticed(by_kind["team_big_player"])),
        "right_200": out_of_ten(right(200, "alert")), "wrong_200": out_of_ten(1 - right(200, "alert")),
        "right_200_strong": out_of_ten(right(200, "strong")),
        "tens_caught": pct(share(counters(tens))), "tens_false": pct(share(others(tens)), 1),
        "sixes_caught": pct(share(counters(parts["faults|half the sixes read as eights"]))),
        "sixes_false": pct(share(others(parts["faults|half the sixes read as eights"])), 1),
        "aces_caught": pct(share(counters(parts["faults|half the aces counted twice"]))),
        "aces_false": pct(share(others(parts["faults|half the aces counted twice"])), 1),
        "tenth_caught": pct(share(counters(parts["faults|10% wrong or missed"]))),
        "tenth_false": pct(share(others(parts["faults|10% wrong or missed"])), 1),
        "worst_caught": pct(share(counters(worst))), "worst_false": pct(share(others(worst)), 1),
        "errors_caught": span([share(counters(r)) for r in some]),
        "errors_n": " to ".join(f"{n(len(others(r)) for r in [*grid.values(), worst, *drift]):,}" for n in (min, max)),
        "errors_chance": f"{196 * (0.01 * 0.99 / min(len(others(r)) for r in [*grid.values(), worst, *drift])) ** 0.5:.1f}",
        "errors_false": span([share(others(r)) for r in [*grid.values(), worst, *drift]], 1),
        "tables": "\n\n" + re.sub(r"(?m)^## ", "### ", (RESULTS / "tables.md").read_text()).strip() + "\n\n",
    }
    cell = lambda rows: re.match(r"([\d.]+)% \((.*)\)", R.rate(R.hit(rows), len(rows))).groups()
    rounded = lambda rows: (float(cell(rows)[0]), cell(rows)[1])
    types = [[R.LABEL[k], *rounded(rows), middle.get(k)] for k, rows in by_kind.items()]
    types.append(["Stress: every disguise at once, no index plays", *rounded(parts["full_cover"]), None])
    kinds = {k: [r for r in o if r["kind"] == k] for k in ("card_memory", "hunch", "loss_chaser", "win_presser", "martingale", "flat")}
    view = {
        "source": "results/tables.md", "sessions": sum(map(len, parts.values())),
        "length": "60 to 400 rounds, perfect card reading",
        "caught": rounded(solo)[0], "caught_range": rounded(solo)[1],
        "false_alarms": rounded(o)[0], "false_range": rounded(o)[1], "ordinary_sessions": len(o),
        "strong_caught": round(100 * share(solo, "strong"), 1), "strong_false": round(100 * share(o, "strong"), 2),
        "types": sorted(types, key=lambda t: -t[1]),
        "ordinary": sorted(([k.replace("_", " "), *rounded(rows)] for k, rows in kinds.items() if rows), key=lambda t: -t[1]),
    }
    return f, view


def weights() -> dict:
    m = json.loads((ROOT / "countwatch" / "model.json").read_text())
    return {f"weight_{n}": f"{w:.2f}" if abs(w) < 1 else f"{w:.1f}" for n, w in m["weights"].items()}


def names() -> dict:
    """What the alerts of the backtest's typical counters and ordinary players are called."""
    n = json.loads((RESULTS / "alert_names.json").read_text())
    f = {}
    for who, (sessions, over, ever, *last) in zip(("solo", "ordinary"), n["groups"].values()):
        d = 0 if who == "solo" else 2
        f |= {f"{who}_over": pct(over / sessions, d), f"{who}_full": pct(ever / sessions, d)}
        f |= {f"{who}_{name}": pct(k / sessions, d) for name, k in zip(("alert", "watch", "note"), last)}
    return f


def attack() -> dict:
    a = json.loads((RESULTS / "attack.json").read_text())
    counters, disguises, ordinary, bettors = a["groups"].values()

    def rate(rows, column, when=1, digits=0):       # column 1: alerted, 2: that or "review first"
        return pct(sum(r[column][when] for r in rows) / sum(r[0] for r in rows), digits)
    pick = lambda *names: [counters[n] for n in names]
    recent = [v for k, v in ordinary.items() if k.startswith("hunch_")]
    others = [v for k, v in ordinary.items() if not k.startswith("hunch_")]
    plain = [v for k, v in counters.items() if k.startswith(("hilo_", "spread_"))]
    total = lambda rows: f"{sum(r[0] for r in rows):,}"
    f = {"disguises": str(len(disguises)), "disguise_sessions": total(disguises.values()),
         "attack_ordinary": rate(others, 1, digits=2), "attack_ordinary_n": total(others), "attack_ordinary_noticed": rate(others, 2, digits=2),
         "attack_recent": rate(recent, 1, digits=1), "attack_recent_n": total(recent),
         "random_flagged": rate(bettors.values(), 1, digits=1), "random_n": total(bettors.values())}
    groups = {"open": plain, "disguise": list(disguises.values()), "cover4": pick("full_cover_1-4"), "cover8": pick("full_cover_1-8"),
              "ace_five": pick("AceFive_1-8"), "tc3": pick("enters_tc3_leaves_shoe")}
    for name, rows in groups.items():
        f |= {f"{name}_100": rate(rows, 1, 0), f"{name}_200": rate(rows, 1), f"{name}_100_noticed": rate(rows, 2, 0),
              f"{name}_200_noticed": rate(rows, 2)}
    f["cover_200"] = span([sum(r[1][1] for r in groups[g]) / sum(r[0] for r in groups[g]) for g in ("cover4", "cover8")])
    f["cover_200_noticed"] = span([sum(r[2][1] for r in groups[g]) / sum(r[0] for r in groups[g]) for g in ("cover4", "cover8")])
    worst = sorted(((sum(r[1][1] for r in [v]) / v[0], k) for k, v in counters.items()))[:8]
    f["attack_worst"] = "\n\n| Kind of counter | Caught by round 200 |\n|---|---|\n" + "\n".join(
        f"| {k.replace('_', ' ')} | {pct(x)} |" for x, k in worst) + "\n\n"
    often = sorted(((v[1][1] / v[0], k) for k, v in ordinary.items()), reverse=True)[:4]
    f["attack_often"] = ", ".join(f"{k.replace('_', ' ')} {pct(x, 1)}" for x, k in often)
    return f


def casefile() -> dict:
    c = json.loads((RESULTS / "casefile.json").read_text())
    row = lambda kind, column, digits: " | ".join(pct(v[column], digits) for v in c["groups"][kind]["flagged"])
    people, kinds = c["groups"]["all ordinary"], ("counter_cover", "full_cover", "back_counter")
    last = {k: c["groups"][k]["flagged"][-1] for k in kinds}
    table = ["| Ever flagged after | " + " | ".join(f"{n} visit" + "s" * (n > 1) for n in c["visits"]) + " |", "|---" * 5 + "|",
             f"| **Case file, ordinary people** | {row('all ordinary', 1, 1)} |",
             f"| Score on each visit alone, ordinary people | {row('all ordinary', 0, 1)} |",
             f"| Case file, cover-bet counter | {row('counter_cover', 1, 0)} |",
             f"| Case file, every disguise at once | {row('full_cover', 1, 0)} |",
             f"| Case file, back-counter | {row('back_counter', 1, 0)} |"]
    end = people["flagged"][-1]
    return {"case_table": "\n\n" + "\n".join(table) + "\n\n",
            "case_people": f"{people['people'] + sum(c['groups'][k]['people'] for k in (*kinds, 'counter_1_8')):,}",
            "case_ordinary": pct(end[1], 1), "case_alone": pct(end[0], 1), "case_strict": pct(end[2], 1),
            "case_alone_caught": span([v[0] for v in last.values()]), "case_strict_caught": span([v[2] for v in last.values()])}


def home() -> dict:
    h = json.loads((RESULTS / "home.json").read_text())
    f = {f"home_{i}": " | ".join(pct(r[0] / h["runs"]) for r in rows) for i, rows in enumerate(h["cases"].values())}
    friend = sum(rows[-1][1] for rows in h["cases"].values())
    return {**f, "home_friend": f"{friend} of {len(h['cases']) * h['runs']}"}


def bursts() -> dict:
    b = json.loads((RESULTS / "bursts.json").read_text())
    return {"burst_n": f"{b['runs']:,}", **{f"burst_{n}": pct(c / b["runs"]) for n, c in zip(b["rounds"], b["caught"])}}


def demo() -> dict:
    d = json.loads((RESULTS / "demo_odds.json").read_text())
    return {"demo_runs": f"{d['runs']:,}", "demo_rounds": str(d["rounds"]), "demo_caught": pct(d["flagged"]["counter_1_8"] / d["runs"]),
            "demo_false": f"{sum(v for k, v in d['flagged'].items() if k != 'counter_1_8')} of the {2 * d['runs']:,}"}


def same(n: int) -> bool:
    """Do n saved sessions of the backtest, spread evenly over all of its parts, come out the same on this version?"""
    import evaluate as E
    done = dict(json.loads(line) for line in (RESULTS / "partial.jsonl").read_text().splitlines()[1:])
    parts = {}
    for task in E.tasks(1.0):
        if task[2] in done:
            parts.setdefault(task[0], []).append(task)
    rng = random.Random(0)
    some = [t for rows in parts.values() for t in rng.sample(rows, min(len(rows), -(-n // len(parts))))]
    with Pool() as pool:
        other = [seed for seed, row in pool.imap_unordered(E.numbered, some, 8) if json.loads(json.dumps(row)) != done[seed]]
    print(f"{len(some) - len(other)} of {len(some)} sessions from {len(parts)} parts came out the same" + (f". Not: {sorted(other)[:10]}" if other else ""))
    return not other


SMALL = (weights, names, attack, casefile, bursts, home, demo)


def fill(text: str, values: dict) -> str:
    def new(m):
        if m[1] not in values:
            raise KeyError(f"no figure called {m[1]}")
        return f"<!--fig {m[1]}-->{values[m[1]]}<!--/fig-->"
    return SLOT.sub(new, text)


def stale_pages(values: dict) -> list[str]:
    texts = {p: (ROOT / p).read_text(encoding="utf-8") for p in PAGES}
    return [p for p, t in texts.items() if fill(t, values) != t]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=PARTS, action="append", help="measure this part, even if it looks up to date")
    ap.add_argument("--share", default="1", help="passed to scripts/evaluate.py")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--same", type=int, metavar="SESSIONS")
    a = ap.parse_args()
    now = {p: made_with(p) for p in PARTS}
    old = json.loads(MADE.read_text(encoding="utf-8")) if MADE.exists() else {"score": {}, "figures": {}}
    if a.check:
        late = [p for p in PARTS if old["score"].get(p) != now[p]]
        pages = stale_pages(old["figures"])
        print("measured on an older score or simulator: " + ", ".join(late) if late else "every part was measured on this version")
        print("not matching results/figures.json: " + ", ".join(pages) if pages else "every page matches")
        sys.exit(bool(late or pages))
    if a.same:
        if not same(a.same):
            sys.exit("the backtest has to be measured again")
        old["score"]["backtest"] = now["backtest"]
        MADE.write_text(json.dumps(old, indent=1) + "\n", encoding="utf-8")
        return
    todo = a.only or [p for p in PARTS if old["score"].get(p) != now[p] or not (RESULTS / PARTS[p][1]).exists()]
    if not a.write:
        for part in todo:
            print(f"measuring: {part}", flush=True)
            subprocess.run([sys.executable, *PARTS[part][0], *(["--share", a.share] if part == "backtest" else [])], cwd=ROOT, check=True)
            old["score"][part] = now[part]
            MADE.write_text(json.dumps(old, indent=1) + "\n", encoding="utf-8")
    values = dict(old["figures"])
    if (RESULTS / "results.json").exists():         # too large for the repository, so its figures are kept instead
        f, view = backtest()
        values |= f
        (ROOT / "countwatch" / "simulated.json").write_text(json.dumps(view, indent=1) + "\n", encoding="utf-8")
    for make in SMALL:
        values |= make()
    MADE.write_text(json.dumps({"score": old["score"], "figures": values}, indent=1) + "\n", encoding="utf-8")
    for p in PAGES:
        path = ROOT / p
        path.write_text(fill(path.read_text(encoding="utf-8"), values), encoding="utf-8")
    subprocess.run([sys.executable, "-m", "countwatch", "demo", "--out", "docs/simulated.html"], cwd=ROOT, check=True)
    print("wrote " + ", ".join(PAGES) + " and docs/simulated.html. The three film pages show the same results view:")
    print("  python -m countwatch footage --out docs/index.html, docs/drawn.html and docs/real.html")


if __name__ == "__main__":
    main()
