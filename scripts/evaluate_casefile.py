"""How the case file does over repeat visits, against scoring each visit alone.

    python scripts/evaluate_casefile.py [tables per group]

People keep their habits between visits, only the luck changes. Seeds start at
30,000,000 and are used for nothing else.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from countwatch.casefile import CaseFile
from countwatch.detector import ALERT_LINE, Detector
from countwatch.features import features
from countwatch.players import ORDINARY, make_player
from countwatch.rules import PRESETS
from countwatch.sim import Seat, Table
from countwatch.tracker import run

SEED, VISITS, SEATS = 30_000_000, 20, 5
AT = (1, 5, 10, 20)
COUNTERS = ("counter_1_8", "counter_cover", "full_cover", "back_counter")
GAMES = ("vegas_6d_s17", "vegas_6d_h17", "vegas_8d_h17", "vegas_2d_h17")


def table(job):
    """Up to five people who meet at one table on twenty visits."""
    number, counters = job
    rng = random.Random(SEED + number)
    rules = PRESETS[rng.choice(GAMES)]
    names, weights = list(ORDINARY), [w for _, w in ORDINARY.values()]
    kinds = list(COUNTERS) if counters else rng.choices(names, weights, k=SEATS)
    habits = [rng.getrandbits(48) for _ in kinds]
    book, detector = CaseFile(), Detector.load()
    single = [[] for _ in kinds]
    for _ in range(VISITS):
        seats = []
        for i, (kind, habit) in enumerate(zip(kinds, habits)):
            player = make_player(kind, random.Random(habit), rules)
            player.rng = random.Random(rng.getrandbits(48))
            seats.append(Seat(f"P{i}", player))
        logs = run(Table(rules, seats, rng).run(rng.randint(40, 130))).logs
        for i in range(len(kinds)):
            log = logs.get(f"P{i}")
            peak = 0.0
            if log is not None:
                book.add(str(i), log, rules.decks)
                X, _ = features(log, rules.decks)
                peak = float(np.max(detector.score(X))) if len(X) else 0.0
            single[i].append(peak)
    out = []
    for i, kind in enumerate(kinds):
        # Visits too short to file do not change the score.
        visits = book.people.get(str(i), [])
        scores = [book.score(visits[:k]) for k in range(1, len(visits) + 1)]
        scores = [-99.0] * (VISITS - len(scores)) + scores
        out.append((kind, single[i], scores))
    return out


def main():
    tables = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    model = CaseFile().model
    jobs = [(n, False) for n in range(tables)] + [(10**6 + n, True) for n in range(tables // 4)]
    with Pool() as pool:
        people = [p for t in pool.imap_unordered(table, jobs, chunksize=1) for p in t]
    groups = defaultdict(list)
    for kind, single, case in people:
        row = [(max(single[:k]) >= ALERT_LINE, max(case[:k]) >= model["line_1pct_20"],
                max(case[:k]) >= model["line_01pct_20"]) for k in AT]
        groups[kind].append(row)
        if kind in ORDINARY:
            groups["all ordinary"].append(row)
    result = {k: {"people": len(v), "flagged": np.mean(v, axis=0).round(4).tolist()} for k, v in groups.items()}
    (ROOT / "results" / "casefile.json").write_text(json.dumps({"visits": AT, "groups": result}, indent=1))
    print(f"{'':16}{'people':>7}   ever flagged by visit {AT}: each visit alone | case file 1% | case file 0.1%")
    for kind, r in sorted(result.items(), key=lambda x: x[0] in ORDINARY):
        columns = zip(*r["flagged"])
        print(f"{kind:16}{r['people']:>7}   " + " | ".join(" ".join(f"{x:6.1%}" for x in c) for c in columns))


if __name__ == "__main__":
    main()
