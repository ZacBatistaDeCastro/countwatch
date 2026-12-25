"""How soon the home test would show a counter: two simulated friends, two decks, 1 to 8 spread.

    python scripts/home_sim.py [--out results/home.json]
"""
import argparse
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from bet_card import STYLES
from countwatch.detector import ALERT_LINE, Detector
from countwatch.errors import ErrorModel, inject
from countwatch.features import features
from countwatch.players import Counter, Player
from countwatch.rules import PRESETS
from countwatch.sim import Seat, Table
from countwatch.tracker import SHOE, run

RULES, DET = PRESETS["home_2d"], Detector.load()
SHUFFLES, RUNS = (5, 10, 20), 200
CASES = {"card followed exactly": (False, ErrorModel()),
         "with human slips": (True, ErrorModel()),
         "slips, 3% cards missed, 3% misread, 5% bets wrong": (True, ErrorModel(0.03, 0.03, 0.05))}


class CardStyle(Player):
    """An ordinary friend following one style from the bet card."""
    units = 0

    def raw_bet(self, view):
        self.units = STYLES[self.style][2](self.last, self.units, self.rng)
        return self.units


def job(args):
    seed, (human, errors) = args
    rng = random.Random(seed)
    friend = CardStyle(rng, RULES, base=1)
    friend.style, friend.cap, friend.p_insure = rng.choice(list(STYLES)), 8, 0
    counter = Counter(rng, RULES, spread=8, base=1, human=human)
    events = Table(RULES, [Seat("A", counter), Seat("B", friend)], rng).run(240)
    logs = run(inject(events, errors, rng)).logs
    out = []
    for n in SHUFFLES:
        scores, flagged = [], []
        for p in "AB":
            X, rows = features(logs[p], RULES.decks)
            early = np.array([logs[p].rows[i][SHOE] <= n for i in rows])
            s = DET.score(X)
            scores.append(s[early][-1])
            flagged.append(bool(s[early].max() >= ALERT_LINE))
        out.append((*flagged, scores[0] > scores[1]))
    return friend.style, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out")
    a = ap.parse_args()
    wrong, table = {s: [] for s in STYLES}, {}
    with Pool() as pool:
        for name, case in CASES.items():
            res = pool.map(job, [(s, case) for s in range(RUNS)])
            print(name)
            table[name] = [[int(sum(r[i][j] for _, r in res)) for j in range(3)] for i in range(len(SHUFFLES))]
            for n, (hit, false, top) in zip(SHUFFLES, table[name]):
                print(f"  {n:2} shuffles: counter flagged {hit / RUNS:.0%}, ordinary friend flagged {false / RUNS:.0%}, "
                      f"counter had the higher score {top / RUNS:.0%}")
            for style, r in res:
                wrong[style].append(r[-1][1])
    print("ordinary friend flagged within 20 shuffles, by style: "
          + ", ".join(f"{s} {sum(w)}/{len(w)}" for s, w in wrong.items()))
    if a.out:
        note = "of these runs: counter flagged, friend flagged, counter scored higher; by 5, 10 and 20 shuffles"
        Path(a.out).write_text(json.dumps({"runs": RUNS, "columns": note, "cases": table}, indent=1) + "\n")


if __name__ == "__main__":
    main()
