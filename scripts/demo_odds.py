"""How often the counter is flagged in games like the one on the front page.

    python scripts/demo_odds.py [--out results/demo_odds.json]

Same three kinds of player, table and length as scripts/camera/demo_film.py, other luck.
"""
import argparse
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from countwatch.detector import Detector
from countwatch.players import make_player
from countwatch.rules import PRESETS
from countwatch.sim import Seat, Table
from countwatch.tracker import run

KINDS, ROUNDS, RUNS, SEED = ("flat", "loss_chaser", "counter_1_8"), 32, 600, 120_000_000
RULES, DET = PRESETS["home_2d"].with_(min_bet=25, max_bet=500, late_surrender=False, max_hands=2), Detector.load()


def job(seed):
    rng = random.Random(seed)
    table = Table(RULES, [Seat(k, make_player(k, rng, RULES)) for k in KINDS], rng)
    table.free = []         # one spot each, as in the film
    logs = run(table.run(ROUNDS)).logs
    return [k in logs and DET.assess(logs[k], RULES.decks).alert for k in KINDS]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out")
    a = ap.parse_args()
    with Pool() as pool:
        flagged = dict(zip(KINDS, map(sum, zip(*pool.map(job, range(SEED, SEED + RUNS))))))
    print(RUNS, "games, flagged within", ROUNDS, "rounds:", flagged)
    if a.out:
        Path(a.out).write_text(json.dumps({"runs": RUNS, "rounds": ROUNDS, "flagged": flagged}) + "\n")


if __name__ == "__main__":
    main()
