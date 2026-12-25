"""How often a counter who bets big only in short bursts is caught.

They bet the least they can, then 3 to 7 rounds at one large size, 5 to 10 times as much. A burst
starts at a good count (KO system), now and then a small one for show at a poor count, and is finished
whatever happens. After it they rest for 2 to 5 rounds, unless the count is very good. The count never
changes how they play a hand. An earlier score caught 19% of such players in 100 rounds, in a separate test.

    python scripts/burst_sim.py [--out results/bursts.json]
"""
import argparse
import json
import os
import random
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from countwatch.detector import Detector
from countwatch.generate import RULE_MIX
from countwatch.players import Counter, chip_round, random_ordinary
from countwatch.rules import PRESETS
from countwatch.sim import Seat, Table
from countwatch.tracker import run

SEED, RUNS, ROUNDS = 99_610_000, 1000, (100, 200)
_det = None


class BurstCounter(Counter):
    kind, good, very_good = "burst_counter", 2, 3.5

    def __init__(self, rng, rules):
        super().__init__(rng, rules, spread=10, system="ko", p_index=0, two_spots_at=None, wong_out=None)
        self.units, self.burst, self.rest = 1.0, 0, 0

    def bets(self, view):
        tc, rng = self.tc(view), self.rng
        if not self.burst:
            self.units = 1.0
            if self.rest and tc < self.very_good:
                self.rest -= 1
            elif tc >= self.good and rng.random() < 0.7:
                depth = min(1, (tc - self.good) / (self.very_good - self.good))
                self.burst, self.units = rng.randint(3, 7), 1 + 9 * max(depth, 0.5)
            elif tc < self.good and rng.random() < 0.007:
                self.burst, self.units = rng.randint(2, 4), 3.7
        want = self.units
        if self.burst:
            self.burst -= 1
            if not self.burst:
                self.rest = rng.randint(2, 5)
        return [chip_round(self.base * want, self.rules.min_bet, self.cap)]


def job(seed: int) -> list[bool]:
    global _det
    _det = _det or Detector.load()
    rng = random.Random(seed)
    rules = PRESETS[rng.choices(list(RULE_MIX), list(RULE_MIX.values()))[0]]
    seats = [Seat("P1", BurstCounter(rng, rules)), *(Seat(f"P{i}", random_ordinary(rng, rules)) for i in range(2, 2 + rng.randint(1, 3)))]
    a = _det.assess(run(Table(rules, seats, rng).run(max(ROUNDS))).logs["P1"], rules.decks)
    return [a.alert_hand is not None and a.rounds[a.alert_hand - 1] < n for n in ROUNDS]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out")
    a = ap.parse_args()
    with Pool() as pool:
        caught = [sum(r) for r in zip(*pool.map(job, range(SEED, SEED + RUNS), chunksize=10))]
    for n, c in zip(ROUNDS, caught):
        print(f"caught by {n} rounds: {c} of {RUNS}")
    if a.out:
        Path(a.out).write_text(json.dumps({"runs": RUNS, "rounds": ROUNDS, "caught": caught}, indent=1) + "\n")


if __name__ == "__main__":
    main()
