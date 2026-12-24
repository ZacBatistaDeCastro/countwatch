"""Backtest on simulated players the detector has never seen.

Seeds here start at 80,000,000 and are used by no other script. Results go to
results/results.json; scripts/report.py turns them into tables and charts.

    python scripts/evaluate.py            everything, about an hour on 4 cores
    python scripts/evaluate.py --scale 0.1    a quick look
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from countwatch.detector import ALERT_LINE, Detector
from countwatch.errors import ErrorModel
from countwatch.features import features
from countwatch.generate import RULE_MIX, simulate
from countwatch.players import SOLO_KINDS
from countwatch.tracker import BET, DEPTH, PLAYED, TC, run

SEED = 80_000_000      # 10 to 70 million were used for earlier versions
CARD_ERRORS = (0.0, 0.01, 0.02, 0.03, 0.05)
BET_ERRORS = (0.0, 0.05, 0.10)
# Faults that lean one way, so that the count drifts.
FAULTS = {
    "tens read as sevens": dict(confused="T7"),
    "half the sixes read as eights": dict(confused="68", confused_rate=0.5),
    "half the aces counted twice": dict(doubled="A", doubled_rate=0.5),
    "10% wrong or missed": dict(card_miss=0.05, card_misread=0.05),
}
_det = None


def baseline_peak(rows: np.ndarray, decks: int, first: int = 20) -> float:
    """Zutis and Hoey (2009): correlation of bets with the running count."""
    p = rows[rows[:, PLAYED] > 0]
    n = np.arange(1, len(p) + 1)
    x, y = p[:, TC] * (decks - p[:, DEPTH] / 52), p[:, BET] / p[0, BET]
    sx, sy = np.cumsum(x), np.cumsum(y)
    vx, vy = np.cumsum(x * x) - sx**2 / n, np.cumsum(y * y) - sy**2 / n
    r = (np.cumsum(x * y) - sx * sy / n) / np.sqrt(np.maximum(vx * vy, 1e-9))
    return float(r[first - 1:].max()) if len(r) >= first else -1.0


def job(task):
    global _det
    _det = _det or Detector.load()
    part, kind, seed, kw = task
    kw = dict(kw)
    if kind == "solo":
        kind = SOLO_KINDS[seed % len(SOLO_KINDS)]
    errors = ErrorModel(**kw.pop("errors", {}))
    table, events, seat, preset = simulate(kind, seed, errors=errors, **kw)
    log = run(events).logs.get("P1")
    row = {"part": part, "kind": seat.player.kind, "preset": preset, "hands": 0, "watched": 0, "alert": None,
           "strong": None, "second": None, "base": -1.0}
    if log and log.rows:
        X, idx = features(log, table.rules.decks)
        s = _det.score(X)
        a, b = np.flatnonzero(s >= ALERT_LINE), np.flatnonzero(s >= _det.strong_line)
        c = np.flatnonzero(_det.second_opinion(log.rows, X, idx, table.rules.decks))
        row.update(second=int(c[0]) + 1 if len(c) else None, hands=len(X), watched=len(log.rows), alert=int(a[0]) + 1 if len(a) else None,
                   strong=int(b[0]) + 1 if len(b) else None,
                   base=baseline_peak(np.asarray(log.rows, float), table.rules.decks))
    return row


def tasks(scale: float, seed: int = SEED):
    def add(part, kind, n, **kw):
        nonlocal seed
        for _ in range(max(1, int(n * scale))):
            seed += 1
            yield part, kind, seed, kw
    yield from add("ordinary", None, 48000)
    for kind in SOLO_KINDS:
        yield from add("typical", kind, 1200)
        yield from add("long", kind, 800, rounds=500)
    yield from add("typical", "team_big_player", 1200)
    yield from add("ghost", "ghost", 3000)
    yield from add("card_memory", "card_memory", 1000)
    yield from add("full_cover", "full_cover", 1000)
    for c in CARD_ERRORS:
        for b in BET_ERRORS:
            if c or b:
                e = dict(card_miss=c / 2, card_misread=c / 2, bet_error=b)
                yield from add(f"errors|{c}|{b}", "solo", 1200, errors=e)
                yield from add(f"errors|{c}|{b}", None, 2500, errors=e)
    e = dict(card_miss=0.05, card_misread=0.05, bet_error=0.10, face_miss_bias=2)
    yield from add("errors|worst", "solo", 1200, errors=e)
    yield from add("errors|worst", None, 2500, errors=e)
    for name, e in FAULTS.items():
        yield from add(f"faults|{name}", "solo", 1200, errors=e)
        yield from add(f"faults|{name}", None, 4000, errors=e)
    for preset in RULE_MIX:
        yield from add(f"rules|{preset}", "solo", 900, preset=preset)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=SEED, help="use another range while still changing the detector")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results" / "results.json"))
    a = ap.parse_args()
    t0 = time.time()
    rows = defaultdict(list)
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(job, tasks(a.scale, a.seed), 32):
            rows[r.pop("part")].append(r)
    Path(a.out).parent.mkdir(exist_ok=True)
    Path(a.out).write_text(json.dumps({"seconds": round(time.time() - t0), "parts": rows}))
    print(f"{sum(map(len, rows.values()))} sessions in {time.time() - t0:.0f}s, wrote {a.out}")


if __name__ == "__main__":
    main()
