"""Backtest on simulated players the detector has never seen.

Seeds here start at 80,000,000 and are used by no other script. Results go to
results/results.json; scripts/report.py turns them into tables and charts.

    python scripts/evaluate.py            everything, about three hours on 4 cores
    python scripts/evaluate.py --share 0.25   every ordinary session, a quarter of the rest: half the time
    python scripts/evaluate.py --scale 0.1    a quick look

Finished sessions are kept in results/partial.jsonl, so a run that is stopped picks up
where it was. The file is only reused for the same detector, seed and scale. It is kept, so a full
run carries on from one with --share, and scripts/figures.py looks sessions up in it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")      # one process per core is faster than sharing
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


def tasks(scale: float, seed: int = SEED, share: float = 1.0):
    def add(part, kind, n, **kw):
        nonlocal seed
        first, n = seed, max(1, int(n * scale))
        seed += n                       # the same seeds whatever the share
        for i in range(n if part == "ordinary" else max(1, int(n * share))):
            yield part, kind, first + i + 1, kw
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


def fingerprint(seed: int, scale: float) -> str:
    """Changes when anything that could change a result does."""
    h = hashlib.sha256(f"{seed} {scale}".encode())
    files = [f for f in (ROOT / "countwatch").glob("*") if f.suffix in (".py", ".npz") or f.name in ("model.json", "second.json")]
    for f in sorted([*files, Path(__file__)]):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:16]


def numbered(task):
    return task[2], job(task)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--share", type=float, default=1.0, help="do only this share of every group but the ordinary players")
    ap.add_argument("--seed", type=int, default=SEED, help="use another range while still changing the detector")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results" / "results.json"))
    a = ap.parse_args()
    t0, out = time.time(), Path(a.out)
    out.parent.mkdir(exist_ok=True)
    partial, mark = out.with_name("partial.jsonl"), fingerprint(a.seed, a.scale)
    done = {}
    if partial.exists():
        lines = partial.read_text().splitlines()
        if lines and lines[0] == json.dumps({"run": mark}):
            for line in lines[1:]:
                try:
                    seed, row = json.loads(line)
                except ValueError:      # the last line of a run that was stopped
                    continue
                done[seed] = row
            print(f"carrying on: {len(done)} sessions already done")
    todo = list(tasks(a.scale, a.seed, a.share))
    with Pool(a.workers) as pool, partial.open("w") as f:
        print(json.dumps({"run": mark}), file=f)
        for seed, row in done.items():
            print(json.dumps([seed, row]), file=f)
        for i, (seed, row) in enumerate(pool.imap_unordered(numbered, [t for t in todo if t[2] not in done], 32)):
            done[seed] = row
            print(json.dumps([seed, row]), file=f, flush=i % 100 == 0)
    rows = defaultdict(list)
    for part, _, seed, _ in todo:       # in a fixed order, so the same run writes the same file
        rows[part].append({k: v for k, v in done[seed].items() if k != "part"})
    out.write_text(json.dumps({"sessions": len(todo), "seed": a.seed, "scale": a.scale, "share": a.share, "parts": rows}))
    print(f"{len(todo)} sessions in {time.time() - t0:.0f}s, wrote {a.out}")


if __name__ == "__main__":
    main()
