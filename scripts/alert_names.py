"""What name an alert gets: ALERT, watch or note (see countwatch/edge.py).

The names say whether the counting beats the house. They don't change who crosses the
alert line, so only the backtest's sessions that crossed it are simulated again, and
this takes minutes where the backtest takes hours. Needs results/partial.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from evaluate import SOLO_KINDS, simulate, tasks

from countwatch.detector import Detector
from countwatch.tracker import run

COLUMNS = ("sessions", "over the line", "ever ALERT", "last ALERT", "last watch", "last note")
_det = None


def named(task):
    global _det
    _det = _det or Detector.load()
    _, kind, seed, kw = task
    table, events, seat, _ = simulate(kind, seed, **kw)
    a = _det.assess(run(events).logs["P1"], table.rules)
    return seat.player.kind, a.alert, a.full_hand is not None, a.level


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "alert_names.json"))
    a = ap.parse_args()
    done = dict(json.loads(line) for line in (ROOT / "results" / "partial.jsonl").read_text().splitlines()[1:])
    groups = {k: [0] * len(COLUMNS) for k in ("solo counters", "ordinary players")}
    kinds, todo = defaultdict(lambda: [0] * len(COLUMNS)), []
    for task in tasks(1.0):
        part, _, seed, _ = task
        if seed in done and (part == "ordinary" or part == "typical" and done[seed]["kind"] in SOLO_KINDS):
            for row in (groups["ordinary players" if part == "ordinary" else "solo counters"], kinds[done[seed]["kind"]]):
                row[0] += 1
            if done[seed]["alert"]:
                todo.append(task)
    with Pool() as pool:
        for kind, alert, full, level in pool.imap_unordered(named, todo, 8):
            if not alert:
                sys.exit("a session no longer crosses the alert line, so the backtest is out of date")
            for row in (groups["solo counters" if kind in SOLO_KINDS else "ordinary players"], kinds[kind]):
                row[1] += 1
                row[2] += full
                row[3 + ("alert", "watch", "note").index(level)] += 1
    rows = ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(kinds.items()))
    Path(a.out).write_text(f'{{"columns": {json.dumps(COLUMNS)},\n "groups": {json.dumps(groups)},\n "kinds": {{\n{rows}\n }}}}\n')
    print(json.dumps(groups))


if __name__ == "__main__":
    main()
