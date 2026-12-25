"""Train the detector and set its alert threshold.

Three separate groups of simulated players are used, by seed range:
  fit        weights
  calibrate  the threshold: 1% of ordinary sessions may ever cross it, on perfect feeds
  (test)     used only by scripts/evaluate.py, never here

    python scripts/train.py --fit 16000 --calibrate 30000

The weights in model.json are the average of two fits: the five numbers of
version 1.1, and the first seven on counters whose disguises still make money. The
seven alone did well on disguises like those they had seen and worse on others.
Two more were added afterwards with weights chosen on development players, and the
other seven were left alone: `recent` (0.4; results hardly change between 0.25 and
0.6) and `moments` (0.5). Refitting all nine here would replace that choice.
`--keep-weights` leaves the weights alone and only sets the lines. This script puts
the line where 1% of ordinary players cross it, which came out at 1.81. The lines in
use (2.0 and 3.6) are stricter, because people who keep sitting out and coming back
are flagged more often than the ordinary players simulated here: at 2.0 they are
flagged as often as they were with the first seven numbers, and 0.8% of the others.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.linear_model import LogisticRegression

from countwatch import generate
from countwatch.detector import EVIDENCE, MIN_PLAYED, MODEL_PATH, evidence, patience
from countwatch.features import F

FIT_SEED, CALIBRATE_SEED = 1_000_000, 2_000_000


def upper_quantile(peaks: np.ndarray, rate: float) -> float:
    """Smallest threshold with at most `rate` of sessions above it."""
    k = int(np.floor(rate * len(peaks)))
    return float(np.sort(peaks)[-(k + 1)]) + 1e-6


def peaks(scorer, sessions, min_hands):
    X = np.concatenate([s.X for s in sessions])
    few = (X[:, F["log_watched"]] < np.log(min_hands) - 1e-6) | (X[:, F["log_hands"]] < np.log(MIN_PLAYED) - 1e-6)
    s = np.where(few, -99.0, scorer(X))
    out, at = [], 0
    for sess in sessions:
        out.append(s[at: at + len(sess.X)].max())
        at += len(sess.X)
    return np.array(out)


def fit_weights(fit) -> np.ndarray:
    rng = np.random.default_rng(0)
    X, y, w = [], [], []
    for s in fit:
        # A dozen moments per session, and every session weighs the same.
        n = len(s.X)
        pick = np.unique(np.r_[rng.integers(0, n, 12), n - 1])
        X.append(s.X[pick])
        y += [s.group == "solo_counter"] * len(pick)
        w += [1 / len(pick)] * len(pick)
    X, y, w = np.concatenate(X), np.array(y), np.array(w)

    lr = LogisticRegression(max_iter=3000).fit(evidence(X), y, sample_weight=w)
    # Rounded before the lines are set, so the file holds exactly what was calibrated.
    return lr.coef_[0].round(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", type=int, default=16000)
    ap.add_argument("--calibrate", type=int, default=30000)
    ap.add_argument("--rate", type=float, default=0.01)
    ap.add_argument("--min-hands", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--keep-weights", action="store_true", help="use the weights in model.json and only set the lines")
    ap.add_argument("--out", default=str(MODEL_PATH))
    a = ap.parse_args()
    t0 = time.time()
    with Pool(a.workers) as pool:
        fit = [s for s in pool.imap_unordered(generate.mixed_job, range(FIT_SEED, FIT_SEED + (0 if a.keep_weights else a.fit)), 32) if s]
        cal = [s for s in pool.imap_unordered(generate.ordinary_job,
                                              range(CALIBRATE_SEED, CALIBRATE_SEED + a.calibrate), 32) if s]
        solo = [s for s in pool.imap_unordered(generate.mixed_job, range(CALIBRATE_SEED + 500_000,
                                               CALIBRATE_SEED + 500_000 + a.calibrate // 4), 32) if s]
    print(f"simulated {len(fit) + len(cal) + len(solo)} sessions in {time.time() - t0:.0f}s", flush=True)

    before = json.loads(MODEL_PATH.read_text())
    weights = np.array(list(before["weights"].values())) if a.keep_weights else fit_weights(fit)
    score = lambda Q: evidence(Q) @ weights + patience(Q)
    ordinary = peaks(score, cal, a.min_hands)
    threshold, strict = upper_quantile(ordinary, a.rate), upper_quantile(ordinary, a.rate / 10)
    counters = [s for s in solo if s.group == "solo_counter"]
    kinds, hit = np.array([s.kind for s in counters]), peaks(score, counters, a.min_hands) > threshold
    print("weights", dict(zip(EVIDENCE, weights)))
    print(f"line {threshold:.2f}, strict line {strict:.2f}, caught {hit.mean():.1%}  " +
          "  ".join(f"{k.replace('counter_', '')} {hit[kinds == k].mean():.0%}" for k in sorted(set(kinds))), flush=True)
    model = {
        "weights": dict(zip(EVIDENCE, weights.tolist())), "threshold": round(threshold, 3),
        "strict_threshold": round(strict, 3), "min_hands": a.min_hands,
        "trained_on": {"fit_sessions": before["trained_on"]["fit_sessions"] if a.keep_weights else len(fit), "calibration_sessions": len(cal), "false_alarm_rate": a.rate},
    }
    Path(a.out).write_text(json.dumps(model, indent=1))
    print(f"wrote {a.out} after {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
