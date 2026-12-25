"""Adds up evidence about one person over several visits.

One visit is often too short to catch a careful counter, but the evidence keeps
adding up while luck cancels out. Each visit is reduced to a few numbers and the
list of count-dependent decisions. Nothing else about the person is kept.

For bets and for sitting out, the match with the count (U) and how much it
varies by chance (V) are stored separately, so visits combine as
sum(U) / sqrt(sum(V)). Every phantom count gets the same allowance for recent
cards as the real count.

Lines are set so that 1% (or 0.1%) of ordinary people ever cross within 20
visits. The casino must recognise the person on return for this to work.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import date
from pathlib import Path

import numpy as np

from .detector import Assessment
from .edge import alert_word
from .features import _controls, _recent_cards, phantom_counts
from .tracker import BET, DEPTH, OUTCOME, PLAYED, SHOE, TC, PlayerLog, bet_in_shoe

MODEL_PATH = Path(__file__).with_name("casefile.json")
BLOCKS = ("line", "ramp", "line_r", "ramp_r", "pres")      # _r: last few rounds' cards removed too
MIN_BETS = 16                                              # fewer than this say nothing about bet sizing


def _basis(X):
    q, r = np.linalg.qr(X)
    return q[:, np.abs(np.diag(r)) > 1e-6 * max(1, np.abs(r).max())]


def _match(y, X, shapes, own=None, floor=0.12) -> tuple[float, float]:
    """(U, V) for y against the real count, column 0 of `shapes`, after controls X.

    `own` holds each count's own recent moves, which are removed from that count.
    """
    q = _basis(X)
    ry = y - q @ (q.T @ y)
    rest = shapes - q @ (q.T @ shapes)
    if own is not None:
        n, p, c = own.shape
        o = own.reshape(n, -1)
        o = (o - q @ (q.T @ o)).reshape(n, p, c)
        a = np.einsum("npc,nqc->cpq", o, o) + 1e-3 * np.eye(p)
        g = np.linalg.solve(a, np.einsum("npc,nc->cp", o, rest)[..., None])[..., 0]
        rest = rest - np.einsum("npc,cp->nc", o, g)
    u = ry @ rest / (ry @ ry / max(len(y) - q.shape[1], 1) + floor**2)
    return float(u[0] - u[1:].mean()), float(u[1:].var())


def _own_moves(counts, shoe):
    """For every count: last move, last upward move, and two fading memories."""
    new = np.r_[True, shoe[1:] != shoe[:-1]]
    d = np.where(new[:, None], 0.0, np.diff(counts, axis=0, prepend=0))
    a, b = np.zeros_like(d), np.zeros_like(d)
    for i in range(1, len(d)):
        if not new[i]:
            a[i], b[i] = 0.4 * a[i - 1] + d[i], 0.7 * b[i - 1] + d[i]
    return np.stack([d, d.clip(0), a, b], axis=1)


def visit(log: PlayerLog, decks: int) -> dict | None:
    """What one visit adds to the file, or None if the player hardly played."""
    a = np.asarray(log.rows, float)
    if not len(a) or (a[:, PLAYED] > 0).sum() < 3:
        return None
    a = a[bet_in_shoe(a)]        # its lines were set without the shoes sat out from start to end
    played = a[:, PLAYED] > 0
    idx = np.flatnonzero(played)
    bet, tc, shoe = a[:, BET], a[:, TC], a[:, SHOE]
    counts = np.column_stack([tc, phantom_counts(a[:, DEPTH], shoe, decks)])
    line, ramp = counts.clip(-4, 7), (counts - 0.5).clip(0, 5)
    X = _controls(played, a[:, OUTCOME], shoe, a[:, DEPTH] / (52 * decks), tc)
    y = np.log(bet[idx])
    found = {}
    if y.std() > 1e-9 and len(idx) >= MIN_BETS:
        Xr, own = np.column_stack([X, _recent_cards(tc, shoe)]), _own_moves(counts, shoe)[idx]
        found["line"] = _match(y, X[idx], line[idx], own[:, :2])
        found["ramp"] = _match(y, X[idx], ramp[idx], own[:, :2])
        found["line_r"] = _match(y, Xr[idx], line[idx], own)
        found["ramp_r"] = _match(y, Xr[idx], ramp[idx], own)
    if (~played).sum() >= 3:
        found["pres"] = _match(played.astype(float), X[:, [0, 6, 7]], line, floor=0.2)
    # Rough money gained by bet timing: half a percent per true count.
    gained = 0.005 * float(((bet[idx] - bet[idx].mean()) * tc[idx]).sum())
    return {"hands": len(idx), "gained": round(gained, 2), "evidence": found,
            "decisions": [[d.name, bool(d.high), round(d.tc, 2), d.index, bool(d.usual)] for d in log.decisions]}


def alert_of(a: Assessment | None) -> dict | None:
    """What the file keeps of an alert: when it came, the score, and whether the play beat the house."""
    if a is None or not a.alert:
        return None
    return {"hand": a.alert_hand, "score": a.score, "flag": a.flag, "level": a.level, "full_hand": a.full_hand,
            "percent": a.edge and round(a.edge["percent"], 2), "percent_error": a.edge and round(a.edge["percent_error"], 2)}


def _alert_line(v: dict) -> str:
    x = v["alert"]
    text = f"{v['date']}: {alert_word(x['level'])}, over the alert line at hand {x['hand']}, {x['flag']}"
    if x["percent"] is not None:
        text += f" ({x['percent']:+.1f}% of the money bet, give or take {x['percent_error']:.1f})"
    if x["full_hand"] and x["level"] != "alert":
        text += f". It was a full alert at hand {x['full_hand']}"
    return text


def _decisions(visits) -> tuple[float, float]:
    """Evidence from count-led plays. A personal habit carries over between visits,
    so someone who always insures never builds up a case by repeating it."""
    habit: dict[str, list[float]] = {}
    total = [0.0, 0.0]
    for v in visits:
        for name, high, tc, index, usual in v["decisions"]:
            follow = 0.03 + 0.94 / (1 + np.exp(-(tc - index) / 0.4))
            ab = habit.setdefault(name, [1.7, 0.3] if usual else [0.3, 1.7])
            p = ab[0] / (ab[0] + ab[1])
            llr = float(np.log(follow / p) if high else np.log((1 - follow) / (1 - p)))
            if high == usual:
                llr = min(llr, 0.0)
            ab[0 if high else 1] += 1
            total[0 if name == "insurance" else 1] += llr
    return total[0], total[1]


def key_of(log: PlayerLog) -> str:
    """One player in one recording."""
    return hashlib.sha256(f"{log.recording} {log.player}".encode()).hexdigest()[:16]


class CaseFile:
    """Visits by person id, kept in one JSON file."""

    def __init__(self, path=None, model: dict | None = None):
        self.path = Path(path) if path else None
        self.model = model or json.loads(MODEL_PATH.read_text())
        self.people: dict[str, list[dict]] = {}
        if self.path and self.path.exists():
            self.people = json.loads(self.path.read_text(encoding="utf-8"))["people"]

    def add(self, person: str, log: PlayerLog, decks: int, when: str | None = None,
            assessment: Assessment | None = None) -> bool:
        """Add a visit. Returns False if it was too short or is already on file.

        A recording saved again after more play replaces the earlier version, and
        one added under another name moves there. It is never counted twice.
        An alert in `assessment` is kept with the visit, whatever later visits show.
        """
        v = visit(log, decks)
        if v is None:
            return False
        v = {"date": when or date.today().isoformat(), **v, "alert": alert_of(assessment), "key": key_of(log)}
        owner = self.owner(log)
        if owner:
            old = next(x for x in self.people[owner] if x["key"] == v["key"])
            v = {**v, "date": old["date"]} if v["hands"] > old["hands"] else old
            if v is old and owner == person:
                return False
            if owner == person:
                self.people[person][self.people[person].index(old)] = v
                return True
            self.people[owner].remove(old)
            if not self.people[owner]:
                del self.people[owner]
        self.people.setdefault(person, []).append(v)
        return True

    def owner(self, log: PlayerLog) -> str | None:
        """Who this player in this recording is already filed under."""
        return next((p for p, visits in self.people.items() if any(x["key"] == key_of(log) for x in visits)), None)

    def forget(self, person: str) -> bool:
        return self.people.pop(person, None) is not None

    def save(self) -> None:
        temporary = f"{self.path}.tmp"
        Path(temporary).write_text(json.dumps({"people": self.people}), encoding="utf-8")
        os.replace(temporary, self.path)

    def z(self, visits) -> dict[str, float]:
        out = {}
        for b in BLOCKS:
            u, v = (sum(x["evidence"][b][i] for x in visits if b in x["evidence"]) for i in (0, 1))
            out[b] = u / np.sqrt(v) if v > 1e-6 else 0.0
        return out

    def score(self, visits) -> float:
        z = self.z(visits)
        r, rr, p = z["ramp"], z["ramp_r"], z["pres"]
        up = lambda x: min(max(x, 0.0), 12.0)
        insurance, plays = _decisions(visits)
        x = [up(r), up(rr), up(z["line"]), up(z["line_r"]), up(p), up(rr) ** 2 / 6, up(p) ** 2 / 6,
             min(max(insurance, -4), 15), min(max(plays, -4), 15), min(max(r - rr - 1, 0), 8), min(max(r, -6), 0)]
        return float(np.dot(x, self.model["coef"]) + self.model["bias"])

    def report(self) -> list[dict]:
        """Everyone on file, those most worth reviewing first."""
        out = []
        for person, visits in self.people.items():
            # The highest score so far, as the lines were set on ever crossing.
            peak = max(self.score(visits[:k]) for k in range(1, len(visits) + 1))
            gained = sum(v["gained"] for v in visits)
            state = ("strong" if peak >= self.model["line_01pct_20"] else
                     "ALERT" if peak >= self.model["line_1pct_20"] else "no alert")
            out.append({"person": person, "visits": len(visits), "hands": sum(v["hands"] for v in visits),
                        "score": round(self.score(visits), 2), "peak": round(peak, 2), "state": state,
                        "gained": round(gained), "match": round(self.z(visits)["ramp"], 1),
                        "alerts": [_alert_line(v) for v in visits if v.get("alert")]})
        chance = lambda p: 1 / (1 + np.exp(-(p["score"] - self.model["line_1pct_20"])))
        return sorted(out, key=lambda p: (p["state"] == "no alert", -chance(p) * max(p["gained"], 1)))
