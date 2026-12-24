"""Real sessions with known answers: who was counting, and did the score notice?

Kept apart from every simulated figure. A file holds one line of results per
player and session. It stores seats, never the ids typed at the table (which may be
names), and no cards or bets.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from . import __version__
from .detector import MIN_PLAYED, Detector
from .events import read_jsonl
from .tracker import run

TRUTHS = ("counter", "ordinary")
DEFAULT = Path(__file__).resolve().parents[1] / "results" / "real_sessions.json"


def load(path=DEFAULT) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("sessions") if isinstance(data, dict) else None
    needed = {"session", "seat", "truth", "hands", "watched", "score", "alert_hand", "cannot_judge"}
    if not isinstance(rows, list) or not all(isinstance(r, dict) and needed <= set(r) for r in rows):
        raise ValueError(f"{path} is not a results file made by the trial command")
    for r in rows:
        if r["truth"] not in TRUTHS:
            raise ValueError(f"{path}: truth must be counter or ordinary, not {r['truth']!r}")
        numbers = [r["hands"], r["watched"], r["score"], *([] if r["alert_hand"] is None else [r["alert_hand"]])]
        if not all(type(x) in (int, float) and math.isfinite(x) for x in numbers) or not isinstance(r["session"], str):
            raise ValueError(f"{path}: hands, watched, score and alert_hand must be numbers, and session text")
    return rows


def save(rows: list[dict], path=DEFAULT) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sessions": rows}, indent=1) + "\n", encoding="utf-8")


def parse_truth(text: str) -> dict[str, str]:
    out = {}
    for pair in filter(None, (x.strip() for x in text.split(","))):
        seat, _, truth = (x.strip() for x in pair.partition("="))
        if not seat or truth not in TRUTHS:
            raise ValueError(f"--truth: cannot read {pair!r}. Write it as P1=counter,P2=ordinary")
        if out.get(seat, truth) != truth:
            raise ValueError(f"--truth: {seat} is given as both {out[seat]} and {truth}")
        out[seat] = truth
    return out


def score(events_path, truth: dict[str, str] | None = None, date: str = "", entry: str = "typed") -> list[dict]:
    """One row for every player in a recording. Everyone who bet needs a known answer: `truth`,
    or without it the answers the recorder page put at the end of the file."""
    events = list(read_jsonl(events_path))
    said = next((e for e in reversed(events) if e["type"] == "truth"), {})
    truth, date = truth or said.get("players", {}), date or said.get("date", "")
    if sum(e["type"] == "table_open" for e in events) > 1:
        raise ValueError(f"{events_path} holds more than one recording. Add each one from its own file")
    tracker, detector = run(events), Detector.load()
    shoe = {h["round"]: h["shoe"] for h in tracker.history}
    # Every finished round with a bet, also those left out of the score because the feed failed.
    played = {(p, h["round"]) for h in tracker.history for p in h["bets"]} | {u for u in tracker.unread if u[1] in shoe}
    first = {}
    for p, rnd in sorted(played, key=lambda x: x[1]):
        first.setdefault(p, rnd)
    if set(first) != set(truth):
        raise ValueError(f"say what everyone at the table was. Players in this recording: {', '.join(sorted(first)) or 'none'}")
    # The same recording must give the same id, or a session could be counted twice.
    session = hashlib.sha256((tracker.recording or tracker.first_cards).encode()).hexdigest()[:10]

    def watched(player) -> int:
        """Rounds the detector had to go on by the player's last bet: all those of every shoe the player bet in."""
        mine = [r for p, r in played if p == player]
        return sum(s in {shoe[r] for r in mine} and r <= max(mine) for r, s in shoe.items())
    rows = []
    for n, p in enumerate(sorted(first), 1):
        a = detector.assess(tracker.logs[p], tracker.rules.decks)
        rows.append({"session": session, "seat": f"Player {n}", "truth": truth[p], "date": date, "entry": entry,
                     "decks": tracker.rules.decks, "hands": sum(q == p for q, _ in played),
                     "watched": watched(p), "score": a.score, "alert_hand": a.alert_hand,
                     "review_first": a.second_hand is not None, "cannot_judge": a.poor_feed or not tracker.logs[p].rows,
                     "version": __version__})
    return rows


def add(rows: list[dict], new: list[dict]) -> list[dict]:
    """Adds a session. The same recording added again replaces its earlier rows, unless it is an
    older save with fewer hands."""
    again = {r["session"] for r in new}
    if sum(r["hands"] for r in rows if r["session"] in again) > sum(r["hands"] for r in new):
        return rows
    return [r for r in rows if r["session"] not in again] + new


def interval(hits: int, n: int) -> tuple[float, float]:
    """95% Wilson interval."""
    p, z = hits / n, 1.96
    mid = (p + z * z / 2 / n) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n**2) / (1 + z * z / n)
    return max(mid - half, 0.0), min(mid + half, 1.0)


def tested(row: dict, min_rounds: int = 20) -> bool:
    """Could this player have set off an alert? Anyone who did, counts."""
    return row["alert_hand"] is not None or row["watched"] >= min_rounds and row["hands"] >= MIN_PLAYED


def summary(rows: list[dict]) -> dict:
    """Counts, not just rates: 1 of 1 is not 100%. Every player long enough to be alerted on
    counts, also where the feed was too poor to judge, because a miss is a miss."""
    out = {"sessions": len({r["session"] for r in rows}), "too_short": 0}
    long = [r for r in rows if tested(r)]
    out["too_short"] = len(rows) - len(long)
    for truth in TRUTHS:
        group = [r for r in long if r["truth"] == truth]
        hits = sum(r["alert_hand"] is not None for r in group)
        out[truth] = {"players": len(group), "alerted": hits,
                      "range": [round(x, 4) for x in interval(hits, len(group))] if group else None}
    return out


def report(rows: list[dict]) -> str:
    if not rows:
        return "No real sessions yet. Add one: python -m countwatch trial game.jsonl --truth P1=counter,P2=ordinary"
    s = summary(rows)
    lines = [f"{s['sessions']} real session{'s' * (s['sessions'] != 1)}"]
    for truth, label in (("counter", "Counters caught"), ("ordinary", "Ordinary players wrongly flagged")):
        g = s[truth]
        lines.append(f"{label}: " + (f"{g['alerted']} of {g['players']}  (95% range {g['range'][0]:.0%} to {g['range'][1]:.0%})"
                                      if g["players"] else "none tested"))
    if s["too_short"]:
        lines.append(f"Left out, too few rounds for an alert to be possible: {s['too_short']}")
    return "\n".join(lines)
