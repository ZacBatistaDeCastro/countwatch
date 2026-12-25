"""Live use: feed events in, get assessments out after every round."""

from __future__ import annotations

from typing import Iterable

from .detector import ALERT_LINE, Assessment, Detector
from .rules import Rules
from .tracker import Tracker


def seen_betting(tracker: Tracker) -> dict[str, float | None]:
    """Everyone who bet in the last finished round, with the amount, or None where it could not be read."""
    last = tracker.history[-1]
    return {**last["bets"], **{p: None for p in tracker.logs if (p, last["round"]) in tracker.unread}}


class LiveMonitor:
    """Tracks a table and scores everyone who has bet."""

    def __init__(self, rules: Rules | None = None, detector: Detector | None = None, strict: bool = True,
                 skip_bad: bool = True):
        self.skip_bad = skip_bad
        self.bad_events = 0
        self.tracker = Tracker(rules, strict)
        self.detector = detector or Detector.load()
        self.latest: dict[str, Assessment] = {}
        self.alerted: dict[str, Assessment] = {}
        self.past_alerts: list[Assessment] = []
        self.full: set[str] = set()

    def feed(self, event: dict) -> list[Assessment]:
        """Returns players who crossed the alert line on this event, and again once such an alert becomes a full one:
        when it is clear enough that the counting beats the house. `level` and `flag` say which it is."""
        if event.get("type") == "table_open":
            # A new table or a restarted feed. Alerts already raised are kept.
            self.past_alerts += self.alerted.values()
            self.latest, self.alerted, self.full = {}, {}, set()
        try:
            done = self.tracker.feed(event)
        except ValueError as err:
            # One bad reading must not stop a live table.
            if not self.skip_bad:
                raise
            self.bad_events += 1
            self.tracker._warn(f"Unusable events were skipped. The first problem was: {err}")
            return []
        if done != "round":
            return []
        new = []
        for player in seen_betting(self.tracker):
            a = self.detector.assess(self.tracker.logs[player], self.tracker.rules)
            self.latest[player] = a
            crossed = a.score >= ALERT_LINE and player not in self.alerted
            if crossed:
                self.alerted[player] = a
            full = player in self.alerted and a.level == "alert" and player not in self.full
            if full:
                self.full.add(player)
            if crossed or full:
                new.append(a)
        return new


def replay(events: Iterable[dict], detector: Detector | None = None) -> dict:
    """Score a finished recording. Returns plain data for display or JSON."""
    detector = detector or Detector.load()
    t = Tracker(strict=True)
    for e in events:
        t.feed(e)
    found = {p: detector.assess(log, t.rules) for p, log in t.logs.items() if log.rows or log.unread}
    players = {p: {**a.to_dict(), "points": a.points} for p, a in found.items()}
    return {"rules": t.rules.to_dict(), "alert_line": ALERT_LINE, "rounds": t.history, "warnings": t.warnings, "left_out": t.left_out(),
            "players": players}
