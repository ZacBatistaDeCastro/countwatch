"""Live use: feed events in, get assessments out after every round."""

from __future__ import annotations

from typing import Iterable

from .detector import ALERT_LINE, Assessment, Detector
from .rules import Rules
from .tracker import Tracker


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

    def feed(self, event: dict) -> list[Assessment]:
        """Returns players who crossed the alert line on this event."""
        if event.get("type") == "table_open":
            # A new table or a restarted feed. Alerts already raised are kept.
            self.past_alerts += self.alerted.values()
            self.latest, self.alerted = {}, {}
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
        for player in self.tracker.history[-1]["bets"]:
            a = self.detector.assess(self.tracker.logs[player], self.tracker.rules.decks)
            self.latest[player] = a
            if a.score >= ALERT_LINE and player not in self.alerted:
                self.alerted[player] = a
                new.append(a)
        return new


def replay(events: Iterable[dict], detector: Detector | None = None) -> dict:
    """Score a finished recording. Returns plain data for display or JSON."""
    detector = detector or Detector.load()
    t = Tracker(strict=True)
    for e in events:
        t.feed(e)
    players = {p: detector.assess(log, t.rules.decks).to_dict() for p, log in t.logs.items() if log.rows}
    return {"rules": t.rules.to_dict(), "alert_line": ALERT_LINE, "rounds": t.history, "warnings": t.warnings,
            "players": players}
