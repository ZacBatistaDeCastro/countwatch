"""The interface for plugging in another camera system.

The camera reader that works today is in `countwatch/camera` and does not use this
file. There is no vision model here. What exists: the shape a camera reader must have, a stub that checks a video
path, and `EventAssembler`, which turns noisy per-frame detections into single
events. The assembler has only been tested on made-up detections.

A casino table would need two cameras, because no single view is good at both jobs:

  overhead   looks straight down and reads the cards (a `CardReader`)
  low side   looks across the felt and reads the height and colour of the chip
             stacks, which an overhead view cannot see (a `ChipReader`)

Both readers should run a small local model on every frame. A cloud LLM is the
wrong tool for this: a table needs many frames a second, the delay and cost
add up, and footage of players would leave the building. Player identity comes
from outside (a seat number at home). Readers must not identify faces.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Protocol

from .count import RANKS, rank_index

VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv", ".webm")


@dataclass(frozen=True)
class CardDetection:
    """One card in one frame. `track` is the object tracker's id for it."""
    track: int
    to: int | str                          # spot number, "dealer" or "burn"
    probs: dict[str, float] | None = None  # None: a card is there but the rank cannot be read
    hand: int = 0
    face_up: bool = True                   # a face-down card is ignored until it is turned over
    position: tuple[float, float] | None = None


@dataclass(frozen=True)
class BetDetection:
    """The chips on one betting spot in one frame."""
    player: str
    spot: int
    amount: float


class CardReader(Protocol):
    """Overhead camera. To be supplied: card detection, rank reading, tracking."""

    def read(self, frame) -> list[CardDetection]: ...


class ChipReader(Protocol):
    """Low side camera. To be supplied: chip colour and stack height."""

    def read(self, frame) -> list[BetDetection]: ...


class TableReader(ABC):
    """Anything that yields events in the format of events.py, in table order."""

    @abstractmethod
    def events(self) -> Iterator[dict]:
        ...


class VideoFileReader(TableReader):
    """STUB. Checks the path, then says what is missing."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"no video file at {self.path}")
        if self.path.suffix.lower() not in VIDEO_SUFFIXES:
            raise ValueError(f"{self.path.name} is not a video file ({', '.join(VIDEO_SUFFIXES)})")

    def events(self) -> Iterator[dict]:
        raise NotImplementedError(
            "This class only shows what another camera system must supply. "
            "To read a table video, use 'python -m countwatch camera FILE' (countwatch/camera).")


@dataclass
class _Track:
    first: CardDetection
    order: int
    last_seen: int
    position: tuple[float, float] | None
    frames: int = 0
    readable: int = 0
    total: dict[str, float] = field(default_factory=dict)
    done: bool = False


class EventAssembler:
    """Turns per-frame detections into single events.

    Call `frame` once per video frame with what the readers saw. A card becomes
    one event after `min_frames` readable frames, with its rank probabilities
    averaged. A card that stays unreadable is sent as seen but unread after
    `unread_frames`. A detection that vanishes for more than `max_gap` frames
    before that is dropped as flicker.

    A bet becomes one event per spot when betting closes: the amount seen most
    often in the last `bet_window` frames. Betting closes by itself when the
    first card of the round is confirmed. The caller says when a round ends
    (`end_round`, after the cards are cleared) and when the dealer shuffles.

    If the tracker loses a card and gives it a new id, the new id is treated as
    the same card when it is within `same_place` of where the lost one lay.
    Without positions, a changed id is counted as a second card.
    """

    def __init__(self, min_frames: int = 5, unread_frames: int = 20, max_gap: int = 5,
                 bet_window: int = 15, same_place: float = 10.0):
        if min_frames < 1 or unread_frames < min_frames or bet_window < 1:
            raise ValueError("need 1 <= min_frames <= unread_frames and bet_window >= 1")
        self.min_frames, self.unread_frames, self.max_gap = min_frames, unread_frames, max_gap
        self.bet_window, self.same_place = bet_window, same_place
        self.n = 0
        self.round = 0
        self.tracks: dict[int, _Track] = {}
        self.swept: set[int] = set()       # ids already reported in earlier rounds
        self._open_bets()

    def _open_bets(self) -> None:
        self.betting = True
        self.votes: deque[dict[tuple[str, int], float]] = deque(maxlen=self.bet_window)

    # ------------------------------------------------------------------
    def frame(self, cards: list[CardDetection] = (), bets: list[BetDetection] = (),
              t: float | None = None) -> list[dict]:
        self.n += 1
        visible = {c.track for c in cards}
        for c in cards:
            if c.face_up and c.track not in self.swept:
                self._see(c, visible)
        self.tracks = {k: tr for k, tr in self.tracks.items()
                       if tr.done or self.n - tr.last_seen <= self.max_gap}

        # Chips touched once cards are out must not change the bet.
        if self.betting and not any(not tr.done for tr in self.tracks.values()):
            self.votes.append({(b.player, b.spot): b.amount for b in bets if b.amount > 0})

        out = []
        for tr in sorted(self.tracks.values(), key=lambda tr: tr.order):
            if not tr.done and (tr.readable >= self.min_frames or tr.frames >= self.unread_frames):
                tr.done = True
                if self.betting and tr.first.to != "burn":
                    out += self.close_bets(t)
                out.append(self._card_event(tr, t))
        return out

    def _see(self, c: CardDetection, visible: set[int]) -> None:
        tr = self.tracks.get(c.track)
        if tr is None:
            tr = self._lost_at(c, visible) or _Track(c, self.n, self.n, c.position)
            self.tracks[c.track] = tr
        tr.last_seen = self.n
        tr.position = c.position or tr.position
        if tr.done:
            return
        tr.frames += 1
        clean = {RANKS[rank_index(r)]: p for r, p in (c.probs or {}).items() if p > 0}
        if clean:
            tr.readable += 1
            scale = max(sum(clean.values()), 1.0)
            for r, p in clean.items():
                tr.total[r] = tr.total.get(r, 0.0) + p / scale

    def _lost_at(self, c: CardDetection, visible: set[int]) -> _Track | None:
        """A track that has gone missing from the place where `c` appeared."""
        if c.position is None:
            return None
        for key, tr in self.tracks.items():
            if key not in visible and tr.position and tr.first.to == c.to:
                gap = sum((a - b) ** 2 for a, b in zip(tr.position, c.position)) ** 0.5
                if gap <= self.same_place:
                    del self.tracks[key]
                    self.swept.add(key)      # the old id must not come back as a new card
                    return tr
        return None

    def _card_event(self, tr: _Track, t) -> dict:
        e = {"type": "card", "to": tr.first.to, "hand": tr.first.hand}
        if tr.readable:
            e["probs"] = {r: round(p / tr.readable, 4) for r, p in tr.total.items()}
        return _stamp(e, t)

    # ------------------------------------------------------------------
    def close_bets(self, t: float | None = None) -> list[dict]:
        """One bet event per spot, then deal_start."""
        if not self.betting:
            return []
        self.betting = False
        out = []
        for player, spot in sorted({k for v in self.votes for k in v}, key=lambda k: (k[1], k[0])):
            # An empty spot votes too, so chips that were taken back are no bet.
            amount, n = Counter(v.get((player, spot), 0) for v in self.votes).most_common(1)[0]
            if amount:
                out.append(_stamp({"type": "bet", "player": player, "spot": spot, "amount": amount,
                                   "confidence": round(n / len(self.votes), 3)}, t))
        out.append(_stamp({"type": "deal_start", "round": self.round}, t))
        return out

    def end_round(self, t: float | None = None) -> list[dict]:
        """Call when the cards have been cleared. Opens betting again."""
        self.swept |= {k for k, tr in self.tracks.items() if tr.done}
        self.tracks = {}
        dealt = not self.betting
        self._open_bets()
        if not dealt:
            return []
        self.round += 1
        return [_stamp({"type": "round_end"}, t)]

    def shuffle(self, t: float | None = None) -> list[dict]:
        return self.end_round(t) + [_stamp({"type": "shuffle"}, t)]


def _stamp(e: dict, t: float | None) -> dict:
    return e if t is None else {**e, "t": t}
