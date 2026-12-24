"""Where things are on the table, in millimetres.

x runs right and y runs down as the overhead camera sees it, from the table's
top left corner. The dealer sits at the top, players at the bottom. A layout is
plain data, so a real table can be described in a JSON file (see `load`).

Four printed ArUco markers fix the camera's position. Any camera angle and
distance then maps to the same millimetres, and a bumped camera corrects itself.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

CARD_W, CARD_H = 63.0, 88.0
CHIP_D, CHIP_T = 39.0, 3.3          # casino chip diameter and thickness
MARKER_IDS = (0, 1, 2, 3)           # top left, top right, bottom right, bottom left
SHUFFLE_MARKER = 10                 # laid on the table while the dealer shuffles
MARKER_DICT = "DICT_4X4_50"


@dataclass(frozen=True)
class Zone:
    x: float
    y: float
    w: float
    h: float

    @property
    def centre(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (self.x - margin <= x <= self.x + self.w + margin
                and self.y - margin <= y <= self.y + self.h + margin)


@dataclass
class Layout:
    name: str
    width: float
    height: float
    marker_size: float
    markers: dict[int, tuple[float, float]]            # id -> centre
    dealer: Zone
    spots: dict[int, Zone]                             # where each spot's cards lie
    bets: dict[int, Zone]                              # where each spot's chips lie
    chips: dict[str, float] = field(default_factory=dict)   # colour name -> value

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")


def from_dict(d: dict) -> Layout:
    zones = {k: {int(i): Zone(**z) for i, z in d[k].items()} for k in ("spots", "bets")}
    return Layout(d["name"], d["width"], d["height"], d["marker_size"],
                  {int(i): tuple(p) for i, p in d["markers"].items()}, Zone(**d["dealer"]),
                  zones["spots"], zones["bets"], dict(d.get("chips", {})))


def load(path) -> Layout:
    return from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


HOME_CHIPS = {"white": 1, "red": 5, "green": 25, "black": 100}


def straight(name: str, spots: int, spot_w: float, chips: dict[str, float] | None = None,
             marker: float = 60.0) -> Layout:
    """Spots side by side below the dealer. A real table curves; the reader does not mind.

    Spot 1 acts first, which is the dealer's left and so the right of the picture.
    """
    side = 110.0
    w = max(spots * spot_w, 700.0) + 2 * side
    left = (w - spots * spot_w) / 2
    h = 700.0
    m = marker / 2 + 15
    return Layout(name, w, h, marker, {0: (m, m), 1: (w - m, m), 2: (w - m, h - m), 3: (m, h - m)},
                  Zone(w / 2 - 260, 20, 520, 170),
                  {i + 1: Zone(left + (spots - 1 - i) * spot_w + 5, 215, spot_w - 10, 265) for i in range(spots)},
                  {i + 1: Zone(left + (spots - 1 - i) * spot_w + 5, 495, spot_w - 10, 175) for i in range(spots)},
                  dict(chips or HOME_CHIPS))


PRESETS = {
    "home_2p": lambda: straight("home_2p", 2, 330),
    "home_3p": lambda: straight("home_3p", 3, 330),
    "casino_5p": lambda: straight("casino_5p", 5, 290),
}
