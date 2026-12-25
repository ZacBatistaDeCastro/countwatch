"""What the chips on this table look like and what they are worth.

The chip models find a chip whatever its colour, but know only a few colours by
name. A `Table` replaces the naming. It holds small cut-outs from the operator's
own photos, and a new chip gets the value of the cut-out it looks most like.
Nothing is trained, so one photo is enough to start.
"""

from __future__ import annotations

import base64
import itertools
import json
import math
import os
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

UNKNOWN = "?"
VIEWS = ("top", "side")             # lying flat seen from above, or the edge of a chip in a stack
TOP, TOP_CHIP = 61, 62.4            # px: size of a cut-out from above, and of the chip it was cut from
SIDE, SIDE_CHIP = (112, 9), 130.0   # px: the same for a chip's edge
GUESSES = {"top": 6, "side": 8}   # colours that each model knows by name
LIGHTS = .6, .8, 1.0, 1.25          # each photo is also remembered darker and brighter, as dark pictures look greyer
SURE = {"top": 2.5, "side": 3.0}    # a chip that differs less than this from a photo has that photo's value
CLEAR = 1.0, 2.0                    # in other light it may differ by so much more, if every other value is so much further off
TIE = {"top": .15, "side": 0}       # two values this close to each other can't be told apart, however well both match
ALIKE = .5                          # two values nearer than this cannot be told apart safely
DIMMED = .7, 1.0                    # the light of a film against that of the setup photos: how bright,
TINTS = [(b, 1, r) for b in (.92, 1, 1.08) for r in (.92, 1, 1.08)]     # and how strong its blue, green and red are
LEVEL = .05                         # below this, such light makes a chip look as much like the other value as like its own
PRINT, MOST = 4.0, 1.5              # how much another print counts against another colour, and the most it can: it settles near ties
FAINT = .03                         # contrast below this is mostly noise
USUAL = .4                          # how far a chip in a film is from its own photo, by its print
RINGS, TURNS = 12, 64               # a print is compared on so many rings of so many points
KEEP = 24                           # cut-outs kept per value and view
_y, _x = np.mgrid[:TOP, :TOP] - TOP // 2
_DISC = _x ** 2 + _y ** 2 < 27 ** 2
_radius = np.linspace(4, 28.5, RINGS)[:, None]
_turn = np.arange(TURNS)[None] * 2 * np.pi / TURNS
_ON_RINGS = [(TOP // 2 + _radius * f(_turn)).astype(np.float32) for f in (np.cos, np.sin)]
_SHARE = (_radius / _radius.sum() / TURNS)[..., None]       # of the chip's area that each point stands for


@dataclass
class Look:
    """One chip in one photo."""
    patch: np.ndarray               # BGR
    guess: np.ndarray               # the model's own colour probabilities

    def __post_init__(self):
        self.colours = np.stack([colours(self.patch, g) for g in LIGHTS])

    @cached_property
    def print(self) -> np.ndarray:
        return printed(self.patch)

    @cached_property
    def tinted(self) -> np.ndarray:
        """The chip's colours in light of every such brightness and tint."""
        return np.stack([colours(np.clip(self.patch * np.array(t) * d, 0, 255).astype(np.uint8)) for d in DIMMED for t in TINTS])


def cut(picture: np.ndarray, x: float, y: float, view: str) -> np.ndarray:
    """The chip at (x, y), in a picture already at the scale of that view."""
    return cv2.getRectSubPix(picture, (TOP, TOP) if view == "top" else SIDE, (float(x), float(y)))


def colours(patch: np.ndarray, light: float = 1.0) -> np.ndarray:
    """Which colours the chip has and how much of each, without how bright they are."""
    p = patch[_DISC] if patch.shape[0] == TOP else patch.reshape(-1, 3)
    lab = cv2.cvtColor(np.clip(p[None].astype(np.float32) * (light / 255), 0, 1), cv2.COLOR_BGR2LAB)[0]
    ab = np.clip((lab[:, 1:] + 88) / 8, 0, 21.99)
    h = np.histogram2d(ab[:, 0], ab[:, 1], bins=22, range=((0, 22), (0, 22)))[0].astype(np.float32)
    h = cv2.GaussianBlur(h, (7, 7), 1.6)
    return np.sqrt(h / h.sum()).ravel()


def printed(patch: np.ndarray) -> np.ndarray:
    """The chip's print: its spots, rings and number, in a form that `print_apart` can turn.

    Light multiplies each colour of the whole chip by the same amount, so in logarithms it only adds to the mean, which is taken out.
    Haze and dark pictures weaken all contrast, so its strength is taken out too, except of a chip that has next to none.
    """
    p = np.log(cv2.remap(cv2.GaussianBlur(patch, (0, 0), 1.5), *_ON_RINGS, cv2.INTER_LINEAR).astype(np.float32) + 25)
    p = (p - (p * _SHARE).sum((0, 1))) * np.sqrt(_SHARE)
    return np.fft.rfft(p / np.sqrt((p ** 2).sum() + 3 * FAINT ** 2), axis=1)


def print_apart(seen: np.ndarray, looks: list[Look]) -> float:
    """How far a print is from the most alike of these, each turned the way it fits best: 0 for the same, 1 for nothing in common."""
    fit = np.fft.irfft((seen * np.stack([k.print for k in looks]).conj()).sum((1, 3)), TURNS)
    return float(np.sqrt(max(1 - fit.max(), 0)))


def colourless(im) -> bool:
    """A black and white picture, such as a camera's night mode gives."""
    small = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA).astype(int)
    return bool(np.percentile(small.max(2) - small.min(2), 99.9) < 8)       # one small chip is colour enough


def difference(seen: np.ndarray, guess: np.ndarray, look: Look) -> float:
    """0 for the same chip. The model's own guess tells white from black, which the colours alone do not."""
    doubt = .9 * look.guess + .1 / len(look.guess)
    return 10 * (1 - float((look.colours @ seen).max())) - math.log(float(guess @ doubt) + .02)


def name_of(value: float) -> str:
    return f"{value:g}"


@dataclass
class Table:
    looks: dict[str, dict[str, list[Look]]] = field(default_factory=dict)     # value, as text -> view -> looks
    deck: dict | None = None                                                  # "red" or "black" suit -> what was misread

    @property
    def values(self) -> dict[str, float]:
        return {n: float(n) for n in self.looks}

    def add(self, value: float, view: str, looks: list[Look]) -> None:
        if not (isinstance(value, (int, float)) and math.isfinite(value) and 0 < value <= 1e7):
            raise ValueError("a chip's value must be a number above 0")
        if view not in VIEWS:
            raise ValueError(f"unknown view {view!r}")
        name = name_of(value)
        if float(name) != value:
            raise ValueError(f"the value {value} has too many digits")
        kept = self.looks.setdefault(name, {v: [] for v in VIEWS})[view]
        kept += looks
        if len(kept) > KEEP:
            kept[:] = [kept[int(i)] for i in np.linspace(0, len(kept) - 1, KEEP)]

    def remove(self, value: float) -> None:
        self.looks.pop(name_of(value), None)

    def has(self, view: str) -> bool:
        return any(v[view] for v in self.looks.values())

    def missing(self, view: str) -> list[str]:
        """Values that were not photographed this way."""
        return [n for n, v in self.looks.items() if not v[view]]

    def rank(self, patch: np.ndarray, guess: np.ndarray, view: str) -> list[tuple[float, str]]:
        """(difference, value) for every value, nearest first.

        Colour alone names a white chip for a grey one if their photos were taken in slightly different light.
        The print does not depend on the light, so a value whose print fits worse than the best one is put further off.
        """
        seen = colours(patch)
        looks = {n: v[view] for n, v in self.looks.items() if v[view]}
        off = [min(difference(seen, guess, k) for k in ks) for ks in looks.values()]    # the nearest one alone: the others may show the chip in another light
        if view == "top" and len(looks) > 1:
            pattern = printed(patch)
            apart = np.array([print_apart(pattern, ks) for ks in looks.values()])
            off = [float(o) for o in off + np.minimum(PRINT * (apart - apart.min()), MOST)]
        return sorted(zip(off, looks))

    def name(self, patch, guess, view: str) -> str:
        return self.pick(self.rank(patch, guess, view), view)

    @staticmethod
    def pick(near: list[tuple[float, str]], view: str) -> str:
        """The value to go by, given all of them with how far off each is, nearest first."""
        if not near:
            return UNKNOWN
        over = near[0][0] - SURE[view]
        lead = near[1][0] - near[0][0] if len(near) > 1 else 0
        if len(near) > 1 and lead < TIE[view]:
            return UNKNOWN
        return near[0][1] if over < 0 or (over < CLEAR[0] and lead > CLEAR[1]) else UNKNOWN

    def alike(self) -> list[tuple[str, str, str]]:
        """Pairs of values whose photos are too close to tell apart, with the view."""
        out = []
        for view in VIEWS:
            names = [n for n, v in self.looks.items() if v[view]]
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    apart = [_apart(k, self.looks[a][view], self.looks[b][view], view) for k in self.looks[a][view]]
                    apart += [_apart(k, self.looks[b][view], self.looks[a][view], view) for k in self.looks[b][view]]
                    if np.median(apart) < ALIKE:
                        out.append((a, b, view))
        return out

    def alike_in_other_light(self) -> list[tuple[str, str]]:
        """Pairs that differ in their photos from above, but where a slight change of light makes each look as much like the other as like itself.

        White and grey are the usual case: what sets their photos apart is mostly the light each was taken in.
        """
        top = {n: v["top"] for n, v in self.looks.items() if v["top"]}
        known = {(a, b) for a, b, view in self.alike() if view == "top"}
        return [(a, b) for a, b in itertools.combinations(top, 2) if (a, b) not in known
                and np.maximum(_apart_tinted(top[a], top[b]), _apart_tinted(top[b], top[a])).min() < LEVEL]

    def taken_for(self, looks: list[Look], name: str, view: str) -> str | None:
        """The other value that these chips plainly show, when `name` has photos already and they are nothing like them."""
        own = self.looks.get(name, {}).get(view)
        if not own or not looks:
            return None
        def far(others):
            return float(np.median([min(difference(k.colours[LIGHTS.index(1.0)], k.guess, q) for q in others) for k in looks]))
        rivals = [(far(v[view]), n) for n, v in self.looks.items() if n != name and v[view]]
        return min(rivals)[1] if rivals and min(rivals)[0] < SURE[view] and far(own) > min(rivals)[0] + CLEAR[1] else None

    def problems(self) -> list[str]:
        how = {"top": "from above", "side": "from the side"}
        out = [f"The {a} and {b} chips look almost the same {how[v]}. Bets with them may be misread." for a, b, v in self.alike()]
        out += [f"The {a} and {b} chips look the same from above as soon as the light changes a little. Many bets with them may be left "
                "unread or be misread. Chips in clearly different colours are safer." for a, b in self.alike_in_other_light()]
        for v in VIEWS:
            if self.has(v) and self.missing(v):
                out.append(f"No photo {how[v]} of: {', '.join(self.missing(v))}. Seen that way, those chips will be unknown or taken for another value.")
        return out + [f"Deck, {suit} suit: {n}" for suit, notes in (self.deck or {}).items() for n in notes]

    def to_dict(self) -> dict:
        def pack(k: Look) -> dict:
            return {"png": base64.b64encode(cv2.imencode(".png", k.patch)[1]).decode(), "guess": [round(float(g), 4) for g in k.guess]}
        return {"countwatch_table": 1, "deck": self.deck,
                "chips": [{"value": float(n), **{v: [pack(k) for k in views[v]] for v in VIEWS}} for n, views in self.looks.items()]}

    def save(self, path) -> None:
        path = Path(path)
        new = path.with_name(path.name + ".new")            # a crash or a full disk must not cost the old file
        new.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        os.replace(new, path)


def _apart(k: Look, own: list[Look], other: list[Look], view: str) -> float:
    """How much nearer a chip is to its own kind than to the other."""
    seen = k.colours[LIGHTS.index(1.0)]
    return (_print_helps(k, own, other) if view == "top" else 0) + min(difference(seen, k.guess, q) for q in other) - min(difference(seen, k.guess, q) for q in own)


def _print_helps(k: Look, own: list[Look], other: list[Look]) -> float:
    """What its print adds to that. A photo matches itself better than any film will, so it is left out and a usual misfit is the least that counts."""
    rest = [q for q in own if q is not k]
    return min(PRINT * max(0.0, print_apart(k.print, other) - max(print_apart(k.print, rest or [k]), USUAL)), MOST)


def _apart_tinted(own: list[Look], other: list[Look]) -> np.ndarray:
    """The same for a whole kind of chip, for each brightness, in the tint that brings it nearest to the other."""
    def off(looks):                                         # chip x light: how far from the nearest of these photos
        return np.array([[min(difference(seen, k.guess, q) for q in looks) for seen in k.tinted] for k in own])
    helps = np.array([[_print_helps(k, own, other)] for k in own])
    return np.median(off(other) - off(own) + helps, axis=0).reshape(len(DIMMED), -1).min(1)


def from_dict(d: dict) -> Table:
    """The reverse of Table.to_dict. ValueError and the like when it is anything else."""
    if d["countwatch_table"] != 1:
        raise ValueError
    table = Table(deck=d["deck"])
    if table.deck is not None:
        table.deck = {suit: [str(n) for n in table.deck[suit]] for suit in ("red", "black") if suit in table.deck}
    for c in d["chips"]:
        for view in VIEWS:
            looks = []
            for k in c[view]:
                patch = cv2.imdecode(np.frombuffer(base64.b64decode(k["png"]), np.uint8), cv2.IMREAD_COLOR)
                if patch is None or patch.shape[:2] != ((TOP, TOP) if view == "top" else SIDE[::-1]):
                    raise ValueError
                guess = np.array(k["guess"], np.float32)
                if guess.shape != (GUESSES[view],) or not np.isfinite(guess).all() or guess.min() < 0:
                    raise ValueError
                looks.append(Look(patch, guess))
            table.add(c["value"], view, looks)
        if not any(table.looks[name_of(c["value"])].values()):
            raise ValueError
    return table


def load(path) -> Table:
    try:
        return from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
    except (cv2.error, KeyError, TypeError, ValueError, AttributeError):
        raise ValueError(f"{path} is not a table file. Make one with: python -m countwatch setup") from None
