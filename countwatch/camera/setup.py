"""Builds a `Table` from photos of the operator's own chips and deck, and says what is wrong with them.

A photo needs no markers and no measurements. Its scale is found by trying a
range of them and keeping the one at which things come out the right size.
"""

from __future__ import annotations

import copy
from collections import Counter, deque

import cv2
import numpy as np

from ..count import HI_LO, RANKS
from .decktest import name as rank_name
from .decktest import one_each
from .layout import CHIP_D
from .reader import PX_MM, TableReader
from .stacks import StackReader, total
from .table import LIGHTS, TOP_CHIP, UNKNOWN, Look, Table, colourless, cut, difference, name_of

FEW = 6                             # cut-outs taken from one photo
DIAGONAL = 82.0                     # mm between the prints in opposite corners of a card, about
CLEAR = .5                          # least score of a chip that is taken as an example
PEOPLE = {"top": "from above", "side": "from the side"}


def open_photo(data: bytes) -> np.ndarray:
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None     # follows the camera's rotation mark
    if im is None:
        raise ValueError("this file is not a photo that can be read. Save it as JPEG or PNG. iPhone photos in HEIC format need converting")
    if min(im.shape[:2]) < 100:
        raise ValueError("this photo is too small")
    if colourless(im):
        raise ValueError("this photo is black and white. Chips are told apart by their colour")
    return im


def resized(photo, longest: float):
    k = longest / max(photo.shape[:2])
    return cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC), k


def rim(picture, x: float, y: float) -> tuple[float, float]:
    """Radius of the round thing at (x, y), and how clear its rim is: 1 when it shows all the way round."""
    big = int(TOP_CHIP * .95)
    around = cv2.getRectSubPix(picture, (2 * big + 1, 2 * big + 1), (float(x), float(y)))       # repeats the border
    p = cv2.warpPolar(around, (big, 72), (float(big), float(big)), big, cv2.WARP_POLAR_LINEAR)
    p = cv2.blur(p, (3, 1)).astype(np.float32)
    step = np.abs(p[:, 4:] - p[:, :-4]).max(2)                  # per direction, along the radius
    ring = cv2.blur((step > 14).mean(0).astype(np.float32)[None], (3, 1))[0]
    ring[:int(TOP_CHIP * .2)] = 0
    # The rim is the outermost clear ring: the print on a chip makes rings inside it.
    good = np.where(ring >= .8 * ring.max())[0]
    return float(good[-1] + 2), float(ring.max())


def flat_chips(photo, reader: TableReader) -> tuple[list[tuple[float, float, float, Look, float]], int]:
    """Chips lying flat, seen from above: (x, y, radius) in px of the photo, the look, and the score.

    The second value is how many more are cut off by the edge of the photo.
    """
    edge = int(.3 * min(photo.shape[:2]))                       # room around a chip that fills the picture
    small, k0 = resized(photo, min(max(photo.shape[:2]), 2000))
    edge = int(edge * k0)
    small = cv2.copyMakeBorder(small, *(edge,) * 4, cv2.BORDER_REPLICATE)
    best, best_fit = [], 0.0
    size = 100.0
    while size <= 2000:
        im, k = resized(small, size)
        found = []
        for c in reader.read_chips(im):
            r, clear = rim(im, c.x * PX_MM, c.y * PX_MM)
            fit = c.score * clear * float(np.exp(-(np.log(2 * r / TOP_CHIP) / .15) ** 2))
            x, y = ((v * PX_MM / k - edge) / r * k for v in (c.x, c.y))
            whole = x > .8 and y > .8 and x < (small.shape[1] - 2 * edge) * k / r - .8 and y < (small.shape[0] - 2 * edge) * k / r - .8
            if fit > .2 and whole:
                found.append((r / k, fit))
        # Many half-right finds in clutter must not beat a few clear ones, nor the spots on a chip the chip itself.
        fit = sum(f ** 2 for _, f in found) * (np.median([r for r, _ in found]) if found else 0) ** 3
        if fit > best_fit:
            best, best_fit = found, fit
        size *= 1.2
    if not best:
        return [], 0
    k = TOP_CHIP / 2 / float(np.median([r for r, _ in best]))
    im = cv2.resize(small, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    out, cut_off = [], 0
    for c in reader.read_chips(im):
        x, y = c.x * PX_MM, c.y * PX_MM
        at = [(v / k - edge) / k0 for v in (x, y)]
        r, clear = rim(im, x, y)
        if not all(.4 * TOP_CHIP < v * k * k0 < n * k * k0 - .4 * TOP_CHIP for v, n in zip(at, photo.shape[1::-1])):
            cut_off += all(0 < v < n for v, n in zip(at, photo.shape[1::-1]))
            continue
        if (clear > .5 and abs(np.log(2 * r / TOP_CHIP)) < .3 or c.score > .7):
            out.append((*at, TOP_CHIP / 2 / k / k0, Look(cut(im, x, y, "top"), c.probs), c.score))
    return out, cut_off


class Setup:
    """The table being set up. The readers are loaded when first needed."""

    def __init__(self, table: Table | None = None, reader: TableReader | None = None, stack_reader: StackReader | None = None):
        self.table = table or Table()
        self._reader, self._stacks = reader, stack_reader

    @property
    def reader(self) -> TableReader:
        self._reader = self._reader or TableReader()
        return self._reader

    @property
    def stack_reader(self) -> StackReader:
        self._stacks = self._stacks or StackReader()
        return self._stacks

    def chip(self, value: float, photo: np.ndarray, view: str) -> dict:
        """Adds one photo that shows only chips of this value. Returns what was found."""
        shown, notes = photo.copy(), []
        if view == "top":
            found, _ = flat_chips(photo, self.reader)
            looks = [(f[3], f[4]) for f in found]
            for x, y, r, _, _ in found:
                ring(shown, x, y, r)
        else:
            piles = self.stack_reader.stacks(photo)
            looks = [(Look(e.patch, e.guess), e.score) for p in piles for e in p]
            for p in piles:
                for e in p:
                    edge(shown, e)
                write(shown, str(len(p)), p[-1].x, p[-1].y - .3 * p[-1].w, p[0].w)
        if not looks:
            raise ValueError(f"no chips were found {PEOPLE[view]} in this photo. " + (
                "Lay a few flat, not touching, on a plain cloth and hold the camera straight above them" if view == "top" else
                "Stack 3 to 10 chips and hold the camera low, looking down only a little"))
        name, seen = name_of(value), len(looks)
        odd = other_kind([q for q, _ in looks], view)
        added = True
        if odd.sum() > .15 * seen:
            notes.append(f"This photo seems to show more than one kind of chip. Leave only the {name} chips in the picture and add it again.")
            added = False
        elif odd.any():
            notes.append(f"{odd.sum()} of {seen} chips looked different from the rest and {'was' if odd.sum() == 1 else 'were'} left out.")
        looks = [q for q, o in zip(looks, odd) if not o]
        rival = self.table.taken_for([q for q, _ in looks], name, view) if added else None
        if rival:
            notes.append(f"These look like your {rival} chips and not like the {name} chips you added before, so nothing was added. "
                         f"Check the value. If it is right, remove the {rival} chips first.")
            added = False
        if added:
            best = sorted(looks, key=lambda q: -q[1])
            clear = [q for q, s in best if s >= CLEAR] or [best[0][0]]
            self.table.add(value, view, [clear[int(i)] for i in np.unique(np.linspace(0, len(clear) - 1, FEW).astype(int))])
        return {"added": added, "found": seen, "notes": notes, "picture": shown}

    def deck(self, photos: list[np.ndarray]) -> dict:
        """Photos that each show all 13 ranks of one suit, in any order.

        The result is kept per colour, so a good photo of a black suit does not
        wipe out a bad one of a red suit. Photos given together count together, and
        photos added later replace what was known of that colour. A photo without
        13 cards proves nothing and is not kept.
        """
        notes, shown, suits, results = [], [], [], {}
        before = self.table.deck or {}
        for i, photo in enumerate(photos, 1):
            which = f"Photo {i}: " if len(photos) > 1 else ""
            cards, k = thirteen(photo, self.reader)
            shown.append(draw_cards(photo.copy(), cards, k))
            wrong = judge_deck(cards)
            notes += [which + n for n in wrong]
            if len(cards) == 13:
                suits.append(ink(photo, cards, k))
                results[suits[-1]] = results.get(suits[-1], []) + wrong
        replaced = [suit for suit, wrong in results.items() if before.get(suit) and not wrong]
        if results:
            self.table.deck = {**before, **results}
        return {"good": not notes, "notes": notes, "suits": suits, "pictures": shown,
                "replaced": " ".join(f"The fault found earlier in a {s} suit is cleared. If that was the other {s} suit, add its photo again." for s in replaced)}

    def bet(self, photo: np.ndarray, view: str) -> dict:
        """Reads the chips in a photo with the table as it is now."""
        if not self.table.has(view):
            raise ValueError(f"no chips have been photographed {PEOPLE[view]} yet")
        shown, notes = photo.copy(), []
        if view == "top":
            seen = []
            found, cut_off = flat_chips(photo, self.reader)
            for x, y, r, q, _ in found:
                value = self.table.name(q.patch, q.guess, view)
                seen.append([value])
                ring(shown, x, y, r)
                write(shown, value, x, y, 2 * r)
            if cut_off:
                notes.append(f"{cut_off} more at the edge of the photo {'is' if cut_off == 1 else 'are'} not counted.")
            amount, unknown = sum(float(v) for s in seen for v in s if v != UNKNOWN), sum(s.count(UNKNOWN) for s in seen)
        else:
            piles = self.stack_reader.stacks(photo, self.table)
            for p in piles:
                for e in p:
                    edge(shown, e, e.value)
            seen = [[e.value for e in p] for p in piles]
            amount, unknown = total(piles)
        if not seen:
            raise ValueError(f"no chips were found {PEOPLE[view]} in this photo")
        return {"stacks": seen, "amount": amount, "unknown": unknown, "notes": notes, "picture": shown}


MIXED = {"top": 2.5, "side": 4.0}   # difference between two chips of one photo above which they are of two kinds


def other_kind(looks: list[Look], view: str) -> np.ndarray:
    """Marks the chips that are of another kind than most in the photo."""
    apart = np.array([[difference(a.colours[LIGHTS.index(1.0)], a.guess, b) for b in looks] for a in looks])
    apart = np.maximum(apart, apart.T)
    most = apart[int(np.median(apart, 1).argmin())]         # as seen from the most typical chip
    return most > MIXED[view]


def ink(photo, cards, k: float) -> str:
    """Whether the suit is red or black, from the cards without a picture."""
    red = 0.0
    for c in cards:
        if c.rank not in "AJQK":
            x, y, r = c.x * PX_MM / k, c.y * PX_MM / k, 25 * PX_MM / k
            p = photo[max(0, int(y - r)):int(y + r), max(0, int(x - r)):int(x + r)].astype(int)
            dark = p.min(2) < .55 * np.percentile(p, 95)
            red += np.sign(np.median((p[..., 2] - p[..., :2].max(2))[dark]) - 40) if dark.any() else 0
    return "red" if red > 0 else "black"


def thirteen(photo, reader: TableReader) -> tuple[list, float]:
    """The cards in a photo of one suit, at the scale where most are read with both corners."""
    def read(im):
        fresh = copy.copy(reader)                           # what one scale teaches about the deck must not spill into the next
        fresh.arms, fresh.guesses = deque(maxlen=300), deque(maxlen=200)
        fresh.by_rank = [deque(maxlen=60) for _ in RANKS]
        return one_each(fresh.read_cards(im))

    best, cards, k = 0.0, [], 1.0
    size = 450.0
    while size <= 2700:
        im, now = resized(photo, size)
        seen = read(im)
        fit = sum(c.score * (1 if c.corners >= 2 else .4) for c in seen) - 2 * max(0, len(seen) - 13)
        if fit > best:
            best, cards, k = fit, seen, now
        size *= 1.2
    across = [max(np.hypot(p[0] - q[0], p[1] - q[1]) for p in c.points for q in c.points) for c in cards if c.corners >= 2]
    if not across:
        return cards, k
    # The model reads cards at many sizes, but best at the size it was trained on. The way from one corner's
    # print to the opposite one tells the size. A few sizes near it vote, so that one unlucky one cannot condemn a deck.
    k *= DIAGONAL / float(np.median(across))
    reads = []
    for f in (1.0, .93, 1.07):
        im = cv2.resize(photo, None, fx=k * f, fy=k * f, interpolation=cv2.INTER_AREA if k * f < 1 else cv2.INTER_CUBIC)
        reads.append(read(im))
        for c in reads[-1]:
            c.x, c.y = c.x / f, c.y / f
    cards = max(reads, key=lambda r: (-abs(len(r) - 13), sum(c.score for c in r)))
    for c in cards:
        near = [m for r in reads if r is not cards for m in r if np.hypot(m.x - c.x, m.y - c.y) < 15]
        c.probs = c.probs + sum(m.probs for m in near)
    return cards, k


def judge_deck(cards) -> list[str]:
    """What is wrong, given that every rank should be there once. No order is needed."""
    if len(cards) != 13:
        return [f"{len(cards)} cards were found, not 13. Lay out ace to king of one suit, not touching, all in the picture, in even light"]
    seen, tag = Counter(c.rank for c in cards), dict(zip(RANKS, HI_LO))
    gone = [r for r in RANKS if r not in seen]
    twice = [r for r in RANKS for _ in range(seen[r] - 1)]
    if not gone:
        return []
    if len(gone) == 1:
        harm = "This moves the count." if tag[gone[0]] != tag[twice[0]] else "The count stays right, but plays may be misjudged."
        return [f"The {rank_name(gone[0])} is read as a {rank_name(twice[0])}. {harm}"]
    return [f"These ranks are misread: {', '.join(rank_name(r) for r in gone)}. They were taken for: {', '.join(rank_name(r) for r in twice)}."]


# drawing on the photos -----------------------------------------------------
INK, PAPER = (0, 220, 255), (30, 30, 30)


def write(im, text: str, x: float, y: float, chip: float) -> None:
    size = max(.4, chip / 90)
    (w, h), _ = cv2.getTextSize(text, 0, size, max(1, int(size * 2)))
    m = int(6 * size)
    x, y = int(np.clip(x - w / 2, m, max(m, im.shape[1] - w - m))), int(np.clip(y + h / 2, h + m, im.shape[0] - m))
    cv2.rectangle(im, (x - m, y - h - m), (x + w + m, y + m), PAPER, -1)
    cv2.putText(im, text, (x, y), 0, size, INK, max(1, int(size * 2)), cv2.LINE_AA)


def ring(im, x, y, r) -> None:
    cv2.circle(im, (int(x), int(y)), int(r), INK, max(2, int(r / 12)), cv2.LINE_AA)


def edge(im, e, text: str = "") -> None:
    y = int(e.y)
    cv2.line(im, (int(e.x - e.w * .48), y), (int(e.x + e.w * .48), y), INK, max(1, int(e.h / 6)), cv2.LINE_AA)
    if text:
        write(im, text, e.x + e.w * .75, e.y, e.h * 5)


def draw_cards(im, cards, k: float):
    for c in cards:
        write(im, "10" if c.rank == "T" else c.rank, c.x * PX_MM / k, c.y * PX_MM / k, CHIP_D * PX_MM / k * 2)
    return im
