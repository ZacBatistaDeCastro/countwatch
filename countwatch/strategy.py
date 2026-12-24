"""Basic strategy and the Hi-Lo index plays.

Upcards are 2-11 with 11 = ace. Actions: H hit, S stand, D double, P split,
R surrender.
"""

from __future__ import annotations

from .rules import Rules


def hand_value(values: list[int]) -> tuple[int, bool]:
    """Best total and whether an ace is still counted as 11."""
    total = sum(values)
    aces = values.count(11)
    while total > 21 and aces:
        total -= 10
        aces -= 1
    return total, aces > 0


def basic(total: int, soft: bool, pair: int, up: int, rules: Rules, can_double: bool,
          can_split: bool, can_surrender: bool) -> str:
    h17 = rules.dealer_hits_soft_17
    few = rules.decks <= 2
    if can_surrender and not soft and not (pair == 8 and not (h17 and up == 11)):
        if total == 16 and (up in (10, 11) or (up == 9 and not few)):
            return "R"
        if total == 15 and (up == 10 or (h17 and up == 11)):
            return "R"
        if total == 17 and h17 and up == 11:
            return "R"
    if can_split and pair:
        das = rules.double_after_split
        if pair in (8, 11):
            return "P"
        if pair in (2, 3) and (2 if das else 4) <= up <= 7:
            return "P"
        if pair == 4 and das and up in (5, 6):
            return "P"
        if pair == 6 and (2 if das or few else 3) <= up <= (7 if few and das else 6):
            return "P"
        if pair == 7 and up <= (8 if few and das else 7):
            return "P"
        if pair == 9 and up in (2, 3, 4, 5, 6, 8, 9):
            return "P"
    if soft:
        if total >= 20:
            return "S"
        if total == 19:
            return "D" if h17 and up == 6 and can_double else "S"
        if total == 18:
            if can_double and (2 if h17 else 3) <= up <= 6:
                return "D"
            return "S" if up <= 8 else "H"
        if can_double:
            low = {17: 3, 16: 4, 15: 4, 14: 5, 13: 5}.get(total, 99)
            if low <= up <= 6:
                return "D"
        return "H"
    if total >= 17:
        return "S"
    if total >= 13:
        return "S" if up <= 6 else "H"
    if total == 12:
        return "S" if 4 <= up <= 6 else "H"
    if can_double:
        if total == 11 and (up <= 10 or h17 or few):
            return "D"
        if total == 10 and up <= 9:
            return "D"
        if total == 9 and (2 if few else 3) <= up <= 6:
            return "D"
    return "H"


INSURANCE_INDEX = 3

# (total, upcard) -> (index, action at or above, action below). The Illustrious
# 18 less insurance and ten-splitting, which are handled separately.
INDEX_PLAYS: dict[tuple[int, int], tuple[int, str, str]] = {
    (16, 10): (0, "S", "H"),
    (15, 10): (4, "S", "H"),
    (16, 9): (5, "S", "H"),
    (13, 2): (-1, "S", "H"),
    (13, 3): (-2, "S", "H"),
    (12, 2): (3, "S", "H"),
    (12, 3): (2, "S", "H"),
    (12, 4): (0, "S", "H"),
    (12, 5): (-2, "S", "H"),
    (12, 6): (-1, "S", "H"),
    (11, 11): (1, "D", "H"),
    (10, 10): (4, "D", "H"),
    (10, 11): (4, "D", "H"),
    (9, 2): (1, "D", "H"),
    (9, 7): (3, "D", "H"),
}
TEN_SPLIT_INDEX = {5: 5, 6: 4}
# Late-surrender indices (Fab 4).
SURRENDER_INDEX = {(14, 10): 3, (15, 10): 0, (15, 9): 2, (15, 11): 1}


def with_indices(total: int, soft: bool, pair: int, up: int, rules: Rules, can_double: bool,
                 can_split: bool, can_surrender: bool, tc: float) -> str:
    """Basic strategy adjusted for the true count."""
    play = basic(total, soft, pair, up, rules, can_double, can_split, can_surrender)
    if soft:
        return play
    if pair == 10:
        if can_split and tc >= TEN_SPLIT_INDEX.get(up, 99):
            return "P"
        return play
    if play == "P":
        return play
    if can_surrender and pair != 8:
        idx = SURRENDER_INDEX.get((total, up))
        if idx is not None and not (total == 15 and up == 11 and rules.dealer_hits_soft_17):
            if tc >= idx:
                return "R"
            if play == "R":
                play = "H"
    if play == "R":
        return play
    entry = INDEX_PLAYS.get((total, up))
    if entry is None:
        return play
    idx, high, low = entry
    if (total, up) == (11, 11) and rules.dealer_hits_soft_17:
        return play
    if high == "D" and not can_double:
        return play
    return high if tc >= idx else low
