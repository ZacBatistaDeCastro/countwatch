"""The 13-card deck test, with a pretend reader so that no model file is needed."""

import cv2
import numpy as np
import pytest

from countwatch.camera import decktest
from countwatch.camera.layout import PRESETS
from countwatch.camera.reader import Card
from countwatch.count import RANKS

LAY = PRESETS["home_2p"]()


class Finder:
    def update(self, frame):
        return np.eye(3)


class Reader:
    """Sees thirteen cards in two rows, with the changes a test asks for."""

    def __init__(self, swap=None, drop=(), extra=()):
        self.swap, self.drop, self.extra = swap or {}, drop, extra

    def read_cards(self, picture, place=None):
        cards = []
        for i, r in enumerate(RANKS):
            if r in self.drop:
                continue
            row, k = divmod(i, 7)
            p = np.zeros(13)
            p[RANKS.index(self.swap.get(r, r))] = 1
            cards.append(Card(150 + 100 * k, 250 + 160 * row + 3 * (k % 2), 0, p, .9, 2))
            if r in self.extra:
                cards.append(Card(158 + 100 * k, 270 + 160 * row, 0, p, .4, 1))
        return cards[::-1]


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "deck.png"
    cv2.imwrite(str(path), np.full((700, 920, 3), 90, np.uint8))
    return path


def result(photo, **kw):
    return decktest.report(decktest.deck_test(photo, LAY, Finder(), Reader(**kw)))


def test_a_deck_that_reads_well(photo):
    good, lines = result(photo)
    assert good and "All 13" in lines[0]
    assert result(photo, extra="Q")[0]          # the same card seen twice is one card


def test_a_rank_that_moves_the_count_is_named(photo):
    good, lines = result(photo, swap={"T": "7"})
    assert not good and "The ten was read as a 7" in lines[0] and "moves the count" in lines[0]
    good, lines = result(photo, swap={"Q": "K"})
    assert not good and "The count is the same" in lines[0]


def test_a_missing_card_is_not_guessed(photo):
    with pytest.raises(ValueError, match="12 cards were found"):
        result(photo, drop="5")
