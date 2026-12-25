"""Tests for the whole-stack check. Drop in tests/; those that need the model are skipped without it."""
from pathlib import Path

import numpy as np
import pytest

import countwatch.camera.ladder as L


def rows(middles, thick, high=192, depth=6.0):
    """What a sure model would say about chips with these middles."""
    out = np.full((13, high), -depth)
    at = np.arange(high) + .5
    for m in middles:
        out[0] = np.maximum(out[0], -depth + 2 * depth * np.exp(-(at - m) ** 2 / 1.3))
        for s in (m - thick / 2, m + thick / 2):
            out[1] = np.maximum(out[1], -depth + 2 * depth * np.exp(-(at - s) ** 2 / 1.3))
    out[2, (at > min(middles) - thick / 2) & (at < max(middles) + thick / 2)] = depth
    out[4] = np.log(thick / 6)
    return out


@pytest.mark.parametrize("n", [1, 2, 5, 12, 20])
def test_counts_an_even_stack(n):
    scores, lines = L.fits(rows([170 - 7 * i for i in range(n)], 7))
    assert scores.argmax() == n
    assert len(lines(n)) == n + 1
    assert np.allclose(-np.diff(lines(n)), 7, atol=1)


def test_one_faint_chip_is_still_counted():
    out = rows([170 - 7 * i for i in range(10)], 7)
    out[0, 126:134] = -1.5
    assert L.fits(out)[0].argmax() == 10


def test_nothing_there():
    assert L.fits(np.where(np.arange(13)[:, None] < 3, -6.0, 0) * np.ones((13, 192)))[0][1:].max() < 0


def reader(monkeypatch, scores):
    r = L.Ladder.__new__(L.Ladder)
    r.net = type("Net", (), {"run": lambda self, names, feed: [np.zeros((1, 13, 80))]})()
    monkeypatch.setattr(L, "fits", lambda out: (np.array(scores, float), lambda n: np.arange(n, -1, -1.0)))
    return lambda voted, trust: r.read(np.zeros((200, 200, 3), np.uint8), 100, 150, 100, 80, voted, trust)[0]


def test_a_sharp_vote_stands(monkeypatch):
    read = reader(monkeypatch, [0, 1, 2, 3, 9, 5, 4, 3, 2])
    assert read(5, .8) is None              # one chip apart: the vote stands
    assert len(read(5, .5)) == 5            # the same in a soft picture: the ladder decides
    assert len(read(8, .8)) == 5            # half as many: a reflection was counted


@pytest.mark.skipif(not L.MODEL.is_file(), reason="needs ladder.onnx")
def test_plain_felt_is_no_stack():
    felt = np.full((300, 300, 3), (60, 110, 40), np.uint8)
    assert L.Ladder().read(felt, 150, 200, 150, 90, 4, .8)[1] < 0
