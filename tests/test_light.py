"""The lamp is measured on white things. No model file is needed."""

import numpy as np
import pytest

from countwatch.camera import layout as L
from countwatch.camera.light import ENOUGH, Lamp, PhotoLight, balance, white_of

EVENING = (.38, .7, 1)


def table_picture(light=(1, 1, 1)):
    """A white card with some print on a green table."""
    im = np.full((300, 300, 3), (60, 110, 40), np.uint8)
    im[80:220, 100:200] = 235
    im[120:180, 120:150] = (40, 40, 190)
    return balance(im, light)


def lamp_over(im, n=3):
    lamp = Lamp()
    for _ in range(n):
        lamp.see_card(im, 150 / 1.6, 150 / 1.6, 0, 1.6)
    return lamp


def test_a_yellow_lamp_is_measured_on_a_card_and_taken_out():
    im = table_picture(EVENING)
    gains = lamp_over(im).gains
    assert np.allclose(gains, np.divide(1, EVENING), rtol=.05)
    assert np.abs(balance(im, gains).astype(int) - table_picture()).max() < 8


def test_about_white_is_left_alone_and_one_card_is_not_enough():
    im = table_picture((.9, .95, 1))
    assert lamp_over(im).gains == (1, 1, 1) and balance(im, (1, 1, 1)) is im
    assert lamp_over(im, 2).gains is None and Lamp().gains is None


def test_burnt_out_and_black_pictures_say_nothing_about_the_lamp():
    assert white_of(np.full((50, 3), 254)) is None and white_of(np.full((50, 3), 20)) is None
    assert white_of(np.zeros((0, 3))) is None


def test_the_marker_paper_shows_the_lamp():
    lay = L.PRESETS["home_2p"]()
    im = np.full((int(lay.height), int(lay.width), 3), (60, 110, 40), np.uint8)
    for x, y in lay.markers.values():
        m = lay.marker_size * .66
        im[int(max(y - m, 0)):int(y + m), int(max(x - m, 0)):int(x + m)] = 240
    lamp = Lamp()
    lamp.see_markers(balance(im, EVENING), np.eye(3), lay, [0, 1, 2, 3])
    assert np.allclose(lamp.gains, np.divide(1, EVENING), rtol=.05)


@pytest.mark.parametrize("right", [1, 4])
def test_the_light_of_the_setup_photos_shows_after_a_few_chips(right):
    p = PhotoLight()
    off = np.full(len(p.ODDS), .7)
    off[right] = .5
    assert p.best == 0
    p.learn(off)
    assert p.best == 0                      # one chip proves nothing
    for _ in range(ENOUGH):
        p.learn(off)
    assert p.best == right
