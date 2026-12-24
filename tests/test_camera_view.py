"""Finding the table from its markers, and reading video files."""

import cv2
import numpy as np
import pytest

from countwatch.camera.capture import open_source
from countwatch.camera.layout import MARKER_DICT, PRESETS, SHUFFLE_MARKER
from countwatch.camera.markers import TableFinder, project

LAY = PRESETS["home_2p"]()
PTS = [(LAY.width / 2, LAY.height / 2), (200, 300), (LAY.width - 200, 600)]


def table(shuffle=False):
    im = np.full((int(LAY.height * 1.5), int(LAY.width * 1.5), 3), (60, 100, 40), np.uint8)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, MARKER_DICT))
    marks = {**LAY.markers, **({SHUFFLE_MARKER: (LAY.width / 2, 350)} if shuffle else {})}
    for i, (x, y) in marks.items():
        m = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(d, i, 90), 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        x0, y0 = int(x * 1.5) - 57, int(y * 1.5) - 57
        im[y0:y0 + 114, x0:x0 + 114] = m[..., None]
    return im


def shot(im, dx=0.0, light=1.0, rng=None):
    src = np.float32([[0, 0], [LAY.width, 0], [LAY.width, LAY.height], [0, LAY.height]])
    dst = src * 1.35 + np.float32([[60, 30], [40, 45], [75, 60], [30, 50]]) + dx
    h = cv2.getPerspectiveTransform(src, np.float32(dst))
    out = cv2.warpPerspective(im, h @ np.diag([1 / 1.5, 1 / 1.5, 1]), (1440, 1080)) * light
    if rng is not None:
        out = out + rng.normal(0, 6, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8), h


def error(finder, h):
    return float(np.linalg.norm(project(finder.homography, PTS) - project(h, PTS), axis=1).max())


@pytest.mark.parametrize("light", [1.0, .3])
def test_finds_the_table(light):         # the drawing itself is only placed to about a pixel
    rng = np.random.default_rng(0)
    f, im = TableFinder(LAY), table()
    for _ in range(6):
        frame, h = shot(im, 0, light, rng)
        f.update(frame)
    assert error(f, h) < 2 and f.quality > .9


def test_hidden_markers_and_a_bump():
    f, im = TableFinder(LAY), table()
    f.update(shot(im)[0])
    for i in (0, 1):
        x, y = LAY.markers[i]
        cv2.circle(im, (int(x * 1.5), int(y * 1.5)), 80, (90, 130, 190), -1)
    for _ in range(6):
        frame, h = shot(im, 12)
        f.update(frame)
    assert f.visible == [2, 3] and error(f, h) < 3


def test_shuffle_marker_comes_and_goes():
    f = TableFinder(LAY)
    seen = []
    for on in [False] * 11 + [True] * 11 + [False] * 11:
        f.update(shot(table(on))[0])
        seen.append(f.shuffle_visible)
    assert not any(seen[:11]) and seen[21] and not seen[-1]


def test_nothing_to_find():
    f = TableFinder(LAY)
    assert f.update(np.zeros((400, 600, 3), np.uint8)) is None


def test_reads_a_file_and_skips_evenly(tmp_path):
    path = str(tmp_path / "a.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(60):
        w.write(np.full((48, 64, 3), i * 4, np.uint8))
    w.release()
    times = [t for t, _ in open_source(path, max_fps=10)]
    assert 19 <= len(times) <= 21 and np.allclose(np.diff(times), .1, atol=.035)


def test_bad_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        next(open_source(tmp_path / "none.mp4"))
    (tmp_path / "x.mp4").write_text("no video")
    with pytest.raises(ValueError):
        next(open_source(tmp_path / "x.mp4"))
