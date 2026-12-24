"""Finds the table in each frame from its four printed corner markers.

`TableFinder.update(frame)` returns the 3x3 homography from table millimetres to
image pixels. Known markers are looked for near where they last were, and the
whole picture is searched on a small copy every few frames.
"""

from __future__ import annotations

import cv2
import numpy as np

from .layout import MARKER_DICT, SHUFFLE_MARKER, Layout

SEARCH_WIDTH = 960      # the whole picture is searched at this width
SEARCH_EVERY = 5        # frames between searches of the whole picture
MARGIN = 0.5            # searched around each known marker, in marker widths
STILL_PX = 1.0          # moves below this are averaged, larger ones followed at once
MIN_SMOOTH = 0.12       # weight of the newest frame when nothing moves
MAX_FIT_PX = 2.5        # mean corner error above which a marker is suspected of being out of place
QUALITY = {4: 1.0, 3: 0.85, 2: 0.6, 1: 0.35}


def marker_corners(centre, size: float) -> np.ndarray:
    """Corners in mm in the order OpenCV reports them, from the marker's top left."""
    x, y = centre
    s = size / 2
    return np.array([[x - s, y - s], [x + s, y - s], [x + s, y + s], [x - s, y + s]])


def project(h: np.ndarray, pts) -> np.ndarray:
    p = np.asarray(pts, float).reshape(-1, 2) @ h[:, :2].T + h[:, 2]
    return p[:, :2] / p[:, 2:]


def _fit(src, dst):
    h, _ = cv2.findHomography(np.asarray(src, float), np.asarray(dst, float), 0)
    return h


def _rms(a, b) -> float:
    return float(np.sqrt(((a - b) ** 2).sum(1).mean()))


def _detector() -> cv2.aruco.ArucoDetector:
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.adaptiveThreshWinSizeMin, p.adaptiveThreshWinSizeMax, p.adaptiveThreshWinSizeStep = 5, 25, 10
    return cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, MARKER_DICT)), p)


class FixedView:
    """Stands in for TableFinder when the camera never moves and no markers are printed.

    `corners` are the pixel positions of the table's four corners in the picture: top
    left, top right, bottom right, bottom left. A shuffle cannot be seen this way.
    """
    quality, moved, shuffle_visible = 1.0, 0.0, False

    def __init__(self, layout: Layout, corners):
        table = np.array([[0, 0], [layout.width, 0], [layout.width, layout.height], [0, layout.height]], np.float32)
        corners = np.array(corners, np.float32)
        if corners.shape != (4, 2) or abs(cv2.contourArea(corners)) < 1000:
            raise ValueError("give four different table corners, each as x,y in pixels")
        self.homography = cv2.getPerspectiveTransform(table, corners).astype(float)
        self.visible = list(layout.markers)

    def update(self, frame):
        return self.homography


class TableFinder:
    """After each `update`:

    quality          0 to 1. 1 is four markers that agree, about 0.35 is one marker. It fades
                     while none is seen, and the last homography keeps being returned.
    moved            pixels the table shifted since the previous frame
    visible          ids of the corner markers seen in this frame
    shuffle_visible  the shuffle marker is on the table. Checked every 5th frame.

    With `camera_matrix` and `dist` the lens is allowed for: the homography is then the best
    straight fit over the table, and `to_pixels` is exact.
    """

    def __init__(self, layout: Layout, camera_matrix=None, dist=None):
        self.layout = layout
        self.table = {i: marker_corners(c, layout.marker_size) for i, c in layout.markers.items()}
        self.camera = None if camera_matrix is None else np.asarray(camera_matrix, float)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, float)
        self.detector = _detector()
        self.frame_edges = np.array([[0, 0], [layout.width, 0], [layout.width, layout.height],
                                     [0, layout.height]], float)
        n = np.linspace(0, 1, 5)
        self.grid = np.array([[x * layout.width, y * layout.height] for y in n for x in n])
        self.reset()

    def reset(self) -> None:
        self.homography = None          # what update returns
        self.ideal = None               # the same without lens distortion
        self.reference = None           # last pose from the most markers, before any similarity
        self.reference_n = 0
        self.quality = self.moved = 0.0
        self.visible: list[int] = []
        self.shuffle_visible = False
        self.shuffle_corners = None
        self.last: dict[int, np.ndarray] = {}       # last pixel corners of each marker
        self.shuffle_hits = 0
        self.frame = -1
        self.unseen = 0

    # -- finding markers -----------------------------------------------------

    def _detect(self, gray) -> dict[int, np.ndarray]:
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return {}
        out: dict[int, np.ndarray] = {}
        for c, i in zip(corners, ids.ravel()):
            c = c.reshape(4, 2).astype(float)
            if int(i) not in out or cv2.contourArea(c.astype(np.float32)) > \
                    cv2.contourArea(out[int(i)].astype(np.float32)):
                out[int(i)] = c
        return out

    def _near(self, frame, i: int, corners) -> np.ndarray | None:
        """Marker i in full resolution, close to `corners`."""
        lo, hi = corners.min(0), corners.max(0)
        m = max(MARGIN * (hi - lo).max(), 12)
        height, width = frame.shape[:2]
        x0, y0 = (int(max(v, 0)) for v in lo - m)
        x1, y1 = (int(v) for v in np.minimum(np.ceil(hi + m), (width, height)))
        if x1 - x0 < 12 or y1 - y0 < 12:
            return None
        crop = frame[y0:y1, x0:x1]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        found = self._detect(gray).get(i)
        if found is None and gray.std() > 4:        # dark and grainy: smooth, stretch, try again
            soft = cv2.normalize(cv2.GaussianBlur(gray, (5, 5), 0), None, 0, 255, cv2.NORM_MINMAX)
            found = self._detect(soft).get(i)
        return None if found is None else found + (x0, y0)

    def _search(self, frame, width: int) -> dict[int, np.ndarray]:
        """Every marker in the picture, on a copy at most `width` wide."""
        scale = min(1.0, width / frame.shape[1])
        small = frame if scale == 1 else cv2.resize(frame, None, fx=scale, fy=scale,
                                                    interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        # The centre of pixel 0 on the small copy is not the centre of pixel 0 on the frame.
        return {i: (c + 0.5) / scale - 0.5 for i, c in self._detect(gray).items()}

    def _find(self, frame) -> dict[int, np.ndarray]:
        seen = {}
        for i, c in self.last.items():
            p = self._near(frame, i, c)
            if p is not None:
                seen[i] = p
        missing = [i for i in self.last if i not in seen]
        if seen and missing:                        # look again where the others say it went
            shift = np.mean([(seen[i] - self.last[i]).mean(0) for i in seen], 0)
            if np.hypot(*shift) > 3:
                for i in missing:
                    p = self._near(frame, i, self.last[i] + shift)
                    if p is not None:
                        seen[i] = p
        lost = not seen and (self.unseen < 10 or self.frame % 3 == 0)
        if self.frame % SEARCH_EVERY == 0 or lost:
            wide = self._search(frame, SEARCH_WIDTH)
            if not seen and not any(i in self.table for i in wide) and self.frame % (3 * SEARCH_EVERY) == 0 \
                    and frame.shape[1] > SEARCH_WIDTH:
                wide = self._search(frame, frame.shape[1])      # markers too small for the copy
            for i, c in wide.items():
                if i in self.table and i not in seen:
                    p = self._near(frame, i, c)
                    seen[i] = c if p is None else p
            self._shuffle(wide.get(SHUFFLE_MARKER))
        return seen

    def _shuffle(self, corners) -> None:
        """Two searches in a row must agree, so one misread card does not end a shoe."""
        if corners is not None and self.homography is not None:
            mm = project(np.linalg.inv(self.homography), corners)
            side = np.linalg.norm(mm - np.roll(mm, 1, 0), axis=1).mean()
            if not 0.5 < side / self.layout.marker_size < 2.5:
                corners = None
        self.shuffle_hits = 0 if corners is None else self.shuffle_hits + 1
        if corners is None:
            self.shuffle_misses = getattr(self, "shuffle_misses", 0) + 1
        else:
            self.shuffle_misses = 0
            self.shuffle_corners = corners
        if self.shuffle_hits >= 2:
            self.shuffle_visible = True
        elif self.shuffle_misses >= 2:
            self.shuffle_visible = False
            self.shuffle_corners = None

    # -- from markers to a pose ----------------------------------------------

    def _stack(self, seen, ids):
        return np.vstack([self.table[i] for i in ids]), np.vstack([seen[i] for i in ids])

    def _agreeing(self, seen) -> tuple[list[int], float]:
        """Drops one marker if the rest fit far better without it, as when a sheet has slipped."""
        ids = sorted(seen)
        if len(ids) < 3:
            return ids, 0.0
        src, dst = self._stack(seen, ids)
        h = _fit(src, dst)
        err = _rms(project(h, src), dst) if h is not None else 1e9
        if err <= MAX_FIT_PX or len(ids) < 4:
            return ids, err
        best, best_err = ids, err
        for i in ids:
            rest = [j for j in ids if j != i]
            s, d = self._stack(seen, rest)
            h = _fit(s, d)
            if h is not None and (e := _rms(project(h, s), d)) < best_err / 3:
                best, best_err = rest, e
        return best, best_err

    def _pose(self, seen, ids) -> np.ndarray | None:
        src, dst = self._stack(seen, ids)
        n = len(ids)
        if self.reference is None or (n == 4 or (n >= 2 and n >= self.reference_n)):
            return _fit(src, dst) if n >= 2 else None
        before = project(self.reference, src)
        if n == 3:
            a, _ = cv2.estimateAffine2D(before, dst, method=cv2.LMEDS)
            if a is None:
                return _fit(src, dst)
            if _rms(before @ a[:, :2].T + a[:, 2], dst) > 1.5:      # tilted as well as moved
                return _fit(src, dst)
            hidden = np.vstack([c for i, c in self.table.items() if i not in ids])
            guess = project(self.reference, hidden) @ a[:, :2].T + a[:, 2]
            return _fit(np.vstack([src, hidden]), np.vstack([dst, guess]))
        # One or two markers: too short a base for a full pose, so move the last good one.
        move = np.eye(3)
        move[:2, 2] = (dst - before).mean(0)
        if n == 2 or _rms(before + move[:2, 2], dst) > 1.5:
            # Least squares similarity. x + iy turns rotation and scale into one complex factor.
            p, q = before @ (1, 1j), dst @ (1, 1j)
            dp, dq = p - p.mean(), q - q.mean()
            k = (dp.conj() @ dq) / (dp.conj() @ dp)
            t = q.mean() - k * p.mean()
            move[:2] = [[k.real, -k.imag, t.real], [k.imag, k.real, t.imag]]
        return move @ self.reference

    def _smooth(self, h) -> np.ndarray:
        """Averages the table corners' positions, less the more they moved."""
        if self.ideal is None:
            return h
        old, new = project(self.ideal, self.frame_edges), project(h, self.frame_edges)
        w = float(np.clip((_rms(old, new) / STILL_PX) ** 2, MIN_SMOOTH, 1))
        return h if w == 1 else _fit(self.frame_edges, old + w * (new - old))

    def to_pixels(self, pts_mm) -> np.ndarray:
        """Table mm to pixels of the frame, lens distortion included."""
        p = project(self.ideal, pts_mm)
        if self.camera is None:
            return p
        rays = np.column_stack([p, np.ones(len(p))]) @ np.linalg.inv(self.camera).T
        return cv2.projectPoints(rays, np.zeros(3), np.zeros(3), self.camera, self.dist)[0].reshape(-1, 2)

    def update(self, frame_bgr) -> np.ndarray | None:
        self.frame += 1
        self.moved = 0.0
        found = self._find(frame_bgr)
        self.visible = sorted(found)
        seen = found
        if self.camera is not None:
            seen = {i: cv2.undistortPoints(c.reshape(-1, 1, 2), self.camera, self.dist,
                                           P=self.camera).reshape(-1, 2) for i, c in found.items()}
        h, ids, err = None, [], 0.0
        if seen:
            ids, err = self._agreeing(seen)
            h = self._pose(seen, ids)
        if h is None:
            self.unseen += 1
            self.quality *= 0.9
            return self.homography
        self.unseen = 0
        if len(ids) >= max(self.reference_n, 2):
            self.reference, self.reference_n = h, len(ids)
        before = self.homography
        self.ideal = self._smooth(h)
        self.homography = self.ideal if self.camera is None else _fit(self.grid, self.to_pixels(self.grid))
        self.homography = self.homography / self.homography[2, 2]
        if before is not None:
            shift = project(self.homography, self.frame_edges) - project(before, self.frame_edges)
            self.moved = float(np.hypot(*shift.mean(0)))
        # Hidden markers keep a predicted position, so they are found again as the arm leaves.
        self.last = {i: found.get(i) if i in ids else self.to_pixels(c) for i, c in self.table.items()}
        self.quality = QUALITY[len(ids)] * float(np.clip(1.5 - err / (2 * MAX_FIT_PX), 0.2, 1))
        return self.homography
