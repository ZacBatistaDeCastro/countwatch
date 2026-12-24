"""Frames with their times, from a recorded file or a live camera."""

from __future__ import annotations

import hashlib
import threading
import time
import uuid
from pathlib import Path
from typing import Iterator

import cv2


def recording_id(source) -> str:
    """The same film always gets the same id, whatever it is called or how it is read. A live camera gets a new one."""
    path = Path(str(source))
    if not path.is_file():
        return uuid.uuid4().hex[:16]
    with open(path, "rb") as f:
        return hashlib.sha256(str(path.stat().st_size).encode() + f.read(1 << 22)).hexdigest()[:16]


def open_source(source, max_fps: float = 12.0, realtime: bool = False) -> Iterator[tuple[float, object]]:
    """Yields (seconds, picture).

    `source` is a video file, a camera number, or a stream address. Files are read
    completely, at up to `max_fps` frames a second. A live camera, or a file with
    `realtime`, skips frames when the reader falls behind instead of lagging.
    """
    live = isinstance(source, int) or str(source).isdigit() or "://" in str(source)
    if live:
        yield from _live(int(source) if str(source).isdigit() else str(source), max_fps)
        return
    if not Path(source).is_file():
        raise FileNotFoundError(f"no video file at {source}")
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError(f"cannot read {source} as video")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 240 else 30.0
    n, due, began = -1, 0.0, time.perf_counter()
    try:
        while cap.grab():
            n += 1
            # Phones vary their frame rate, so use the file's own clock when it has one.
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if t <= 0 and n:
                t = n / fps
            if t + .25 / fps < due:
                continue
            if realtime:
                ahead = t - (time.perf_counter() - began)
                if ahead < -1.5 / max_fps:
                    continue
                if ahead > 0:
                    time.sleep(ahead)
            ok, frame = cap.retrieve()
            if ok:
                due = max(due + 1 / max_fps, t)
                yield t, frame
    finally:
        cap.release()


def _live(source, max_fps) -> Iterator[tuple[float, object]]:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError(f"cannot open camera {source}")
    newest: list = [None]
    ended = threading.Event()

    def grab():
        while not ended.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            newest[0] = (time.perf_counter(), frame)
        ended.set()

    began = time.perf_counter()
    worker = threading.Thread(target=grab, daemon=True)
    worker.start()
    try:
        while not ended.is_set():
            item, newest[0] = newest[0], None
            if item is None:
                time.sleep(.002)
                continue
            yield item[0] - began, item[1]
            time.sleep(max(0.0, 1 / max_fps - (time.perf_counter() - item[0])))
    finally:
        ended.set()
        worker.join(2)
        cap.release()
