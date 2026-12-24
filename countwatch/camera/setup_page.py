"""The `setup` and `bet` commands: a local page for the photos, and the same without a page."""

from __future__ import annotations

import base64
import binascii
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import cv2

from .. import dashboard
from ..dashboard import _Refused
from . import table as tables
from .setup import PEOPLE, Setup, open_photo, resized
from .table import UNKNOWN

PAGE = Path(__file__).with_name("setup.html")
MAX_PHOTOS = 24_000_000             # bytes in one request. The page makes photos smaller before it sends them
SHOWN = 900                         # px, longest side of a picture sent back


def data_url(im) -> str:
    im = resized(im, SHOWN)[0] if max(im.shape[:2]) > SHOWN else im
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 82])[1]).decode()


def number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("a chip's value must be a number above 0")
    return float(value)


class _Handler(dashboard._Handler):
    def _get(self):
        path = urlsplit(self.path).path
        if path == "/":
            self._send(200, PAGE.read_bytes(), "text/html")
        elif path == "/api/table":
            with self.server.lock:
                self._send(200, self._state())
        else:
            raise _Refused(404, "not found")

    def _state(self) -> dict:
        table = self.server.setup.table
        chips = [{"value": float(n), "name": n, **{v: len(views[v]) for v in tables.VIEWS},
                  "picture": data_url((views["top"] or views["side"])[0].patch)} for n, views in table.looks.items()]
        return {"file": str(self.server.file), "chips": sorted(chips, key=lambda c: c["value"]), "deck": table.deck, "problems": table.problems()}

    def _photo(self, text):
        if not isinstance(text, str):
            raise ValueError("a photo is missing")
        try:
            return open_photo(base64.b64decode(text, validate=True))
        except binascii.Error:
            raise ValueError("the photo did not arrive whole") from None

    def _post(self):
        path = urlsplit(self.path).path
        body = self._body(MAX_PHOTOS)
        try:
            with self.server.lock:
                said = self._change(path, body)
                self._send(200, {**said, "table": self._state()})
        except FileNotFoundError as err:            # a model that was not put in place
            raise _Refused(500, str(err)) from None
        except (ValueError, cv2.error) as err:
            raise _Refused(400, str(err) if isinstance(err, ValueError) else "this photo could not be read") from None

    def _change(self, path: str, body: dict) -> dict:
        setup = self.server.setup
        if path == "/api/chip":
            said = setup.chip(number(body.get("value")), self._photo(body.get("photo")), self._view(body))
            said["picture"] = data_url(said["picture"])
        elif path == "/api/deck":
            photos = body.get("photos")
            if not isinstance(photos, list) or not 0 < len(photos) <= 4:
                raise ValueError("send 1 to 4 photos of the deck")
            said = setup.deck([self._photo(p) for p in photos])
            said["pictures"] = [data_url(p) for p in said["pictures"]]
        elif path == "/api/bet":
            said = setup.bet(self._photo(body.get("photo")), self._view(body))
            said["picture"] = data_url(said["picture"])
            return said
        elif path == "/api/remove":
            setup.table.remove(number(body.get("value")))
            said = {}
        else:
            raise _Refused(404, "not found")
        setup.table.save(self.server.file)          # nothing to press at the end, and nothing to lose
        return said

    @staticmethod
    def _view(body) -> str:
        if body.get("view") not in tables.VIEWS:
            raise ValueError("say whether the photo was taken from above or from the side")
        return body["view"]


def make_server(file, port: int = 8767, setup: Setup | None = None) -> ThreadingHTTPServer:
    file = Path(file)
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    server.daemon_threads = True
    server.file, server.lock = file, threading.Lock()
    server.setup = setup or Setup(tables.load(file) if file.exists() else None)
    return server


def serve(file, port: int) -> None:
    with make_server(file, port) as server:
        print(f"Open http://127.0.0.1:{server.server_port}/ to add photos. They stay on this computer. "
              f"The table is saved in {file}. Ctrl-C to stop.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print()


def _open(path) -> object:
    try:
        return open_photo(Path(path).read_bytes())
    except (OSError, ValueError) as err:
        raise ValueError(f"{path}: {err.strerror if isinstance(err, OSError) else err}") from None


def from_files(file, top, side, deck) -> None:
    """The same as the page. What works is saved, and it ends in an error if anything did not."""
    file = Path(file)
    setup, failed = Setup(tables.load(file) if file.exists() else None), 0
    chips = []
    for view, items in (("top", top), ("side", side)):
        for item in items:
            value, _, photo = item.partition("=")
            try:
                chips.append((view, float(value), photo))
            except ValueError:
                raise ValueError(f"write VALUE=PHOTO, for example 25=green.jpg, not {item!r}") from None
    for view, value, photo in chips:
        try:
            said = setup.chip(value, _open(photo), view)
        except ValueError as err:
            failed += 1
            print(str(err) if str(err).startswith(f"{photo}: ") else f"{photo}: {err}")
            continue
        failed += not said["added"]
        print(f"{photo}: {said['found']} chip{'s' * (said['found'] != 1)} found {PEOPLE[view]}." + "".join(f" {n}" for n in said["notes"]))
    photos = []
    for p in deck or ():
        try:
            photos.append(_open(p))
        except ValueError as err:
            failed += 1
            print(err)
    if photos:
        said = setup.deck(photos)
        failed += not said["good"]
        print("Deck: " + (" ".join(said["notes"]) or f"all 13 ranks were read correctly. {said['replaced']}".strip()))
    if setup.table.looks or setup.table.deck:
        setup.table.save(file)
        print(f"Saved {file}.")
    for line in setup.table.problems():
        print(f"NOTE: {line}")
    if failed:
        raise ValueError("some photos did not work, see above")


def read_bet(photo, file, view: str, out=None) -> None:
    said = Setup(tables.load(file)).bet(_open(photo), view)
    for pile in said["stacks"]:
        print(f"{len(pile)} chip{'s' * (len(pile) != 1)}, bottom first: {' '.join(pile)}")
    print(f"Total {said['amount']:g}" + (f", and {said['unknown']} chips that match no photo ({UNKNOWN})" if said["unknown"] else ""))
    for n in said["notes"]:
        print(f"NOTE: {n}")
    if out:
        try:
            if not cv2.imwrite(str(out), said["picture"]):
                raise ValueError(f"could not write {out}")
        except cv2.error:
            raise ValueError(f"could not write {out}. Use a name that ends in .jpg or .png") from None
