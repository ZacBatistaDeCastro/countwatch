"""Write docs/camera_mat.html: the markers to print and where to put everything.

    python scripts/camera/print_mat.py [--layout home_2p]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from countwatch.camera.layout import MARKER_DICT, PRESETS, SHUFFLE_MARKER  # noqa: E402

NAMES = {0: "top left", 1: "top right", 2: "bottom right", 3: "bottom left"}


def marker(i: int, x: float, y: float, size: float) -> str:
    """Marker i as SVG squares, with the white border it needs."""
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, MARKER_DICT))
    bits = cv2.aruco.generateImageMarker(d, i, 6)
    k = size / 6
    cells = "".join(f'<rect x="{x + c * k:.3f}" y="{y + r * k:.3f}" width="{k + .1:.3f}" height="{k + .1:.3f}"/>'
                    for r in range(6) for c in range(6) if bits[r, c] < 128)
    return f'<rect x="{x - 8}" y="{y - 8}" width="{size + 16}" height="{size + 16}" fill="#fff" stroke="#bbb" stroke-width=".3"/>{cells}'


def page(lay) -> str:
    def tag(i, x, y, size, text):
        return marker(i, x, y, size) + f'<text x="{x}" y="{y + size + 14}" font-size="5">{text}</text>'
    s = lay.marker_size
    one = "".join(tag(i, 20 + (n % 2) * 95, 20 + (n // 2) * 105, s, f"{i}: {NAMES[i]} (this way up)") for n, i in enumerate(NAMES))
    ruler = '<path d="M20 235h100M20 232v6M120 232v6" stroke="#000" stroke-width=".4" fill="none"/>' \
            '<text x="20" y="245" font-size="5">This line must measure 100 mm. If not, print again at 100% scale.</text>'
    f = 170 / lay.width
    def box(z, text, colour):
        return (f'<rect x="{z.x}" y="{z.y}" width="{z.w}" height="{z.h}" fill="{colour}" stroke="#333" stroke-width="2"/>'
                f'<text x="{z.x + 10}" y="{z.y + 32}" font-size="24">{text}</text>')
    zones = box(lay.dealer, "dealer's cards", "#dde8f6") + "".join(box(z, f"spot {i} cards", "#e3f3e3") for i, z in lay.spots.items()) \
        + "".join(box(z, f"spot {i} chips", "#fdf0d5") for i, z in lay.bets.items()) \
        + "".join(marker(i, x - s / 2, y - s / 2, s) for i, (x, y) in lay.markers.items())
    (x0, y0), (x1, _), (_, y2) = lay.markers[0], lay.markers[1], lay.markers[2]
    chips = ", ".join(f"{c} = {v:g}" for c, v in lay.chips.items())
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Camera mat: {lay.name}</title>
<style>@page{{margin:8mm}}body{{font:11pt/1.4 system-ui,sans-serif;margin:0}}section{{page-break-after:always;padding:4mm}}svg{{display:block}}li{{margin:1mm 0}}</style>
<section><svg width="194mm" height="250mm" viewBox="0 0 194 250">{one}{ruler}</svg></section>
<section><svg width="194mm" height="140mm" viewBox="0 0 194 140">{tag(SHUFFLE_MARKER, 20, 20, 75, "SHUFFLE: lay this face up mid-table while you shuffle, then take it away")}</svg></section>
<section><h2>Setting up the table ({lay.name})</h2>
<svg width="{lay.width * f:.0f}mm" height="{lay.height * f:.0f}mm" viewBox="0 0 {lay.width:g} {lay.height:g}"><rect width="100%" height="100%" fill="#f4f4f4"/>{zones}</svg>
<ol><li>Cut out the four corner markers and leave their white edge on. Tape them flat, all the same way up, as in the picture.</li>
<li>Marker centres: <b>{x1 - x0:g} mm</b> apart across and <b>{y2 - y0:g} mm</b> apart down. Measure this well. Card positions depend on it.</li>
<li>Keep cards and chips inside their boxes. Fan cards so that each corner number stays visible.</li>
<li><b>Lay chips flat, side by side. Never stack them</b>: from above a stack looks like one chip. Values: {chips}.</li>
<li>Fix the phone directly above, in landscape, with all four markers in view. Film in 4K if you can, otherwise 1080p. Lock focus and exposure. Avoid a lamp's reflection on the cards.</li>
<li>Before each shuffle, clear the table and lay the shuffle marker in the middle for at least 3 seconds.</li>
<li>Clear all cards after every round, and leave the table empty for about a second before the next deal.</li></ol></section></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--layout", default="home_2p", choices=list(PRESETS))
    ap.add_argument("--out", default=str(ROOT / "docs/camera_mat.html"))
    a = ap.parse_args()
    Path(a.out).write_text(page(PRESETS[a.layout]()), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
