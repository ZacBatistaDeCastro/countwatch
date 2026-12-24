"""Score the card reader on labelled photos of a real table (YOLO labels, one box per visible corner).

    python scripts/camera/real_photos.py images labels names.yaml --card-px 96

The photos are never used for training. A corner counts as found when a reading lies
on it, and as right when the rank matches.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from countwatch.camera.layout import CARD_W  # noqa: E402
from countwatch.camera.reader import CARDS, MODEL, PX_MM, TableReader  # noqa: E402
from countwatch.count import HI_LO, rank_index  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("images")
    ap.add_argument("labels")
    ap.add_argument("names")
    ap.add_argument("--card-px", type=float, required=True, help="width of a card in the photos, in pixels")
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--card-model", default=str(CARDS), help="the separate card model, or 'none'")
    ap.add_argument("--draw", help="folder for pictures with the readings drawn in")
    a = ap.parse_args()
    names = re.search(r"names:\s*\[(.*?)\]", Path(a.names).read_text(), re.S)[1].replace(" ", "").split(",")
    reader = TableReader(a.model, 4, card_model=None if a.card_model == "none" else a.card_model)
    f = PX_MM * CARD_W / a.card_px
    total = found = right = tag = extra = 0
    for p in sorted(Path(a.images).glob("*.jpg")):
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        cards = reader.read_cards(im)
        seen = [(x * PX_MM, y * PX_MM, c.rank) for c in cards for x, y in c.points]
        truth = [(float(v[1]) * w * f, float(v[2]) * h * f, names[int(v[0])][:-1].replace("10", "T"))
                 for v in map(str.split, Path(a.labels, p.stem + ".txt").read_text().splitlines()) if v]
        used, n = set(), [0, 0, 0]
        for x, y, r in truth:
            near = [(np.hypot(x - u, y - v), i) for i, (u, v, _) in enumerate(seen) if i not in used]
            if near and min(near)[0] < 16:
                i = min(near)[1]
                used.add(i)
                n[0] += 1
                n[1] += seen[i][2] == r
                n[2] += HI_LO[rank_index(seen[i][2])] == HI_LO[rank_index(r)]
        print(f"{p.stem}: {len(truth)} corners, found {n[0]}, rank right {n[1]}, extra {len(seen) - len(used)}")
        total, found, right, tag, extra = total + len(truth), found + n[0], right + n[1], tag + n[2], extra + len(seen) - len(used)
        if a.draw:
            for x, y, r in seen:
                cv2.putText(im, r, (int(x) + 8, int(y)), 0, .8, (255, 0, 255), 2)
                cv2.circle(im, (int(x), int(y)), 4, (255, 0, 255), -1)
            cv2.imwrite(str(Path(a.draw) / p.name), im)
    print(f"all: {total} corners, found {found / total:.1%}, rank right {right / total:.1%}, count value right {tag / total:.1%}, extra {extra}")


if __name__ == "__main__":
    main()
