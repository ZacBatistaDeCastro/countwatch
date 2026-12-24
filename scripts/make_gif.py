"""Film the demo page for the README: python scripts/make_gif.py (needs playwright and ffmpeg)."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from countwatch.__main__ import DEMO, DEMO_TRUTH  # noqa: E402
from countwatch.dashboard import export  # noqa: E402


def main():
    from playwright.sync_api import sync_playwright
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "docs" / "demo.gif"))
    ap.add_argument("--browser", help="path to Chromium, if Playwright did not install one")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        tmp = Path(tmp)
        export(DEMO, tmp / "demo.html", DEMO_TRUTH, demo=True)
        page = p.chromium.launch(executable_path=a.browser).new_page(viewport={"width": 1180, "height": 900}, reduced_motion="reduce")
        page.goto((tmp / "demo.html").as_uri())
        shots = []

        def shot(seconds):
            path = tmp / f"{len(shots):04}.jpg"
            page.screenshot(path=path, type="jpeg", quality=92)
            shots.append((path, seconds))

        page.evaluate("selected = 'P2'; pos = 0; step = 0; draw()")
        for r in range(2):                              # two rounds card by card
            for s in range(5, page.evaluate(f"data.deals[{r}].length"), 1):
                if page.evaluate(f"data.deals[{r}][{s - 1}][0]") == "card":
                    page.evaluate(f"pos = {r}; step = {s}; draw()")
                    shot(0.12)
            page.evaluate(f"seek({r})")
            shot(0.6)
        alert = page.evaluate("(p => p.at[p.alert_hand - 1])(data.players.find(p => p.alert_hand))")
        for r in range(2, alert):                       # then a round at a time
            page.evaluate(f"seek({r})")
            shot(0.16)
        page.evaluate(f"selected = 'P3'; seek({alert})")
        shot(3.5)
        page.check("#truth")
        shot(4)
        listing = tmp / "list.txt"
        listing.write_text("".join(f"file '{f}'\nduration {d}\n" for f, d in shots) + f"file '{shots[-1][0]}'\n")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-vf",
                        "scale=1000:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=220[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
                        "-fps_mode", "vfr", a.out], check=True)
    print(f"wrote {a.out}, {Path(a.out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
