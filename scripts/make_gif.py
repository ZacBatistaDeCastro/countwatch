"""Film the front page of docs/ for the README: python scripts/make_gif.py (needs playwright and ffmpeg)."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CROP = {"x": 0, "y": 52, "width": 1400, "height": 690}      # the film, the count, the players and the reasons


def main():
    from playwright.sync_api import sync_playwright
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--page", default=str(ROOT / "docs" / "index.html"), help="a page made by `countwatch footage`")
    ap.add_argument("--out", default=str(ROOT / "docs" / "demo.gif"))
    ap.add_argument("--browser", help="path to Chromium, if Playwright did not install one")
    ap.add_argument("--watch", type=float, default=11, help="seconds of film shown at the start and before the alert")
    a = ap.parse_args()
    source = Path(a.page)
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        tmp = Path(tmp)
        film = source.with_suffix(".mp4")
        # Chromium without its licensed codecs can't play the page's own film.
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(film), "-r", "8", "-c:v", "libvpx", "-deadline", "realtime", "-cpu-used", "8",
                        "-b:v", "4M", "-g", "8", str(tmp / "film.webm")], check=True)
        text = source.read_text(encoding="utf-8")
        assert f'"src":"{film.name}"' in text, "the page's film is not beside it"
        (tmp / "page.html").write_text(text.replace(f'"src":"{film.name}"', '"src":"film.webm"'), encoding="utf-8")
        page = p.chromium.launch(executable_path=a.browser).new_page(viewport={"width": 1400, "height": 1000}, reduced_motion="reduce")
        page.goto((tmp / "page.html").as_uri())
        page.wait_for_function("video.readyState >= 2")
        shots = []

        def shot(t, seconds):
            page.evaluate("""t => new Promise(done => { video.onseeked = () => requestAnimationFrame(() => { followFilm(); done(); });
                                                        video.currentTime = t; })""", t)
            path = tmp / f"{len(shots):04}.png"
            page.screenshot(path=path, clip=CROP)
            shots.append((path, seconds))

        first = page.evaluate("data.film.steps[0].find(t => t != null)")
        ends = page.evaluate("data.film.ends")
        who = page.evaluate("data.players.filter(p => p.full_hand).map(p => [p.at[p.full_hand - 1], p.player]).sort((a, b) => a[0] - b[0])[0]")
        page.evaluate("selected = data.players.find(p => !p.full_hand)?.player || selected")
        for k in range(int(a.watch * 2)):                   # the start of the film, twice as fast as it was dealt
            shot(first + k / 2, .25)
        alert, player = who or (len(ends) - 1, None)
        for r in range(1, alert):                           # then one look at each round, as the cards lie
            shot(ends[r] - 2.5, .45)
        if player:
            page.evaluate("who => { selected = who; draw(); }", player)
        for k in range(int(a.watch), 0, -1):
            shot(ends[alert] - k / 2, .25)
        shot(ends[alert] + .3, 4)
        listing = tmp / "list.txt"
        listing.write_text("".join(f"file '{f}'\nduration {d}\n" for f, d in shots) + f"file '{shots[-1][0]}'\n")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-vf",
                        "scale=1000:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=200[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
                        "-fps_mode", "vfr", a.out], check=True)
    print(f"wrote {a.out}, {Path(a.out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
