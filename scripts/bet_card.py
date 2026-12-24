#!/usr/bin/env python3
"""Print the instruction cards for a blind home test, and draw who plays what.

    python scripts/bet_card.py --spread 8 --unit 5            writes docs/bet_card.html
    python scripts/bet_card.py --draw 25 --players Ann,Ben    draws the secret roles

The HTML has two pages: one for the friend who follows the count, one for the
friend who plays an ordinary style. The bets come from the same table as the
simulated counters (players.NAMED_RAMPS).

--draw writes a sealed file with every role, and one slip per friend with only
their own. Nothing secret is printed on screen. Roles stay fixed within a
recording, because the detector builds evidence about a person over many hands.
"""

from __future__ import annotations

import argparse
import csv
import html
import math
import random
import re
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from countwatch.count import HI_LO, RANKS  # noqa: E402
from countwatch.players import NAMED_RAMPS  # noqa: E402
from countwatch.strategy import INDEX_PLAYS, INSURANCE_INDEX  # noqa: E402

CHIPS = "white=1,red=5,green=25,black=100"
SEALED_DIR = ROOT / "footage" / "sealed"          # footage/ is in .gitignore

# The ordinary styles. Each has a rule for the card and the same rule as code,
# so the home test can be simulated: (last result, last bet, rng) -> units.
STYLES = {
    "flat": ("Same bet", "Bet 2 units on every hand, whatever happens.",
             lambda last, bet, rng: 2),
    "whim": ("Whim", "Bet anything from 1 to 8 units, as the mood takes you. Change it when you feel like it. "
             "Do not use the cards on the table as a reason.",
             lambda last, bet, rng: bet if bet and rng.random() < 0.5 else rng.choice((1, 2, 3, 4, 6, 8))),
    "raise_after_losses": ("Raise after losses", "Start at 1 unit. After a loss, double your bet, up to 8 units. "
                           "After a win, go back to 1. After a tie, keep the same bet.",
                           lambda last, bet, rng: 1 if not bet or last > 0 else min(bet * 2, 8) if last < 0 else bet),
    "raise_after_wins": ("Raise after wins", "Start at 1 unit. After a win, double your bet, up to 8 units. "
                         "After a loss, go back to 1. After a tie, keep the same bet.",
                         lambda last, bet, rng: 1 if not bet or last < 0 else min(bet * 2, 8) if last > 0 else bet),
}

# (total, upcard) in the order printed. Numbers come from strategy.INDEX_PLAYS.
KEY_PLAYS = ((16, 10), (15, 10), (10, 10), (12, 3), (12, 2))
VERBS = {"S": "stand", "H": "hit", "D": "double"}


def bet_levels(spread: int) -> list[tuple[int, int]]:
    """[(lowest true count, units)], one line per change of bet."""
    ramp = NAMED_RAMPS[spread]
    return [(tc, u) for tc, u in enumerate(ramp) if tc == 0 or u != ramp[tc - 1]]


def decks_left_rows(decks: int) -> list[float]:
    if decks <= 2:
        return [d / 2 for d in range(2 * decks, 0, -1)]
    return [float(d) for d in range(decks, 0, -1)]


def running_needed(true_count: int, decks_left: float) -> int:
    """Smallest running count that gives at least this true count."""
    return math.ceil(true_count * decks_left)


def parse_chips(text: str) -> list[tuple[str, int]]:
    try:
        chips = [(name.strip(), int(v)) for name, v in (c.split("=") for c in text.split(","))]
    except ValueError:
        raise ValueError(f"chips must look like {CHIPS}") from None
    if any(v < 1 for _, v in chips):
        raise ValueError("chip values must be positive")
    return sorted(chips, key=lambda c: -c[1])


def stack(amount: int, chips: list[tuple[str, int]]) -> str:
    out = []
    for name, value in chips:
        n, amount = divmod(amount, value)
        if n:
            out.append(f"{n} {name}")
    if amount:
        raise ValueError("this unit cannot be made up from these chips")
    return " + ".join(out)


def half(x: float) -> str:
    whole, part = int(x), x % 1
    return (str(whole) if whole or not part else "") + ("½" if part else "")


CSS = """
@page { margin: 12mm }
* { box-sizing: border-box }
body { margin: 0; background: #fff; color: #000; font: 10pt/1.28 Arial, Helvetica, sans-serif }
.page { width: 100%; max-width: 186mm; margin: 0 auto; padding: 0 }
.page + .page { break-before: page }
h1 { font-size: 19pt; line-height: 1.15; margin: 0 0 1mm }
h2 { font-size: 11.5pt; margin: 3mm 0 1mm; border-bottom: .6mm solid #000 }
p, ul, ol { margin: 1mm 0 } ul, ol { padding-left: 5.5mm }
table { border-collapse: collapse; width: 100%; margin: 1.5mm 0 }
th, td { border: .3mm solid #000; padding: .45mm 2mm; text-align: center }
.two { columns: 2; column-gap: 8mm }
.big td { font-size: 13pt; font-weight: bold }
@media screen { .page { padding: 10mm 4mm } .page + .page { border-top: 1px dashed #000 } }
"""

SHARED_PLAY = """<h2>Playing your hands (the same for both friends)</h2>
<ul>
<li>Hard 17 or more: stand. Hard 13 to 16: stand against 2 to 6, hit against 7 or higher.
Hard 12: stand against 4 to 6, otherwise hit. Below 12: hit, unless you double.</li>
<li>Double 11 always, 10 against 2 to 9, 9 against 2 to 6.</li>
<li>Ace counted as 11: hit 17 or less, stand on 19 or more. Stand on 18 against 2 to 8, hit it against 9, 10 or ace.</li>
<li>Split aces and 8s always. Never split 10s, 5s or 4s. Split 2s, 3s, 6s and 7s against 2 to 7.
Split 9s against 2 to 6, 8 and 9.</li>
<li>No surrender in this test. Play every round and one spot only.</li>
</ul>"""


def table(head: list[str], rows: list[list], cls: str = "") -> str:
    h = "".join(f"<th>{c}</th>" for c in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><tr>{h}</tr>{body}</table>'


def tag_groups() -> list[tuple[str, int]]:
    names = ["10" if r == "T" else r for r in RANKS]
    return [(" ".join(n for n, t in zip(names, HI_LO) if t == want), want) for want in (1, 0, -1)]


def counter_page(decks: int, spread: int, unit: int, chips) -> str:
    levels = bet_levels(spread)
    groups = tag_groups()
    bets = [[f"below {levels[1][0]}" if tc == 0 else f"{tc} or more" if (tc, u) == levels[-1] else
             str(tc) if nxt == tc + 1 else f"{tc} to {nxt - 1}", u, u * unit, stack(u * unit, chips)]
            for (tc, u), nxt in zip(levels, [tc for tc, _ in levels[1:]] + [0])]
    need = [[half(d), "less"] + [f"{running_needed(tc, d):+d}" for tc, _ in levels[1:]] for d in decks_left_rows(decks)]
    plays = "".join(
        f"<li>{total} against a {up}: {VERBS[hi]} at {idx:+d} or above, otherwise {VERBS[lo]}.</li>".replace("+0", "0")
        for (total, up) in KEY_PLAYS for idx, hi, lo in [INDEX_PLAYS[(total, up)]])
    return f"""<section class="page"><h1>Counter card</h1>
<p>{decks} deck{'s' * (decks > 1)}, bets from 1 to {spread} units, 1 unit = {unit}. Keep this hidden. Do not count aloud or move your lips.</p>
<h2>1. Keep the running count</h2>
<p>Start at 0 after every shuffle. Add this for every card you see, including the dealer's and the other player's.</p>
{table([g for g, _ in groups], [[f"{t:+d}" if t else "0" for _, t in groups]], "big")}
<h2>2. Get the true count</h2>
<p>True count = running count ÷ decks <b>not yet dealt</b>. Judge the decks left from the discard pile, to the nearest half deck.
Round down. Example: running count +5 with 1½ decks left is 3.3, so the true count is 3.</p>
<h2>3. Bet before the next deal</h2>
{table(["True count", "Units", "Bet", "Chips"], bets)}
<p>Or skip the division. Find the row for the decks left. Your bet is the last column to the right whose number your running count reaches:</p>
{table(["Decks left", f"Bet {levels[0][1]}"] + [f"Bet {u}" for _, u in levels[1:]], need)}
<p>The bets in this table are in units. Never sit out, even at a bad count. Bet 1 unit instead.</p>
<h2>4. Change these plays with the true count</h2>
<p>Use the count at that moment, with every card you can see.</p>
<ul class="two"><li><b>Insurance: take it at {INSURANCE_INDEX:+d} or above, never below.</b></li>{plays}</ul>
{SHARED_PLAY}</section>"""


def ordinary_page(unit: int, chips, style: str | None = None) -> str:
    if style:
        title, rule, _ = STYLES[style]
        pick = f"<h2>Your style</h2><p><b>{title}.</b> {rule}</p>"
    else:
        rows = [[i, f"<b>{t}</b>", r] for i, (t, r, _) in enumerate(STYLES.values(), 1)]
        pick = ("<h2>Your style</h2><p>If your slip names a style, use that one. Otherwise roll a die in secret "
                f"(on 5 or 6, roll again). Keep the same style for the whole recording.</p>{table(['Die', 'Style', 'What to do'], rows)}")
    units = (1, 2, 3, 4, 6, 8)
    return f"""<section class="page"><h1>Ordinary player card</h1>
<p>1 unit = {unit}. Keep this hidden. Do not tell anyone your style.</p>
{pick}
<h2>Chips for each bet</h2>
{table(["Units", "Bet", "Chips"], [[u, u * unit, stack(u * unit, chips)] for u in units])}
<h2>Rules for you</h2>
<ul><li>Do not count cards. Do not let the cards already dealt change your bet.</li>
<li>Never take insurance.</li>
<li>Look at the table as much as the other player does, so that you do not give the roles away.</li></ul>
{SHARED_PLAY}</section>"""


def document(title: str, *sections: str) -> str:
    return (f'<!DOCTYPE html>\n<html lang="en-GB"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title>'
            f"<style>{CSS}</style></head><body>\n" + "\n".join(sections) + "\n</body></html>\n")


def draw(shuffles: int, block: int, players: list[str], rng: random.Random) -> list[dict]:
    """One line per shuffle and player. Exactly one counter in each recording."""
    out = []
    for start in range(0, shuffles, block):
        counter = rng.choice(players)
        roles = {p: "counter" if p == counter else rng.choice(list(STYLES)) for p in players}
        for s in range(start, min(start + block, shuffles)):
            out += [{"shuffle": s + 1, "recording": start // block + 1, "player": p, "role": roles[p]}
                    for p in players]
    return out


def slip(player: str, rows: list[dict]) -> str:
    mine: dict[int, list[dict]] = {}
    for r in rows:
        if r["player"] == player:
            mine.setdefault(r["recording"], []).append(r)
    lines = [[n, f"{rs[0]['shuffle']} to {rs[-1]['shuffle']}",
              "Counter card" if rs[0]["role"] == "counter" else
              f"Ordinary player card: {STYLES[rs[0]['role']][0]}"] for n, rs in mine.items()]
    return document(f"Slip for {player}", f'<section class="page"><h1>Only {html.escape(player)} may read this</h1>'
                    f"{table(['Recording', 'Shuffles', 'Play'], lines)}"
                    "<p>Do not show or tell anyone until every recording has been scored.</p></section>")


def write_draw(rows: list[dict], players: list[str], out: Path, force: bool = False) -> list[Path]:
    slips = {p: out / f"slip_{re.sub(r'[^A-Za-z0-9_-]', '_', p)}.html" for p in players}
    if len({str(s).lower() for s in slips.values()}) < len(players):
        raise ValueError("player names must be different")
    sealed = out / "SEALED_do_not_open.csv"
    if sealed.exists() and not force:
        raise ValueError(f"{sealed} already exists; use --force to replace it")
    out.mkdir(parents=True, exist_ok=True)
    with open(sealed, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["shuffle", "recording", "player", "role"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for p, path in slips.items():
        path.write_text(slip(p, rows), encoding="utf-8")
    return [sealed, *slips.values()]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Bet cards and secret roles for a blind home test.")
    ap.add_argument("--decks", type=int, default=2, choices=range(1, 9))
    ap.add_argument("--spread", type=int, default=8, choices=sorted(NAMED_RAMPS))
    ap.add_argument("--unit", type=int, default=5, help="value of one betting unit")
    ap.add_argument("--chips", default=CHIPS, help=f"your chip colours and values (default {CHIPS})")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "bet_card.html")
    ap.add_argument("--draw", type=int, metavar="N", help="draw secret roles for N shuffles instead")
    ap.add_argument("--block", type=int, default=5, help="shuffles per recording; roles are fixed within one")
    ap.add_argument("--players", default="A,B", help="names for --draw, comma separated")
    ap.add_argument("--seed", type=int, help="with --draw: makes the draw repeatable, so whoever knows the seed can "
                    "work out the roles; leave it out for a real test. Without --draw: picks the ordinary style")
    ap.add_argument("--sealed-dir", type=Path, default=SEALED_DIR)
    ap.add_argument("--force", action="store_true", help="replace an existing draw")
    a = ap.parse_args(argv)
    try:
        if a.draw is not None:
            players = [p.strip() for p in a.players.split(",") if p.strip()]
            if a.draw < 1 or a.block < 1 or len(players) < 2:
                raise ValueError("a draw needs at least 1 shuffle, a block of at least 1 and 2 players")
            rng = random.Random(secrets.randbits(128) if a.seed is None else a.seed)
            paths = write_draw(draw(a.draw, a.block, players, rng), players, a.sealed_dir, a.force)
            print(f"{math.ceil(a.draw / a.block)} recording(s) drawn. Nobody opens {paths[0]} until the end.")
            for p, path in zip(players, paths[1:]):
                print(f"only {p} opens {path}")
            return
        if a.unit < 1:
            raise ValueError("unit must be at least 1")
        chips = parse_chips(a.chips)
        style = None if a.seed is None else random.Random(a.seed).choice(list(STYLES))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(document("Bet cards for the home test", counter_page(a.decks, a.spread, a.unit, chips),
                                  ordinary_page(a.unit, chips, style)), encoding="utf-8")
        print(f"wrote {a.out}")
    except (OSError, ValueError) as err:
        sys.exit(f"error: {err}")


if __name__ == "__main__":
    main()
