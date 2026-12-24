"""Turn results/results.json into results/tables.md and two charts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
LABEL = {
    "counter_1_4": "Counter, 1-4 spread", "counter_1_8": "Counter, 1-8 spread", "counter_1_12": "Counter, 1-12 spread",
    "counter_cover": "Counter with cover bets", "back_counter": "Back-counter (plays good counts only)",
    "counter_other_system": "Counter, other systems (KO, Zen...)", "team_big_player": "Team big player (secondary)",
}
CHECKPOINTS = (50, 100, 200, 400)


def rate(hits, n):
    """'93.1% (92-94)' with a 95% Wilson interval."""
    if not n:
        return "n/a"
    p, z = hits / n, 1.96
    mid, half = (p + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / 4 / n**2) / (1 + z * z / n)
    d = 2 if p < 0.03 else 0
    return f"{p:.{d or 1}%} ({100 * max(mid - half, 0):.{d}f}-{100 * (mid + half):.{d}f})"


def hit(rows, key="alert", by=10**9):
    return sum(r[key] is not None and r[key] <= by for r in rows)


def noticed(rows):
    """Alerted, or put on the watch list with 'review first'."""
    return sum(r["alert"] is not None or r["second"] is not None for r in rows)


def baseline_line(ordinary, share=0.01):
    peaks = np.sort([r["base"] for r in ordinary])
    return peaks[-(int(share * len(peaks)) + 1)]


def median_hands(rows, key="alert"):
    """Median over every player, caught or not; None if fewer than half are caught."""
    v = np.array([r[key] if r[key] else np.inf for r in rows])
    m = np.median(v)
    return None if np.isinf(m) else int(m)


def main():
    parts = json.loads((OUT / "results.json").read_text())["parts"]
    o, md = parts["ordinary"], []
    line = baseline_line(o)
    md += ["## False alarms, ordinary players, sessions of 60 to 400 rounds", "",
           f"- Alert line: {rate(hit(o), len(o))} of {len(o):,} sessions",
           f"- Alerted, or marked 'review first' by the second opinion: {rate(noticed(o), len(o))}",
           f"- Strong evidence line: {rate(hit(o, 'strong'), len(o))}", "",
           "| Ordinary type | Sessions | Alerted | Alerted or 'review first' |", "|---|---|---|---|"]
    kinds = sorted({r["kind"] for r in o})
    for k in kinds:
        rows = [r for r in o if r["kind"] == k]
        md.append(f"| {k.replace('_', ' ')} | {len(rows):,} | {rate(hit(rows), len(rows))} | {rate(noticed(rows), len(rows))} |")
    g = parts["ghost"]
    md.append(f"| stress: copies a counter's bets from another shoe | {len(g):,} | {rate(hit(g), len(g))} | {rate(noticed(g), len(g))} |")

    g = parts["card_memory"]
    md.append(f"| card memory, larger sample | {len(g):,} | {rate(hit(g), len(g))} | {rate(noticed(g), len(g))} |")

    md += ["", "## Caught in a typical session (60 to 400 rounds, perfect camera)", "",
           "| Player | Alerted | Alerted or 'review first' | Strong line (0.1%) | 2009 method at 1% |", "|---|---|---|---|---|"]
    solo = []
    for k in LABEL:
        rows = [r for r in parts["typical"] if r["kind"] == k]
        if k != "team_big_player":
            solo += rows
        md.append(f"| {LABEL[k]} | {rate(hit(rows), len(rows))} | {rate(noticed(rows), len(rows))} | {rate(hit(rows, 'strong'), len(rows))} | "
                  f"{rate(sum(r['base'] > line for r in rows), len(rows))} |")
    md.append(f"| **All solo types, equal weight** | **{rate(hit(solo), len(solo))}** | **{rate(noticed(solo), len(solo))}** | **{rate(hit(solo, 'strong'), len(solo))}** | "
              f"{rate(sum(r['base'] > line for r in solo), len(solo))} |")
    for part, text in (("full_cover", "Stress: every disguise at once, no index plays"),):
        rows = parts[part]
        md.append(f"| {text} | {rate(hit(rows), len(rows))} | {rate(noticed(rows), len(rows))} | {rate(hit(rows, 'strong'), len(rows))} | "
                  f"{rate(sum(r['base'] > line for r in rows), len(rows))} |")

    md += ["", "## Hands needed (500-round sessions)", "",
           "| Player | Median hands to alert | " + " | ".join(f"by {c}" for c in CHECKPOINTS) + " |", "|---|---|" + "---|" * len(CHECKPOINTS)]
    curves = {}
    for k in LABEL:
        rows = [r for r in parts["long"] if r["kind"] == k]
        if not rows:
            continue
        m = median_hands(rows)
        md.append(f"| {LABEL[k]} | {m or 'more than half missed'} | " + " | ".join(f"{hit(rows, by=c) / len(rows):.0%}" for c in CHECKPOINTS) + " |")
        curves[k] = [hit(rows, by=c) / len(rows) for c in range(0, 401, 5)]
    md += ["", "Hands are hands the player bet on. Back-counters play few, so their table time is longer."]

    md += ["", "## Reading errors", "", "Catch rate of solo counters / false alarm rate, thresholds unchanged.", "",
           "| Cards wrong or missed | Bets right | 5% of bets wrong | 10% of bets wrong |", "|---|---|---|---|"]
    grid = {("0.0", "0.0"): (solo, o)}
    for name, rows in parts.items():
        if name.startswith("errors|") and "worst" not in name:
            _, c, b = name.split("|")
            grid[(c, b)] = ([r for r in rows if "counter" in r["kind"]], [r for r in rows if "counter" not in r["kind"]])
    cards, bets = sorted({c for c, _ in grid}, key=float), sorted({b for _, b in grid}, key=float)
    for c in cards:
        cells = [f"{hit(s) / len(s):.0%} / {hit(f) / len(f):.1%}" for s, f in (grid[(c, b)] for b in bets)]
        md.append(f"| {float(c):.0%} | " + " | ".join(cells) + " |")
    w = parts["errors|worst"]
    s, f = [r for r in w if "counter" in r["kind"]], [r for r in w if "counter" not in r["kind"]]
    md += ["", f"Worst case (5% missed, court cards twice as often, plus 5% misread, 10% of bets wrong): "
           f"{rate(hit(s), len(s))} caught, {rate(hit(f), len(f))} false alarms."]

    md += ["", "## Faults that make the count drift", "", "| Fault | Solo counters caught | False alarms |", "|---|---|---|"]
    for name, rows in parts.items():
        if name.startswith("faults|"):
            s, f = [r for r in rows if "counter" in r["kind"]], [r for r in rows if "counter" not in r["kind"]]
            md.append(f"| {name.split('|')[1]} | {rate(hit(s), len(s))} | {rate(hit(f), len(f))} |")

    md += ["", "## By rules (all solo types)", "", "| Rules | Caught |", "|---|---|"]
    for name, rows in parts.items():
        if name.startswith("rules|"):
            md.append(f"| {name.split('|')[1]} | {rate(hit(rows), len(rows))} |")

    md += ["", "## How many alerts would be right", "", "| Counters among players | Alert line | Strong line |", "|---|---|---|"]
    for n in (50, 200, 1000):
        cells = []
        for key in ("alert", "strong"):
            t, fa = hit(solo, key) / len(solo), hit(o, key) / len(o)
            cells.append(f"{t / (t + fa * (n - 1)):.0%}")
        md.append(f"| 1 in {n} (illustrative) | {cells[0]} | {cells[1]} |")
    (OUT / "tables.md").write_text("\n".join(md) + "\n")
    charts(curves, grid, cards, bets)
    print("\n".join(md))


def charts(curves, grid, cards, bets):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8984", "axes.grid": True, "grid.color": "#e6e5e0", "text.color": "#1f1e1b"})
    colours = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    for (k, v), c in zip(curves.items(), colours):
        ax.plot(range(0, 401, 5), np.array(v) * 100, color=c, lw=2, label=LABEL[k])
    ax.set(xlabel="Hands played", ylabel="Counters caught (%)", ylim=(0, 100), xlim=(0, 400))
    ax.set_title("Most counters are caught within 100 hands", loc="left", weight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.savefig(OUT / "hands_to_catch.png", dpi=150)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for b, c, mark in zip(bets, ("#86b6ef", "#2a78d6", "#104281"), "osD"):
        y = [100 * hit(grid[(x, b)][0]) / len(grid[(x, b)][0]) for x in cards]
        ax.plot([100 * float(x) for x in cards], y, color=c, lw=2, marker=mark, label=f"{float(b):.0%} of bets misread")
    ax.set(xlabel="Cards missed or misread (%)", ylabel="Solo counters caught (%)", ylim=(0, 100))
    ax.set_title("What camera errors cost", loc="left", weight="bold")
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(OUT / "reading_errors.png", dpi=150)


if __name__ == "__main__":
    main()
