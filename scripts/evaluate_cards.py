#!/usr/bin/env python3
"""Compare the cards a reader reported with a written log of the true cards.

    python scripts/evaluate_cards.py true.csv detected.csv [--decks 2] [--json]

Both files are CSV with the columns shoe, order, rank (others are ignored). A
"shoe" is everything between two shuffles. Ranks are A 2-9 10/T J Q K. In the
detected file a rank of "?" means a card was seen but not read. The detected
file may also be a countwatch .jsonl event file.

The two sequences of each shoe are lined up by edit distance first. Without
that, one missed card would shift every later card and look like hundreds of
misreads. Where two line-ups need the same number of corrections, the one with
more exact matches is used. So two cards logged in swapped order show up as one
miss and one extra card, not as two misreads.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from countwatch.count import HI_LO, RANKS, rank_index  # noqa: E402
from countwatch.events import read_jsonl  # noqa: E402

UNREAD = "?"


def tag(rank: str) -> int:
    return 0 if rank == UNREAD else HI_LO[rank_index(rank)]


def load_csv(path, allow_unread: bool = False) -> dict[str, list[str]]:
    """Ranks in dealing order for each shoe."""
    rows: dict[str, dict[int, str]] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        names = {(n or "").strip().lower(): n for n in reader.fieldnames or ()}
        missing = [c for c in ("shoe", "order", "rank") if c not in names]
        if missing:
            raise ValueError(f"{path}: missing column {', '.join(missing)}")
        for row in reader:
            shoe, order, rank = ((row[names[c]] or "").strip() for c in ("shoe", "order", "rank"))
            if not (shoe or order or rank):
                continue
            where = f"{path}, line {reader.line_num}"
            if allow_unread and rank in ("", UNREAD):
                rank = UNREAD
            else:
                try:
                    rank = RANKS[rank_index(rank)]
                except ValueError as err:
                    raise ValueError(f"{where}: {err}") from None
            try:
                n = int(order)
            except ValueError:
                raise ValueError(f"{where}: order must be a whole number, not {order!r}") from None
            cards = rows.setdefault(shoe, {})
            if n in cards:
                raise ValueError(f"{where}: shoe {shoe} has two cards with order {n}")
            cards[n] = rank
    return {s: [cards[n] for n in sorted(cards)] for s, cards in rows.items()}


def load_events(path) -> dict[str, list[str]]:
    """Cards from an event file. Shoes are numbered from 1."""
    shoes: list[list[str]] = [[]]
    for e in read_jsonl(path):
        if e["type"] in ("shuffle", "mid_shoe_start") and shoes[-1]:
            shoes.append([])
        elif e["type"] == "card":
            rank = e.get("rank") or (max(e["probs"], key=e["probs"].get) if e.get("probs") else None)
            if rank is not None:
                shoes[-1].append(RANKS[rank_index(rank)])
            elif e["to"] != "burn":
                shoes[-1].append(UNREAD)
    return {str(i): cards for i, cards in enumerate(shoes, 1) if cards}


def align(true: list[str], seen: list[str]) -> list[tuple[str | None, str | None]]:
    """Pairs (true, detected). None on the right is a miss, on the left an extra."""
    n, m = len(true), len(seen)
    # cost = (corrections, -exact matches), compared in that order
    cost = [[(0, 0)] * (m + 1) for _ in range(n + 1)]
    step = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(m + 1):
            options = []
            if i and j:
                c, k = cost[i - 1][j - 1]
                same = true[i - 1] == seen[j - 1]
                options.append((c + (not same), k - same, "pair"))
            if i:
                c, k = cost[i - 1][j]
                options.append((c + 1, k, "miss"))
            if j:
                c, k = cost[i][j - 1]
                options.append((c + 1, k, "extra"))
            if options:
                best = min(options, key=lambda o: o[:2])
                cost[i][j], step[i][j] = best[:2], best[2]
    out, i, j = [], n, m
    while i or j:
        s = step[i][j]
        i -= s != "extra"
        j -= s != "miss"
        out.append((true[i] if s != "extra" else None, seen[j] if s != "miss" else None))
    return out[::-1]


def upper_bound(errors: int, n: int, confidence: float = 0.95) -> float:
    """One-sided exact binomial (Clopper-Pearson) upper limit on an error rate.

    The largest rate p at which seeing `errors` or fewer in n still has
    probability 1 - confidence. With no errors in 300 cards it is 0.99%.
    """
    if not 0 <= errors <= n:
        raise ValueError("errors must be between 0 and n")
    if errors == n:
        return 1.0
    logs = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) for k in range(errors + 1)]

    def at_most(p):
        return math.fsum(math.exp(c + k * math.log(p) + (n - k) * math.log1p(-p)) for k, c in enumerate(logs))

    lo, hi = errors / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if mid in (lo, hi):
            break
        lo, hi = (mid, hi) if at_most(mid) > 1 - confidence else (lo, mid)
    return hi


def evaluate(true: dict[str, list[str]], seen: dict[str, list[str]]) -> dict:
    shoes = []
    ranks = {r: {"dealt": 0, "missed": 0, "unread": 0, "misread": 0, "read_as": Counter()} for r in RANKS}
    for shoe in [*true, *(s for s in seen if s not in true)]:
        pairs = align(true.get(shoe, []), seen.get(shoe, []))
        r = dict(shoe=shoe, cards=0, correct=0, missed=0, unread=0, misread=0, misread_changed_count=0,
                 extra=0, max_count_error=0, final_count_error=0, cards_with_wrong_count=0)
        error = 0
        for want, got in pairs:
            error += (tag(got) if got else 0) - (tag(want) if want else 0)
            if abs(error) > abs(r["max_count_error"]):
                r["max_count_error"] = error
            if want is None:
                r["extra"] += 1
                continue
            r["cards"] += 1
            r["cards_with_wrong_count"] += error != 0
            row = ranks[want]
            row["dealt"] += 1
            if got is None:
                r["missed"] += 1
                row["missed"] += 1
            elif got == UNREAD:
                r["unread"] += 1
                row["unread"] += 1
            elif got != want:
                r["misread"] += 1
                r["misread_changed_count"] += tag(got) != tag(want)
                row["misread"] += 1
                row["read_as"][got] += 1
            else:
                r["correct"] += 1
        r["final_count_error"] = error
        shoes.append(r)

    totals = {k: sum(s[k] for s in shoes) for k in
              ("cards", "correct", "missed", "unread", "misread", "misread_changed_count", "extra",
               "cards_with_wrong_count")}
    n = totals["cards"]
    counts = {k: totals[k] for k in ("missed", "unread", "misread", "misread_changed_count")}
    counts["any_error"] = n - totals["correct"]
    rates = {k: {"errors": e, "rate": e / n if n else None, "upper_95": upper_bound(e, n)}
             for k, e in counts.items()}
    return {"totals": totals, "rates": rates, "shoes": shoes,
            "ranks": {r: {**v, "read_as": dict(v["read_as"])} for r, v in ranks.items()},
            "bound": "one-sided 95% exact binomial (Clopper-Pearson) upper limit, per true card"}


def log_problems(true: dict[str, list[str]], decks: int) -> list[str]:
    """Ranks that appear in the true log more often than the decks hold."""
    return [f"shoe {s}: the true log has {n} cards of rank {r}, but {decks} deck(s) hold only {4 * decks}"
            for s, cards in true.items() for r, n in Counter(cards).items() if n > 4 * decks]


def report(res: dict) -> str:
    t = res["totals"]
    out = [f"{t['cards']} true cards in {len(res['shoes'])} shoe(s), {t['correct']} read correctly", "",
           f"{'per true card':<30}{'errors':>7}{'rate':>9}{'could be up to':>16}"]
    for key, label in (("missed", "missed"), ("unread", "seen but not read"), ("misread", "misread"),
                       ("misread_changed_count", "  misread and count changed"),
                       ("any_error", "any of the above")):
        r = res["rates"][key]
        rate = "-" if r["rate"] is None else f"{r['rate']:.2%}"
        out.append(f"{label:<30}{r['errors']:>7}{rate:>9}{r['upper_95']:>16.2%}")
    out += [f"{'extra cards (never dealt)':<30}{t['extra']:>7}", "",
            "'Could be up to' is a one-sided 95% exact (Clopper-Pearson) upper limit. It assumes errors are",
            "independent, so the real limit is worse if one bad angle or one bad card causes several.", "",
            "Running count error (reported minus true)",
            f"{'shoe':<8}{'cards':>6}{'missed':>8}{'unread':>8}{'misread':>9}{'extra':>7}{'worst':>7}{'final':>7}"
            f"{'cards with wrong count':>24}"]
    out += [f"{s['shoe']:<8}{s['cards']:>6}{s['missed']:>8}{s['unread']:>8}{s['misread']:>9}{s['extra']:>7}"
            f"{s['max_count_error']:>+7}{s['final_count_error']:>+7}{s['cards_with_wrong_count']:>24}"
            for s in res["shoes"]]
    out += ["", f"{'rank':<6}{'dealt':>6}{'missed':>8}{'miss rate':>11}{'unread':>8}{'misread':>9}  read as"]
    for r, v in res["ranks"].items():
        rate = f"{v['missed'] / v['dealt']:.1%}" if v["dealt"] else "-"
        as_ = ", ".join(f"{k} x{n}" for k, n in sorted(v["read_as"].items(), key=lambda x: -x[1]))
        out.append(f"{r:<6}{v['dealt']:>6}{v['missed']:>8}{rate:>11}{v['unread']:>8}{v['misread']:>9}  {as_}".rstrip())
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Compare detected cards with a log of the true cards.")
    ap.add_argument("true", help="CSV of the true cards: shoe, order, rank")
    ap.add_argument("detected", help="CSV of the detected cards, or a .jsonl event file")
    ap.add_argument("--decks", type=int, help="check that the true log is possible with this many decks")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        true = load_csv(a.true)
        if not true:
            raise ValueError(f"{a.true}: no cards")
        jsonl = a.detected.lower().endswith(".jsonl")
        seen = load_events(a.detected) if jsonl else load_csv(a.detected, allow_unread=True)
    except (OSError, ValueError) as err:
        sys.exit(f"error: {err}")
    for s in sorted(set(true) ^ set(seen)):
        print(f"warning: shoe {s} is only in the {'true log' if s in true else 'detected file'}", file=sys.stderr)
    for p in log_problems(true, a.decks) if a.decks else ():
        print(f"warning: {p}", file=sys.stderr)
    res = evaluate(true, seen)
    print(json.dumps(res, indent=2) if a.json else report(res))


if __name__ == "__main__":
    main()
