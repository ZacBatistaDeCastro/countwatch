"""Attacks the detector with players from the second simulator.

    pip install -r redteam/requirements.txt
    python redteam/attack.py                      # a quick look, about a minute
    python redteam/attack.py --sessions 200       # steadier numbers
    python redteam/attack.py --sessions 200 --out results/attack.json     # for the pages

disguises.json holds disguises drawn at random that still make money.

Every counter should be flagged and no ordinary player should be. Disguised counters are
the ones that get away; see docs/RED_TEAM.md for the full results.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from simulator import (
    BIGPLAYER,
    CARDMEM,
    CHASER,
    COUNTER,
    DALEMBERT,
    DEALERBUST,
    DEPTH,
    DRIFT,
    HOTHAND,
    LOWCARDS,  # noqa: E402
    MARTINGALE,
    NEWSHOE,
    OSCAR,
    P1326,
    PAROLI,
    RANDOM,
    SHOEPRESS,
    player,
    rules,
    run,
)

from countwatch.detector import Detector  # noqa: E402
from countwatch.tracker import run as track  # noqa: E402

RANK = " A23456789TJQK"
ACTION = {0: "hit", 1: "stand", 2: "double", 4: "split", 5: "surrender"}

H = dict(bet=COUNTER, dev=1, ins_mode=2, tc_lo=0.999, tc_hi=4, round_tc=1)
COUNTERS = {
    "hilo_1-4": dict(H, spread=4),
    "hilo_1-8": dict(H, spread=8),
    "hilo_1-12": dict(H, spread=12, tc_hi=5),
    "spread_1-2": dict(H, spread=2),
    "spread_1-3": dict(H, spread=3),
    "no_deviations_1-8": dict(H, spread=8, dev=0, ins_mode=0),
    "cover_only_raise_after_win_1-8": dict(H, spread=8, cov_win=1),
    "cover_parlay_max2x_win_1-8": dict(H, spread=8, cov_win=1, cov_jump=2),
    "cover_big_off_top_1-8": dict(H, spread=8, off_top=4),
    "cover_25pct_random_1-8": dict(H, spread=8, noise_p=0.25),
    "cover_50pct_random_1-8": dict(H, spread=8, noise_p=0.5),
    "full_cover_1-4": dict(H, spread=4, cov_win=1, cov_jump=2, off_top=2, noise_p=0.2, dev=0, ins_mode=0),
    "late_ramp_tc3_1-8": dict(H, spread=8, tc_lo=2, tc_hi=4),
    "sloppy_count_1-8": dict(H, spread=8, count_err=1.0, follow=0.7, err=0.02),
    "KO_1-8": dict(H, spread=8, sys=1, round_tc=0),
    "HiOptI_1-8": dict(H, spread=8, sys=2),
    "OmegaII_1-8": dict(H, spread=8, sys=3),
    "Halves_1-8": dict(H, spread=8, sys=4),
    "AceFive_1-8": dict(H, spread=8, sys=5, dev=0, ins_mode=0),
    "wong_out_tc-1_1-8": dict(H, spread=8, leave=-1, leave_shoe=1),
    "wong_out_1-4": dict(H, spread=4, leave=-1, leave_shoe=1),
    "wong_in_flat": dict(H, spread=1, enter=2, leave=0.5),
    "wong_in_1-3": dict(H, spread=3, enter=1, leave=0),
    "big_player_flat8": dict(H, bet=BIGPLAYER, spread=8, enter=3, leave=1),
    "flat_with_deviations": dict(H, spread=1),
    "two_hands_not_bigger": dict(H, spread=1, two_spot=2),
    "two_hands_1-4": dict(H, spread=4, two_spot=2),
}
I = dict(ins_mode=1, ins_p=0.2, err=0.08)
INNOCENT = {
    "flat": dict(I),
    "random_1-4": dict(I, bet=RANDOM, spread=4),
    "random_1-12": dict(I, bet=RANDOM, spread=12),
    "random_sticky_1-8": dict(I, bet=RANDOM, spread=8, p1=0.15),
    "martingale_16": dict(I, bet=MARTINGALE, spread=16),
    "paroli_8": dict(I, bet=PAROLI, spread=8),
    "1-3-2-6": dict(I, bet=P1326, spread=6),
    "oscar": dict(I, bet=OSCAR, spread=20),
    "dalembert_8": dict(I, bet=DALEMBERT, spread=8),
    "chaser": dict(I, bet=CHASER, spread=8, p1=20),
    "drift_up": dict(I, bet=DRIFT, spread=5, p1=100),
    "deeper_bigger": dict(I, bet=DEPTH, spread=5),
    "low_cards_hunch": dict(I, bet=LOWCARDS, spread=6, p1=6),
    "after_dealer_bust": dict(I, bet=DEALERBUST, spread=4),
    "press_winning_shoe": dict(I, bet=NEWSHOE, spread=8, p1=5),
    "big_start_of_shoe": dict(I, bet=SHOEPRESS, spread=4),
    "hot_hand": dict(I, bet=HOTHAND, spread=8, p1=0.7),
    "perfect_basic_random": dict(bet=RANDOM, spread=6),
    "perfect_basic_flat": dict(),
    "insures_big_bets": dict(I, bet=RANDOM, spread=6, ins_mode=4, ins_p=0.05),
    "insures_good_hands": dict(I, bet=RANDOM, spread=6, ins_mode=3, ins_p=0.9),
    "always_insures_hot": dict(I, bet=HOTHAND, spread=8, p1=0.7, ins_p=1),
    "stands_16v10_half": dict(I, bet=RANDOM, spread=4, play_style=3),
    "never_bust": dict(I, bet=HOTHAND, spread=6, p1=0.7, play_style=1),
    "in_and_out": dict(I, bet=RANDOM, spread=4, sit_p=0.08, back_p=0.15),
    "in_and_out_flat": dict(I, sit_p=0.08, back_p=0.15),
    "stop_loss_hot": dict(I, bet=HOTHAND, spread=8, p1=0.7, stop_loss=15, stop_win=20),
}

E = dict(bet=COUNTER, dev=1, ins_mode=2, round_tc=1)
COUNTERS.update(
    {
        "evade_offtop_late_lag": dict(E, spread=8, tc_lo=3, tc_hi=4, off_top=6.8, follow=0.5, two_spot=4, sys=4),
        "evade_big_spread": dict(E, spread=24, tc_lo=3, tc_hi=3.5, off_top=7.3, follow=0.35, two_spot=4, sys=1),
        "enters_tc3_leaves_shoe": dict(E, spread=8, tc_lo=3, tc_hi=4, enter=3, leave=2, leave_shoe=1),
        "full_cover_1-8": dict(E, spread=8, cov_win=1, cov_jump=2, off_top=2, noise_p=0.2, dev=0, ins_mode=0),
    }
)
INNOCENT.update(
    {
        "hunch_1_round": dict(I, bet=LOWCARDS, spread=3, p1=8),
        "hunch_3_rounds": dict(I, bet=CARDMEM, spread=4, p1=8, p2=0.6, p3=1),
        "hunch_sticky": dict(I, bet=CARDMEM, spread=4, p1=8, p2=0.6, p3=0.3),
    }
)
RANDOM_BETTORS = ("perfect_basic_random", "in_and_out", "random_1-4", "stands_16v10_half")     # flagged most by some versions
COMPANY = ["flat", "random_1-4", "hot_hand", "flat", "random_sticky_1-8"]


def table(kind, seed, rounds, others=2):
    """The player under test in a random seat, with ordinary company. Returns (log, seat)."""
    g = np.random.default_rng(seed ^ 0x5EED)
    players = [player(**INNOCENT[COMPANY[g.integers(len(COMPANY))]]) for _ in range(others)]
    seat = int(g.integers(others + 1))
    players.insert(seat, player(**kind))
    return run(seed, players, rules(), rounds), seat


def to_events(o, rl, net=False):
    """bjsim log -> countwatch events. Player p sits on spots 2p+1 and 2p+2 (second only when playing two)."""
    (sh, _, _, _), (B, N, ins, _, sp), (cr, crd, own, hole), (d, _), _ = o
    n, ns = B.shape
    ev = [
        dict(
            type="table_open",
            table="RT",
            rules=dict(
                decks=int(rl[0]),
                penetration=float(rl[1]),
                dealer_hits_soft_17=bool(rl[2]),
                blackjack_pays=float(rl[6]),
                double_after_split=bool(rl[3]),
                resplit_aces=bool(rl[5]),
                late_surrender=bool(rl[4]),
                min_bet=int(rl[7]),
                max_bet=int(rl[8]),
            ),
        )
    ]
    cs = np.searchsorted(crd, np.arange(n + 1))
    ds = np.searchsorted(d[:, 0], np.arange(n + 1))
    last = None
    here = set()
    P = lambda p: f"P{p+1}"
    for r in range(n):
        if sh[r] != last:
            ev.append(dict(type="shuffle"))
            last = sh[r]
        for p in range(ns):
            if B[r, p] > 0:
                if p not in here:
                    ev.append(dict(type="player_joined", player=P(p), spot=2 * p + 1))
                    here.add(p)
                for h in range(sp[r, p]):
                    ev.append(dict(type="bet", player=P(p), spot=2 * p + 1 + h, amount=float(B[r, p])))
        if not (B[r] > 0).any():
            pass
        ev.append(dict(type="deal_start", round=r))
        c = cs[r]

        def card(to, hand=None):
            nonlocal c
            e = dict(type="card", rank=RANK[cr[c]], to=to)
            if hand is not None:
                e["hand"] = hand
            c += 1
            ev.append(e)

        for pas in range(2):
            for p in range(ns):
                if B[r, p] > 0:
                    for h in range(sp[r, p]):
                        card(2 * p + 1 + h, 0)
            if pas == 0:
                card("dealer")
        for p in range(ns):
            if ins[r, p] == 2:
                for h in range(sp[r, p]):
                    ev.append(dict(type="insurance", player=P(p), spot=2 * p + 1 + h))
        mp = {}
        for i in range(ds[r], ds[r + 1]):
            p, h, a = d[i, 1], d[i, 2], d[i, 8]
            if p not in mp:
                mp[p] = [(k, 0) for k in range(sp[r, p])]
            s, hh = mp[p][h]
            spot = int(2 * p + 1 + s)
            ev.append(dict(type="action", player=P(p), spot=spot, hand=int(hh), action=ACTION[int(a)]))
            if a in (0, 2):
                card(spot, int(hh))
            elif a == 4:
                g = max(x[1] for x in mp[p] if x[0] == s) + 1
                mp[p].append((s, g))
                card(spot, int(hh))
                card(spot, int(g))
        while c < cs[r + 1]:
            card("dealer")
        e = dict(type="round_end")
        if net:
            e["net"] = {P(p): float(N[r, p]) for p in range(ns) if B[r, p] > 0}
        ev.append(e)
    return ev


_detector = None


def disguises() -> dict[str, dict]:
    found = json.loads(Path(__file__).with_name("disguises.json").read_text())["disguises"]
    keep = lambda d: {k: v for k, v in d.items() if k not in ("earns", "of_open_counter")}
    return {f"disguise {i + 1}": dict(E, leave_shoe=1, **keep(d)) for i, d in enumerate(found)}


def flagged(job) -> tuple[str, list[bool], list[bool]]:
    """Alerted, and alerted or marked 'review first', by half the session and by its end."""
    global _detector
    _detector = _detector or Detector.load()
    name, kind, seed, rounds = job
    log, seat = table(kind, seed, rounds)
    tracker = track(to_events(log, rules()))
    who = f"P{seat + 1}"
    if who not in tracker.logs or not tracker.logs[who].rows:
        return name, [False] * 2, [False] * 2
    a = _detector.assess(tracker.logs[who], tracker.rules.decks)      # who is flagged, not whether they beat the house
    hands = [sum(r < end for r in a.rounds) for end in (rounds // 2, rounds)]
    alert = [a.alert_hand is not None and a.alert_hand <= n for n in hands]
    return name, alert, [x or (a.second_hand is not None and a.second_hand <= n) for x, n in zip(alert, hands)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sessions", type=int, default=20, help="sessions per kind of player")
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", help="also write the counts to this file")
    a = ap.parse_args()
    results = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for title, kinds, n in (
            ("Counters: flagged is good", COUNTERS, a.sessions),
            ("Random disguises that make money: flagged is good", disguises(), max(1, a.sessions // 10)),
            ("Ordinary players: flagged is a false alarm", INNOCENT, a.sessions),
            ("Random bettors, five times as many: flagged is a false alarm", {f"extra {k}": INNOCENT[k] for k in RANDOM_BETTORS}, 5 * a.sessions),
        ):
            jobs = [(k, p, zlib.crc32(f"{a.seed}/{k}/{i}".encode()), a.rounds) for k, p in kinds.items() for i in range(n)]
            found = {k: [] for k in kinds}
            for name, *hit in pool.map(flagged, jobs, chunksize=5):
                found[name].append(hit)
            print(f"\n{title}\n{'':34}{'alert':>8}{'or review first':>18}")
            for name, hits in found.items():
                alert, noticed = np.mean(hits, axis=0)[:, 1]
                if not name.startswith("disguise "):
                    print(f"{name.replace('_', ' '):34}{alert:8.0%}{noticed:18.0%}")
            every = [h for hits in found.values() for h in hits]
            for part, when in ((0, f"by round {a.rounds // 2}"), (1, f"by round {a.rounds}")):
                alert, noticed = np.mean(every, axis=0)[:, part]
                print(f"{f'all, {len(jobs)} sessions, {when}':34}{alert:8.1%}{noticed:18.1%}")
            results[title.split(":")[0]] = {k: [len(v), *np.sum(v, axis=0).tolist()] for k, v in found.items()}
    if a.out:
        note = "sessions, [alerted by half time, by the end], [the same or marked 'review first']"
        rows = [f"{json.dumps(g)}: {{\n" + ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in r.items()) + "\n }" for g, r in results.items()]
        head = json.dumps({"rounds": a.rounds, "columns": note})[:-1]
        Path(a.out).write_text(head + ', "groups": {\n ' + ",\n ".join(rows) + "\n}}\n")


if __name__ == "__main__":
    main()
