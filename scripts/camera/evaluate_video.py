"""Run the camera reader on videos whose truth is known, and count its mistakes.

    python scripts/camera/evaluate_video.py a.mp4 b.mp4 [--json out.json]

Each video needs a .truth.jsonl beside it. Reported: cards missed, misread and
extra, how wrong the running count got, bets read exactly, decisions, rounds and
shuffles found, whether each player's alert is the same as with perfect reading,
and speed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from countwatch.camera.capture import open_source  # noqa: E402
from countwatch.camera.footage import read_parts, spell  # noqa: E402
from countwatch.camera.pipeline import CameraRun  # noqa: E402
from countwatch.camera.reader import CARDS, MODEL, TableReader  # noqa: E402
from countwatch.camera.run import fixed_view, get_layout  # noqa: E402
from countwatch.count import HI_LO, expected_tag, rank_index  # noqa: E402
from countwatch.events import read_jsonl, write_jsonl  # noqa: E402
from countwatch.monitor import replay  # noqa: E402
from countwatch.rules import Rules  # noqa: E402


def rank_of(e):
    return e.get("rank") or (max(e["probs"], key=e["probs"].get) if e.get("probs") else "?")


def shoes(events):
    """Per shoe with cards: list of rounds, each {cards, bets, acts}."""
    out, now, bets = [[]], None, {}
    for e in events:
        k = e["type"]
        if k == "shuffle" and out[-1]:
            out.append([])
        elif k == "bet":
            bets[e["spot"]] = e["amount"]
        elif k == "deal_start":
            now = dict(cards=[], bets=bets, acts=[], t=e["t"])
            bets = {}
            out[-1].append(now)
        elif k == "card":
            now["cards"].append((str(e["to"]), rank_of(e), expected_tag(e.get("rank"), e.get("probs")), e["t"]))
        elif k == "action":
            now["acts"].append((e["spot"], e.get("hand", 0), e["action"]))
    return [s for s in out if s]


def compare(truth, seen):
    r = dict(cards=0, missed=0, misread=0, tag_wrong=0, extra=0, bets=0, bets_right=0, acts=0, acts_right=0, acts_extra=0,
             rounds=sum(map(len, truth)), rounds_seen=sum(map(len, seen)), shoes=len(truth), shoes_seen=len(seen),
             drift=[], worst=[], errors=[])
    for a, b in zip(truth, seen):
        run_a = run_b = 0.0
        worst = 0.0
        # Rounds are matched by time, so one lost round does not spoil the rest.
        for x in a:
            y = min(b, key=lambda q: abs(q["cards"][0][3] - x["cards"][0][3])) if b else None
            if y is None or abs(y["cards"][0][3] - x["cards"][0][3]) > 3:
                y = dict(cards=[], bets={}, acts=[])
            for to in sorted({c[0] for c in x["cards"] + y["cards"]}):
                p, q = [c[1] for c in x["cards"] if c[0] == to], [c[1] for c in y["cards"] if c[0] == to]
                r["cards"] += len(p)
                # The order within a hand does not matter to the count, so only the cards are compared.
                gone, new = Counter(p) - Counter(q), Counter(q) - Counter(p)
                if not gone and not new:
                    continue
                n = min(gone.total(), new.total())
                tags = Counter(HI_LO[rank_index(u)] for u in gone.elements()), Counter(HI_LO[rank_index(u)] for u in new.elements())
                r["misread"] += n
                r["tag_wrong"] += n - min(n, (tags[0] & tags[1]).total())
                r["missed"] += gone.total() - n
                r["extra"] += new.total() - n
                r["errors"].append(f"{x['cards'][0][3]:.1f}s {to}: true {' '.join(p)} read {' '.join(q)}")
            for s, v in x["bets"].items():
                r["bets"] += 1
                ok = y["bets"].get(s) == v
                r["bets_right"] += ok
                if not ok:
                    r["errors"].append(f"{x['cards'][0][3]:.1f}s bet {s}: true {v} read {y['bets'].get(s)}")
            left = list(y["acts"])
            for act in x["acts"]:
                r["acts"] += 1
                if act in left:
                    left.remove(act)
                    r["acts_right"] += 1
            r["acts_extra"] += len(left)
            run_a += sum(c[2] for c in x["cards"])
            run_b += sum(c[2] for c in y["cards"])
            worst = max(worst, abs(run_a - run_b))
        r["drift"].append(round(run_b - run_a, 2))
        r["worst"].append(round(worst, 2))
    return r


def evaluate(video, layout="home_2p", model=MODEL, threads=None, card_model=CARDS, corners=(), play=()):
    video = Path(video)
    truth = list(read_jsonl(video.with_suffix(".truth.jsonl")))
    rules = Rules(**truth[0]["rules"])
    layout, reader = get_layout(layout), TableReader(model, threads, card_model=card_model)
    events, n, start = [], 0, time.perf_counter()
    worst = 0.0
    if corners or play:             # no markers, so no one can see a shuffle: the stretches of play are given
        parts = [spell(p) for p in play] or [(0.0, float("inf"))]
        events, _, _ = read_parts(video, layout, rules, [fixed_view(c, layout) for c in corners] or [None], parts=parts, cut=False, reader=reader)
        events = [{"t": 0.0, **e} for e in events if not play or any(a <= e.get("t", a) <= b for a, b in parts)]
        truth = [e for e in truth if not play or e["type"] == "shuffle" or any(a <= e.get("t", a) <= b for a, b in parts)]
    else:
        for step in CameraRun(open_source(video), layout, rules, reader).steps():
            events += [{"t": 0.0, **e} for e in step.events]
            worst = max(worst, step.status.get("ms", 0))
            n += 1
    took = time.perf_counter() - start
    write_jsonl(events, video.with_suffix(".seen.jsonl"))
    r = compare(shoes(truth), shoes(events))
    a, b = replay(truth)["players"], replay(events)["players"]
    pay = {e["player"]: e["spot"] for e in truth if e["type"] == "bet"}
    r["scores"] = {p: dict(true=round(v["score"], 1), read=round(b.get(f"P{pay.get(p)}", {}).get("score", -1), 1), hands=v["hands"],
                           alert_true=v["alert"], alert_read=b.get(f"P{pay.get(p)}", {}).get("alert"),
                           alert_hand=(v["alert_hand"], b.get(f"P{pay.get(p)}", {}).get("alert_hand"))) for p, v in a.items()}
    return {"video": video.name, "frames": n, "fps": round(n / took, 1) if n else None, "worst_ms": round(worst), **r}


def line(r):
    pc = lambda a, b: f"{100 * a / b:.1f}%" if b else "-"
    return (f"{r['video']}: {r['cards']} cards, missed {r['missed']}, misread {r['misread']} ({r['tag_wrong']} change the count), extra {r['extra']}; "
            f"count error at shoe end {r['drift']}, worst {max(r['worst'], default=0)}; bets {pc(r['bets_right'], r['bets'])}, "
            f"decisions {pc(r['acts_right'], r['acts'])} (+{r['acts_extra']}); rounds {r['rounds_seen']}/{r['rounds']}, "
            f"shoes {r['shoes_seen']}/{r['shoes']}; " + (f"{r['fps']} frames/s; " if r['fps'] else "")
            + ", ".join(f"{p} {s['true']}->{s['read']}" for p, s in r["scores"].items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--layout", default="home_2p", help="a preset or a layout .json file")
    ap.add_argument("--corners", nargs="*", default=[], help="for a film without markers, as in `countwatch footage`")
    ap.add_argument("--play", nargs="*", default=[], metavar="START-END", help="the stretches of play in seconds, one for each shoe")
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--card-model", default=str(CARDS), help="the separate card model, or 'none'")
    ap.add_argument("--threads", type=int, help="processor threads for the models (default: up to 4)")
    ap.add_argument("--json")
    ap.add_argument("--errors", action="store_true", help="list every mistake")
    a = ap.parse_args()
    out = []
    for v in a.videos:
        r = evaluate(v, a.layout, a.model, a.threads, None if a.card_model == "none" else a.card_model, a.corners, a.play)
        out.append(r)
        print(line(r), flush=True)
        if a.errors:
            print("   " + "\n   ".join(r["errors"]))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
