"""Command line entry point: python -m countwatch <command>."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

from .detector import ALERT_LINE, WATCH_LINE
from .errors import ErrorModel, inject
from .events import read_jsonl, write_jsonl
from .players import ALL_KINDS, make_player, random_ordinary
from .rules import PRESETS
from .sim import Seat, Table


def cmd_score(a):
    from .monitor import replay
    result = replay(read_jsonl(a.events))
    if a.json:
        json.dump(result, sys.stdout)
        return
    print(f"{len(result['rounds'])} rounds")
    for w in result["warnings"]:
        print(f"WARNING, round {w['round'] + 1}: {w['text']}")
    for p in sorted(result["players"].values(), key=lambda p: -p["score"]):
        state = (f"ALERT at hand {p['alert_hand']}" if p["alert"] else
                 "watch" if p["score"] >= WATCH_LINE else
                 "cannot judge, the feed has faults" if p["poor_feed"] else
                 "no sign of counting" if p["enough_evidence"] else "not enough evidence yet")
        if p["second_hand"] and not p["alert"]:
            state = "watch, review first"
        if p["alert"] and p["score"] < WATCH_LINE:
            state += ", but later play did not support it"
        if p["strong"]:
            state += ", strong evidence"
        print(f"\n{p['player']}: score {p['score']:.0f} (alert line {ALERT_LINE:.0f}), {p['hands']} hands, {state}")
        for r in p["reasons"]:
            print(f"  - {r}")


def cmd_simulate(a):
    rng = random.Random(a.seed)
    rules = PRESETS[a.rules]
    seats = []
    for i, kind in enumerate(a.players.split(",")):
        kind = kind.strip()
        player = random_ordinary(rng, rules) if kind == "ordinary" else make_player(kind, rng, rules)
        seats.append(Seat(f"P{i + 1}", player))
    events = Table(rules, seats, rng).run(a.rounds)
    errors = ErrorModel(a.card_miss, a.card_misread, a.bet_error)
    write_jsonl(inject(events, errors, rng), a.out)
    print(f"wrote {a.out}: " + ", ".join(f"{s.player_id} is {s.player.kind}" for s in seats))


def cmd_replay(a):
    from .dashboard import export, serve
    if a.out:
        export(a.events, a.out)
        print(f"wrote {a.out}; open it in a browser")
    else:
        serve(a.events, port=a.port)


DEMO = Path(__file__).resolve().parents[1] / "data" / "samples" / "demo.jsonl"
DEMO_TRUTH = {"P1": "flat bettor", "P2": "Martingale: doubles after a loss",
              "P3": "card counter, 1 to 8 spread", "P4": "raises after a win", "P5": "bets on hunches"}


def cmd_demo(a):
    from .dashboard import export, serve
    if a.out:
        export(DEMO, a.out, DEMO_TRUTH, demo=True)
        print(f"wrote {a.out}; open it in a browser")
    else:
        serve(DEMO, port=a.port, truth=DEMO_TRUTH, demo=True)


def cmd_trial(a):
    from . import trials
    rows = trials.load(a.file)
    if a.remove:
        kept = [r for r in rows if r["session"] != a.remove]
        print("removed" if len(kept) < len(rows) else f"{a.remove} is not on file")
        rows = kept
        trials.save(rows, a.file)
    for path in a.events:
        new = trials.score(path, trials.parse_truth(a.truth), a.date, a.entry)
        rows = trials.add(rows, new)
        if new[0] not in rows:
            print(f"{path}: an older save of session {new[0]['session']}, which is on file with more hands. Left as it was.\n")
            continue
        trials.save(rows, a.file)
        for r in new:
            print(f"{r['seat']}, {r['truth']}: score {r['score']:.0f} after {r['hands']} hands, "
                  + (f"alert at hand {r['alert_hand']}" if r["alert_hand"] else "no alert"))
        print(f"Saved as session {new[0]['session']} in {a.file}\n" if new else "")
    print(trials.report(rows))


def cmd_case(a):
    from .casefile import CaseFile, key_of
    from .tracker import run
    book = CaseFile(a.file)
    if a.forget:
        print("removed" if book.forget(a.forget) else f"{a.forget} is not on file")
        book.save()
    who = {}
    for pair in filter(None, (x.strip() for x in a.who.split(","))):
        seat, _, name = (x.strip() for x in pair.partition("="))
        if not seat or not name:
            raise SystemExit(f"--who: cannot read {pair!r}. Write it as P1=anna,P2=ben")
        who[seat] = name
    unnamed, seats = False, set()
    for path in a.events:
        t = run(read_jsonl(path))
        added = []
        for p, log in t.logs.items():
            seats.add(p)
            # "P1" is a seat, and someone else may sit there tomorrow. Unless it
            # was said before who this was, it stays apart from other evenings.
            seat = p not in who and re.fullmatch(r"P\d+", p) and not book.owner(log)
            person = (who.get(p) or book.owner(log) or
                      (f"{Path(path).stem}-{key_of(log)[:4]}:{p}" if seat else p))
            if book.add(person, log, t.rules.decks):
                added.append(person)
                unnamed |= bool(seat)
        print(f"{path}: added a visit for {', '.join(added) or 'nobody (too short, or already on file)'}")
    if a.events and set(who) - seats:
        print(f"Nobody sat at {', '.join(sorted(set(who) - seats))} in these recordings.")
    if unnamed:
        print("Seats such as P1 are kept apart for each recording. To add up visits, say who sat there: --who P1=anna,P2=ben")
    if a.events:
        book.save()
    print(f"{'person':16}{'visits':>7}{'hands':>7}{'score':>8}{'match':>7}{'gained':>9}  state")
    for p in book.report():
        print(f"{p['person'][:15]:16}{p['visits']:>7}{p['hands']:>7}{p['score']:>8.1f}{p['match']:>7.1f}{p['gained']:>9,}  {p['state']}")


def _home_rules(a):
    return PRESETS[a.rules].with_(**({"decks": a.decks} if a.decks else {}))


def cmd_manual(a):
    from .manual import run
    run(_home_rules(a), a.players, a.save)


def cmd_live(a):
    from .dashboard import serve
    serve(port=a.port, rules=_home_rules(a), players=a.players, save=a.save)


def cmd_camera(a):
    try:
        from .camera.run import run
    except ModuleNotFoundError as err:
        sys.exit(f"error: {err.name} is not installed. Run: pip install -r requirements-camera.txt")
    run(a)


def cmd_setup(a):
    try:
        from .camera import setup_page
    except ModuleNotFoundError as err:
        sys.exit(f"error: {err.name} is not installed. Run: pip install -r requirements-camera.txt")
    if a.top or a.side or a.deck:
        setup_page.from_files(a.file, a.top, a.side, a.deck)
    else:
        setup_page.serve(a.file, a.port)


def cmd_bet(a):
    try:
        from .camera import setup_page
    except ModuleNotFoundError as err:
        sys.exit(f"error: {err.name} is not installed. Run: pip install -r requirements-camera.txt")
    setup_page.read_bet(a.photo, a.table, a.view, a.out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="countwatch", description="Casino-side card counter detection.")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="open the operator screen on a simulated game")
    p.add_argument("--out", help="write a self-contained HTML file instead of serving")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(run=cmd_demo)

    p = sub.add_parser("score", help="score every player in an event file")
    p.add_argument("events")
    p.add_argument("--json", action="store_true")
    p.set_defaults(run=cmd_score)

    p = sub.add_parser("simulate", help="write a simulated session as an event file")
    p.add_argument("out")
    p.add_argument("--players", default="counter_1_8,ordinary,ordinary",
                   help="comma separated: ordinary, " + ", ".join(ALL_KINDS))
    p.add_argument("--rules", default="vegas_6d_s17", choices=list(PRESETS))
    p.add_argument("--rounds", type=int, default=200)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--card-miss", type=float, default=0.0)
    p.add_argument("--card-misread", type=float, default=0.0)
    p.add_argument("--bet-error", type=float, default=0.0)
    p.set_defaults(run=cmd_simulate)

    p = sub.add_parser("replay", help="step through a session on the surveillance page")
    p.add_argument("events")
    p.add_argument("--out", help="write a self-contained HTML file instead of serving")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(run=cmd_replay)

    from .trials import DEFAULT as TRIALS
    p = sub.add_parser("trial", help="add a real session with known answers to the results view")
    p.add_argument("events", nargs="*", help="recordings of real sessions; leave out to print the totals")
    p.add_argument("--truth", default="", metavar="P1=counter,P2=ordinary", help="what every player at the table really was. Not needed if the recorder page saved it")
    p.add_argument("--date", default="", help="when it was played, for example 2027-01-15")
    p.add_argument("--entry", default="typed", choices=("typed", "camera"), help="how the cards and bets were read")
    p.add_argument("--file", default=str(TRIALS), help="results file")
    p.add_argument("--remove", metavar="SESSION", help="take a session out again")
    p.set_defaults(run=cmd_trial)

    p = sub.add_parser("case", help="add up visits by the same person")
    p.add_argument("file", help="case file (JSON); created if missing")
    p.add_argument("events", nargs="*", help="recordings to add, one visit each; the same player id means the same person")
    p.add_argument("--who", default="", metavar="P1=anna,P2=ben", help="who sat in each seat in these recordings")
    p.add_argument("--forget", metavar="PERSON", help="delete everything held on a person")
    p.set_defaults(run=cmd_case)

    for name, run, text in (("manual", cmd_manual, "type cards and bets in the terminal"),
                            ("live", cmd_live, "type cards and bets in the browser")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--decks", type=int, help="1 to 8 (default 2)")
        p.add_argument("--players", type=int, default=2)
        p.add_argument("--rules", default="home_2d", choices=list(PRESETS))
        p.add_argument("--save", default="session.jsonl",
                       help="file to save to; an existing session is continued (default session.jsonl)")
        if name == "live":
            p.add_argument("--port", type=int, default=8765)
        p.set_defaults(run=run)

    p = sub.add_parser("camera", help="read a table video or a live camera, and score the players")
    p.add_argument("source", help="video file, camera number, or stream address")
    p.add_argument("--layout", default="home_2p", help="a preset (home_2p, home_3p, casino_5p) or a layout .json file")
    p.add_argument("--table", metavar="FILE", help="the table file made by `setup`, with your own chips and their values")
    p.add_argument("--rules", default="home_2d", choices=list(PRESETS))
    p.add_argument("--decks", type=int, help="1 to 8 (default 2)")
    p.add_argument("--save", default="camera.jsonl", help="event file to write (default camera.jsonl)")
    p.add_argument("--check", metavar="IMAGE", help="only draw what the camera sees in the first seconds, to check its position")
    p.add_argument("--deck-test", action="store_true", help="the film or photo shows A to 7 in a row and 8 to K below: say which ranks are misread")
    p.add_argument("--corners", metavar="'X,Y X,Y X,Y X,Y'", help="for a fixed camera without markers: the table's corners in the picture, "
                   "top left, top right, bottom right, bottom left")
    p.add_argument("--mid-shoe", action="store_true", help="the recording starts inside a shoe")
    p.add_argument("--realtime", action="store_true", help="play a file at true speed, as a live camera would")
    p.add_argument("--show", type=int, metavar="PORT", help="serve a live page with the picture, count and scores")
    p.set_defaults(run=cmd_camera)

    p = sub.add_parser("setup", help="teach the camera your own chips and deck from photos")
    p.add_argument("file", nargs="?", default="table.json", help="table file to make or add to (default table.json)")
    p.add_argument("--top", action="append", default=[], metavar="VALUE=PHOTO", help="chips of one value, lying flat, from above. May be repeated")
    p.add_argument("--side", action="append", default=[], metavar="VALUE=PHOTO", help="a stack of one value, from the side. May be repeated")
    p.add_argument("--deck", action="append", default=[], metavar="PHOTO", help="ace to king of one suit. May be repeated")
    p.add_argument("--port", type=int, default=8767, help="for the page, which opens when no photo is given")
    p.set_defaults(run=cmd_setup)

    p = sub.add_parser("bet", help="read the chips in one photo")
    p.add_argument("photo")
    p.add_argument("--table", default="table.json", metavar="FILE")
    p.add_argument("--view", default="side", choices=("side", "top"))
    p.add_argument("--out", metavar="IMAGE", help="also save the photo with what was read drawn on it")
    p.set_defaults(run=cmd_bet)

    a = ap.parse_args(argv)
    try:
        a.run(a)
    except (ValueError, OSError) as err:
        sys.exit(f"error: {err}")


if __name__ == "__main__":
    main()
