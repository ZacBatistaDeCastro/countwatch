"""Command line entry point: python -m countwatch <command>."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

from .detector import ALERT_LINE, WATCH_LINE, Detector
from .edge import alert_word
from .errors import ErrorModel, inject
from .events import read_jsonl, write_jsonl
from .players import ALL_KINDS, make_player, random_ordinary
from .rules import PRESETS, named_rules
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
    if result["left_out"]:
        print(f"NOTE: {result['left_out']}")
    for p in sorted(result["players"].values(), key=lambda p: -p["score"]):
        state = (f"{alert_word(p['level'])}, over the alert line at hand {p['alert_hand']}, {p['flag']}" if p["alert"] else
                 "watch" if p["score"] >= WATCH_LINE else
                 "cannot judge, the big bets often could not be read" if p["big_unread"] else
                 "cannot judge, the feed has faults" if p["poor_feed"] else
                 "no sign of counting" if p["enough_evidence"] else "not enough evidence yet")
        if p["second_hand"] and not p["alert"]:
            state = "watch, review first"
        if p["alert"] and p["score"] < WATCH_LINE:
            state += ", but later play did not support it"
        if p["strong"]:
            state += ", strong evidence"
        hands = f"{p['hands']} hands"
        if p["unread"]:
            hands = f"judged on {p['hands']} of {p['hands'] + len(p['unread'])} hands, the other bets could not be read"
        if p["unsure"]:
            hands += f", {len(p['unsure'])} with a bet that is only the likeliest amount"
        print(f"\n{p['player']}: {p['points']} (alert line {ALERT_LINE:.0f}), {hands}, {state}")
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
            blind = r["cannot_judge"] and not r["alert_hand"]
            print(f"{r['seat']}, {r['truth']}: " + ("could not be judged" if blind else f"score {r['score']:.0f}") + f" after {r['hands']} hands, "
                  + (f"alert at hand {r['alert_hand']}" if r["alert_hand"] else "no alert")
                  + (". Too many cards or bets could not be read" + (". It still counts as a miss" if r["truth"] == "counter" else "") if blind else ""))
        print(f"Saved as session {new[0]['session']} in {a.file}\n" if new else "")
    print(trials.report(rows))


def cmd_case(a):
    from .casefile import CaseFile, key_of
    from .tracker import run
    book, detector = CaseFile(a.file), Detector.load() if a.events else None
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
            if book.add(person, log, t.rules.decks, assessment=detector.assess(log, t.rules)):
                added.append(person)
                unnamed |= bool(seat)
        for p, log in t.logs.items():
            if log.unread and not any(r[0] > 0 for r in log.rows):
                print(f"{path}: nothing is added for {p}. None of {len(log.unread)} bets could be read")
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
        for line in p["alerts"]:
            print(f"    {line}")


def _home_rules(a):
    return named_rules(a.rules).with_(**({"decks": a.decks} if a.decks else {}))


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


def cmd_footage(a):
    try:
        from .camera.footage import run
    except ModuleNotFoundError as err:
        sys.exit(f"error: {err.name} is not installed. Run: pip install -r requirements-camera.txt")
    run(a)


def cmd_autosetup(a):
    try:
        from .camera.filmsetup import run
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


RULES_HELP = ("the table's rules. Without them the home_2d rules are assumed, and an alert can't say whether the player beats the house")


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
        p.add_argument("--rules", choices=list(PRESETS), help=RULES_HELP)
        p.add_argument("--save", default="session.jsonl",
                       help="file to save to; an existing session is continued (default session.jsonl)")
        if name == "live":
            p.add_argument("--port", type=int, default=8765)
        p.set_defaults(run=run)

    p = sub.add_parser("camera", help="read a table video or a live camera, and score the players")
    p.add_argument("source", help="video file, camera number, or stream address")
    p.add_argument("--layout", default="home_2p", help="a preset (home_2p, home_3p, casino_5p) or a layout .json file")
    p.add_argument("--table", metavar="FILE", help="the table file made by `setup`, with your own chips and their values")
    p.add_argument("--dealt", type=float, metavar="SHARE", help="how much of the shoe is dealt before a shuffle, such as 0.84. Rounds beyond it are taken for a missed shuffle")
    p.add_argument("--burn", type=int, metavar="CARDS", help="cards put aside unseen after a shuffle")
    p.add_argument("--setup", metavar="FILE", help="the file made by `autosetup`, once confirmed. Replaces --layout and --corners")
    p.add_argument("--stacked", type=float, metavar="MM", help="bets are stacked: read the piles from a fixed camera that looks at the table at a slant. "
                   "MM is how much a chip adds to a pile, usually 3.45. Needs --corners or --setup, and --table")
    p.add_argument("--rules", choices=list(PRESETS), help=RULES_HELP)
    p.add_argument("--decks", type=int, help="1 to 8 (default 2)")
    p.add_argument("--save", default="camera.jsonl", help="event file to write (default camera.jsonl)")
    p.add_argument("--check", metavar="IMAGE", help="only draw what the camera sees in the first seconds, to check its position")
    p.add_argument("--deck-test", action="store_true", help="the film or photo shows A to 7 in a row and 8 to K below: say which ranks are misread")
    p.add_argument("--corners", metavar="'X,Y X,Y X,Y X,Y'", help="for a fixed camera without markers: the table's corners in the picture, "
                   "top left, top right, bottom right, bottom left")
    p.add_argument("--mid-shoe", action="store_true", help="the recording starts inside a shoe")
    p.add_argument("--learn", metavar="FILE", help="write down what was learned about this table, for the next game there")
    p.add_argument("--profile", metavar="FILE", help="start with what --learn wrote down at this table. Replaces --layout, --table and --stacked, "
                   "and --corners too, as the table is found by its print")
    p.add_argument("--realtime", action="store_true", help="play a file at true speed, as a live camera would")
    p.add_argument("--show", type=int, metavar="PORT", help="serve a live page with the picture, count and scores")
    p.set_defaults(run=cmd_camera)

    p = sub.add_parser("footage", help="make a page that plays a table film with the reader's boxes, the count and the scores")
    p.add_argument("source", nargs="?", help="video file. Leave it out to write the page again from its last reading")
    p.add_argument("--out", default="footage.html", help="page to write; the film goes beside it (default footage.html)")
    p.add_argument("--about", default="Real video", help="what the film is. Shown at the top of the page")
    p.add_argument("--truth", nargs="*", default=[], metavar="P1=TEXT", help="what each player really is, for \"Show the answers\"")
    p.add_argument("--layout", default="home_2p", help="a preset (home_2p, home_3p, casino_5p) or a layout .json file")
    p.add_argument("--table", metavar="FILE", help="the table file made by `setup`")
    p.add_argument("--dealt", type=float, metavar="SHARE", help="how much of the shoe is dealt before a shuffle, such as 0.84. Rounds beyond it are taken for a missed shuffle")
    p.add_argument("--burn", type=int, metavar="CARDS", help="cards put aside unseen after a shuffle")
    p.add_argument("--setup", metavar="FILE", help="the file made by `autosetup`, once confirmed. Replaces --layout, --corners and --play")
    p.add_argument("--stacked", type=float, metavar="MM", help="bets are stacked: read the piles from a fixed camera that looks at the table at a slant. "
                   "MM is how much a chip adds to a pile, usually 3.45. Needs --corners or --setup, and --table")
    p.add_argument("--rules", choices=list(PRESETS), help=RULES_HELP)
    p.add_argument("--decks", type=int, help="1 to 8 (default 2)")
    p.add_argument("--limits", metavar="LOW-HIGH", help="the table's smallest and largest bet, such as 25-500")
    p.add_argument("--corners", nargs="*", default=[], metavar="'X,Y X,Y X,Y X,Y'", help="for a fixed camera without markers, as in `camera`. "
                   "Once, or once for each part of --play")
    p.add_argument("--play", nargs="*", default=[], metavar="START-END", help="the stretches of play, in seconds, one for each shoe. The rest is cut out")
    p.add_argument("--mid-shoe", action="store_true", help="the recording starts inside a shoe")
    p.add_argument("--typed-bets", metavar="FILE", help="take bets and insurance from this event file, for a table whose chips can't be read. Its times are those of FILM. The page says so")
    p.add_argument("--height", type=int, default=720, help="height of the film on the page (default 720)")
    p.add_argument("--quality", type=int, default=30, help="x264 quality of that film, lower is better and larger (default 30)")
    p.add_argument("--embed", action="store_true", help="put the film inside the page, as one file")
    p.add_argument("--link", nargs="*", default=[], metavar="TEXT=PAGE", help="links to other pages, shown at the top")
    p.set_defaults(run=cmd_footage)

    p = sub.add_parser("autosetup", help="work out a film's table map, seats, bet circles and shoes, and show them to you to confirm")
    p.add_argument("film", help="video file, from a camera that stands still")
    p.add_argument("--out", metavar="FILE", help="setup file to write (default: the film's name with .setup.json)")
    p.add_argument("--review", metavar="FILE", help="do not look at the film again, only open this setup file to check and change it")
    p.add_argument("--decks", type=int, default=8, help="how many decks a shoe holds at most, to notice a shuffle that was cut out (default 8)")
    p.add_argument("--no-page", action="store_true", help="only write the file. It can't be used until someone has confirmed it with --review")
    p.add_argument("--port", type=int, default=8768)
    p.set_defaults(run=cmd_autosetup)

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
