"""The assembler on made-up detections. No real video is involved."""

import pytest

from countwatch.events import validate
from countwatch.tracker import run
from countwatch.vision import BetDetection, CardDetection, EventAssembler, VideoFileReader

KING = {"K": 0.6, "Q": 0.4}


def feed(asm, frames, cards=(), bets=()):
    out = []
    for _ in range(frames):
        out += asm.frame(list(cards), list(bets))
    for e in out:
        validate(e)
    return out


def cards_in(events):
    return [e for e in events if e["type"] == "card"]


def test_card_seen_for_many_frames_is_one_event_with_averaged_ranks():
    asm = EventAssembler(min_frames=4)
    out = []
    for i in range(50):
        probs = {"K": 0.8, "Q": 0.2} if i % 2 else {"K": 0.4, "Q": 0.6}
        out += asm.frame([CardDetection(1, 1, probs)])
    card, = cards_in(out)
    assert card["probs"] == pytest.approx({"K": 0.6, "Q": 0.4})


def test_flicker_is_dropped_and_short_gaps_are_bridged():
    asm = EventAssembler(min_frames=5, max_gap=3)
    card = CardDetection(1, 1, KING)
    assert not feed(asm, 2, [card]) + feed(asm, 10)
    assert not feed(asm, 4, [card]) + feed(asm, 2)
    assert len(cards_in(feed(asm, 1, [card]))) == 1


def test_unreadable_card_is_still_reported_once():
    asm = EventAssembler(min_frames=5, unread_frames=8)
    card, = cards_in(feed(asm, 30, [CardDetection(1, "dealer")]))
    assert "probs" not in card and "rank" not in card


def test_face_down_card_waits_until_it_is_turned():
    asm = EventAssembler(min_frames=3)
    assert not feed(asm, 40, [CardDetection(1, "dealer", face_up=False)])
    assert len(cards_in(feed(asm, 3, [CardDetection(1, "dealer", KING)]))) == 1


def test_new_track_id_in_the_same_place_is_the_same_card():
    asm = EventAssembler(min_frames=3)
    first = CardDetection(1, 1, KING, position=(100, 100))
    again = CardDetection(2, 1, KING, position=(103, 101))
    other = CardDetection(3, 1, KING, position=(140, 100))
    assert len(cards_in(feed(asm, 5, [first]))) == 1
    assert not cards_in(feed(asm, 5, [again]))
    assert not cards_in(feed(asm, 5, [first]))          # the old id comes back
    assert len(cards_in(feed(asm, 5, [first, other]))) == 1


def test_bet_is_the_steady_amount_and_later_chips_do_not_change_it():
    asm = EventAssembler(min_frames=3, bet_window=10)
    bet = lambda n: [BetDetection("A", 1, n)]  # noqa: E731
    assert not feed(asm, 10, bets=bet(5)) + feed(asm, 8, bets=bet(25)) + feed(asm, 1, bets=bet(30))
    out = feed(asm, 20, [CardDetection(1, 1, KING)], bet(100))
    assert [e["type"] for e in out] == ["bet", "deal_start", "card"]
    assert out[0]["amount"] == 25 and out[0]["confidence"] == pytest.approx(0.8)


def test_chips_taken_back_are_no_bet():
    asm = EventAssembler(bet_window=6)
    feed(asm, 10, bets=[BetDetection("A", 1, 5)])
    feed(asm, 5)
    assert [e["type"] for e in asm.close_bets()] == ["deal_start"]


def test_two_rounds_reach_the_tracker():
    asm = EventAssembler(min_frames=2)
    events = asm.shuffle()
    for r in range(2):
        events += feed(asm, 6, bets=[BetDetection("A", 1, 5 * (r + 1))])
        table = [CardDetection(10 * r + i, to, {rank: 1.0})
                 for i, (to, rank) in enumerate([(1, "K"), ("dealer", "6"), (1, "9"), ("dealer", "T"), ("dealer", "8")])]
        events += feed(asm, 5, table)
        events += asm.end_round(t=1.5)
        assert not feed(asm, 5, table)          # cards still lying there are not dealt again
    t = run(events, strict=True)
    assert [h["bets"] for h in t.history] == [{"A": 5}, {"A": 10}]
    assert [h["net"]["A"] for h in t.history] == [5, 10]
    assert t.count.running == -2 and t.count.cards_dealt == 10


def test_video_reader_is_an_honest_stub(tmp_path):
    with pytest.raises(FileNotFoundError):
        VideoFileReader(tmp_path / "none.mp4")
    text = tmp_path / "a.txt"
    text.write_text("x")
    with pytest.raises(ValueError):
        VideoFileReader(text)
    film = tmp_path / "a.MP4"
    film.write_bytes(b"x")
    with pytest.raises(NotImplementedError, match="countwatch camera"):
        VideoFileReader(film).events()
