import csv
import math
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bet_card as bc  # noqa: E402
from countwatch.players import NAMED_RAMPS, Counter  # noqa: E402
from countwatch.rules import PRESETS  # noqa: E402

CHIPS = bc.parse_chips(bc.CHIPS)


@pytest.mark.parametrize("spread", sorted(NAMED_RAMPS))
def test_both_tables_match_the_simulated_counter(spread):
    sim = Counter(random.Random(0), PRESETS["home_2d"], spread=spread, human=False)
    levels = bc.bet_levels(spread)
    for tc in range(-5, 12):
        assert [u for low, u in levels if tc >= low or low == 0][-1] == sim.units(tc)
    for left in bc.decks_left_rows(2) + bc.decks_left_rows(8):
        for running in range(-20, 60):
            units = [u for tc, u in levels if tc == 0 or running >= bc.running_needed(tc, left)][-1]
            assert units == sim.units(math.floor(running / left))


def test_counter_page():
    page = bc.counter_page(2, 8, 5, CHIPS)
    assert "<th>2 3 4 5 6</th><th>7 8 9</th><th>A 10 J Q K</th>" in page
    assert "<td>4 or more</td><td>8</td><td>40</td><td>1 green + 3 red</td>" in page
    assert "<td>1½</td><td>less</td><td>+2</td><td>+3</td><td>+5</td><td>+6</td>" in page
    assert "take it at +3" in page and "16 against a 10: stand at 0 or above, otherwise hit" in page


def test_chips():
    assert bc.stack(37, CHIPS) == "1 green + 2 red + 2 white"
    with pytest.raises(ValueError):
        bc.stack(7, [("red", 5)])
    with pytest.raises(ValueError):
        bc.parse_chips("red")


def test_styles():
    rng = random.Random(0)
    losses, wins = bc.STYLES["raise_after_losses"][2], bc.STYLES["raise_after_wins"][2]
    assert [losses(-1, b, rng) for b in (0, 1, 4, 8)] == [1, 2, 8, 8]
    assert (losses(1, 8, rng), losses(0, 4, rng), wins(1, 2, rng), wins(-1, 8, rng)) == (1, 4, 4, 1)
    assert {bc.STYLES["whim"][2](0, 3, rng) for _ in range(200)} == {1, 2, 3, 4, 6, 8}


def test_draw_has_one_counter_and_fixed_roles_per_recording():
    rows = bc.draw(12, 5, ["Ann", "Ben"], random.Random(3))
    assert len(rows) == 24 and {r["recording"] for r in rows} == {1, 2, 3}
    for n in (1, 2, 3):
        roles = {(r["player"], r["role"]) for r in rows if r["recording"] == n}
        assert len(roles) == 2 and sum(role == "counter" for _, role in roles) == 1


def test_draw_stays_sealed(tmp_path, capsys):
    args = ["--draw", "10", "--players", "Ann,Ben", "--seed", "4", "--sealed-dir", str(tmp_path)]
    bc.main(args)
    said = capsys.readouterr().out
    assert "counter" not in said and not any(s in said for s in bc.STYLES)
    rows = list(csv.DictReader(open(tmp_path / "SEALED_do_not_open.csv", encoding="utf-8")))
    assert [r["role"] for r in rows] == [r["role"] for r in bc.draw(10, 5, ["Ann", "Ben"], random.Random(4))]
    ann = (tmp_path / "slip_Ann.html").read_text(encoding="utf-8")
    assert "Ben" not in ann
    assert ann.count("Counter card") == sum(r["role"] == "counter" and r["player"] == "Ann" for r in rows) // 5
    with pytest.raises(SystemExit):
        bc.main(args)           # never replaces a draw by accident


def test_page_is_written(tmp_path):
    out = tmp_path / "card.html"
    bc.main(["--spread", "12", "--unit", "1", "--seed", "2", "--out", str(out)])
    page = out.read_text(encoding="utf-8")
    assert page.count('<section class="page">') == 2 and "Your style" in page and "roll a die" not in page
