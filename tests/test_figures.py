"""The pages must show the measured figures, not older ones."""
import json
import shutil
import subprocess
import sys
from itertools import islice
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import figures  # noqa: E402

MADE = json.loads(figures.MADE.read_text(encoding="utf-8"))


def test_every_page_shows_the_measured_figures():
    """If this fails: python scripts/figures.py --write"""
    assert figures.stale_pages(MADE["figures"]) == []


def test_the_small_measurements_give_the_same_figures():
    for make in figures.SMALL:
        for name, value in make().items():
            assert MADE["figures"][name] == value, name


def test_the_results_view_agrees_with_the_pages():
    view = json.loads((ROOT / "countwatch" / "simulated.json").read_text(encoding="utf-8"))
    f = MADE["figures"]
    assert f"{view['caught']:.0f}%" == f["solo_caught"] and f"{view['sessions']:,}" == f["sessions"]
    assert abs(view["false_alarms"] - float(f["false_alarms"].rstrip("%"))) <= 0.051


def test_an_unknown_figure_is_refused():
    with pytest.raises(KeyError, match="nothing_like_it"):
        figures.fill("<!--fig nothing_like_it-->1<!--/fig-->", {})


def test_only_the_marked_text_changes():
    text = "a <!--fig x-->old<!--/fig--> b 90%"
    assert figures.fill(text, {"x": "new"}) == "a <!--fig x-->new<!--/fig--> b 90%"


@pytest.fixture
def copy(tmp_path, monkeypatch):
    """The files that the figures depend on, free to be changed."""
    for name in ("countwatch", "scripts", "redteam"):
        shutil.copytree(ROOT / name, tmp_path / name, ignore=shutil.ignore_patterns("camera", "__pycache__"))
    monkeypatch.setattr(figures, "ROOT", tmp_path)
    return tmp_path


def ids():
    return {p: figures.made_with(p) for p in figures.PARTS}


def test_every_file_of_the_score_counts_also_a_new_one(copy):
    """moments.py was once missing from a fixed list, so a change in it went unnoticed."""
    before = ids()
    used = [f for f in (copy / "countwatch").iterdir() if f.is_file() and f.suffix != ".html" and f.name not in figures.NOT_MEASURED]
    assert {"moments.py", "features.py", "strategies.py", "model.json", "bank.npz"} <= {f.name for f in used}
    for f in used:
        old = f.read_bytes()
        f.write_bytes(old + b" ")
        assert all(ids()[p] != before[p] for p in before), f.name
        f.write_bytes(old)
    assert ids() == before
    (copy / "countwatch" / "new_idea.py").write_text("x = 1")
    assert all(ids()[p] != before[p] for p in before)


def test_the_files_left_out_are_not_used_by_the_score():
    """What the measurements import, looked up in a fresh Python."""
    code = ("import sys; sys.path[:0] = ['scripts', 'redteam']; import evaluate, evaluate_casefile, burst_sim, home_sim, demo_odds; "
            "print(*sorted(m.split('.')[1] + '.py' for m in sys.modules if m.startswith('countwatch.')))")
    used = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    assert "moments.py" in used
    assert set(used) & set(figures.NOT_MEASURED) <= {"edge.py"}


def test_the_name_of_an_alert_does_not_change_who_is_flagged(monkeypatch):
    """That is why edge.py only dates the part that measures the names."""
    from countwatch import detector
    from countwatch.generate import simulate
    from countwatch.tracker import run
    table, events, _, _ = simulate("counter_1_8", 5, rounds=120)
    log, rules = run(events).logs["P1"], table.rules
    before = detector.Detector.load().assess(log, rules)
    assert before.alert
    monkeypatch.setattr(detector, "names", lambda log, rules, plays, idx, first: [("counting but not beating the house", None)] * (len(idx) - first))
    monkeypatch.setattr(detector, "in_words", lambda *a: "")
    after = detector.Detector.load().assess(log, rules)
    assert after.level == "note" != before.level
    assert (after.alert, after.alert_hand, after.strong, after.second_hand, after.scores) == (before.alert, before.alert_hand, before.strong, before.second_hand, before.scores)


def test_a_changed_script_dates_only_its_own_part(copy):
    before = ids()
    (copy / "redteam" / "simulator.py").write_text("changed")
    assert [p for p in before if ids()[p] != before[p]] == ["attack"]


def test_a_change_to_the_names_dates_only_the_names(copy):
    before = ids()
    (copy / "countwatch" / "edge.py").write_text("changed")
    assert [p for p in before if ids()[p] != before[p]] == ["names"]


def test_a_change_to_a_screen_dates_nothing(copy):
    before = ids()
    (copy / "countwatch" / "dashboard.py").write_text("changed")
    assert ids() == before


def test_saved_sessions_are_compared_with_new_ones(tmp_path, monkeypatch):
    import evaluate
    monkeypatch.setattr(figures, "RESULTS", tmp_path)
    rows = [evaluate.numbered(task) for task in islice(evaluate.tasks(1.0), 3)]

    def save():
        (tmp_path / "partial.jsonl").write_text("\n".join(json.dumps(x) for x in ["the version", *rows]))
    save()
    assert figures.same(3)
    rows[1][1]["hands"] += 1
    save()
    assert not figures.same(3)
