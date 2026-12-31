import json
import math
import time
from datetime import date, timedelta

from fvmm.feed import FairFeed
from fvmm.features import BASE, NEWS, base_features, features, last_update, parse_day, position_letter
from fvmm.trees import Trees

HIST = [(date(2024, 6, 1), 20e6), (date(2024, 12, 15), 30e6), (date(2025, 6, 1), 40e6), (date(2025, 12, 10), 35e6)]


def test_last_update_is_strictly_before():
    assert last_update(HIST, date(2025, 12, 10)) == 2
    assert last_update(HIST, date(2025, 12, 11)) == 3
    assert last_update(HIST, date(2024, 1, 1)) == -1


def test_base_features():
    f = base_features(date(2026, 1, 9), HIST, date(2000, 1, 1), "Centre-Forward")
    assert math.isclose(f["lv"], math.log(35e6))
    assert math.isclose(f["dl1"], math.log(35 / 40)) and math.isclose(f["dl2"], math.log(40 / 30))
    assert f["el"] == 30 and f["gap"] == (date(2025, 12, 10) - date(2025, 6, 1)).days
    assert math.isclose(f["pk3"], math.log(35 / 40))
    assert f["pF"] == 1.0 and f["pG"] == f["pD"] == f["pM"] == 0.0
    assert base_features(date(2024, 1, 1), HIST, None, "") is None


def test_position_letters():
    assert [position_letter(x) for x in ("Goalkeeper", "Right-Back", "Defensive Midfield", "Left Winger", "M", "")] \
        == ["G", "D", "M", "F", "M", ""]


def test_news_features_need_enough_days():
    origin = date(2024, 1, 1)
    days = (date(2026, 1, 9) - origin).days
    flat = [1000.0] * days
    f = features(date(2026, 1, 9), HIST, date(2000, 1, 1), "M", flat, origin)
    assert set(BASE + NEWS) <= set(f)
    assert math.isclose(f["n_ratio"], 0.0, abs_tol=1e-12) and f["n_spike"] < 0.01
    sparse = [None] * days
    g = features(date(2026, 1, 9), HIST, date(2000, 1, 1), "M", sparse, origin)
    assert all(g[k] is None for k in NEWS)


def test_parse_day():
    assert parse_day("20261231") == parse_day("2026-12-31") == date(2026, 12, 31)


def stump_model(path):
    """One tree: a < 0.5 -> -1, else +1; missing goes right; base score 0.5."""
    tree = {"left_children": [1, -1, -1], "right_children": [2, -1, -1], "split_indices": [0, 0, 0],
            "split_conditions": [0.5, -1.0, 1.0], "default_left": [False, False, False]}
    doc = {"learner": {"feature_names": ["a", "b"], "learner_model_param": {"base_score": "[5E-1]"},
                       "gradient_booster": {"model": {"trees": [tree]}}}, "fvmm": {"note": "test"}}
    path.write_text(json.dumps(doc), encoding="utf-8")


def test_trees_walk(tmp_path):
    p = tmp_path / "m.json"
    stump_model(p)
    t = Trees(str(p))
    assert t.predict({"a": 0.1}) == -0.5
    assert t.predict({"a": 0.9}) == 1.5
    assert t.predict({"a": None}) == 1.5 and t.predict({}) == 1.5
    assert t.meta == {"note": "test"}


def write_preds(path, m, value, el=30, age_h=0.0):
    path.write_text(json.dumps({"computed_at": time.time() - age_h * 3600,
                                "tickers": {"X": {"m": m, "value": value, "el": el}}}), encoding="utf-8")


def test_feed_rules(tmp_path):
    p = tmp_path / "p.json"
    write_preds(p, math.log(1.20), 40e6)
    f = FairFeed(p, cap_pct=8, check_s=0)
    m, why = f.view("X", 40000)
    assert math.isclose(m, math.log(1.08)) and not why  # capped at +8%
    m, why = f.view("X", 41000)
    assert m is None and why  # made for another valuation
    write_preds(p, math.log(1.05), 40e6, el=0)
    f = FairFeed(p, check_s=0)
    m, _ = f.view("X", 40000)
    assert m < 0.1 * math.log(1.05)  # ramps in after a fresh valuation
    write_preds(p, math.log(1.05), 40e6, age_h=42)
    f = FairFeed(p, check_s=0)
    m, _ = f.view("X", 40000)
    assert math.isclose(m, 0.5 * math.log(1.05), rel_tol=1e-3)  # half-way through the fade
    m, why = FairFeed(tmp_path / "missing.json", check_s=0).view("X", 40000)
    assert m is None and why
