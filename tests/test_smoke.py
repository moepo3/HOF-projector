"""
tests/test_smoke.py

Two kinds of test:
  * unit tests on small synthetic frames (always run), and
  * data tests against data/hof.db and data/processed (skipped when the
    pipeline hasn't been run).  These pin down facts that the original code
    got wrong, so a regression shows up as a failing test.

    pytest
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine

from config import DB_PATH, PROCESSED_DIR
import features
import greatness
import value
from evaluate import map_names, norm


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------
def test_top_n_sum_ignores_nan_and_order():
    assert features.top_n_sum(pd.Series([1.0, np.nan, 5.0, 3.0]), 2) == 8.0
    assert features.top_n_sum(pd.Series([2.0]), 5) == 2.0


def test_vorp_constant_recovers_known_k():
    rng = np.random.default_rng(0)
    s = pd.DataFrame({"bpm": rng.normal(0, 3, 500), "mp_total": rng.uniform(500, 3000, 500), "g": 60})
    s["vorp"] = 0.99 * (s["bpm"] + 2) * s["mp_total"] / (48 * 82)
    assert value.fit_vorp_constant(s) == pytest.approx(0.99, abs=1e-6)


def test_accolade_scores_and_aba_discount():
    a = pd.DataFrame({
        "player_id": ["x", "x", "x", "y", "y"],
        "award":     ["All_League_1", "All_League_2", "MVP_Share", "All_League_1", "All_Star"],
        "lg":        ["NBA", "NBA", "NBA", "ABA", "ABA"],
        "share":     [np.nan, np.nan, 0.5, np.nan, np.nan],
    })
    out = features.accolade_features(a)
    assert out.loc["x", "all_league_score"] == pytest.approx(1.5)
    assert out.loc["x", "mvp_share"] == pytest.approx(0.5)
    assert out.loc["y", "all_league_score"] == pytest.approx(value.ABA_FACTOR)
    assert out.loc["y", "all_star"] == pytest.approx(value.ABA_FACTOR)


def test_make_pairs_skips_unlisted_ties_and_is_balanced():
    Z = np.arange(8, dtype=float).reshape(4, 2)
    rank = np.array([1, 2, greatness.UNLISTED_RANK, greatness.UNLISTED_RANK])
    D, y, w = greatness.make_pairs(Z, rank, np.arange(4), np.random.RandomState(0))
    # pairs: (1,2), (1,u), (1,u), (2,u), (2,u); the unlisted-unlisted pair is skipped
    assert len(y) == 5
    assert set(np.unique(y)) <= {0.0, 1.0}
    assert w.mean() == pytest.approx(1.0)


def test_pair_weights_favour_the_top_of_the_list():
    assert greatness.pair_weight(np.array([1.0]), np.array([5.0]))[0] > \
           greatness.pair_weight(np.array([81.0]), np.array([85.0]))[0]


def test_pairwise_weights_recover_true_ordering():
    rng = np.random.RandomState(1)
    Z = rng.normal(size=(120, 2))
    score = 2 * Z[:, 0] + 0.5 * Z[:, 1]
    rank = (-score).argsort().argsort() + 1.0
    D, y, pw = greatness.make_pairs(Z, rank, np.arange(120), rng)
    w = greatness.fit_weights(D, y, pw)
    assert w[0] > w[1] > 0


def test_name_normalisation():
    assert norm("Nikola Jokić") == "nikola jokic"
    assert norm("Shaquille O'Neal*") == "shaquille oneal"
    assert norm("Nate Archibald") == "tiny archibald"
    players = pd.DataFrame({"name": ["Bobby Jones", "Bobby Jones"], "player_id": ["jonesbo01", "jonesbo02"],
                            "career_value": [10.0, 90.0]})
    assert map_names(pd.Series(["Bobby Jones"]), players).iloc[0] == "jonesbo02"


# ---------------------------------------------------------------------------
# Data tests
# ---------------------------------------------------------------------------
needs_db = pytest.mark.skipif(not DB_PATH.exists(), reason="run ./run_pipeline.sh first")
needs_out = pytest.mark.skipif(not (PROCESSED_DIR / "hof_predictions.csv").exists(),
                               reason="run ./run_pipeline.sh first")


@pytest.fixture(scope="module")
def engine():
    return create_engine(f"sqlite:///{DB_PATH}")


@needs_db
def test_no_double_counted_traded_seasons(engine):
    s = pd.read_sql("SELECT player_id, season, lg FROM seasons", engine)
    assert not s.duplicated().any()


@needs_db
def test_pre_1974_players_have_value(engine):
    f = pd.read_sql("SELECT player_id, career_value FROM features", engine).set_index("player_id")
    # Russell and Chamberlain played (almost) entirely before BPM existed.
    assert f.loc["russebi01", "career_value"] > 150
    assert f.loc["chambwi01", "career_value"] > 200


@needs_db
def test_hof_labels_use_correct_ids(engine):
    p = pd.read_sql("SELECT player_id, hof_inducted, nba_merit_hof FROM players", engine).set_index("player_id")
    assert p.loc["sabonar01", "hof_inducted"] == 1 and p.loc["sabonar01", "nba_merit_hof"] == 0
    assert p.loc["sabondo01", "hof_inducted"] == 0          # Domantas, not Arvydas
    assert p["hof_inducted"].sum() > 150


@needs_db
def test_finals_mvp_2024_is_brown(engine):
    a = pd.read_sql("SELECT player_id FROM awards WHERE award='Finals_MVP' AND season=2024", engine)
    assert a["player_id"].tolist() == ["brownja02"]


@needs_out
def test_ranking_top_and_hof_calibration():
    r = pd.read_csv(PROCESSED_DIR / "alltime_ranking.csv")
    top10 = set(r.head(10)["player_id"])
    assert {"jordami01", "jamesle01", "abdulka01"} <= top10
    p = pd.read_csv(PROCESSED_DIR / "hof_predictions.csv")
    d = p[(p["decided"] == 1) & (p["hof_inducted"].eq(0) | p["nba_merit_hof"].eq(1))]
    expected, actual = d["hof_prob_oof"].sum(), d["nba_merit_hof"].sum()
    assert abs(expected - actual) / actual < 0.1
    active_expected = p.loc[p["active"] == 1, "hof_prob"].sum()
    assert 15 < active_expected < 45


# ---------------------------------------------------------------------------
# Round 2: playoffs, Finals MVP, era
# ---------------------------------------------------------------------------
def test_playoff_excess_is_relative_to_own_regular_season():
    s = pd.DataFrame({"player_id": ["a", "b"], "season": [2000, 2000], "lg": ["NBA", "NBA"],
                      "ws": [10.0, 10.0], "mp_total": [2400.0, 2400.0]})       # both 0.2 WS/48
    po = pd.DataFrame({"player_id": ["a", "b"], "season": [2000, 2000], "lg": ["NBA", "NBA"],
                       "g": [10, 10], "mp": [480.0, 480.0], "ws": [3.0, 1.0]})  # 0.3 vs 0.1 WS/48
    out = features.playoff_features(s, po)
    # average change is 0, so a gains +0.1 WS/48 over 10 games (= 1 win), b loses 1
    assert out.loc["a", "po_ws_excess"] == pytest.approx(1.0)
    assert out.loc["b", "po_ws_excess"] == pytest.approx(-1.0)


def test_retroactive_finals_mvp_gets_partial_credit():
    a = pd.DataFrame({"player_id": ["x", "x"], "award": ["Finals_MVP", "Finals_MVP"],
                      "lg": ["NBA", "NBA"], "share": [np.nan, 0.6]})
    assert features.accolade_features(a).loc["x", "finals_mvp"] == pytest.approx(1.6)


@needs_db
def test_retro_finals_mvps_and_playoff_extremes(engine):
    f = pd.read_sql("SELECT player_id, finals_mvp, po_ws_excess, mvp_any FROM features", engine).set_index("player_id")
    assert f.loc["russebi01", "finals_mvp"] == pytest.approx(6 * 0.6)    # no official award before 1969
    assert f.loc["ervinju01", "finals_mvp"] == pytest.approx(2 * 0.8)    # two ABA Playoffs MVPs, ABA-discounted
    assert f.loc["malonka01", "po_ws_excess"] < -5
    assert f.loc["jamesle01", "po_ws_excess"] > 5
    assert f.loc["rosede01", "mvp_any"] == 1


@needs_db
def test_title_counts(engine):
    f = pd.read_sql("SELECT player_id, rings, ring_equity FROM features", engine).set_index("player_id")
    assert f.loc["russebi01", "rings"] == 11
    assert f.loc["horryro01", "rings"] == 7
    assert f.loc["thompkl01", "rings"] == 4
    # a core piece but not the best player: much less equity per title than the leader
    assert f.loc["thompkl01", "ring_equity"] < f.loc["curryst01", "ring_equity"] / 2


@needs_out
def test_era_variable_is_capped_for_active_players():
    import classifier
    f = pd.read_csv(PROCESSED_DIR / "player_features.csv")
    cap = classifier.era_cap(f)
    assert 2005 < cap < 2020
    assert classifier.add_era(f[f["active"] == 1], cap)["era"].eq(cap).mean() > 0.99


def test_hof_score_scale():
    """0 = empty career, 100 = coin flip, and the points add up to the score."""
    import classifier
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.exponential(1.0, (400, len(classifier.FEATURES))), columns=classifier.FEATURES)
    y = (X.sum(axis=1) + rng.normal(0, 1, 400) > 9).astype(int)
    m = classifier.make_model().fit(X, y)
    pts = classifier.hof_score_points(m, X)
    assert pts["hof_score"].values == pytest.approx(pts.drop(columns="hof_score").sum(axis=1).values)
    zero = pd.DataFrame(np.zeros((1, len(classifier.FEATURES))), columns=classifier.FEATURES)
    assert classifier.hof_score_points(m, zero)["hof_score"].iloc[0] == 0
    # score maps exactly to probability: P = sigmoid(unit * (score/100 - 1)),
    # with -unit the log-odds of an empty career; so 100 is exactly 50%
    p0 = m.predict_proba(zero)[0, 1]
    unit = -np.log(p0 / (1 - p0))
    p = m.predict_proba(X[classifier.FEATURES])[:, 1]
    implied = 1 / (1 + np.exp(-unit * (pts["hof_score"].values / 100 - 1)))
    assert np.allclose(p, implied)


def test_simmons_rebase_slots_modern_players_in():
    """Simmons' 2010 order is kept; modern players take the slots the other lists give them."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_consensus as B
    sims = pd.DataFrame({"rank": [1, 2, 3], "player_id": ["a", "b", "c"]})
    modern = pd.Series({"m1": 2.0, "m2": 2.0})          # two moderns both around #2
    r, length = B.rebase_simmons(sims, modern, ["a", "b", "c"])
    assert r.to_dict() == {"a": 1, "b": 4, "c": 5} and length == 5
