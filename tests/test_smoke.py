"""
tests/test_smoke.py

Smoke tests for the HOF projector pipeline.

These verify that core logic functions return correct shapes and values
without requiring the full database to be populated. Run with:

    pytest tests/
"""

import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, "src")

from constants import AWARD_WEIGHTS, NBA_CHAMPIONS, FINALS_OPPONENTS, FINALS_MVP
from features import (
    best_consecutive_window,
    window_averages,
    compute_defensive_score,
    compute_championship_scores,
)


# ---------------------------------------------------------------------------
# constants.py
# ---------------------------------------------------------------------------

class TestConstants:
    def test_award_weights_keys(self):
        required = {"MVP", "Finals_MVP", "DPOY", "All_NBA_1", "All_Star"}
        assert required.issubset(AWARD_WEIGHTS.keys())

    def test_award_weights_ordering(self):
        # MVP should outweigh All-Star — sanity check on relative magnitudes
        assert AWARD_WEIGHTS["MVP"] > AWARD_WEIGHTS["All_Star"]
        assert AWARD_WEIGHTS["All_NBA_1"] > AWARD_WEIGHTS["All_NBA_3"]

    def test_nba_champions_coverage(self):
        # Should cover from at least 1947 through 2024
        assert min(NBA_CHAMPIONS.keys()) <= 1947
        assert max(NBA_CHAMPIONS.keys()) >= 2024

    def test_finals_opponents_symmetry(self):
        # Every champion season should have a known Finals opponent
        missing = set(NBA_CHAMPIONS.keys()) - set(FINALS_OPPONENTS.keys())
        assert not missing, f"Missing Finals opponents for seasons: {missing}"

    def test_finals_mvp_no_duplicate_seasons(self):
        # Each season can only have one Finals MVP winner
        assert len(FINALS_MVP) == len(set(FINALS_MVP.keys()))


# ---------------------------------------------------------------------------
# features.py — best_consecutive_window
# ---------------------------------------------------------------------------

def make_seasons(vorps, start_season=2010):
    """Helper: build a minimal player-seasons DataFrame."""
    return pd.DataFrame({
        "season": range(start_season, start_season + len(vorps)),
        "vorp":   vorps,
        "g":      [70] * len(vorps),
    })


class TestBestConsecutiveWindow:
    def test_returns_best_3_window(self):
        seasons = make_seasons([1, 5, 6, 7, 2, 1])
        window = best_consecutive_window(seasons, n=3)
        assert window["vorp"].sum() == pytest.approx(18.0)

    def test_fewer_seasons_than_window(self):
        seasons = make_seasons([4, 5])
        window = best_consecutive_window(seasons, n=7)
        # Should return all available seasons, not crash
        assert len(window) == 2

    def test_gap_is_skipped(self):
        # A gap of >2 years should not be selected as a window
        seasons = pd.DataFrame({
            "season": [2010, 2011, 2015, 2016, 2017],
            "vorp":   [1,    1,    10,   10,   10],
            "g":      [70] * 5,
        })
        window = best_consecutive_window(seasons, n=3)
        assert all(window["season"] >= 2015)

    def test_empty_input_returns_empty(self):
        seasons = pd.DataFrame(columns=["season", "vorp", "g"])
        window = best_consecutive_window(seasons, n=3)
        assert window.empty


# ---------------------------------------------------------------------------
# features.py — window_averages
# ---------------------------------------------------------------------------

class TestWindowAverages:
    def test_weighted_by_games(self):
        window = pd.DataFrame({
            "g":          [10, 90],
            "pts_per75":  [20.0, 10.0],
            "vorp":       [1.0, 2.0],
            "ws":         [2.0, 4.0],
        })
        avgs = window_averages(window)
        # 90-game season should dominate the weighted average
        assert avgs["pts_per75"] < 12.0

    def test_empty_returns_empty_dict(self):
        assert window_averages(pd.DataFrame()) == {}

    def test_vorp_sum_is_total(self):
        window = pd.DataFrame({
            "g":    [50, 50],
            "vorp": [3.0, 4.0],
            "ws":   [5.0, 6.0],
        })
        avgs = window_averages(window)
        assert avgs["vorp_sum"] == pytest.approx(7.0)


# ---------------------------------------------------------------------------
# features.py — compute_defensive_score
# ---------------------------------------------------------------------------

class TestDefensiveScore:
    def test_positive_dbpm_amplifies_blocks(self):
        good_defender = pd.DataFrame({
            "dbpm":      [3.0],
            "blk_per75": [4.0],
            "stl_per75": [2.0],
        })
        bad_defender = pd.DataFrame({
            "dbpm":      [-2.0],
            "blk_per75": [4.0],
            "stl_per75": [2.0],
        })
        assert compute_defensive_score(good_defender) > compute_defensive_score(bad_defender)

    def test_empty_returns_zero(self):
        assert compute_defensive_score(pd.DataFrame()) == 0.0


# ---------------------------------------------------------------------------
# features.py — compute_championship_scores (unit, no DB)
# ---------------------------------------------------------------------------

class TestChampionshipScores:
    def test_higher_vorp_share_scores_higher(self):
        # Player A has more VORP on the same championship team — should score higher
        seasons = pd.DataFrame({
            "player_id": ["player_a", "player_b"],
            "season":    [1991, 1991],
            "team":      ["CHI", "CHI"],
            "vorp":      [8.0, 2.0],
        })
        scores = compute_championship_scores(seasons)
        a_score = scores[scores["player_id"] == "player_a"]["championship_score"].values[0]
        b_score = scores[scores["player_id"] == "player_b"]["championship_score"].values[0]
        assert a_score > b_score

    def test_non_champion_team_not_scored(self):
        seasons = pd.DataFrame({
            "player_id": ["player_x"],
            "season":    [1991],
            "team":      ["LAL"],   # LA lost to Chicago in 1991
            "vorp":      [5.0],
        })
        scores = compute_championship_scores(seasons)
        assert "player_x" not in scores["player_id"].values
