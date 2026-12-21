"""Tests for the Elo rating helpers in sportsbot.features.elo.

Run with:  PYTHONPATH=src python -m pytest tests/ -q
"""

import pytest

from sportsbot.features.elo import HOME_ADVANTAGE, expected_result, result_score


def test_equal_teams_home_side_is_favoured_by_home_advantage():
    # Equal 1500 ratings: home advantage (+60) makes the expected
    # home result about 0.585, not 0.5.
    assert expected_result(1500, 1500) == pytest.approx(0.5855, abs=1e-3)


def test_stronger_home_team_has_higher_expected_result():
    assert expected_result(1700, 1500) > expected_result(1500, 1500)
    assert expected_result(1700, 1500) == pytest.approx(0.8171, abs=1e-3)


def test_expected_result_is_a_probability():
    for home, away in [(1200, 1800), (1500, 1500), (2000, 1000)]:
        assert 0.0 < expected_result(home, away) < 1.0


def test_result_score_maps_match_outcomes():
    assert result_score("H") == 1.0
    assert result_score("D") == 0.5
    assert result_score("A") == 0.0


def test_home_advantage_is_positive():
    assert HOME_ADVANTAGE > 0
