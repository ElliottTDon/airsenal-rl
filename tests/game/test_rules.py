"""
The rules of each past season, checked against what FPL recorded that season.

AIrsenal's own entry has the points FPL took off for its transfers every gameweek since
20/21, which the rules must reproduce.
"""

import json

import pytest

from airsenal.core.data_files import data_file
from airsenal.game.enums import Position
from airsenal.game.mappings import chips_by_api_name
from airsenal.game.rules import CURRENT_RULES, SeasonRules, rules_for
from airsenal.game.scoring import POINTS_HIT_COST, SQUAD_SIZE
from airsenal.game.season import CURRENT_SEASON, get_next_season

ENTRY_SEASONS = ["2021", "2122", "2223", "2324", "2425", "2526"]


def wrong_hits(season: str, rules: SeasonRules) -> list[int]:
    """Gameweeks where `rules` give a different hit to the one FPL took off."""
    history = json.loads(data_file(f"airsenal_history_{season}.json").read_text())
    rebuilt = {
        chip["event"]
        for chip in history["chips"]
        if (known := chips_by_api_name.get(chip["name"])) and known.rebuilds_squad
    }
    first, *entries = history["current"]
    free_transfers = rules.with_events(1, first["event"] + 1)
    wrong = []
    for entry in entries:
        gameweek, n_transfers = entry["event"], entry["event_transfers"]
        rebuilds = gameweek in rebuilt
        hit = 0 if rebuilds else POINTS_HIT_COST * max(0, n_transfers - free_transfers)
        if hit != entry["event_transfers_cost"]:
            wrong.append(gameweek)
        free_transfers = rules.free_transfers_after(
            n_transfers, free_transfers, gameweek, rebuilds_squad=rebuilds
        )
    return wrong


@pytest.mark.parametrize("season", ENTRY_SEASONS)
def test_rules_reproduce_the_hits_fpl_took_off(season):
    assert wrong_hits(season, rules_for(season)) == []


@pytest.mark.parametrize(("season", "gameweek"), [("2223", 17), ("2526", 16)])
def test_one_off_events_are_needed_to_reproduce_hits(season, gameweek):
    """The test above would fail without them, so does check them."""
    assert gameweek in wrong_hits(season, SeasonRules())


@pytest.mark.parametrize(
    ("season", "expected"),
    [("1516", 2), ("1617", 2), ("2324", 2), ("2425", 5), ("2526", 5)],
)
def test_most_free_transfers_that_can_be_saved(season, expected):
    free_transfers = 1
    for _ in range(10):
        free_transfers = rules_for(season).free_transfers_after(0, free_transfers)
    assert free_transfers == expected


@pytest.mark.parametrize(("season", "expected"), [("2324", 1), ("2425", 2)])
def test_free_transfers_after_wildcard(season, expected):
    got = rules_for(season).free_transfers_after(12, 2, 8, rebuilds_squad=True)
    assert got == expected


@pytest.mark.parametrize(("season", "gameweek"), [("1920", 39), ("2223", 17)])
def test_unlimited_transfers(season, gameweek):
    rules = rules_for(season)
    assert rules.free_transfers_after(1, 1, gameweek - 1) == SQUAD_SIZE
    assert rules.free_transfers_after(9, SQUAD_SIZE, gameweek) == 1


def test_top_up_even_after_using_every_transfer():
    rules = rules_for("2526")
    assert rules.free_transfers_after(1, 1, 14) == 1
    assert rules.free_transfers_after(1, 1, 15) == 5
    assert rules.free_transfers_after(2, 5, 16) == 4


def test_one_off_events_are_not_carried_over():
    rules = rules_for("2627")
    assert rules == SeasonRules()
    assert rules_for(get_next_season(CURRENT_SEASON)) == CURRENT_RULES


@pytest.mark.parametrize(("season", "expected"), [("2021", 6), ("2425", 10)])
def test_points_for_goalkeeper_goal(season, expected):
    assert rules_for(season).points_for_goal[Position.GKP] == expected
