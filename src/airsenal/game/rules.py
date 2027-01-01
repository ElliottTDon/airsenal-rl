"""
The FPL rules that change from season to season.

`rules_for` gives the rules of any season, so that a past season is replayed as it was
really played. To add a rule change, add an entry to `_RULES_FROM` if it lasts, or to
`_ONE_OFF_EVENTS` if it is only for some gameweeks of one season. Rules that have been
the same in every season we have data for are in `scoring.py`, and chips in `chips.py`.

Points for defensive contributions started in 25/26. They need no entry here, as
earlier seasons have none recorded, so none are predicted or awarded.

Sources:
    24/25: https://www.premierleague.com/en/news/4058895
    25/26: https://www.premierleague.com/en/news/4362102
    22/23: https://www.premierleague.com/news/2667633
    19/20: https://www.fantasyfootballscout.co.uk/2020/06/08/fpl-relaunches-with-unlimited-transfers-for-all-managers
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cache
from typing import Any

from airsenal.game.enums import Position
from airsenal.game.scoring import MAX_FREE_TRANSFERS, SQUAD_SIZE, points_for_goal
from airsenal.game.season import CURRENT_SEASON, season_str_to_year


@dataclass(frozen=True)
class SeasonRules:
    """The rules of one season. The defaults are the most recent rules."""

    max_free_transfers: int = MAX_FREE_TRANSFERS
    # Whether saved transfers are kept after a wildcard or free hit, rather than
    # going back to one.
    rebuild_keeps_free_transfers: bool = True
    points_for_goal: Mapping[str, int] = field(
        default_factory=lambda: dict(points_for_goal)
    )
    # Gameweeks in which everyone could make any number of transfers for free
    unlimited_transfer_gameweeks: frozenset[int] = frozenset()
    # Gameweeks in which everyone is given at least this many free transfers
    free_transfer_top_ups: Mapping[int, int] = field(default_factory=dict)

    def has_unlimited_transfers(self, gameweek: int | None) -> bool:
        return gameweek in self.unlimited_transfer_gameweeks

    def with_events(self, free_transfers: int, gameweek: int) -> int:
        """
        The free transfers for `gameweek`, after any one-off event in it.

        With unlimited transfers this is the size of the squad, as no more can be used.
        """
        if self.has_unlimited_transfers(gameweek):
            return SQUAD_SIZE
        return max(free_transfers, self.free_transfer_top_ups.get(gameweek, 0))

    def free_transfers_after(
        self,
        n_transfers: int,
        prev_free_transfers: int,
        gameweek: int | None = None,
        *,
        rebuilds_squad: bool = False,
    ) -> int:
        """
        How many free transfers there are the gameweek after making `n_transfers`.

        One is added each gameweek, up to the maximum, and there is always at least one.

        Args:
            gameweek: The gameweek the transfers are made in. One-off events are
                ignored if this is None.
            rebuilds_squad: True for a wildcard or free hit.
        """
        if self.has_unlimited_transfers(gameweek):
            # assumed to be like a wildcard at the time, as no source says
            free_transfers = 1
        elif rebuilds_squad:
            free_transfers = (
                prev_free_transfers if self.rebuild_keeps_free_transfers else 1
            )
        else:
            free_transfers = max(
                1, min(self.max_free_transfers, 1 + prev_free_transfers - n_transfers)
            )
        if gameweek is None:
            return free_transfers
        return self.with_events(free_transfers, gameweek + 1)


# The first season of each set of rules, oldest first. The first is used for every
# earlier season too.
_RULES_FROM: list[tuple[str, SeasonRules]] = [
    (
        "1617",
        SeasonRules(
            max_free_transfers=2,
            rebuild_keeps_free_transfers=False,
            points_for_goal={**points_for_goal, Position.GKP: 6},
        ),
    ),
    ("2425", SeasonRules()),
]

# These are not carried over to the next season. Gameweeks are numbered as in the
# database, where the 19/20 restart is gameweek 39 rather than "30+".
_ONE_OFF_EVENTS: dict[str, dict[str, Any]] = {
    # the restart after Covid
    "1920": {"unlimited_transfer_gameweeks": frozenset({39})},
    # the World Cup
    "2223": {"unlimited_transfer_gameweeks": frozenset({17})},
    # the Africa Cup of Nations
    "2526": {"free_transfer_top_ups": {16: 5}},
}


@cache
def rules_for(season: str) -> SeasonRules:
    """The rules a season was played under. Future seasons have the latest rules."""
    year = season_str_to_year(season)
    rules = _RULES_FROM[0][1]
    for first_season, new_rules in _RULES_FROM:
        if season_str_to_year(first_season) <= year:
            rules = new_rules
    return replace(rules, **_ONE_OFF_EVENTS.get(season, {}))


CURRENT_RULES = rules_for(CURRENT_SEASON)
