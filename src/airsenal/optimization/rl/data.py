"""Reading what the policy needs from the database, for training and for real runs."""

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from airsenal.core.console import track
from airsenal.core.env import airsenal_home
from airsenal.core.logging import get_logger
from airsenal.core.lookup import ConfigError
from airsenal.db.models import Fixture, Player, PlayerPrediction, PlayerScore
from airsenal.db.queries.fixtures import get_fixtures_for_gameweeks
from airsenal.db.queries.gameweeks import get_gameweeks_array, get_max_gameweek
from airsenal.db.queries.players import list_players
from airsenal.optimization.rl.game import (
    HORIZON,
    POSITIONS,
    BoolArray,
    FloatArray,
    GameweekView,
    IntArray,
    SeasonData,
)
from airsenal.prediction.protocols import PointsModel
from airsenal.prediction.run import make_predictedscore_table

logger = get_logger(__name__)


def rl_dir() -> Path:
    """Where prepared seasons and trained policies are saved, created if needed."""
    directory = airsenal_home() / "rl"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def season_file(season: str) -> Path:
    return rl_dir() / f"season_{season}.npz"


def save_season(data: SeasonData, path: Path) -> None:
    np.savez_compressed(path, allow_pickle=False, **_arrays(data))


def _arrays(data: SeasonData) -> dict[str, np.ndarray]:
    """The arrays (and the season's name) in `data`, by field name."""
    return {
        name: np.asarray(getattr(data, name))
        for name in SeasonData.__dataclass_fields__
    }


def load_season(season: str) -> SeasonData:
    """Load a season saved by `prepare_season`."""
    path = season_file(season)
    if not path.exists():
        msg = (
            f"Season {season} has not been prepared. "
            f"Run `airsenal rl prepare --season {season}` first."
        )
        raise ConfigError(msg)
    with np.load(path, allow_pickle=False) as arrays:
        fields = {name: arrays[name] for name in SeasonData.__dataclass_fields__}
    fields["season"] = str(fields["season"])
    return SeasonData(**fields)


def _expected_points(
    player_ids: Sequence[int],
    *,
    tag: str,
    gameweeks: Sequence[int],
    season: str,
    dbsession: Session,
) -> FloatArray:
    """Predicted points, by player and gameweek ahead; zero after the last gameweek."""
    rows = dbsession.execute(
        select(
            PlayerPrediction.player_id,
            Fixture.gameweek,
            PlayerPrediction.predicted_points,
        )
        .join(Fixture, PlayerPrediction.fixture_id == Fixture.fixture_id)
        .where(PlayerPrediction.tag == tag, Fixture.season == season)
    )
    row_of = {player_id: i for i, player_id in enumerate(player_ids)}
    column_of = {gameweek: i for i, gameweek in enumerate(gameweeks[:HORIZON])}
    expected = np.zeros((len(player_ids), HORIZON))
    for player_id, gameweek, points in rows:
        if player_id in row_of and gameweek in column_of:
            expected[row_of[player_id], column_of[gameweek]] += points
    return expected


def _prices_and_teams(
    players: Sequence[Player], *, team_ids: dict[str, int], gameweek: int, season: str
) -> tuple[IntArray, IntArray]:
    """Every player's price and team in a gameweek. Adds new teams to `team_ids`."""
    prices = [player.price(gameweek, season) for player in players]
    teams = [
        team_ids.setdefault(player.team(gameweek, season) or "", len(team_ids))
        for player in players
    ]
    return np.array(prices, dtype=np.int64), np.array(teams, dtype=np.int64)


def _positions(players: Sequence[Player], season: str) -> IntArray:
    positions = []
    for player in players:
        position = player.position(season)
        if position is None:
            msg = f"{player} has no position in season {season}"
            raise ValueError(msg)
        positions.append(POSITIONS.index(position))
    return np.array(positions, dtype=np.int64)


def view_from_database(
    players: Sequence[Player],
    *,
    tag: str,
    gameweeks: Sequence[int],
    season: str,
    dbsession: Session,
) -> GameweekView:
    """The players as they are before the first of `gameweeks`, all of them buyable."""
    price, team = _prices_and_teams(
        players, team_ids={}, gameweek=gameweeks[0], season=season
    )
    return GameweekView(
        position=_positions(players, season),
        team=team,
        price=price,
        expected=_expected_points(
            [player.player_id for player in players],
            tag=tag,
            gameweeks=gameweeks,
            season=season,
            dbsession=dbsession,
        ),
        can_buy=np.ones(len(players), dtype=bool),
    )


def _prediction_tag(
    gameweeks: list[int],
    season: str,
    points_model: PointsModel | None,
    dbsession: Session,
) -> str:
    """
    The tag of the predictions for these gameweeks, making them if there are none.

    Gameweeks without any matches, which are in the 19/20 and 22/23 seasons, are left
    out as there is nothing to predict. If that is all of them, no predictions have the
    tag.
    """
    prefix = f"RL_{season}_GW{gameweeks[0]:02d}_"
    existing = dbsession.scalars(
        select(PlayerPrediction.tag)
        .where(PlayerPrediction.tag.startswith(prefix, autoescape=True))
        .limit(1)
    ).first()
    if existing is not None:
        return existing
    with_matches = [
        gameweek
        for gameweek in gameweeks
        if get_fixtures_for_gameweeks([gameweek], season, dbsession)
    ]
    if not with_matches:
        return prefix
    return make_predictedscore_table(
        gameweeks=with_matches,
        season=season,
        tag_prefix=prefix,
        points_model=points_model,
        dbsession=dbsession,
    )


def _actual(
    player_ids: Sequence[int], gameweeks: Sequence[int], season: str, dbsession: Session
) -> tuple[IntArray, IntArray]:
    """The actual points and minutes of every player, by gameweek and player."""
    rows = dbsession.execute(
        select(
            PlayerScore.player_id,
            Fixture.gameweek,
            func.sum(PlayerScore.points),
            func.sum(PlayerScore.minutes),
        )
        .join(Fixture, PlayerScore.fixture_id == Fixture.fixture_id)
        .where(Fixture.season == season)
        .group_by(PlayerScore.player_id, Fixture.gameweek)
    )
    scores: dict[tuple[int, int], tuple[int, int]] = defaultdict(lambda: (0, 0))
    for player_id, gameweek, points, minutes in rows:
        if gameweek is not None:
            scores[player_id, gameweek] = (points, minutes)
    table = np.array(
        [
            [scores[player_id, gameweek] for player_id in player_ids]
            for gameweek in gameweeks
        ],
        dtype=np.int64,
    )
    return table[..., 0], table[..., 1]


def prepare_season(
    points_model: PointsModel | None = None,
    *,
    season: str,
    dbsession: Session,
) -> SeasonData:
    """
    Predict every gameweek of a past season, and save it with what happened.

    Each gameweek is predicted using only data from before it, like in a replay. This
    takes about half a minute per gameweek. Predictions already in the database from an
    earlier call are used again, so it can be stopped and restarted.
    """
    gameweeks = list(range(1, get_max_gameweek(season, dbsession=dbsession) + 1))
    expected_by_gameweek: list[tuple[str, list[int]]] = []
    for gameweek in track(gameweeks, description=f"Predicting {season}"):
        window = get_gameweeks_array(
            HORIZON, gameweek_start=gameweek, season=season, dbsession=dbsession
        )
        tag = _prediction_tag(window, season, points_model, dbsession)
        expected_by_gameweek.append((tag, window))

    listed = [
        {
            p.player_id: p
            for p in list_players(gameweek=gameweek, season=season, dbsession=dbsession)
        }
        for gameweek in gameweeks
    ]
    by_id = {pid: player for players in listed for pid, player in players.items()}
    player_ids = sorted(by_id)
    players = [by_id[pid] for pid in player_ids]
    team_ids: dict[str, int] = {}
    prices, teams, expected, can_buy = [], [], [], []
    for gameweek, in_game, (tag, window) in zip(
        gameweeks, listed, expected_by_gameweek, strict=True
    ):
        price, team = _prices_and_teams(
            players, team_ids=team_ids, gameweek=gameweek, season=season
        )
        prices.append(price)
        teams.append(team)
        expected.append(
            _expected_points(
                player_ids,
                tag=tag,
                gameweeks=window,
                season=season,
                dbsession=dbsession,
            )
        )
        buyable: BoolArray = np.array([pid in in_game for pid in player_ids])
        can_buy.append(buyable)
    points, minutes = _actual(player_ids, gameweeks, season, dbsession)
    data = SeasonData(
        season=season,
        gameweeks=np.array(gameweeks, dtype=np.int64),
        player_ids=np.array(player_ids, dtype=np.int64),
        position=_positions(players, season),
        team=np.stack(teams),
        price=np.stack(prices),
        expected=np.stack(expected),
        can_buy=np.stack(can_buy),
        points=points,
        minutes=minutes,
    )
    path = season_file(season)
    save_season(data, path)
    logger.info("Saved season %s to %s", season, path)
    return data
