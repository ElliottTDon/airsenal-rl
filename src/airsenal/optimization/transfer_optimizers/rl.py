"""
Chooses this gameweek's transfers with a trained reinforcement learning policy.

The policy only decides what to do in the first gameweek, as in training it always saw
new predictions before each one. The rest of the plan makes no transfers.

It doesn't play chips, and needs the "rl" extra to be installed. See
docs/reinforcement-learning.md for how to train one.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from airsenal.core.logging import get_logger
from airsenal.core.lookup import ConfigError
from airsenal.db.models import Player
from airsenal.db.queries.players import list_players, require_player
from airsenal.db.session import get_session
from airsenal.game.scoring import SQUAD_SIZE
from airsenal.optimization.moves import (
    GameweekMove,
    calc_free_transfers,
    calc_points_hit,
)
from airsenal.optimization.plan import Plan, TransferSearchResult, baseline_plan
from airsenal.optimization.protocols import TransferSearchRequest
from airsenal.optimization.rl.data import rl_dir, view_from_database
from airsenal.optimization.rl.game import (
    N_CANDIDATES,
    N_FEATURES,
    SLOT_POSITIONS,
    GameweekView,
    SquadState,
    candidate_transfers,
    make_transfer,
    observe,
)
from airsenal.squad.player import CandidateCache
from airsenal.squad.squad import Squad, SquadError

if TYPE_CHECKING:
    from stable_baselines3 import PPO

logger = get_logger(__name__)


def default_policy_path() -> Path:
    return rl_dir() / "transfer_policy.zip"


def load_policy(path: Path) -> "PPO":
    """Load a trained policy. Only load files you trust, as they can run code."""
    if not path.exists():
        msg = f"There is no trained policy at {path}. Run `airsenal rl train` first."
        raise ConfigError(msg)
    try:
        from stable_baselines3 import PPO  # noqa: PLC0415
    except ImportError as e:
        msg = "The rl transfer optimizer needs an extra: run `uv sync --extra rl`"
        raise ConfigError(msg) from e
    model = PPO.load(path, device="cpu")
    if model.observation_space.shape != (N_FEATURES,):
        msg = (
            f"The policy at {path} was trained by a different version of AIrsenal. "
            "Run `airsenal rl train` again."
        )
        raise ConfigError(msg)
    return model


@dataclass(frozen=True)
class RLConfig:
    """Settings for the reinforcement learning optimizer."""

    # None means the file `airsenal rl train` writes by default
    policy_path: Path | None = None


class RLOptimizer:
    """Chooses transfers with a trained policy, rather than by searching."""

    def __init__(self, config: RLConfig | None = None) -> None:
        self.config = config if config is not None else RLConfig()

    def search(self, request: TransferSearchRequest) -> TransferSearchResult:
        if any(
            chips.chip_to_play is not None or chips.chips_allowed
            for chips in map(request.chip_schedule.for_gameweek, request.gameweeks)
        ):
            msg = "The rl transfer optimizer does not play chips: turn them off"
            raise ConfigError(msg)
        model = load_policy(self.config.policy_path or default_policy_path())
        players, view = _players_and_view(request)
        state = _state_from_squad(request, players)
        gameweek = request.gameweeks[0]
        unlimited = request.rules.has_unlimited_transfers(gameweek)
        limit = SQUAD_SIZE if unlimited else request.constraints.max_opt_transfers
        while state.n_transfers < limit:
            candidates = candidate_transfers(state, view)
            observation = observe(state, view, candidates, gameweek, request.rules)
            action, _ = model.predict(observation, deterministic=True)
            choice = int(action) - 1
            if choice < 0 and _must_transfer(request, state):
                logger.info("Making a transfer, as a free one would be lost otherwise")
                choice = 0
            if not 0 <= choice < min(len(candidates), N_CANDIDATES):
                break
            after = make_transfer(state, view, candidates, choice)
            max_hit = request.constraints.max_total_hit
            if max_hit is not None and after.points_hit > max_hit:
                break
            state = after

        bought = [players[state.players[slot]] for slot in state.changed]
        sold = [players[row] for row in state.sold]
        return _result(request, sold, bought)


def _must_transfer(request: TransferSearchRequest, state: SquadState) -> bool:
    """Whether to make a transfer whatever the policy says; see `--allow-unused`."""
    constraints = request.constraints
    return (
        not constraints.allow_unused_transfers
        and state.n_transfers == 0
        and state.free_transfers == request.rules.max_free_transfers
    )


def _players_and_view(
    request: TransferSearchRequest,
) -> tuple[list[Player], GameweekView]:
    """Everyone who can be bought or is in the squad, and what is known about them."""
    dbsession = get_session()
    gameweek, season = request.gameweeks[0], request.season
    players = list_players(gameweek=gameweek, season=season, dbsession=dbsession)
    listed = {player.player_id for player in players}
    # anyone who has left the league, but is still in the squad
    left = [
        require_player(int(p.player_id), dbsession)
        for p in request.starting_squad.players
        if p.player_id not in listed
    ]
    everyone = [*players, *left]
    view = view_from_database(
        everyone,
        tag=request.tag,
        gameweeks=request.gameweeks,
        season=season,
        dbsession=dbsession,
    )
    can_buy = np.array([player.player_id in listed for player in everyone])
    return everyone, replace(view, can_buy=can_buy)


def _state_from_squad(
    request: TransferSearchRequest, players: list[Player]
) -> SquadState:
    """The starting squad as rows of `players`, sorted by position."""
    row_of = {player.player_id: row for row, player in enumerate(players)}
    squad = request.starting_squad
    order = [
        p
        for position in squad.num_position
        for p in squad.players
        if p.position == position
    ]
    if len(order) != len(SLOT_POSITIONS):
        msg = f"The starting squad has {len(order)} players"
        raise SquadError(msg)
    return SquadState(
        players=np.array([row_of[int(p.player_id)] for p in order], dtype=np.int64),
        purchase_price=np.array([p.purchase_price for p in order], dtype=np.int64),
        bank=squad.budget,
        free_transfers=request.num_free_transfers,
    )


def _transfer(
    squad: Squad, sold: list[Player], bought: list[Player], gameweek: int
) -> Squad:
    """The squad after the transfers, made in order with the usual checks."""
    squad = squad.copy()
    candidates = CandidateCache(gameweek, squad.season)
    for player_out, player_in in zip(sold, bought, strict=True):
        removed = squad.remove_player(player_out.player_id, gameweek=gameweek)
        if not removed or not squad.add_player(
            candidates.get(player_in), gameweek=gameweek
        ):
            msg = f"The policy made an illegal transfer: {player_out} to {player_in}"
            raise SquadError(msg)
    return squad


def _result(
    request: TransferSearchRequest, sold: list[Player], bought: list[Player]
) -> TransferSearchResult:
    """The plan that makes these transfers in the first gameweek, and then none."""
    gameweeks, sub_weights = request.gameweeks, request.scoring.sub_weights
    baseline = baseline_plan(
        request.starting_squad, gameweeks, request.tag, sub_weights=sub_weights
    )
    squad = _transfer(request.starting_squad, sold, bought, gameweeks[0])
    held = baseline_plan(squad, gameweeks, request.tag, sub_weights=sub_weights)
    move = GameweekMove(len(sold))
    hit = calc_points_hit(move, request.num_free_transfers)
    first = held.outcomes[0]
    outcomes = [
        replace(
            first,
            move=move,
            points=first.points - hit * first.discount_factor,
            points_hit=hit,
            players_in=tuple(player.player_id for player in bought),
            players_out=tuple(player.player_id for player in sold),
        ),
        *held.outcomes[1:],
    ]
    free_transfers = request.num_free_transfers
    for i, outcome in enumerate(outcomes):
        free_transfers = calc_free_transfers(
            outcome.move, free_transfers, outcome.gameweek, request.rules
        )
        outcomes[i] = replace(outcome, free_transfers=free_transfers)
    plan = Plan(root_gameweek=gameweeks[0], outcomes=tuple(outcomes))
    # the policy's plan is used even if the baseline is predicted to score more
    return TransferSearchResult(
        best=plan, baseline=baseline, considered=(plan, baseline)
    )
