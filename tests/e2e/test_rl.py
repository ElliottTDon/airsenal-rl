"""
Tests for the reinforcement learning transfer policy, using the small test database.

The most important ones check that the fast version of the game in
`optimization/rl/game.py` has the same rules as `Squad`, as otherwise the policy would
be trained to play a different game.
"""

from dataclasses import replace

import numpy as np
import pytest

from airsenal.core.lookup import ConfigError
from airsenal.game.enums import Chip
from airsenal.game.rules import rules_for
from airsenal.optimization.moves import ChipSchedule
from airsenal.optimization.protocols import (
    TransferConstraints,
    TransferSearchRequest,
)
from airsenal.optimization.rl import data as rl_data
from airsenal.optimization.rl.game import (
    HORIZON,
    N_CANDIDATES,
    SquadBuilder,
    actual_points,
    candidate_transfers,
    make_transfer,
    observe,
    sell_prices,
    squad_points,
)
from airsenal.optimization.squad_score import (
    get_discounted_squad_score,
)
from airsenal.optimization.transfer_optimizers import build_transfer_optimizer
from airsenal.optimization.transfer_optimizers.rl import (
    RLConfig,
    RLOptimizer,
    load_policy,
)
from airsenal.prediction.protocols import PointsPrediction
from airsenal.squad.squad import Squad, SubWeights
from tests.e2e.conftest import PAST_SEASONS

pytest.importorskip("stable_baselines3")

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO

from airsenal.optimization.rl.env import (
    END_GAMEWEEK,
    REWARD_SCALE,
    TransferEnv,
)
from airsenal.optimization.rl.training import (
    BASELINES,
    TrainingConfig,
    evaluate_policy,
    train_policy,
    trained_policy,
)

SEASON = PAST_SEASONS[-1]


class RandomPointsModel:
    """Predicts random points, so that no two players are predicted the same."""

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.n_fits = 0

    def fit(self, request):  # noqa: ARG002
        self.n_fits += 1
        return self

    def predict(self, request):  # noqa: ARG002
        return PointsPrediction(expected_points=float(self.rng.uniform(0, 8)))


@pytest.fixture(scope="module")
def rl_home(tmp_path_factory):
    path = tmp_path_factory.mktemp("rl")
    patch = pytest.MonkeyPatch()
    patch.setattr(rl_data, "rl_dir", lambda: path)
    yield path
    patch.undo()


@pytest.fixture(scope="module")
def data(pipeline_db, rl_home):
    return rl_data.prepare_season(
        RandomPointsModel(), season=SEASON, dbsession=pipeline_db
    )


@pytest.fixture
def rng():
    return np.random.default_rng(1)


def real_squad(state, data, gameweek):
    """The same squad as `state`, as a `Squad`."""
    squad = Squad(season=data.season)
    for row, price in zip(state.players, state.purchase_price, strict=True):
        added = squad.add_player(
            int(data.player_ids[row]), price=int(price), gameweek=gameweek
        )
        assert added, "the fast version made a squad that Squad does not allow"
    assert squad.is_complete()
    squad.budget = state.bank
    return squad


def tag_for(gameweek, dbsession):
    window = list(range(gameweek, min(gameweek + HORIZON, 9)))
    return rl_data._prediction_tag(window, SEASON, None, dbsession), window


# --------------------------- the same rules as Squad ---------------------------


@pytest.mark.parametrize("gameweek", [1, 4, 8])
def test_scores_match_squad(data, pipeline_db, rng, gameweek):
    """The predicted and actual points of a squad are the same as `Squad` gives."""
    index = gameweek - 1
    view = data.view(index)
    tag, window = tag_for(gameweek, pipeline_db)
    for _ in range(5):
        state = SquadBuilder(noise=1.0).build(view, rng)
        fast = squad_points(view.expected[state.players].T)
        for ahead, future_gameweek in enumerate(window):
            # Use a new squad each time, as `Squad` counts the captain from the last
            # lineup twice when it chooses the next one, so may not find the best.
            squad = real_squad(state, data, gameweek)
            assert fast[ahead] == pytest.approx(
                get_discounted_squad_score(
                    squad, [future_gameweek], tag, sub_weights=SubWeights()
                )
            )
        squad = real_squad(state, data, gameweek)
        squad.optimize_lineup(tag, gameweek)
        assert actual_points(state, data, index) == squad.get_actual_points(
            gameweek, SEASON
        )


def test_absent_players_are_substituted_like_squad(data, pipeline_db, rng, monkeypatch):
    """Substitutes and the vice-captain are used in the same way as in `Squad`."""
    gameweek, index = 3, 2
    minutes = data.minutes.copy()
    # about a third of players don't play; the test database has everyone playing
    minutes[index] *= rng.random(minutes.shape[1]) > 0.35
    points = rng.integers(1, 15, size=data.points.shape)
    changed = replace(data, minutes=minutes, points=points)
    row_of = {int(pid): row for row, pid in enumerate(data.player_ids)}

    class Score:
        def __init__(self, player_id):
            self.minutes = int(minutes[index, row_of[player_id]])
            self.points = int(points[index, row_of[player_id]])

    monkeypatch.setattr(
        "airsenal.squad.squad.get_playerscores_for_player_gameweek",
        lambda player_id, *_: [Score(player_id)],
    )
    tag, _ = tag_for(gameweek, pipeline_db)
    n_absent = 0
    for _ in range(20):
        state = SquadBuilder(noise=1.0).build(data.view(index), rng)
        n_absent += int((minutes[index, state.players] == 0).sum())
        squad = real_squad(state, data, gameweek)
        squad.optimize_lineup(tag, gameweek)
        assert actual_points(state, changed, index) == squad.get_actual_points(
            gameweek, SEASON
        )
    assert n_absent > 0


def test_transfers_are_legal_and_priced_like_squad(data, rng):
    """`Squad` allows every candidate transfer, and has the same bank afterwards."""
    view = data.view(1)
    state = SquadBuilder().build(view, rng)
    # some players have changed price since they were bought
    state = replace(state, purchase_price=state.purchase_price - rng.integers(0, 4, 15))
    candidates = candidate_transfers(state, view)
    assert len(candidates) > 0
    for choice in range(len(candidates)):
        after = make_transfer(state, view, candidates, choice)
        squad = real_squad(state, data, 2)
        player_out = int(data.player_ids[state.players[candidates.slots[choice]]])
        player_in = int(data.player_ids[candidates.players[choice]])
        assert squad.remove_player(player_out, gameweek=2)
        assert squad.add_player(player_in, gameweek=2)
        assert squad.budget == after.bank


def test_gain_is_change_in_score(data, rng):
    view = data.view(0)
    state = SquadBuilder(noise=1.0).build(view, rng)
    candidates = candidate_transfers(state, view)
    before = squad_points(view.expected[state.players].T)
    after = make_transfer(state, view, candidates, 0)
    change = squad_points(view.expected[after.players].T) - before
    assert candidates.gain_now[0] == pytest.approx(change[0])
    assert (np.diff(candidates.gain) <= 0).all(), "best transfer should be first"


def test_player_transferred_this_gameweek_is_left_alone(data, rng):
    view = data.view(0)
    state = SquadBuilder(noise=1.0).build(view, rng)
    after = make_transfer(state, view, candidate_transfers(state, view), 0)
    candidates = candidate_transfers(after, view)
    assert after.changed[0] not in candidates.slots
    assert after.sold[0] not in candidates.players


def test_price_rise_is_halved(data, rng):
    view = data.view(0)
    state = SquadBuilder().build(view, rng)
    now = view.price[state.players]
    risen = replace(state, purchase_price=now - 3)
    fallen = replace(state, purchase_price=now + 3)
    np.testing.assert_array_equal(sell_prices(risen, view), now - 2)
    np.testing.assert_array_equal(sell_prices(fallen, view), now)


# --------------------------- preparing data ---------------------------


def test_season_can_be_saved_and_loaded(data):
    loaded = rl_data.load_season(SEASON)
    assert loaded.season == SEASON
    np.testing.assert_array_equal(loaded.expected, data.expected)
    np.testing.assert_array_equal(loaded.points, data.points)


def test_preparing_again_reuses_predictions(data, pipeline_db):
    model = RandomPointsModel()
    again = rl_data.prepare_season(model, season=SEASON, dbsession=pipeline_db)
    assert model.n_fits == 0
    np.testing.assert_array_equal(again.expected, data.expected)


def test_no_predictions_after_season_ends(data):
    assert (data.expected[-1, :, 0] > 0).any()
    assert (data.expected[-1, :, 1:] == 0).all()


def test_unprepared_season_is_a_config_error(rl_home):
    with pytest.raises(ConfigError, match="airsenal rl prepare --season 0102"):
        rl_data.load_season("0102")


# --------------------------- the environment ---------------------------


def test_environment_follows_gymnasium_api(data):
    check_env(TransferEnv([data]), skip_render_check=True)


def test_holding_has_no_reward(data):
    """The reward is relative to the starting squad, so is zero without transfers."""
    env = TransferEnv([data], random_start=False)
    env.reset(seed=0)
    rewards, infos, terminated = [], [], False
    while not terminated:
        _, reward, terminated, _, info = env.step(END_GAMEWEEK)
        rewards.append(reward)
        infos.append(info)
    assert rewards == [0.0] * len(data)
    assert [info["gameweek"] for info in infos] == data.gameweeks.tolist()


def test_second_transfer_costs_a_hit(data):
    env = TransferEnv([data], random_start=False)
    env.reset(seed=0)
    _, reward, _, _, info = env.step(1)
    assert (reward, info) == (0.0, {})
    held = env._held_points[0]
    _, reward, _, _, info = env.step(1)
    # the gameweek ends by itself, after the most transfers allowed
    assert info["n_transfers"] == 2
    assert info["points_hit"] == 4
    assert reward == pytest.approx((info["points"] - held) / REWARD_SCALE)


def as_season(data, season, first_gameweek):
    """The same players and points, as if they were from part of another season."""
    gameweeks = np.arange(first_gameweek, first_gameweek + len(data))
    return replace(data, season=season, gameweeks=gameweeks)


def hold_from_start(data):
    """The free transfers in each gameweek, if none are made."""
    env = TransferEnv([data], random_start=False)
    env.reset(seed=0)
    free_transfers, terminated = [], False
    while not terminated:
        free_transfers.append(env.state.free_transfers)
        _, _, terminated, _, _ = env.step(END_GAMEWEEK)
    return free_transfers


def test_seasons_are_played_under_their_own_rules(data):
    assert hold_from_start(as_season(data, "2324", 1)) == [1, 2, 2, 2, 2, 2, 2, 2]
    assert hold_from_start(as_season(data, "2425", 1)) == [1, 2, 3, 4, 5, 5, 5, 5]
    # unlimited transfers in gameweek 17
    assert hold_from_start(as_season(data, "2223", 15)) == [1, 2, 15, 1, 2, 2, 2, 2]
    # also if the episode starts there
    assert hold_from_start(as_season(data, "2223", 17))[:2] == [15, 1]
    # topped up to five in gameweek 16
    assert hold_from_start(as_season(data, "2526", 15))[:2] == [1, 5]


def test_whole_squad_can_change_with_unlimited_transfers(data):
    env = TransferEnv([as_season(data, "2223", 17)], random_start=False)
    env.reset(seed=0)
    for _ in range(3):
        _, _, _, _, info = env.step(1)
        assert info == {}, "the gameweek should not end after the usual two transfers"
    _, _, _, _, info = env.step(END_GAMEWEEK)
    assert info["n_transfers"] == 3
    assert info["points_hit"] == 0


def test_policy_sees_the_rules(data, rng):
    """The same squad and gameweek look different under different rules."""
    view = data.view(0)
    state = replace(SquadBuilder().build(view, rng), free_transfers=2)
    candidates = candidate_transfers(state, view)

    def seen(season, gameweek=5):
        return observe(state, view, candidates, gameweek, rules_for(season))

    changed = np.flatnonzero(seen("2324") != seen("2425"))
    assert len(changed) == 2  # the most that can be saved, and next gameweek's
    np.testing.assert_array_equal(seen("2425"), seen("2526"))
    # before a one-off event
    assert (seen("2425", 15) != seen("2526", 15)).sum() == 1


# --------------------------- training and using a policy ---------------------------


@pytest.fixture(scope="module")
def policy_path(data, rl_home):
    path = rl_home / "policy.zip"
    config = TrainingConfig(timesteps=64, n_envs=1, n_steps=64, batch_size=32)
    train_policy([data], path, config)
    return path


def test_evaluate_trained_policy_and_baselines(data, policy_path):
    policies = {**BASELINES, "trained": trained_policy(load_policy(policy_path))}
    results = {
        name: evaluate_policy(policy, data, n_episodes=2)
        for name, policy in policies.items()
    }
    assert (results["never transfer"].n_transfers == 0).all()
    assert (results["use free transfers"].points_hit == 0).all()
    assert all(result.points.shape == (2,) for result in results.values())


@pytest.fixture
def request_(data, pipeline_db, rng):
    gameweek = 2
    tag, window = tag_for(gameweek, pipeline_db)
    state = SquadBuilder(noise=1.0).build(data.view(gameweek - 1), rng)
    return TransferSearchRequest(
        starting_squad=real_squad(state, data, gameweek),
        gameweeks=window,
        tag=tag,
        season=SEASON,
        chip_schedule=ChipSchedule(),
        num_free_transfers=1,
    )


class FixedPolicy:
    """Takes the same action every time."""

    def __init__(self, action):
        self.action = action

    def predict(self, observation, deterministic):  # noqa: ARG002
        return np.int64(self.action), None


def search(request, monkeypatch, action):
    monkeypatch.setattr(
        "airsenal.optimization.transfer_optimizers.rl.load_policy",
        lambda _: FixedPolicy(action),
    )
    return RLOptimizer().search(request)


def test_trained_policy_makes_a_plan(request_, policy_path):
    result = RLOptimizer(RLConfig(policy_path=policy_path)).search(request_)
    assert list(result.best.gameweeks) == request_.gameweeks
    assert result.baseline.is_baseline


def test_plan_has_policys_transfers(request_, monkeypatch):
    result = search(request_, monkeypatch, action=1)
    first, *rest = result.best.outcomes
    assert first.move.n_transfers == 2
    assert first.points_hit == 4
    assert len(set(first.players_in)) == len(set(first.players_out)) == 2
    assert all(outcome.move.n_transfers == 0 for outcome in rest)
    assert [o.free_transfers for o in result.best.outcomes] == [1, 2, 3]
    # the squad does improve, by more than the hit takes off
    assert result.best.total_score + 4 > result.baseline_score


def test_holding_is_the_baseline(request_, monkeypatch):
    result = search(request_, monkeypatch, action=END_GAMEWEEK)
    assert result.best.is_baseline
    assert result.best.total_score == pytest.approx(result.baseline_score)


def test_constraints_are_followed(request_, monkeypatch):
    no_hits = replace(request_, constraints=TransferConstraints(max_total_hit=0))
    result = search(no_hits, monkeypatch, action=N_CANDIDATES)
    assert result.best.outcomes[0].move.n_transfers == 1

    full = replace(request_, num_free_transfers=5)
    result = search(full, monkeypatch, action=END_GAMEWEEK)
    assert result.best.outcomes[0].move.n_transfers == 1

    unused = replace(full, constraints=TransferConstraints(allow_unused_transfers=True))
    result = search(unused, monkeypatch, action=END_GAMEWEEK)
    assert result.best.outcomes[0].move.n_transfers == 0


def test_chips_are_rejected(request_):
    chips = ChipSchedule.from_gameweeks(request_.gameweeks, {Chip.WILDCARD: 2})
    with pytest.raises(ConfigError, match="does not play chips"):
        RLOptimizer().search(replace(request_, chip_schedule=chips))


def test_missing_policy_is_a_config_error(request_, tmp_path):
    optimizer = RLOptimizer(RLConfig(policy_path=tmp_path / "none.zip"))
    with pytest.raises(ConfigError, match="airsenal rl train"):
        optimizer.search(request_)


def test_policy_from_other_version_is_a_config_error(tmp_path):
    env = gym.make("CartPole-v1")
    path = tmp_path / "old.zip"
    PPO("MlpPolicy", env, device="cpu").save(path)
    with pytest.raises(ConfigError, match="different version"):
        load_policy(path)


def test_search_flags_are_rejected():
    with pytest.raises(ConfigError, match="no search flags"):
        build_transfer_optimizer("rl", max_expansions=5)
