"""
The transfer game as a Gymnasium environment.

An episode is a season, or the rest of one. Each step either makes one of the
`N_CANDIDATES` best transfers (actions 1 to `N_CANDIDATES`) or ends the gameweek
(action 0). The gameweek also ends once `max_transfers` have been made, or if the
chosen transfer doesn't exist. Each season is played under the rules it really had.
"""

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import gymnasium as gym
import numpy as np
import numpy.typing as npt

from airsenal.game.scoring import SQUAD_SIZE
from airsenal.optimization.protocols import DEFAULT_MAX_OPT_TRANSFERS
from airsenal.optimization.rl.game import (
    N_CANDIDATES,
    N_FEATURES,
    Candidates,
    SeasonData,
    SquadBuilder,
    SquadState,
    actual_points,
    candidate_transfers,
    make_transfer,
    observe,
)

type Observation = npt.NDArray[np.float32]

END_GAMEWEEK = 0
# Points are divided by this to give rewards of around one.
REWARD_SCALE = 10


class TransferEnv(gym.Env[Observation, np.int64]):
    """
    Plays past seasons one transfer at a time.

    The reward for ending a gameweek is the points the squad actually scored, less any
    hit, minus what the squad the episode started with scored in the same gameweek.
    Whatever the policy does, the points of the starting squad are the same, so taking
    them away doesn't change which policy is best. It does remove most of the luck,
    which makes learning much easier. `info["points"]` has the actual points.
    """

    def __init__(
        self,
        seasons: Sequence[SeasonData],
        max_transfers: int = DEFAULT_MAX_OPT_TRANSFERS,
        random_start: bool = True,
        builder: SquadBuilder | None = None,
    ) -> None:
        """
        Set up the environment.

        Args:
            max_transfers: The most transfers in one gameweek, except in one with
                unlimited transfers, when the whole squad can be changed.
            random_start: Start each episode at a random gameweek in the first three
                quarters of the season, rather than the first.
        """
        if not seasons:
            msg = "TransferEnv needs at least one season"
            raise ValueError(msg)
        self.seasons = list(seasons)
        self.max_transfers = max_transfers
        self.random_start = random_start
        self.builder = builder if builder is not None else SquadBuilder()
        self.action_space = gym.spaces.Discrete(N_CANDIDATES + 1)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(N_FEATURES,), dtype=np.float32
        )
        self.data = self.seasons[0]
        self.index = 0
        self.state: SquadState
        # the transfers that actions 1 to `N_CANDIDATES` would make
        self.candidates: Candidates
        self.observation: Observation

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        super().reset(seed=seed, options=options)
        self.data = self.seasons[int(self.np_random.integers(len(self.seasons)))]
        n_starts = max(1, len(self.data) * 3 // 4) if self.random_start else 1
        self.index = int(self.np_random.integers(n_starts))
        state = self.builder.build(self.data.view(self.index), self.np_random)
        self.state = replace(
            state,
            free_transfers=self.data.rules.with_events(
                state.free_transfers, self.gameweek
            ),
        )
        self._held_points = [
            actual_points(self.state, self.data, i) if i >= self.index else 0
            for i in range(len(self.data))
        ]
        return self._observe(), {}

    @property
    def gameweek(self) -> int:
        """The gameweek being played."""
        return int(self.data.gameweeks[self.index])

    def _transfer_limit(self) -> int:
        unlimited = self.data.rules.has_unlimited_transfers(self.gameweek)
        return SQUAD_SIZE if unlimited else self.max_transfers

    def step(
        self, action: np.int64
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        choice = int(action) - 1
        if 0 <= choice < len(self.candidates):
            view = self.data.view(self.index)
            self.state = make_transfer(self.state, view, self.candidates, choice)
            if self.state.n_transfers < self._transfer_limit():
                return self._observe(), 0.0, False, False, {}
        return self._end_gameweek()

    def _end_gameweek(self) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        hit = self.state.points_hit
        points = actual_points(self.state, self.data, self.index) - hit
        reward = (points - self._held_points[self.index]) / REWARD_SCALE
        info = {
            "gameweek": self.gameweek,
            "points": points,
            "points_hit": hit,
            "n_transfers": self.state.n_transfers,
        }
        next_state = self.state.next_gameweek(self.gameweek, self.data.rules)
        self.index += 1
        terminated = self.index == len(self.data)
        if terminated:
            return np.zeros(N_FEATURES, dtype=np.float32), reward, True, False, info
        self.state = next_state
        return self._observe(), reward, False, False, info

    def _observe(self) -> Observation:
        view = self.data.view(self.index)
        self.candidates = candidate_transfers(self.state, view)
        self.observation = observe(
            self.state, view, self.candidates, self.gameweek, self.data.rules
        )
        return self.observation
