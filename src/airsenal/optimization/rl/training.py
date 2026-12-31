"""Training a transfer policy with PPO, and comparing it to simple rules."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from airsenal.core.console import track
from airsenal.optimization.rl.env import END_GAMEWEEK, TransferEnv
from airsenal.optimization.rl.game import N_CANDIDATES, SeasonData

BEST_TRANSFER = 1

# Chooses an action for the environment's current state.
type Policy = Callable[[TransferEnv], int]


@dataclass(frozen=True)
class TrainingConfig:
    """Settings for PPO. The rest are Stable-Baselines3's defaults."""

    timesteps: int = 300_000
    n_envs: int = 4
    n_steps: int = 512
    batch_size: int = 256
    learning_rate: float = 3e-4
    # A transfer matters for several gameweeks, but not for the rest of the season
    discount: float = 0.97
    entropy_coefficient: float = 0.01
    seed: int = 0


def train_policy(
    seasons: Sequence[SeasonData], path: Path, config: TrainingConfig | None = None
) -> PPO:
    """Train a policy on past seasons, and save it to `path`."""
    config = config if config is not None else TrainingConfig()
    envs = VecMonitor(DummyVecEnv([lambda: TransferEnv(seasons)] * config.n_envs))
    model = PPO(
        "MlpPolicy",
        envs,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        gamma=config.discount,
        ent_coef=config.entropy_coefficient,
        seed=config.seed,
        # the network is small enough that a GPU would be slower
        device="cpu",
        verbose=1,
    )
    model.learn(config.timesteps)
    model.save(path)
    return model


def trained_policy(model: PPO) -> Policy:
    def policy(env: TransferEnv) -> int:
        action, _ = model.predict(env.observation, deterministic=True)
        return int(action)

    return policy


def hold(env: TransferEnv) -> int:  # noqa: ARG001
    """Never make a transfer."""
    return END_GAMEWEEK


def use_free_transfers(env: TransferEnv) -> int:
    """Make the best transfer whenever one is free and has any predicted gain."""
    has_free = env.state.n_transfers < env.state.free_transfers
    has_gain = len(env.candidates) > 0 and env.candidates.gain[0] > 0
    return BEST_TRANSFER if has_free and has_gain else END_GAMEWEEK


def random_actions(env: TransferEnv) -> int:
    return int(env.np_random.integers(N_CANDIDATES + 1))


BASELINES: dict[str, Policy] = {
    "never transfer": hold,
    "random": random_actions,
    "use free transfers": use_free_transfers,
}


@dataclass(frozen=True)
class Evaluation:
    """Each episode's total for one policy, over the same starting squads."""

    points: np.ndarray
    n_transfers: np.ndarray
    points_hit: np.ndarray


def evaluate_policy(
    policy: Policy, data: SeasonData, n_episodes: int = 50
) -> Evaluation:
    """
    Play a whole season from gameweek 1, from `n_episodes` different squads.

    Episode `i` starts with the same squad for every policy, so compare policies by
    their difference in each episode.
    """
    totals = np.zeros((n_episodes, 3), dtype=np.int64)
    env = TransferEnv([data], random_start=False)
    for episode in track(range(n_episodes), description="Playing seasons"):
        env.reset(seed=episode)
        terminated = False
        while not terminated:
            _, _, terminated, _, info = env.step(np.int64(policy(env)))
            if info:
                totals[episode] += (
                    info["points"],
                    info["n_transfers"],
                    info["points_hit"],
                )
    return Evaluation(*totals.T)
