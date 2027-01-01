"""Commands for the reinforcement learning transfer policy."""

from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Annotated

import typer
from rich.table import Table

from airsenal.cli import options
from airsenal.core.console import console
from airsenal.core.lookup import ConfigError
from airsenal.db.session import session_scope
from airsenal.optimization.rl.data import load_season, prepare_season
from airsenal.optimization.transfer_optimizers.rl import (
    default_policy_path,
    load_policy,
)
from airsenal.prediction.player_models import DEFAULT_PLAYER_MODEL
from airsenal.prediction.points_models import build_points_model
from airsenal.prediction.team_models import DEFAULT_TEAM_MODEL

app = typer.Typer(
    no_args_is_help=True,
    help="Train a reinforcement learning policy to choose transfers.",
)

PolicyPath = Annotated[
    Path | None,
    typer.Option(
        help=(
            "The policy file. Defaults to the one used by --transfer-optimizer rl. "
            "Only open files you trust, as they can run code."
        )
    ),
]


def _training() -> ModuleType:
    """The training module, which needs the optional packages."""
    try:
        return import_module("airsenal.optimization.rl.training")
    except ImportError as e:
        msg = "The rl commands need an extra: run `uv sync --extra rl`"
        raise ConfigError(msg) from e


@app.command()
def prepare(
    season: options.Season,
    player_model: options.PlayerModel = DEFAULT_PLAYER_MODEL,
    team_model: options.TeamModel = DEFAULT_TEAM_MODEL,
) -> None:
    """
    Predict every gameweek of a past season, to train or evaluate on.

    The default models need expected goals, which start in 2223. For that season and
    earlier ones use `--team-model extended --player-model conjugate`. Predictions
    already in the database are used again, whichever models made them.
    """
    points_model = build_points_model(team_model=team_model, player_model=player_model)
    with session_scope() as dbsession:
        prepare_season(points_model, season=season, dbsession=dbsession)


@app.command()
def train(
    season: Annotated[
        list[str], typer.Option(help="A season to train on. Can be repeated.")
    ],
    timesteps: Annotated[
        int, typer.Option(min=1, help="Number of environment steps to train for.")
    ] = 300_000,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
    policy: PolicyPath = None,
) -> None:
    """Train a transfer policy on prepared seasons."""
    training = _training()
    path = policy or default_policy_path()
    training.train_policy(
        [load_season(s) for s in season],
        path,
        training.TrainingConfig(timesteps=timesteps, seed=seed),
    )
    console.print(f"Saved the policy to {path}")


@app.command()
def evaluate(
    season: options.Season,
    n_episodes: Annotated[
        int, typer.Option(min=2, help="Number of starting squads to play from.")
    ] = 50,
    policy: PolicyPath = None,
) -> None:
    """
    Compare the policy to simple rules, over a prepared season.

    Use a season that the policy was not trained on.
    """
    training = _training()
    model = load_policy(policy or default_policy_path())
    data = load_season(season)
    policies = {**training.BASELINES, "trained policy": training.trained_policy(model)}
    results = {
        name: training.evaluate_policy(rule, data, n_episodes)
        for name, rule in policies.items()
    }
    reference = results["use free transfers"].points
    table = Table(title=f"{season}: mean of {n_episodes} starting squads")
    for heading in ("Policy", "Points", "vs free transfers", "Transfers", "Hits"):
        table.add_column(heading, justify="left" if heading == "Policy" else "right")
    for name, result in results.items():
        difference = result.points - reference
        error = difference.std(ddof=1) / n_episodes**0.5
        table.add_row(
            name,
            f"{result.points.mean():.0f}",
            f"{difference.mean():+.0f} ± {error:.0f}",
            f"{result.n_transfers.mean():.1f}",
            f"{result.points_hit.mean():.0f}",
        )
    console.print(table)
