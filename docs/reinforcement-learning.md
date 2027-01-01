# Choosing transfers with reinforcement learning

`--transfer-optimizer rl` chooses transfers with a policy trained by reinforcement
learning, instead of by searching. It uses AIrsenal's points predictions like the other
transfer optimizers do, and learns from past seasons when a transfer is worth making.

It is a basic implementation, built on [Gymnasium](https://gymnasium.farama.org/) and
the PPO algorithm from [Stable-Baselines3](https://stable-baselines3.readthedocs.io/).

## Using it

Install the extra, and fill a database with past seasons. Predicting a season needs
results from before it, so include at least one season more than you train on:

```shell
uv sync --extra rl
uv run airsenal db create --n-previous 4
```

Predict every gameweek of the seasons to use. This is slow (about 15 minutes a season),
but only has to be done once, and carries on from where it got to if you stop it:

```shell
uv run airsenal rl prepare --season 2324
uv run airsenal rl prepare --season 2425
uv run airsenal rl prepare --season 2526
```

Train on some seasons, and evaluate on one that wasn't used for training:

```shell
uv run airsenal rl train --season 2324 --season 2425
uv run airsenal rl evaluate --season 2526
```

Then use it like any other transfer optimizer:

```shell
uv run airsenal optimize transfers --transfer-optimizer rl
uv run airsenal replay --season 2526 --transfer-optimizer rl
```

Training takes about five minutes on a laptop-sized CPU. Prepared seasons and the
trained policy are saved in `$AIRSENAL_HOME/rl`. A policy file can run code when it is
loaded, so only use ones you trust.

## How it works

| part | what it is |
|---|---|
| episode | a season, or in training the rest of one from a random gameweek, starting from a randomly generated squad |
| action | 0 ends the gameweek, and 1 to 5 make one of the five best transfers |
| observation | the gameweek, free transfers, transfers made, bank and predicted points, then the predicted gain and cost of each of the five transfers |
| reward | when the gameweek ends, the points the squad really scored (less any hit), minus what the starting squad scored in the same gameweek |

The five transfers are found in the same way as the `single` strategy: the best
affordable replacement for each player, sorted by predicted points gained over three
gameweeks. The policy can make up to two transfers each gameweek, one at a time.

Predictions for each gameweek only use data from before it. The policy never sees the
real points, except through the reward in training.

Subtracting the starting squad's points doesn't change which policy is best, as nothing
the policy does can change them. It removes most of the luck, which makes learning
easier.

The code is in `optimization/rl/`. `game.py` is a copy of the squad rules in numpy, as
training needs hundreds of thousands of steps and `Squad` is too slow for that. If you
change the rules in `squad/squad.py`, change them there too: `tests/e2e/test_rl.py`
checks that they agree.

## Results

**It doesn't beat simple rules yet.** It has learned to make sensible transfers, but
always using the free transfer is at least as good. These are for policies trained on
2324 and 2425 with the default settings, then evaluated on 2526 from 50 starting squads,
without any chips:

| policy | points | difference to using free transfers | transfers | hits |
|---|---|---|---|---|
| never transfer | 1574 | -460 ± 28 | 0 | 0 |
| random | 1952 | -82 ± 14 | 59.3 | 86 |
| use free transfers | 2034 | 0 | 38.0 | 0 |
| trained, seed 0 | 1994 | -40 ± 12 | 27.3 | 2 |
| trained, seed 1 | 2004 | -30 ± 12 | 29.5 | 2 |
| trained, seed 2 | 2034 | 0 ± 12 | 36.4 | 8 |

"Use free transfers" makes the transfer with the largest predicted gain whenever one is
free. The errors are for the choice of starting squad only. They don't include how much
luck there is in a season, and there is only one season here.

The seed 0 policy was also compared to the default `auto` optimizer by replaying
gameweeks 2 to 38 of 2526 from the same squad. The policy scored 1922 points and `auto`
scored 1931. That is one replay of each, so it doesn't show that either is better.

Some reasons it may not do better, and so places to start:

- Two seasons is only 76 gameweeks of real results, which are mostly luck. More seasons
  would help most, or a reward that uses predicted as well as real points.
- The policy is only shown transfers that are already sorted by predicted gain, so
  "take the first" is hard to beat.

## What it doesn't do

- **Chips.** It raises an error if any are turned on.
- **Plan ahead.** It chooses this gameweek's transfers, and the plan it returns makes
  none after that. Run it again each gameweek.
- **Build the first squad.** That still uses `--squad-optimizer`.
- **Consider pairs of transfers together**, such as selling an expensive player to
  afford an upgrade elsewhere, unless the first is among the five best by itself.
