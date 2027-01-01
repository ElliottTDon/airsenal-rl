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

Expected goals are only recorded from 2223 onwards, and the default models can't be used
without them. For 2223 and earlier seasons, use the models fitted to goals:

```shell
uv run airsenal rl prepare --season 2223 --team-model extended --player-model conjugate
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
| observation | the gameweek, free transfers, the season's transfer rules, transfers made, bank and predicted points, then the predicted gain and cost of each of the five transfers |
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

## Each season's own rules

FPL's rules change, so each season is played under the ones it really had, in training,
in `airsenal rl evaluate` and in `airsenal replay`. They are in `game/rules.py`:

| seasons | free transfers that can be saved | after a wildcard or free hit | goalkeeper's goal | one-off events |
|---|---|---|---|---|
| to 2324 | 2 | back to 1 | 6 points | 1920: unlimited transfers before gameweek 39 (the restart, which FPL called 30+). 2223: unlimited transfers before gameweek 17 (the World Cup) |
| 2425 onwards | 5 | kept | 10 points | 2526: topped up to 5 in gameweek 16 (the Africa Cup of Nations) |

The policy sees the rules as two numbers: how many free transfers can be saved, and how
many it would have next gameweek if it stopped now. The second shows it a one-off event
the gameweek before. So seasons with different rules can be used to train one policy,
and it isn't taught that they are all the same game. In a gameweek with unlimited
transfers it can change the whole squad, rather than two players.

`tests/game/test_rules.py` checks that the rules give the same points hits that FPL took
off AIrsenal's own entry, in every gameweek from 2021 to 2526. That entry never saved
more than two transfers before 2425, so the limit itself comes from
[FPL's announcement](https://www.premierleague.com/en/news/4058895). Two things are
assumed rather than sourced: that everyone had one free transfer in the gameweek after
unlimited ones, and that the 2324 rules also apply to seasons before 1617.

Points are the ones really awarded, so they already follow the season's scoring. Points
for defensive contributions started in 2526 and weren't recorded before then, so older
seasons have none, and say nothing about which players would have got them.

What is not covered:

- Chip rules, such as the second free hit in 2122. The policy doesn't play chips.
- `airsenal replay` with the other transfer optimizers still makes at most
  `--max-transfers` in a gameweek with unlimited transfers, without a hit.
- `airsenal replay` can't play a gameweek with no matches (7 in 2223, and 30 to 38 in
  1920). `airsenal rl` can.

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
