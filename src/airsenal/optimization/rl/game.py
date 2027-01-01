"""
A fast version of the transfer game, for reinforcement learning.

Training plays many thousands of gameweeks, which is far too slow with `Squad` and the
database. Here every player is a row in some numpy arrays, and a squad is an array of
fifteen row numbers. The rules are the same as in `squad/squad.py`, and
`tests/optimization/rl/test_game.py` checks that the two agree.

Squads always have their players in the same order of positions (`SLOT_POSITIONS`), as a
transfer always replaces a player with another in the same position.
"""

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
import numpy.typing as npt

from airsenal.game.enums import Position
from airsenal.game.rules import SeasonRules, rules_for
from airsenal.game.scoring import MAX_FREE_TRANSFERS, POINTS_HIT_COST, SQUAD_SIZE
from airsenal.optimization.squad_score import DEFAULT_DISCOUNT
from airsenal.squad.lineup import FORMATION_POSITIONS, FORMATIONS
from airsenal.squad.squad import TOTAL_PER_POSITION, SubWeights

type FloatArray = npt.NDArray[np.float64]
type IntArray = npt.NDArray[np.int64]
type BoolArray = npt.NDArray[np.bool_]

# Gameweeks of predicted points the policy uses, including the one being played.
HORIZON = 3
# Transfers the policy chooses between at each step.
N_CANDIDATES = 5
# Observations are this long; see `observe`.
N_SQUAD_FEATURES = 9
N_CANDIDATE_FEATURES = 4
N_FEATURES = N_SQUAD_FEATURES + N_CANDIDATES * N_CANDIDATE_FEATURES

MAX_PER_TEAM = 3
POSITIONS = tuple(Position)
SLOT_POSITIONS: IntArray = np.repeat(
    np.arange(len(POSITIONS)), [TOTAL_PER_POSITION[p] for p in POSITIONS]
)
# The slots of each position, and how many of each start in each formation
_SLOTS = {p: np.flatnonzero(i == SLOT_POSITIONS) for i, p in enumerate(POSITIONS)}
_DISCOUNTS: FloatArray = np.array([DEFAULT_DISCOUNT**i for i in range(HORIZON)])


def _formation_masks() -> BoolArray:
    """Which slots start in each formation, if each position is sorted best first."""
    masks = np.zeros((len(FORMATIONS), SQUAD_SIZE), dtype=bool)
    for mask, formation in zip(masks, FORMATIONS, strict=True):
        mask[_SLOTS[Position.GKP][0]] = True
        for position, n_starting in zip(FORMATION_POSITIONS, formation, strict=True):
            mask[_SLOTS[position][:n_starting]] = True
    return masks


_FORMATION_MASKS = _formation_masks()
_OUTFIELD = POSITIONS.index(Position.GKP) != SLOT_POSITIONS
_N_OUTFIELD_SUBS = 3


@dataclass(frozen=True)
class GameweekView:
    """What is known about every player before a gameweek's deadline."""

    position: IntArray  # (player,) index into `POSITIONS`
    team: IntArray  # (player,)
    price: IntArray  # (player,)
    expected: FloatArray  # (player, HORIZON) predicted points, from this gameweek on
    can_buy: BoolArray  # (player,)

    @cached_property
    def value(self) -> FloatArray:
        """Each player's total predicted points, discounted."""
        return self.expected @ _DISCOUNTS


@dataclass(frozen=True)
class SeasonData:
    """A whole past season: what was predicted before each gameweek, and what happened.

    Arrays with a gameweek have one row for each of `gameweeks`, in order.
    """

    season: str
    gameweeks: IntArray  # (gameweek,)
    player_ids: IntArray  # (player,)
    position: IntArray  # (player,)
    team: IntArray  # (gameweek, player)
    price: IntArray  # (gameweek, player)
    expected: FloatArray  # (gameweek, player, HORIZON)
    can_buy: BoolArray  # (gameweek, player)
    points: IntArray  # (gameweek, player) actual points
    minutes: IntArray  # (gameweek, player) actual minutes

    def __len__(self) -> int:
        return len(self.gameweeks)

    @property
    def rules(self) -> SeasonRules:
        """The rules this season was really played under."""
        return rules_for(self.season)

    @cached_property
    def _views(self) -> list[GameweekView]:
        return [
            GameweekView(
                position=self.position,
                team=self.team[i],
                price=self.price[i],
                expected=self.expected[i],
                can_buy=self.can_buy[i],
            )
            for i in range(len(self))
        ]

    def view(self, index: int) -> GameweekView:
        """What was known before the gameweek at `index` in `gameweeks`."""
        return self._views[index]


@dataclass(frozen=True)
class SquadState:
    """A squad part way through choosing a gameweek's transfers."""

    players: IntArray  # (SQUAD_SIZE,) rows, in the order of `SLOT_POSITIONS`
    purchase_price: IntArray  # (SQUAD_SIZE,)
    bank: int
    free_transfers: int = 1
    # Slots changed and players sold this gameweek, which can't be sold or bought back
    changed: tuple[int, ...] = ()
    sold: tuple[int, ...] = ()

    @property
    def n_transfers(self) -> int:
        """Transfers made so far this gameweek."""
        return len(self.changed)

    @property
    def points_hit(self) -> int:
        """The hit for the transfers made so far this gameweek."""
        return POINTS_HIT_COST * max(0, self.n_transfers - self.free_transfers)

    def next_gameweek(self, gameweek: int, rules: SeasonRules) -> "SquadState":
        """The squad after `gameweek`, ready to make the next one's transfers."""
        return replace(
            self,
            free_transfers=rules.free_transfers_after(
                self.n_transfers, self.free_transfers, gameweek
            ),
            changed=(),
            sold=(),
        )


@dataclass(frozen=True)
class Candidates:
    """The best replacement for each player in the squad, best transfer first."""

    slots: IntArray
    players: IntArray
    gain: FloatArray  # predicted points gained over the horizon, discounted
    gain_now: FloatArray  # predicted points gained in this gameweek

    def __len__(self) -> int:
        return len(self.slots)


def sell_prices(state: SquadState, view: GameweekView) -> IntArray:
    """What each player in the squad would sell for, as in `squad/pricing.py`."""
    now = view.price[state.players]
    bought = state.purchase_price
    return np.where(now > bought, (now + bought) // 2, now)


def _sort_within_positions(expected: FloatArray) -> IntArray:
    """The order of slots (last axis) that puts each position's best players first."""
    # positions are at least this far apart, so players are never moved between them
    offset = SLOT_POSITIONS * (np.abs(expected).max(initial=0.0) * 2 + 1)
    return np.argsort(offset - expected, axis=-1, kind="stable")


def squad_points(
    expected: FloatArray, sub_weights: SubWeights | None = None
) -> FloatArray:
    """
    The predicted points of squads with their best lineup, including the captain.

    Args:
        expected: Predicted points, with the fifteen slots as the last axis.
        sub_weights: How much the bench counts for, by default as `SubWeights()`.
    """
    weights = sub_weights if sub_weights is not None else SubWeights()
    order = _sort_within_positions(expected)
    points = np.take_along_axis(expected, order, axis=-1)
    totals = points @ _FORMATION_MASKS.T.astype(float)
    best = totals.argmax(axis=-1)
    total = np.take_along_axis(totals, best[..., None], axis=-1)[..., 0]
    captain = points.max(axis=-1)
    benched = ~_FORMATION_MASKS[best]
    subs = np.where(benched & _OUTFIELD, points, -np.inf)
    subs = -np.sort(-subs, axis=-1)[..., :_N_OUTFIELD_SUBS]
    reserve_keeper = points[..., _SLOTS[Position.GKP][1]]
    return (
        total
        + captain
        + subs @ np.array(weights.outfield)
        + weights.GKP * reserve_keeper
    )


def candidate_transfers(state: SquadState, view: GameweekView) -> Candidates:
    """
    The best affordable replacement for each player, sorted by how much they gain.

    As in `optimization/strategies/single.py`, the replacement for a player is the one
    with the most predicted points of those that keep the squad legal.
    """
    squad = state.players
    budget = state.bank + sell_prices(state, view)
    buyable = view.can_buy.copy()
    buyable[squad] = False
    buyable[list(state.sold)] = False
    squad_teams = view.team[squad]
    slots, players = [], []
    for slot in range(SQUAD_SIZE):
        if slot in state.changed:
            continue
        others = np.delete(squad_teams, slot)
        teams, counts = np.unique(others, return_counts=True)
        full_teams = teams[counts >= MAX_PER_TEAM]
        allowed = (
            buyable
            & (view.position == SLOT_POSITIONS[slot])
            & (view.price <= budget[slot])
        )
        for team in full_teams:
            allowed &= view.team != team
        if not allowed.any():
            continue
        slots.append(slot)
        players.append(int(np.where(allowed, view.value, -np.inf).argmax()))

    slot_array = np.array(slots, dtype=np.int64)
    player_array = np.array(players, dtype=np.int64)
    n_candidates = len(slots)
    # the current squad, then the squad after each transfer
    squads = np.tile(squad, (n_candidates + 1, 1))
    squads[np.arange(1, n_candidates + 1), slot_array] = player_array
    points = squad_points(view.expected[squads].swapaxes(1, 2))
    gain = (points[1:] - points[0]) @ _DISCOUNTS
    gain_now = points[1:, 0] - points[0, 0]
    order = np.argsort(-gain, kind="stable")
    return Candidates(
        slots=slot_array[order],
        players=player_array[order],
        gain=gain[order],
        gain_now=gain_now[order],
    )


def make_transfer(
    state: SquadState, view: GameweekView, candidates: Candidates, choice: int
) -> SquadState:
    """The squad after making one of the `candidates`."""
    slot, player = int(candidates.slots[choice]), int(candidates.players[choice])
    price = int(view.price[player])
    bank = state.bank + int(sell_prices(state, view)[slot]) - price
    players, purchase_price = state.players.copy(), state.purchase_price.copy()
    players[slot], purchase_price[slot] = player, price
    return replace(
        state,
        players=players,
        purchase_price=purchase_price,
        bank=bank,
        changed=(*state.changed, slot),
        sold=(*state.sold, int(state.players[slot])),
    )


def observe(
    state: SquadState,
    view: GameweekView,
    candidates: Candidates,
    gameweek: int,
    rules: SeasonRules,
) -> npt.NDArray[np.float32]:
    """
    What the policy sees, scaled so that values are mostly between -1 and 1.

    First the squad's features (`N_SQUAD_FEATURES`), then the features of each of the
    `N_CANDIDATES` best transfers, which are zero if there are fewer.

    The season's rules are included as the most free transfers that can be saved, and
    how many there would be next gameweek if this one ended now. The second includes
    any one-off event next gameweek.
    """
    squad_expected = view.expected[state.players]
    next_hit = POINTS_HIT_COST * (state.n_transfers >= state.free_transfers)
    next_free_transfers = state.next_gameweek(gameweek, rules).free_transfers
    features = np.zeros(N_FEATURES, dtype=np.float32)
    features[:N_SQUAD_FEATURES] = [
        gameweek / 38,
        # 3 if transfers are unlimited, as there are then as many as players
        state.free_transfers / MAX_FREE_TRANSFERS,
        rules.max_free_transfers / MAX_FREE_TRANSFERS,
        next_free_transfers / MAX_FREE_TRANSFERS,
        state.n_transfers / 2,
        next_hit / POINTS_HIT_COST,
        state.bank / 50,
        float(squad_points(squad_expected[:, 0])) / 100,
        # players not expected to score, who are usually injured or have no match
        float((squad_expected[:, 0] < 0.5).sum()) / 5,
    ]
    shown = min(len(candidates), N_CANDIDATES)
    rows = features[N_SQUAD_FEATURES:].reshape(N_CANDIDATES, N_CANDIDATE_FEATURES)
    slots, players = candidates.slots[:shown], candidates.players[:shown]
    cost = view.price[players] - sell_prices(state, view)[slots]
    rows[:shown, 0] = 1
    rows[:shown, 1] = candidates.gain[:shown] / 5
    rows[:shown, 2] = candidates.gain_now[:shown] / 5
    rows[:shown, 3] = cost / 20
    return features


@dataclass(frozen=True)
class Lineup:
    """The chosen starters, bench order and captains, as slots of the squad."""

    starters: list[int]
    bench: list[int]  # first substitute first
    captain: int
    vice_captain: int


def choose_lineup(expected: FloatArray) -> Lineup:
    """The lineup with the most predicted points, given one for each slot."""
    order = _sort_within_positions(expected)
    points = expected[order]
    mask = _FORMATION_MASKS[(_FORMATION_MASKS @ points).argmax()]
    by_points = np.argsort(-expected, kind="stable")
    return Lineup(
        starters=order[mask].tolist(),
        bench=sorted(order[~mask].tolist(), key=lambda slot: -expected[slot]),
        captain=int(by_points[0]),
        vice_captain=int(by_points[1]),
    )


def _is_legal(slots: list[int]) -> bool:
    counts = np.bincount(SLOT_POSITIONS[slots], minlength=len(POSITIONS))
    outfield = tuple(int(counts[POSITIONS.index(p)]) for p in FORMATION_POSITIONS)
    return counts[POSITIONS.index(Position.GKP)] == 1 and outfield in FORMATIONS


def actual_points(state: SquadState, data: SeasonData, index: int) -> int:
    """
    What the squad scored in a gameweek, before any hit, as `Squad.get_actual_points`.

    The lineup and captain are chosen by predicted points. Starters who didn't play are
    replaced from the bench if that leaves a legal formation, and the vice-captain
    scores double if the captain didn't play.
    """
    played = data.minutes[index, state.players] > 0
    # a player can lose points without playing, but `Squad` does not count them
    points = np.where(played, data.points[index, state.players], 0)
    lineup = choose_lineup(data.expected[index, state.players, 0])
    on_pitch = list(lineup.starters)
    bench = list(lineup.bench)
    for out in lineup.starters:
        if played[out]:
            continue
        for sub in bench:
            after = [slot for slot in on_pitch if slot != out] + [sub]
            if played[sub] and _is_legal(after):
                on_pitch = after
                bench.remove(sub)
                break
    total = int(points[on_pitch].sum())
    if played[lineup.captain]:
        return total + int(points[lineup.captain])
    # the vice-captain can be the reserve goalkeeper, who then doesn't score double
    if lineup.vice_captain in lineup.starters:
        total += int(points[lineup.vice_captain])
    return total


@dataclass(frozen=True)
class SquadBuilder:
    """
    Builds legal starting squads for training, by upgrading the cheapest one.

    `noise` is the standard deviation of the random factor each player's predicted
    points are multiplied by (on a log scale), so that every episode starts with a
    different squad.
    """

    noise: float = 0.3
    budget: int = 1000
    max_upgrades: int = 40

    def build(self, view: GameweekView, rng: np.random.Generator) -> SquadState:
        noise = np.exp(rng.normal(0, self.noise, size=len(view.price)))
        noisy = replace(view, expected=view.expected * noise[:, None])
        players = self._cheapest(noisy)
        price = view.price[players]
        state = SquadState(players, price, self.budget - int(price.sum()))
        if state.bank < 0:
            msg = f"The cheapest squad costs more than the budget of {self.budget}"
            raise RuntimeError(msg)
        for _ in range(self.max_upgrades):
            candidates = candidate_transfers(state, noisy)
            if not len(candidates) or candidates.gain[0] <= 0:
                break
            state = make_transfer(state, noisy, candidates, 0)
            state = replace(state, changed=(), sold=())
        return state

    @staticmethod
    def _cheapest(view: GameweekView) -> IntArray:
        """The cheapest legal squad, choosing the best players at each price."""
        order = np.lexsort((-view.value, view.price))
        per_team: dict[int, int] = {}
        chosen: list[int] = []
        for position, position_slots in enumerate(_SLOTS.values()):
            n_needed = len(position_slots)
            for player in order:
                team = int(view.team[player])
                if (
                    not view.can_buy[player]
                    or view.position[player] != position
                    or per_team.get(team, 0) >= MAX_PER_TEAM
                ):
                    continue
                chosen.append(int(player))
                per_team[team] = per_team.get(team, 0) + 1
                n_needed -= 1
                if n_needed == 0:
                    break
            if n_needed:
                msg = f"Not enough players in position {POSITIONS[position]}"
                raise RuntimeError(msg)
        return np.array(chosen, dtype=np.int64)
