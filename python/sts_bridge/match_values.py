"""Match and Keep's value table for ``sts.match_game_solver`` (sts_env's ``match_game`` module): every card the run's
category pools can deal (``EnvEpisode.match_game_pools``, public facts only), valued as the win network W's change when
that card is obtained at the last map screen before the event: ``W(map copy + card) - W(map copy)``.

The card is obtained as a reward pick obtains it (``EnvEpisode.add_card``: Omamori, the eggs and Darkstone Periapt act), so
a curse Omamori negates is worth about nothing and an egg's upgrade is in its card's value. The solver prices a hidden
category by its pool's mean and a kept set by the sum of its cards; it refuses a board without the floor's table.

    tracker = MatchValues(wnet)                 # wnet: Net.load("models/w_p3c10")
    tracker.at_decision(env, obs, mask)         # at every decision reached: keeps the map copy, sets the table at the event

The bridge's played episode always runs it (`sts_bridge.shadow`; ``launch`` refuses without a W); training never does.
"""

from __future__ import annotations

import math


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def win_probability(wnet, ep) -> float:
    """W of an episode at a map selection screen; raises anywhere else (W is valid at map screens alone)."""
    obs = ep.observation()
    if not wnet.map_screen(obs, obs["mask"]):
        raise ValueError("W is read at a map selection screen; this episode is not at one")
    return sigmoid(float(wnet.forward(obs, obs["mask"], stack="macro")[1]))


def match_values(map_ep, wnet, w0: float | None = None) -> dict[str, float]:
    """``{java_id: W delta}`` for every card of the run's Match and Keep pools, from ``map_ep`` (an ``EnvEpisode`` at a
    map screen, left untouched; ``w0``: its W when already read). Raises when a card cannot be obtained (``add_card``'s
    ``ValueError``)."""
    if w0 is None:
        w0 = win_probability(wnet, map_ep)
    ids = sorted({j for pool in map_ep.match_game_pools().values() for j in pool})
    values = {}
    for j in ids:
        ep = map_ep.copy()
        ep.add_card(j, 0)
        values[j] = win_probability(wnet, ep) - w0
    return values


def no_match_solver(ep) -> None:
    """Turns Match and Keep's solver off on a lookahead copy (a rollout, a what-if world): it plays the rule, since it
    holds no table for an event it reaches (the solver refuses one). An approximation of the played episode's picks
    only at the event itself; a no-op on an engine without the solver or a copy already off."""
    if getattr(ep, "match_game_solver", False):
        ep.match_game_solver = False


class MatchValues:
    """Keeps a copy of the episode at every map screen and, at the first decision inside Match and Keep (the map click's
    afterstate under ``sts.afterstate_nodes``, before the board's first flip), sets the table built from that copy
    (``EnvEpisode.set_match_values``). Keyed by the event's floor, not by a map screen
    seen in between: a single-path map move is auto-applied, so two Match and Keep rooms can follow with no map
    screen between them, and the second needs its own table (the solver refuses one stamped for another floor)."""

    def __init__(self, wnet):
        self.wnet = wnet
        self.map_ep = None
        self.set_floor: int | None = None
        self.tables: list[dict[str, float]] = []
        # W at the map copy each table was built from: the base the overlay adds a flip's value to (the solver's values
        # are W deltas, `EnvEpisode.match_game_trace`).
        self.w0: float | None = None

    def at_decision(self, env, obs, mask) -> dict[str, float] | None:
        """Called at every decision ``env`` reaches (``obs``, ``mask``: that decision's); returns the table it set
        there, or None."""
        if self.wnet.map_screen(obs, mask):
            self.map_ep = env.copy()
            return None
        if env.in_match_and_keep and env.floor != self.set_floor:
            if self.map_ep is None:
                raise RuntimeError("Match and Keep before any map screen: no state to value its cards at")
            w0 = win_probability(self.wnet, self.map_ep)
            table = match_values(self.map_ep, self.wnet, w0)
            env.set_match_values(table)
            self.tables.append(table)
            self.set_floor = env.floor
            self.w0 = w0
            return table
        return None


def flip_wins(trace, at: int, x: str, choices: dict[int, int], w0: float) -> list[tuple[int, float]] | None:
    """Match and Keep's overlay numbers at the env's input ``at`` (``x``, a solver flip): ``[(choose j, win rate)]`` for
    every face-down card, the solver's pick first and then by value; a card's rate is ``w0`` (W at the map copy) plus
    the solver's value for flipping it next (``EnvEpisode.match_game_trace``'s W deltas), so the pick holds the
    largest. ``choices``: our ``opt k`` as the game's ``choose j`` (`Translator.match_choices`). None where the trace
    has no flip at ``at`` or its pick is not ``x`` (the numbers would not be this flip's)."""
    flip = next((f for f in trace if f[0] == at), None)
    if flip is None or x != f"opt {flip[1]}":
        return None
    _, pick, values = flip
    cards = [(k, v) for k, v in enumerate(values) if v is not None and k in choices]
    if pick not in dict(cards):
        return None
    cards.sort(key=lambda kv: (kv[0] != pick, -kv[1]))
    return [(choices[k], min(1.0, max(0.0, w0 + v))) for k, v in cards]
