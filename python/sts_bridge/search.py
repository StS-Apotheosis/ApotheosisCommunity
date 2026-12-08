"""Search at play time (the user, 2026-10-08: search when the agent plays counts toward the 80%
A20H goal): the trainer's lookahead, `sts_train.search.Lookahead` in the evaluation's ``lookahead``
mode (`sts_train.eval.policy_for`), run by the bridge on its shadow env with the numpy network.
`sts_train.search`'s module docs are the semantics; this is a port for one root at a time, in numpy.

**What it computes.** At a decision of a searched kind (`Player`'s ``kinds``: ``--search combat``
the four in-combat kinds, ``all`` every kind but MATCH_GAME (H1's training setting was ``all`` when it still included MATCH_GAME); Match and Keep is
never searched, the user's rule of 2026-10-20 as the trainer's: `kind_names`) with masked logits ``l`` and
value ``v``, **every legal action** ``a`` gets a ``q(a)`` (whatever the kind: the DECK_SELECT top-m of
before and its patches were retired on 2026-11-06, the user's decision, notes/design.md "Every macro
option searched"; an export's or a launch's recorded ``macro_top_m``, ``macro_complete``,
``macro_act_expanded`` and ``macro_top_fixed`` are ignored, `sts_train.eval.RETIRED_SEARCH_KEYS`), and
the act is the argmax of ``l + beta * q`` over the legal actions (``macro_beta`` at an out-of-combat
root; an option whose every line errored at the root step takes ``v``, the trainer's fallback):

- **combat roots** (the turn horizon, ``search_horizon turn``): ``combat_k`` determinized pool roots
  (K worlds, 1 by default; below); each action's line on each world follows the network's argmax ply
  by ply to the turn boundary (the leaf's turn number above the root's plus ``horizon_turns`` - 1:
  the next turn's start at 1, the default; below), the combat's end, a terminal, a cut, an engine
  error, or ``max_plies`` plies (END TURN forced at the last ply where legal; a line still open after
  it takes the critic where it stands). With ``close_on_win`` a line
  whose step wins its combat closes there; with ``take_free_kills`` a line's COMBAT_TURN nodes play a
  free kill the pool's probe (`VecEnv.pool_free_kill`: the prefilter, then the detector, the policy's
  play first) finds. A line's value is its rewards plus ``gamma`` times the value head at a
  non-terminal leaf, and ``q(a)`` the mean of its lines' values over the K worlds.
  ``search_horizon ply`` (depth 1): a line's value is ``r + gamma * V(child)``.
- **out-of-combat roots** (the combat-start horizon): ``macro_k`` determinized pool roots; every
  option on each, the line following the network's argmax, stepped in place, to the next combat's
  first decision (or a terminal, a cut, an error, ``macro_max_plies`` plies); ``q`` is the mean over
  the K worlds.

The reward along a line is the checkpoint's own (`sts_train.rewards.make_rule`, numpy: the run
reward with ``B`` for the Heart alone when the bridge plays heart runs, as the evaluation's search
follows its env config; with the run's floor refund, ``floor_refund`` in the export's ``search``
block, off when missing: a line that ends at a lost terminal pays the floor credit back, the trainer's
`_expand`: a macro line always, a combat wave's line as V's chain, `sts_train.rewards.combat_refund`);
the training-only terms (the free-kill penalty at the roots, the combat
turn cost) are 0, as in ``eval.py``. A child cut by UNIMPLEMENTED takes its parent's value, an
engine error the parent's value (the trainer's conventions, each where the trainer has it).

**K worlds at combat roots** (``combat_k`` K; ``ppo.py --search-combat-k``; track K, ported by
track E): a combat root is determinized K times, world 0 from the root's one seed (`root_seeds`, as
before) and world w from it plus ``w * WORLD_STRIDE`` mod 2^63 (`world_seeds`: the trainer's rule
for its own draw), every root action's line is followed on every world (line ``p * K + w``, the
trainer's root-action-major order), and ``q(a)`` is the mean over the worlds before the score
(``l + beta * q``), as the trainer's ``qfull``. The trainer's "copies of a card are one action"
rule belongs to the adaptive expansion alone (``combat_k_max``: the gap between the two best
*distinct* actions), not to the mean, and the expansion is unported: `unsearchable` refuses
``combat_k_max > 0``. The trainer's deduplication of identical leaf rows is its batching, not its
semantics: the bridge evaluates every leaf.

**The combat horizon of N turns** (``horizon_turns`` N; ``ppo.py --search-horizon-turns``; the export's
``search`` block, missing: 1; `sts_train.search`'s module docs "The combat horizon of N turns"): a
combat line closes at the first decision whose turn exceeds the root's by at least N (``turn >
root_turn + N - 1``), so the network plays with its training horizon. Everything else is the turn
horizon's: the combat's end, a terminal, a cut, an error and ``close_on_win`` close a line, the ply
bound forces END TURN at the last ply where legal (``max_plies`` is the export's, not scaled by N), and
at that last ply a line whose step passed a turn closes at that turn start, so a slow line may close
short of N turns (at N 1 the same rule closes every such line already). N > 1 needs the turn horizon
(`unsearchable`). The export's ``combat_k_flip`` (the run's threshold as a probability) is
informational here: it stands for ``combat_k_c``, whose expansion the bridge does not run.

**The two chains** (``chains`` ``"semi"``; ``ppo.py --chains semi``, track C2; `sts_train.search`'s
module docs "The two chains"; ported by track E): an export of ``--stacks shared`` carries the macro
critic W (`net.Net`). A **macro line** (an out-of-combat root's, every wave of it: the root's options
and the in-place plies) sums the **macro reward** (`rewards.make_rule(..., hp_term=macro_hp_scale)`:
the run reward without its HP term at 0, the trainer's ``macro_rule``) and prices every leaf with W
(``stack="macro"``: at the next fight's first decision too, where the routed value would be V); its
in-line argmax reads that pass's logits (the one policy head, the same logits). A **combat line**
keeps the run reward and the routed value (V in combat, W out of it), and a child of a combat wave
at ``scalars.turn`` 0 (it left the fight alive; a terminal's value is dropped, a blank's and an
error's replaced after) has its value multiplied by ``c_w``, in wave 1 and every ply (the trainer's
`_expand`: the rule keys on the child's turn alone, so a won fight straight into another fight's
first turn, ``close_on_win``'s case, keeps its routed V unweighed). The root's own value
(``v_root``: an errored child's fallback) is the root's routed value, W at a root out of combat. ``"step"`` (the default) is the
search of before, operation for operation.

**The combat exit term** (``combat_exit`` ``"const_diff"``; ``ppo.py --combat-exit const_diff``;
`sts_train.combat_exit`'s module docs; notes/design.md "The combat exit term C + W(y') - W(y°)
(2026-10-10)"): under ``chains semi`` a combat wave's child at ``scalars.turn`` 0 (it left its fight:
``c_w``'s rule, which const_diff replaces; ``c_w`` is 1 there) is valued ``C + (W(y') - W(y°))``
(``combat_exit_const`` C) in place of ``W(y')``: y° is the child's row with the ``combat_exit_reset``
items of **its root's pre-fight snapshot** (`combat_exit.ExitSnapshots.ycirc`, the trainer's own
code: the potions table, the potion verbs' mask bits and the potion items' claimability; max HP,
HP clamped to it; since 2026-10-13 ``gold``, the gold scalar, and ``deck``, the deck's card rows and
``deck_size``, which the bridge takes with no code of its own: its tracker observes the tables the
trainer's `ExitSnapshots.observes` names and `exit_root` ships every field the items have). W(y') is
the child's own value (the routed value at turn 0 is the macro critic:
`net.Net.forward`'s ``stack="macro"`` pass, one row at a time, so a second pass of y' gives the same
float: the first half of the trainer's float32 pair ``[y'; y°]``), W(y°) one more ``stack="macro"``
pass per child whose y° differs from y'. A child whose y° equals y' (in every table y° touches) takes
exactly C; a terminal, an engine error and a blank cut get no exit term (their values as before);
``close_on_win``'s won fight into another fight's turn keeps V. The snapshot is the player's
(`Player`'s one-env `ExitSnapshots`, which observes every decision's row as the trainer's tracker
observes every env step's: the last macro row, dropped with the episode, frozen through a fight; after
a Courier rebuild the decision's row is the rebuilt env's), passed with each combat root
(`Lookahead.search`'s ``exit``, `exit_root`) and shipped to the worker processes with each job. A
root without one (an episode that started in a fight: never from Neow) prices its exits at C, as the
trainer does. ``Result.extra["exit"]`` counts the children priced, those without a snapshot, those
passed again (``pass_rows``) and among them those whose potions table, max HP, gold or deck (its
card rows or ``deck_size``) differ.

**On the pool, never on the shadow.** The root is the shadow's env (`EnvEpisode`, with every RNG
resync and Courier rebuild the bridge applied) copied into a one-env `VecEnv`
(``VecEnv.load_episode``), then the trainer's own pool calls: ``pool_roots`` (the determinizer:
every root is resampled from a seed, so no line reads the true draw order, RNG state or unseen
lists, pools and pre-rolls of the run), ``pool_expand``, ``pool_step``, ``pool_free_kill``. The
search inherits the determinizer's documented gaps from training (crates/sts-engine/src/determinize.rs,
"Known gaps"): the fields a monster rolls at construction and shows only when it uses them (a
Louse's bite damage before its first bite) stay as rolled, as do the monsters and rewards a combat
event builds before its fight (their HP, its gold and relics: a line that wins the fight sees
them). The shadow's env is only read, so the search changes no game the bridge compares
(play-equivalence by construction, like the HUD).

**Seeds.** A root's determinization seeds are drawn from
``seed`` (``--search-seed``) and the decision's index (`root_seeds`): never from the game's seed, and
the same for the run and its prediction. The parity harness passes the trainer's own seeds instead
(`Lookahead.search`'s ``seeds``). No other noise is drawn (the retired DECK_SELECT top-m's Gumbel
draw was the one).

**Ties.** Where the trainer takes ``argmax`` (a line's policy, the take's kill, the root's improved
score), this port takes the lowest index within `TIE` of the largest value, the bridge's greedy rule
(`net.TIE`): identical actions (two copies of a card, Match and Keep's face-down cards) differ by
float noise, which decides a plain argmax by the machine and the batch. Such actions can still have
different futures, so a line through a tie may part from the trainer's (whose own choice there is
noise); `Wave.tie` flags those lines (`Result.extra["tie"]`) and `tests/search_parity.py`'s check
judges ``q`` on the others (equal within 1e-5 on H1's heart runs). With the trainer's ties broken by
this rule too (`tests/search_parity.align_ties`; ``record --tie-rule bridge``) every line agrees:
``python/sts_train/tests/test_bridge_search.py`` judges every line's value per world and every root's
action that way. The flag reaches `TIE_EDGE` beyond `TIE` (a diagnostic only: the actions are the
rule's): the trainer applies the rule to its own logits, which differ from the numpy pass's by float
noise (up to 5.7e-5 on ts_map 104.9M's 30,890 recorded roots), so an argmax whose next action is just
above `TIE` in numpy can be a tie in torch (one line of ts_map's recording, a margin of 1.011e-4).

**Workers.** `Pool` runs a root's actions round-robin in worker processes, each with its own mirror
of the shadow (`estimate.Mirror`: the adopted state after a recovery, the RNG resyncs, the soul-race repairs and the
Courier's overrides, checked against the shadow before every job) and its own pool; every line is the one this process would run, so the
choices are the same, only sooner. A worker failure turns the pool off for the run.

**Failures.** `Player` falls back to the network's greedy action for that decision when the search
raises (a Rust panic included) and counts it; a root the determinizer refuses (a Runic Dome
combat whose hidden rolls the engine did not record) is played by the network alone, as the trainer's search does. A search the bridge cannot
run (`unsearchable`: depth 2, the combat reward, the adaptive expansion of K worlds, ``chains semi``
without the macro critic, a combat exit term other than ``w`` and ``const_diff`` or one the
trainer refuses; the constant alone, ``const``, and V at the turn starts only, ``v_rows`` ``turn_start``, by name: not
ported) is refused when it starts.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from sts_env import layout, splitmix64

# `sts_train.search`'s kind lists (it imports torch, so the Mac cannot import it; tests/test_search.py
# checks these against its source).
COMBAT_KINDS = ("COMBAT_TURN", "HAND_SELECT", "GRID_SELECT", "CARD_CHOICE")
MACRO_KINDS = (
    "NEOW", "MAP", "EVENT", "MATCH_GAME", "COMBAT_REWARD", "CARD_REWARD", "BOSS_RELIC", "SHOP", "CAMPFIRE",
    "DECK_SELECT", "CHEST",
)
# The schema's ``decision_kind`` enum, in its order (tests/test_search.py checks it against the env's): ``launch --search``
# checks a kind list against it before the game starts; `Player` parses against the live schema's.
KIND_NAMES = ("TERMINAL", *COMBAT_KINDS, *MACRO_KINDS)
# `sts_train.search.NEVER_SEARCHED` and its message (tests/test_search.py checks them against its source): the kinds no
# search roots (the user, 2026-10-20: Match and Keep is never searched; `kind_names`).
NEVER_SEARCHED = ("MATCH_GAME",)
NEVER_SEARCHED_WHY = (
    "Match and Keep (MATCH_GAME) is never searched (the user, 2026-10-20: the event is too specialized for this search; "
    "a return to it needs a module of its own; sts_train.search's module docs \"The decision-kind mask\")"
)


def kind_names(spec: str | None, names, strict: bool = True) -> set[str]:
    """`sts_train.search.kind_names`: the decision-kind names a ``--search-kinds`` value searches, out of ``names``:
    None, empty or "all" is every kind but `NEVER_SEARCHED`'s (MATCH_GAME); else its comma-separated parts left to
    right, each adding ``combat``'s kinds, every kind (``all``) or a kind, and a part ``-KIND`` removing one (a no-op
    when it is not in the set). The result never holds MATCH_GAME: a part adding it is refused (ValueError,
    `NEVER_SEARCHED_WHY`), a part ``-MATCH_GAME`` is a no-op (an export's ``all,-MATCH_GAME`` reads as before).
    ``-combat`` and ``-all`` are refused (ValueError), as is an unknown name unless ``strict`` is False (kept as it
    is)."""
    if spec is None or spec.strip() in ("", "all"):
        return set(names) - set(NEVER_SEARCHED)
    out: set[str] = set()
    for part in spec.split(","):
        part = part.strip()
        drop = part.startswith("-")
        name = part[1:].strip() if drop else part
        if drop and name in ("combat", "all"):
            raise ValueError(f"{part!r}: an alias cannot be removed; remove kinds by name (e.g. all,-SHOP)")
        if name in NEVER_SEARCHED:
            if drop:
                continue  # never in the set: removing it is a no-op
            raise ValueError(f"{part!r}: {NEVER_SEARCHED_WHY}")
        if name == "combat":
            kinds = set(COMBAT_KINDS)
        elif name == "all":
            kinds = set(names)
        elif name in names or not strict:
            kinds = {name}
        else:
            raise ValueError(f"unknown decision kind {name!r} (have combat, all and {names})")
        out = out - kinds if drop else out | kinds
    return out - set(NEVER_SEARCHED)  # ``all`` added them


def names_macro_kind(spec: str | None) -> bool:
    """Whether a ``--search`` spec searches an out-of-combat kind (the trainer's `search.names_macro_kind`,
    torch-free): None, blank or ``all`` do; a list does if `kind_names` leaves a `MACRO_KINDS` name in it (never
    MATCH_GAME)."""
    return any(k in MACRO_KINDS for k in kind_names(spec, COMBAT_KINDS + MACRO_KINDS, strict=False))

TIE = 1e-4  # `net.TIE`: the lowest index within TIE of the largest value
TIE_EDGE = 1e-4  # `Wave.tie` flags an argmax with another action within TIE + TIE_EDGE (module docs "Ties")
NEG = np.float32(-1e9)  # the trainer's masked logit
_MASK64 = (1 << 64) - 1

# Why an out-of-combat line closed (`sts_train.search.CLOSE_REASONS`). The bridge's lines never close by
# ``fight_end`` or ``ceiling`` (the trainer's ``macro_leaf="fight_end"`` and its ply ceiling: `unsearchable`
# refuses the rollout leaf, and the ceiling cannot fire at the combat-start leaf).
OPEN = -1
CLOSE_REASONS = ("combat_start", "act_end", "death", "cap", "unimplemented", "error", "env_cap", "other", "fight_end", "ceiling",
                 "waypoint", "fork", "one_room", "ahead")
(COMBAT_START, ACT_END, DEATH, CAP, UNIMPLEMENTED, ERROR, ENV_CAP, OTHER, FIGHT_END, CEILING, WAYPOINT, FORK,
 ONE_ROOM, AHEAD) = range(len(CLOSE_REASONS))

# The training-only settings an export records but play ignores (module docs).
TRAINING_ONLY = ("amp_leaf", "dedup", "free_kill_penalty", "combat_turn_cost")

# `sts_train.search.WORLD_STRIDE` (tests/test_search.py checks it against the trainer's source): world
# w of a combat root is determinized with world 0's seed plus w times this, mod 2^63 (`world_seeds`).
WORLD_STRIDE = 0x9E3779B97F4A7C15
_MASK63 = (1 << 63) - 1
# `sts_train.chains.CHAINS`: the trainer's search modes of the two chains.
CHAINS = ("step", "semi")
# `sts_train.eval.RETIRED_SEARCH_KEYS` (tests/test_search.py checks it against the trainer's source): the DECK_SELECT
# settings retired 2026-11-06, which `settings_of` drops from an export's block (a copy, so that reading an export's
# block needs no import of the trainer's evaluation).
RETIRED_SEARCH_KEYS = ("macro_top_m", "macro_complete", "macro_act_expanded", "macro_top_fixed")
# The combat exit term's counts per root (`Lookahead._exit_diff`; the first three are the trainer's
# ``last`` keys of the same names).
EXIT_STATS = ("exit/priced", "exit/no_snapshot", "exit/pass_rows", "exit/potions", "exit/max_hp", "exit/gold", "exit/deck")
_NOT_DONE = np.zeros(1, dtype=bool)


def exit_observe(tracker, obs: dict) -> None:
    """A decision's row into a player's pre-fight snapshot (`Lookahead.exit_tracker`; ``obs`` the
    decision's observation, batch 1): `combat_exit.ExitSnapshots.observe` of a one-env ring (a macro
    row takes the snapshot, any other row leaves it), the tables its reset items read
    (`ExitSnapshots.observes`). Idempotent; the tracker is the episode's, so its start needs no
    drop."""
    tracker.observe({k: np.asarray(obs[k])[None] for k in tracker.observes}, 0, _NOT_DONE)


def exit_root(tracker) -> dict:
    """A tracker's snapshot as a root's ``exit`` (`Lookahead.search`): plain lists (a worker job
    carries it as JSON; the values round-trip exactly) and whether there is one (``valid``)."""
    fields, valid = tracker.current(np.zeros(1, dtype=np.int64))
    return {"valid": bool(valid[0]), **{f: a[0].tolist() for f, a in fields.items()}}


def settings_of(meta: dict) -> tuple[dict, str]:
    """The search settings of an export (``agent.json``): its ``search`` block
    (`sts_train.export_numpy.search_settings`), else `sts_train.eval.search_kw_of` of its run's
    arguments (an export from before the block: the trainer's defaults for whatever the run did not
    set); either way without the retired DECK_SELECT settings (`sts_train.eval.RETIRED_SEARCH_KEYS`: an
    export from before 2026-11-06 holds them in its block, as history; every legal option is expanded
    now). Returns the settings and where they came from (``"export"`` or ``"args"``)."""
    s = meta.get("search")
    if s:
        return {k: v for k, v in s.items() if k not in RETIRED_SEARCH_KEYS}, "export"
    from sts_train.eval import search_kw_of

    return search_kw_of((meta.get("model") or {}).get("args") or {}), "args"


def parse_kinds(spec: str | None, names: list[str]) -> frozenset[int]:
    """`sts_train.search.parse_kinds`: the decision-kind codes of a ``--search-kinds`` value (``combat``,
    ``all``/None, or comma-separated kind names, ``-KIND`` removing one; `kind_names`), never MATCH_GAME's: `Player`'s
    mask, so the bridge roots no Match and Keep decision whatever ``--search`` or the export's ``kinds`` say."""
    return frozenset(names.index(k) for k in kind_names(spec, names))


def greedy(values: np.ndarray, legal: np.ndarray | None = None, tie: float = TIE) -> int:
    """The lowest index within ``tie`` of the largest of ``values`` (among ``legal`` when given)."""
    v = np.asarray(values, dtype=np.float64)
    if legal is not None:
        v = np.where(legal, v, -np.inf)
    return int(np.flatnonzero(v >= v.max() - tie)[0])


def root_seeds(seed: int, decision: int, k: int) -> list[int]:
    """The determinization seeds of a root: a function of ``seed`` (``--search-seed``) and the
    decision's index alone (module docs). Seed ``i`` of decision ``d`` is the same whatever ``k``."""
    key = splitmix64((seed ^ splitmix64((decision << 8) & _MASK64)) & _MASK64)
    return [splitmix64(key ^ (i + 1)) for i in range(k)]


def world_seeds(seed: int, k: int) -> list[int]:
    """The K worlds' determinization seeds of a combat root whose one seed (world 0's: the
    trainer's one draw per env and call, here `root_seeds`'s) is ``seed``: ``[seed]`` at K 1, else
    world w's ``seed + w * WORLD_STRIDE`` mod 2^63, world 0 included (`sts_train.search`'s
    ``_improve_gen``: its draws are below 2^63, so its world 0 is the draw)."""
    if k == 1:
        return [int(seed)]
    return [(int(seed) + w * WORLD_STRIDE) & _MASK63 for w in range(k)]


@dataclass
class Wave:
    """One wave's children (`Lookahead._expand`): pool slot ids, flags, reward, value, the
    network's argmax, and what the lines read of each child."""

    ids: np.ndarray
    done: np.ndarray
    term: np.ndarray
    trunc: np.ndarray
    err: np.ndarray
    r: np.ndarray
    v: np.ndarray
    q: np.ndarray
    act: np.ndarray
    logits: np.ndarray
    turn: np.ndarray
    kind: np.ndarray
    outcome: np.ndarray
    won: np.ndarray
    end_ok: np.ndarray
    tie: np.ndarray  # the network's argmax is ambiguous: another legal action within TIE + TIE_EDGE of it
    potions: np.ndarray  # the children's potions tables (the next wave's parents' under the reward-potion rule: `_exit_diff`)

    def take(self, sel: np.ndarray) -> "Wave":
        return Wave(**{k: getattr(self, k)[sel] for k in self.__dataclass_fields__})


@dataclass
class Result:
    """One root's search: the improved scores (``score``, the legal actions' ``l + beta * q``, the
    illegal ones' ``l``), the ``q`` per action (NaN where none), the action (the score's greedy pick), and its cost."""

    kind: str
    action: int
    policy_action: int
    score: np.ndarray
    q: np.ndarray
    seconds: float
    leaves: int
    lines: int
    plies: int
    searched: bool = True
    why: str | None = None
    extra: dict = field(default_factory=dict)


class Lookahead:
    """The search of one root at a time on a one-env `VecEnv` (module docs). ``net``: the numpy
    network (`net.Net`); ``kw``: `sts_train.search.Lookahead`'s keyword arguments as
    `sts_train.eval.search_kw_of` gives them (the export's ``search`` block, `settings_of`);
    ``cfg``: the shadow's env config (the pool's game; the reward's heart rule follows its final
    act, as the evaluation's search follows its env's). ``threads``: the pool's threads."""

    def __init__(self, net, kw: dict, cfg: dict, threads: int = 2):
        from sts_env import VecEnv
        from sts_train.rewards import (afterstate_nodes, auto_claims_potions, combat_refund, discard_only_for_waiting_potion, make_rule,
                                       plays_final_act, weights_array, hp_scale_of)

        why = unsearchable(kw)
        if why is not None:
            raise ValueError(f"the bridge cannot run this search: {why}")
        horizon = kw.get("horizon", "ply")
        self.net, self.kw = net, dict(kw)
        self.beta, self.gamma = float(kw.get("beta", 10.0)), float(kw.get("gamma", 1.0))
        mb = kw.get("macro_beta")
        self.macro_beta = self.beta if mb is None else float(mb)
        self.horizon, self.max_plies = horizon, int(kw.get("max_plies", 8))
        # The combat horizon of N turns (module docs; an export from before it: 1).
        self.horizon_turns = 1 if kw.get("horizon_turns") is None else int(kw["horizon_turns"])
        self.macro_k, self.macro_max_plies = int(kw.get("macro_k", 4)), int(kw.get("macro_max_plies", 24))
        # ``w_at_x0``: whether W is trained at a fight's first decision (`configure` reads it: the bridge's macro lines
        # close there). The retired DECK_SELECT settings an old export's ``kw`` may hold are not read (module docs).
        self.w_at_x0 = True if kw.get("w_at_x0") is None else bool(kw["w_at_x0"])
        self.cap_terminal = bool(kw.get("cap_terminal", False))
        self.take_kills = bool(kw.get("take_free_kills", False))
        self.close_on_win = bool(kw.get("close_on_win", False))
        # K worlds at combat roots and the two chains (module docs).
        self.combat_k = int(kw.get("combat_k") or 1)
        self.chains = kw.get("chains") or "step"
        self.c_w = float(1.0 if kw.get("c_w") is None else kw["c_w"])
        self.macro_hp_scale = float(kw.get("macro_hp_scale") or 0.0)
        if self.chains == "semi" and not getattr(net, "has_w", False):
            raise ValueError("chains semi prices the macro lines' leaves with the macro critic W (stack='macro'): the network "
                             "has one critic (an export of --stacks shared has both)")
        self.env = VecEnv(1, threads, 0, cfg)
        s = self.schema = self.env.schema()
        # The afterstate nodes (``"sts": {"afterstate_nodes": ...}``, 2026-10-28, the env's default since 2026-11-01; the
        # trainer's `Lookahead.forced_rows`): the out-of-combat rows the env surfaces with at most one legal action beyond the
        # potion verbs are not searched (the player acts by the network). Read as the shadow's env reads the config
        # (`sts_train.rewards.afterstate_nodes`: a run config without the key plays the rule); off under ``false``: the search
        # of before, bit for bit. (The run-ending kill's terminal, ``"sts": {"run_ends_at_kill": ...}``, 2026-11-03, needs no
        # reader here: the shadow's env ends the episode at the kill, and the trailing Proceed row of ``false`` was a forced
        # row the player never searched; the trainer's `Lookahead` reads none either.)
        self.forced_rows = afterstate_nodes(cfg)
        self.potion_verbs = np.zeros(layout.ACTION_COUNT, dtype=bool)
        self.potion_verbs[layout.USE_POTION_BASE : layout.DISCARD_POTION_BASE + layout.MAX_POTIONS] = True
        # The combat exit term (module docs): y°'s rewriting (`ExitSnapshots.ycirc` of one env) and C;
        # the root's snapshot is set per call (`lines`' ``exit``).
        self.combat_exit = kw.get("combat_exit") or "w"
        self.exit, self.exit_const = None, None
        self._exit_root: tuple[dict[str, np.ndarray], np.ndarray] | None = None
        if self.combat_exit != "w":
            from sts_train.combat_exit import DEFAULT_CONST, DEFAULT_RESET, ExitSnapshots

            const = DEFAULT_CONST if kw.get("combat_exit_const") is None else float(kw["combat_exit_const"])
            # The env's reward-potion rule (the shadow's config): y° takes a line's exit step's claims (`_exit_diff`); its
            # discard rule (``discard_only_for_waiting_potion``, on by default): y°'s DISCARD bits recomputed by it, as
            # the trainer's tracker does (one set of rules: the mask itself is the shadow env's).
            self.exit = ExitSnapshots(s, 1, kw.get("combat_exit_reset") or DEFAULT_RESET, macro_kinds=MACRO_KINDS,
                                      auto_potions=auto_claims_potions(cfg), discard_rule=discard_only_for_waiting_potion(cfg))
            self.exit_const = float(const)
        self._root_potions: np.ndarray | None = None  # the combat root's potions table (the rule above: `lines`)
        self.heart = plays_final_act(cfg)
        reward = kw.get("reward", "combat")
        rule_args = (s, reward, float(kw.get("win_bonus", 3.0)), float(kw.get("progress", 0.3)),
                     float(kw.get("act_bonus", 0.0) or 0.0), self.heart)
        # The floor refund (`sts_train.rewards`' module docs; the export's ``search`` block, missing: off): a line that ends
        # lost pays the floor credit back where the network's critics learnt it: the macro lines' rule always, the combat
        # waves' as V's chain (`combat_refund`: not under chains semi with the const_diff exit).
        self.floor_refund = bool(kw.get("floor_refund") or False)
        # The HP term's scale (`sts_train.rewards`' module docs "The HP scale per class"): the shadow's class's starting max
        # HP, read from its config as ``heart`` is (80, the rules' default, for the Ironclad), as the trainer's search does.
        self.hp_scale = hp_scale_of(cfg)
        self.rule = make_rule(*rule_args, floor_refund=combat_refund(self.floor_refund, self.chains, self.combat_exit),
                              hp_scale=self.hp_scale)
        # The macro lines' reward (chains semi): the run reward without its HP term, or with the shaping
        # term (healed - lost) / macro_hp_scale (the trainer's `macro_rule`, one rule object).
        self.macro_rule = (make_rule(*rule_args, hp_term=self.macro_hp_scale, floor_refund=self.floor_refund, hp_scale=self.hp_scale)
                           if self.chains == "semi" else None)
        self.w = weights_array(s, kw.get("weights"))
        names = list(s.enums["decision_kind"])
        self.kind_names = names
        self.macro_codes = frozenset(names.index(k) for k in MACRO_KINDS if k in names)
        self.combat_codes = np.asarray([names.index(k) for k in COMBAT_KINDS if k in names])
        self.deck_select = names.index("DECK_SELECT")
        self.turn_code = names.index("COMBAT_TURN")
        self.terminal_code = names.index("TERMINAL")
        self.col_kind, self.col_turn = s.col("scalars", "decision_kind"), s.col("scalars", "turn")
        self.col_won = s.col("events", "combat_won")
        self.outcome = {n: i for i, n in enumerate(s.enums["outcome"])}
        self.cap_codes = np.asarray([self.outcome.get("TURN_CAP", -1), self.outcome.get("DECISION_CAP", -1)])
        self.tables = [t for t in net.tables]
        self._block: dict[str, np.ndarray] = {}
        self._cap = 0
        self.stats: dict[str, float] = {}

    def is_macro(self, kind: int) -> bool:
        """Whether a root of decision kind ``kind`` gets the combat-start horizon (K worlds)."""
        return kind in self.macro_codes

    # -- the pool's waves ----------------------------------------------------------------------
    def _out(self, k: int) -> dict[str, np.ndarray]:
        if k > self._cap:
            self._cap = max(k, 2 * self._cap, 32)
            self._block = self.env.alloc_pool_block(self._cap)
        return {name: arr[:k] for name, arr in self._block.items()}

    def _evaluate(self, out: dict[str, np.ndarray], rows: np.ndarray, stack: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The network on block rows ``rows``: masked logits ``[n, 256]`` and values ``[n]`` (the
        routed value, or ``stack``'s critic: `net.Net.forward`)."""
        lg = np.full((len(rows), 256), NEG, dtype=np.float32)
        v = np.zeros(len(rows))
        for j, i in enumerate(rows):
            obs = {t: out[t][i : i + 1] for t in self.tables}
            lg[j], v[j] = self.net.forward(obs, out["mask"][i]) if stack is None else self.net.forward(obs, out["mask"][i], stack)
        self.stats["leaves"] = self.stats.get("leaves", 0) + len(rows)
        return lg, v

    def _exit_diff(self, out: dict[str, np.ndarray], cand: np.ndarray, v: np.ndarray, before: np.ndarray | None = None) -> np.ndarray:
        """``W(y') - W(y°)`` of block rows ``cand`` (a combat wave's children that left their fight
        alive; ``v`` the wave's values, W(y') at those rows): y° from each row and the root's pre-fight
        snapshot (`combat_exit.ExitSnapshots.ycirc`), one ``stack="macro"`` pass per row whose y°
        differs, 0 at the others (the term is then exactly C: module docs). Counts into ``stats``
        (``exit/priced``, ``exit/no_snapshot``, ``exit/pass_rows``, and of those passed
        ``exit/potions``, ``exit/max_hp``, ``exit/gold`` and ``exit/deck``: the rows whose potions
        table, max HP, gold, or deck rows and ``deck_size`` the reset changed). ``before``: the rows' parents' ``potions``
        (the env's reward-potion rule: the exit steps' claims go into y°, `combat_exit.ExitSnapshots.ycirc`)."""
        if self._exit_root is None:
            raise RuntimeError("the combat exit term prices a combat line's exit with its root's pre-fight snapshot: none was set")
        snaps = self.exit
        n = len(cand)
        rows = {t: out[t][cand] for t in snaps.needs}
        fields, has = self._exit_root
        snap = {f: np.repeat(a, n, axis=0) for f, a in fields.items()}
        mod, changed = (snaps.ycirc(rows, snap, np.repeat(has, n)) if before is None
                        else snaps.ycirc(rows, snap, np.repeat(has, n), before))
        st = self.stats
        st["exit/priced"] = st.get("exit/priced", 0) + n
        st["exit/no_snapshot"] = st.get("exit/no_snapshot", 0) + (0 if has[0] else n)
        st["exit/pass_rows"] = st.get("exit/pass_rows", 0) + int(changed.sum())
        diff = np.zeros(n)
        for j in np.flatnonzero(changed):
            i = cand[j]
            if "potions" in mod:
                st["exit/potions"] = st.get("exit/potions", 0) + int((mod["potions"][j] != rows["potions"][j]).any())
            if "max_hp" in snaps.items:
                st["exit/max_hp"] = st.get("exit/max_hp", 0) + int(mod["scalars"][j, snaps.c_max_hp] != rows["scalars"][j, snaps.c_max_hp])
            if "gold" in snaps.items:
                st["exit/gold"] = st.get("exit/gold", 0) + int(mod["scalars"][j, snaps.c_gold] != rows["scalars"][j, snaps.c_gold])
            if "deck" in snaps.items:
                st["exit/deck"] = st.get("exit/deck", 0) + int((mod["cards"][j] != rows["cards"][j]).any()
                                                               or (mod["cards_b"][j] != rows["cards_b"][j]).any()
                                                               or mod["scalars"][j, snaps.c_deck_size] != rows["scalars"][j, snaps.c_deck_size])
            obs = {t: (mod[t][j : j + 1] if t in mod else out[t][i : i + 1]) for t in self.tables}
            mask = mod["mask"][j] if "mask" in mod else out["mask"][i]
            _, w_circ = self.net.forward(obs, mask, "macro")
            diff[j] = v[i] - w_circ
        self.stats["leaves"] = self.stats.get("leaves", 0) + int(changed.sum())
        return diff

    def _set_exit_root(self, root: dict | None) -> None:
        """The root's pre-fight snapshot for its combat lines (`exit_root`'s dict; module docs)."""
        if root is None:
            raise ValueError("the combat exit term needs the combat root's pre-fight snapshot (exit: `exit_root` of the "
                             "player's tracker)")
        fields = {f: np.asarray(root[f], dtype=a.dtype).reshape(a.shape) for f, a in self.exit.fields.items()} \
            if root.get("valid") else {f: np.zeros_like(a) for f, a in self.exit.fields.items()}
        self._exit_root = (fields, np.asarray([bool(root.get("valid"))]))

    def exit_tracker(self):
        """A tracker of the pre-fight snapshot for one episode (`combat_exit.ExitSnapshots` of one
        env; `exit_observe` each decision, `exit_root` at a root), or None without the combat exit
        term."""
        if self.exit is None:
            return None
        from sts_train.combat_exit import ExitSnapshots

        return ExitSnapshots(self.schema, 1, self.exit.items, macro_kinds=MACRO_KINDS, auto_potions=self.exit.auto_potions,
                             discard_rule=self.exit.discard_rule)

    def _before_kw(self, potions) -> dict:
        """`_expand`'s ``before`` (the parents' potions) under the env's reward-potion rule, nothing otherwise (the call
        of before, which an override of `_expand` with the old signature still serves)."""
        return {"before": potions} if self.exit is not None and self.exit.auto_potions and potions is not None else {}

    def _expand(self, parents: np.ndarray, actions: np.ndarray, v_fallback: np.ndarray, in_place: bool = False,
                macro: bool = False, before: np.ndarray | None = None) -> Wave:
        """One wave (`sts_train.search.Lookahead._expand`): the children of the (slot, action) pairs
        (``in_place``: the slots stepped in place, a macro line's playout), their reward, and the
        network on every child whose value or action a line can read; ``q = r + gamma * (1 -
        terminated) * v``, the parent's value (``v_fallback``) for an UNIMPLEMENTED cut's ``v`` and
        an engine error's ``q``. ``macro``: a macro line's wave, which under ``chains semi`` sums the
        macro reward and reads W at every child; a combat wave's child out of combat is weighed by
        ``c_w`` there (module docs). ``before``: the parents' ``potions`` tables (a combat wave under the env's
        reward-potion rule: `_exit_diff`)."""
        macro_wave = self.chains == "semi" and macro
        stack = "macro" if macro_wave else None
        rule = self.macro_rule if macro_wave else self.rule
        k = len(parents)
        out = self._out(k)
        actions = np.asarray(actions, dtype=np.int32)
        if in_place:
            self.env.pool_step(parents, actions, out)
            ids = np.asarray(parents, dtype=np.uint32)
        else:
            ids = self.env.pool_expand(parents, actions, out)
        term = out["terminated"].astype(bool)
        trunc = out["truncated"].astype(bool)
        if self.cap_terminal:
            term = term | (trunc & np.isin(out["outcome"], self.cap_codes))
        err = out["error_code"] != 0
        done = term | trunc
        sc = out["scalars"]
        turn, kind = sc[:, self.col_turn].astype(np.int64), sc[:, self.col_kind].astype(np.int64)
        blank = trunc & ~term & (kind == self.terminal_code)
        if rule is not None:
            zeros = np.zeros(k)
            r, _, _ = rule.step(zeros, zeros, out["events"], done.astype(np.float64), rule.enemy_hp(out["monsters"]), out["ep_stats"],
                                terminal=term)  # (the floor refund at a child ended without a bootstrap)
            r = np.asarray(r, dtype=np.float64)
        else:
            r = out["events"].astype(np.float32) @ self.w
        # The network where a line can read it: every child but a terminal (q = r), an engine
        # error (the parent's value) and an UNIMPLEMENTED cut (the parent's value).
        need = np.flatnonzero(~(term | err | blank))
        logits = np.full((k, 256), NEG, dtype=np.float32)
        v = np.zeros(k)
        if len(need):
            logits[need], v[need] = self._evaluate(out, need, stack)
        if self.chains == "semi" and not macro_wave and self.exit is not None:
            # The combat exit term (module docs): a combat wave's child out of combat (turn 0) left the
            # fight, priced C + (W(y') - W(y°)) (a terminal's value is dropped below, a blank's and an
            # error's replaced, as the trainer's `_resolve`: the difference only where it is used).
            diff = np.zeros(k)
            cand = np.flatnonzero((turn == 0) & ~term & ~err & ~blank)
            if len(cand):
                diff[cand] = (self._exit_diff(out, cand, v) if before is None or not self.exit.auto_potions
                              else self._exit_diff(out, cand, v, np.asarray(before)[cand]))
            v = np.where(turn == 0, self.exit_const + diff, v)
        elif self.chains == "semi" and not macro_wave and self.c_w != 1.0:
            # A combat wave's child out of combat (turn 0) left the fight alive: its routed value is W,
            # weighed by c_w (a terminal's is dropped below, a blank's and an error's replaced).
            v = np.where(turn == 0, self.c_w * v, v)
        v = np.where(blank, v_fallback, v)
        q = r + self.gamma * (~term) * v
        q = np.where(err, v_fallback, q)
        act = np.zeros(k, dtype=np.int32)
        tie = np.zeros(k, dtype=bool)
        for i in need:
            act[i] = greedy(logits[i])
            tie[i] = int((logits[i] >= logits[i].max() - TIE - TIE_EDGE).sum()) > 1
        return Wave(
            ids=ids, done=done, term=term, trunc=trunc, err=err, r=np.asarray(r, dtype=np.float64), v=v, q=q, act=act,
            logits=logits, turn=turn, kind=kind, outcome=out["outcome"].astype(np.int64),
            won=out["events"][:, self.col_won] > 0, end_ok=out["mask"][:, layout.END_TURN] != 0, tie=tie,
            potions=out["potions"].copy(),
        )

    # -- the turn horizon ------------------------------------------------------------------------
    def _won_on(self, w: Wave) -> np.ndarray:
        """A step that won its combat into another combat's decision (``close_on_win``)."""
        if not self.close_on_win:
            return np.zeros(len(w.won), dtype=bool)
        return w.won & (w.turn != 0)

    def _take(self, cur: Wave, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The lines' free kills at a ply (`sts_train.search.Lookahead._take`): COMBAT_TURN nodes
        probed on the pool; a node with a kill plays the policy's choice when it is one, else the
        set's play with the largest logit. Returns the actions and the rows that took a kill."""
        self._kill_tie = np.zeros(len(a), dtype=bool)
        cand = np.flatnonzero(cur.kind == self.turn_code)
        if len(cand) == 0:
            return a, cand
        out = self.env.pool_free_kill(cur.ids[cand], a[cand], False)
        flags, words = out[:, 3], out[:, :3]
        has = ((flags & layout.PROBE_RAN) != 0) & (words != 0).any(1)
        self.stats["take_probes"] = self.stats.get("take_probes", 0) + len(cand)
        if not has.any():
            return a, cand[:0]
        rows = cand[has]
        km = layout.free_kill_mask(words[has])
        a = a.copy()
        for j, i in enumerate(rows):
            if not km[j, a[i]]:
                a[i] = greedy(cur.logits[i], km[j])
                z = np.where(km[j], cur.logits[i], -np.inf)
                self._kill_tie[i] = int((z >= z.max() - TIE - TIE_EDGE).sum()) > 1
        self.stats["take_kills"] = self.stats.get("take_kills", 0) + len(rows)
        return a, rows

    def _to_boundary(self, w1: Wave, root_turn: int) -> tuple[np.ndarray, int, np.ndarray]:
        """`sts_train.search.Lookahead._to_boundary_gen` for one root: every wave-1 line followed
        with the network's argmax to the turn boundary (``horizon_turns`` N turns ahead: a decision whose
        turn exceeds ``root_turn + N - 1``) or the combat's end; returns each line's q,
        the plies expanded, and which lines took an ambiguous argmax (`Wave.tie`: where a plain
        argmax decides by float noise, so the trainer's line may have gone the other way)."""
        g = self.gamma
        n = len(w1.ids)
        ret = w1.r.copy()
        disc = np.full(n, g)
        N = self.horizon_turns
        stop_turn = root_turn + N - 1  # a line closes at the first decision whose turn exceeds it
        won = self._won_on(w1)
        closed1 = w1.done | w1.err
        left = (((w1.turn == 0) & (root_turn > 0)) | won) & ~closed1
        open_ = ~closed1 & (w1.turn <= stop_turn) & ~left
        q_line = w1.q.copy()
        tied = np.zeros(n, dtype=bool)
        cur, idx, plies = w1, np.arange(n), 0
        for ply in range(self.max_plies):
            sel = np.flatnonzero(open_[idx])
            if len(sel) == 0:
                break
            lines = idx[sel]
            c = cur.take(sel)
            a = c.act.copy()
            tie = c.tie.copy()
            if ply == self.max_plies - 1:  # the ply bound: END TURN where legal
                a = np.where(c.end_ok, layout.END_TURN, a).astype(np.int32)
                tie &= ~c.end_ok
            if self.take_kills:
                a, took = self._take(c, a)
                tie[took] |= self._kill_tie[took]
            tied[lines] |= tie
            w = self._expand(c.ids, a, c.v, **self._before_kw(c.potions))
            plies += len(sel)
            ret[lines] += disc[lines] * w.r
            won = self._won_on(w)
            left = (((w.turn == 0) & (root_turn > 0)) | won) & ~(w.done | w.err)
            closed = w.done | w.err | (w.turn > stop_turn) | left
            if N > 1 and ply == self.max_plies - 1:  # the ply bound's last ply: a line whose step passed a turn closes there
                closed = closed | (w.turn > c.turn)
            leaf_v = np.where(w.err, c.v, w.v)
            value = ret[lines] + disc[lines] * np.where(w.term, 0.0, leaf_v)
            q_line[lines] = np.where(closed, value, q_line[lines])
            open_[lines] = open_[lines] & ~closed
            disc[lines] = disc[lines] * g
            cur, idx = w, lines
        still = np.flatnonzero(open_[idx])
        if len(still):  # still mid-turn after the bound (END TURN never legal): the critic there
            lines = idx[still]
            q_line[lines] = ret[lines] + disc[lines] * cur.v[still]
        return q_line, plies, tied

    # -- the combat-start horizon ----------------------------------------------------------------
    def _close_reasons(self, w: Wave) -> np.ndarray:
        """`sts_train.search.Lookahead._close_reasons`."""
        code = self.outcome.get
        out = np.full(len(w.done), OPEN, dtype=np.int64)
        out[np.isin(w.kind, self.combat_codes) & (w.turn > 0)] = COMBAT_START
        oc = w.outcome
        out[w.done] = OTHER
        out[w.done & np.isin(oc, [code("ACT_END", -1), code("VICTORY", -1)])] = ACT_END
        out[w.done & (oc == code("DEATH", -1))] = DEATH
        out[w.done & np.isin(oc, self.cap_codes)] = ENV_CAP
        out[w.done & (oc == code("UNIMPLEMENTED", -1))] = UNIMPLEMENTED
        out[w.err] = ERROR
        return out

    def _to_combat_start(self, w1: Wave) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """`sts_train.search.Lookahead._to_combat_start_gen`: every macro line from its wave-1 child,
        the network's argmax at each decision, its slot stepped in place, until a combat kind's
        decision in combat, a terminal, a cut, an error, or ``macro_max_plies`` plies. Returns the
        lines' q, their plies (the root option included) and close reasons."""
        g = self.gamma
        n = len(w1.ids)
        ret = w1.r.copy()
        disc = np.full(n, g)
        q_line = w1.q.copy()
        length = np.ones(n, dtype=np.int64)
        reason = self._close_reasons(w1)
        self._macro_tied = np.zeros(n, dtype=bool)
        cur, idx = w1, np.arange(n)
        for _ in range(self.macro_max_plies):
            sel = np.flatnonzero(reason[idx] == OPEN)
            if len(sel) == 0:
                break
            lines = idx[sel]
            c = cur.take(sel)
            self._macro_tied[lines] |= c.tie
            w = self._expand(c.ids, c.act, c.v, in_place=True, macro=True)
            length[lines] += 1
            at_parent = ret[lines] + disc[lines] * c.v
            ret[lines] += disc[lines] * w.r
            disc[lines] = disc[lines] * g
            rs = self._close_reasons(w)
            closed = rs != OPEN
            value = ret[lines] + disc[lines] * np.where(w.term, 0.0, w.v)
            value = np.where(w.err, at_parent, value)
            q_line[lines] = np.where(closed, value, q_line[lines])
            reason[lines[closed]] = rs[closed]
            cur, idx = w, lines
        still = np.flatnonzero(reason[idx] == OPEN)
        if len(still):  # the ply cap: the critic where the line stands
            lines = idx[still]
            q_line[lines] = ret[lines] + disc[lines] * cur.v[still]
            reason[lines] = CAP
        return q_line, length, reason

    # -- one root ------------------------------------------------------------------------------
    def forced(self, mask) -> bool:
        """Whether the decision is a forced row the afterstate nodes surfaced (`forced_rows`; the trainer's
        `Lookahead.forced`): at most one legal action beyond the potion verbs. False when the config turns the nodes off."""
        return self.forced_rows and int((np.asarray(mask).reshape(-1) != 0)[~self.potion_verbs].sum()) <= 1

    def options(self, legal: np.ndarray) -> np.ndarray:
        """The root actions to expand, ascending: every legal one, whatever the root's kind (module docs)."""
        return np.flatnonzero(legal).astype(np.int32)

    def lines(self, episode, kind: int, root_turn: int, v_root: float, seeds: list[int], actions,
              exit: dict | None = None) -> dict | None:
        """The lines of root actions ``actions`` from ``episode``'s decision (an `EnvEpisode`, only
        read; module docs): a combat root's on ``combat_k`` determinized pool roots (from
        ``seeds[0]``: `world_seeds`), an out-of-combat root's on ``macro_k`` (``seeds``), ``q``
        their mean. ``exit``: the root's pre-fight snapshot (`exit_root`), which a combat root needs
        under the combat exit term. Returns ``q`` and ``tie``
        per action (`Wave.tie`: a line through an ambiguous argmax), ``err`` per action (every line's
        root step errored: no searched q),
        the lines, plies and leaves, an out-of-combat root's close reasons and under the combat exit
        term its counts (``exit``); None when the determinizer refused the root. A worker process runs
        a share of a root's actions (`Pool`): every line is the same either way."""
        self.stats = {}
        actions = np.asarray(actions, dtype=np.int32)
        macro = kind in self.macro_codes
        if self.exit is not None and not macro:
            self._set_exit_root(exit)
        self.env.load_episode(0, episode)
        if self.exit is not None and self.exit.auto_potions and not macro:  # the combat lines' first parents (`_combat`)
            self._root_potions = np.asarray(episode.observation()["potions"])
        try:
            if macro:
                out = self._macro(float(v_root), seeds, actions)
            else:
                out = self._combat(float(v_root), root_turn, seeds[0], actions)
        finally:
            self.env.pool_clear()
            self._exit_root = None
            self._root_potions = None
        if out is not None:
            out["leaves"] = int(self.stats.get("leaves", 0))
            if self.exit is not None:
                out["exit"] = {k[5:]: int(self.stats.get(k, 0)) for k in EXIT_STATS}
        return out

    def search(self, episode, obs: dict, ml: np.ndarray, v_root: float, seeds: list[int],
               pool: "Pool | None" = None, snap: dict | None = None, exit: dict | None = None) -> Result:
        """The search of the root at ``episode``'s decision (an `EnvEpisode`, only read; ``obs`` its
        observation): ``ml`` its masked logits and ``v_root`` its value (the network's routed value);
        ``seeds``: one determinization seed for a combat root (world 0's; its ``combat_k`` worlds
        derive from it, `world_seeds`), ``macro_k`` for an out-of-combat one (`is_macro`).
        ``pool`` (with ``snap``, the
        shadow's `estimate.snapshot`): the lines in worker processes when there are enough of them
        (`Pool.MIN_LINES`). ``exit``: the root's pre-fight snapshot (`exit_root` of the player's
        tracker), which a combat root needs under the combat exit term (module docs). Returns a
        `Result` (``searched`` False when the determinizer refused the root: the action is then the
        network's own)."""
        t0 = time.perf_counter()
        ml = np.asarray(ml, dtype=np.float32)
        sc = np.asarray(obs["scalars"])[0]
        kind, root_turn = int(sc[self.col_kind]), int(sc[self.col_turn])
        legal = np.asarray(obs["mask"])[0] != 0
        pol = greedy(ml, legal)
        macro = kind in self.macro_codes
        name = self.kind_names[kind]
        if len(seeds) != (self.macro_k if macro else 1):
            raise ValueError(f"a {name} root takes {self.macro_k if macro else 1} seeds, not {len(seeds)}")
        acts = self.options(legal)
        n_lines = len(acts) * (self.macro_k if macro else self.combat_k)
        out: dict | None | bool = False
        if self.exit is not None and not macro and exit is None:
            raise ValueError("the combat exit term needs the combat root's pre-fight snapshot (exit: `exit_root` of the "
                             "player's tracker)")
        if pool is not None and snap is not None and pool.usable(n_lines):
            try:
                out = pool.lines(snap, kind, root_turn, float(v_root), seeds, acts, exit)
            except Exception as e:  # noqa: BLE001 - the pool is off from here; this root runs in this process
                pool.fail(e)
        if out is False:
            out = self.lines(episode, kind, root_turn, float(v_root), seeds, acts, exit)
        if out is None:
            return Result(name, pol, pol, ml.copy(), np.full(256, np.nan), time.perf_counter() - t0, 0, 0, 0,
                          searched=False, why="not determinized")
        q = np.full(256, np.nan)
        tie = np.zeros(256, dtype=bool)
        q[acts] = out["q"]  # every legal option has its lines (an option whose every root step errored: the root's value)
        tie[acts] = out["tie"]
        beta = self.macro_beta if macro else self.beta
        score = np.where(legal, ml + beta * np.nan_to_num(q, nan=0.0), ml).astype(np.float64)
        action = greedy(score, legal)
        extra = {"tie": tie, "expanded": acts, "workers": out.get("workers", 0), "worlds": self.macro_k if macro else self.combat_k}
        if "q_k" in out:  # the lines' values per expanded action and world (in this process; tests)
            extra["q_k"] = out["q_k"]
        if "exit" in out:  # the combat exit term's counts (module docs)
            extra["exit"] = out["exit"]
        if macro:
            extra.update(options=len(acts), closed=out.get("closed", {}))
        return Result(name, action, pol, score, q, time.perf_counter() - t0, int(out["leaves"]), int(out["lines"]),
                      int(out["plies"]), extra=extra)

    def _combat(self, v_root: float, root_turn: int, seed: int, act: np.ndarray) -> dict | None:
        """A combat root's lines (module docs): K worlds from ``seed`` (`world_seeds`), every root
        action on each (line ``p * K + w``), ``q`` the mean over the worlds."""
        K = self.combat_k
        ids, failed = self.env.pool_roots(np.zeros(K, dtype=np.int64), np.asarray(world_seeds(seed, K), dtype=np.uint64),
                                          strict=False)
        if len(failed):
            return None
        n = len(act)
        lo, lk = np.repeat(np.arange(n), K), np.tile(np.arange(K), n)
        before = None if self._root_potions is None else np.repeat(self._root_potions, n * K, axis=0)
        w1 = self._expand(np.asarray(ids)[lk], act[lo], np.full(n * K, v_root), **self._before_kw(before))
        plies = 0
        tie = np.zeros(n * K, dtype=bool)
        if self.horizon == "turn":
            q_line, plies, tie = self._to_boundary(w1, root_turn)
        else:
            q_line = w1.q
        return {"q": q_line.reshape(n, K).mean(1), "tie": tie.reshape(n, K).any(1), "err": w1.err.reshape(n, K).all(1),
                "lines": n * K, "plies": plies + n * K, "q_k": q_line.reshape(n, K)}

    def _macro(self, v_root: float, seeds: list[int], a: np.ndarray) -> dict | None:
        """An out-of-combat root's lines (module docs): K worlds from ``seeds``, every option of ``a`` on each (line
        ``p * K + w``), ``q`` the mean over the worlds, ``err`` per option whether every line's root step errored (no
        searched q)."""
        K = self.macro_k
        ids, failed = self.env.pool_roots(np.zeros(K, dtype=np.int64), np.asarray(seeds, dtype=np.uint64), strict=False)
        if len(failed):
            return None
        n_opt = len(a)
        if n_opt == 0:
            return {"q": np.zeros(0), "tie": np.zeros(0, dtype=bool), "err": np.zeros(0, dtype=bool), "lines": 0, "plies": 0,
                    "q_k": np.zeros((0, K)), "closed": {}}
        lo, lk = np.repeat(np.arange(n_opt), K), np.tile(np.arange(K), n_opt)
        w1 = self._expand(ids[lk], a[lo], np.full(len(lo), v_root), macro=True)
        q_line, length, reason = self._to_combat_start(w1)
        return {"q": q_line.reshape(n_opt, K).mean(1), "tie": self._macro_tied.reshape(n_opt, K).any(1),
                "err": w1.err.reshape(n_opt, K).all(1), "lines": len(lo), "plies": int(length.sum()),
                "q_k": q_line.reshape(n_opt, K), "closed": {CLOSE_REASONS[c]: int((reason == c).sum()) for c in np.unique(reason)}}


class SimpleNet:
    """A deterministic stand-in for the network (tests, and workers given ``model`` ``"simple"`` or
    ``"simple-shared"``): the `net.Net` interface the search uses (``tables``, ``forward``,
    ``has_w``), its logits a fixed function of the observation's scalars and the action index, its
    value V the HP fraction; ``stacks="shared"`` adds a macro critic W (the HP fraction plus a
    hundredth of the gold and of each potion held, so W and V differ at every row and W reads what
    the combat exit term's y° resets: potions, max HP and gold) routed by ``scalars.turn`` as
    `net.Net.forward` routes it."""

    tables = ["scalars", "cards", "cards_b", "hand_dmg", "monsters", "powers", "potions", "relics", "options", "map"]
    COL_TURN, COL_GOLD = 9, 32  # sts_env's scalars (hp 4 and max_hp 5 as below; tests/test_search.py checks them)
    COL_POTION_ID = 1  # sts_env's potions table (tests/test_search.py checks it)

    def __init__(self, stacks: str = "one"):
        self.stacks = stacks
        self.has_w = stacks == "shared"

    def forward(self, obs: dict, mask=None, stack: str | None = None) -> tuple[np.ndarray, float]:
        sc = np.asarray(obs["scalars"]).reshape(-1).astype(np.int64)
        m = np.asarray(obs["mask"] if mask is None else mask).reshape(-1) != 0
        h = int(np.bitwise_xor.reduce(sc * (np.arange(len(sc)) + 1) * 2654435761 & 0xFFFFFFFF))
        a = np.arange(256)
        z = ((a * 40503 + h) % 1009).astype(np.float32) / np.float32(100.0)
        logits = np.where(m, z, NEG).astype(np.float32)
        hp, max_hp = int(sc[4]), max(int(sc[5]), 1)
        v = float(hp) / max_hp
        if not self.has_w:
            if stack is not None:
                raise ValueError(f"a one-stack network: stack must be None, not {stack!r}")
            return logits, v
        if stack is None:
            stack = "combat" if sc[self.COL_TURN] > 0 else "macro"
        if stack == "combat":
            return logits, v
        held = int((np.asarray(obs["potions"]).reshape(-1, np.asarray(obs["potions"]).shape[-1])[:, self.COL_POTION_ID] != 0).sum()) \
            if "potions" in obs else 0
        return logits, v + float(sc[self.COL_GOLD]) / 100.0 + held / 100.0

    def greedy(self, obs: dict, mask=None) -> int:
        return greedy(self.forward(obs, mask)[0])


def load_net(model):
    """The network of an export path (`net.Net.load`), or the stand-in for ``"simple"`` (one critic)
    and ``"simple-shared"`` (two)."""
    if str(model) == "simple":
        return SimpleNet()
    if str(model) == "simple-shared":
        return SimpleNet("shared")
    from .net import Net

    return Net.load(model)


# ---- the worker processes ------------------------------------------------------------------------
class Pool:
    """Worker processes that run a root's lines in parallel (``launch --search-procs``): each holds
    the network, a `Lookahead` and a mirror of the shadow env (`estimate.Mirror`: the bridge's RNG
    resyncs and soul-race repairs where they happened and the Courier's overrides from the start, checked against the
    shadow's streams and observation before every job), and runs its share of the root's actions
    (round-robin) on its own pool. Every line is the one `Lookahead.lines` runs in this process (the
    same root and seeds; the network one row at a time), so the scores are the same, only sooner.
    A root with fewer than `MIN_LINES` lines stays in this process. Any failure (a worker's error, a
    dead pipe, `TIMEOUT`) turns the pool off for the rest of the run (`fail`: logged and counted),
    and the root runs in this process."""

    MIN_LINES = 4
    TIMEOUT = 120.0

    def __init__(self, init: dict, procs: int, log=None, log_path=None):
        import os
        import queue
        import subprocess
        import sys
        import threading

        self.log = log or (lambda m: None)
        self.replies: queue.Queue = queue.Queue()
        self.next_id = 1
        self.failure: str | None = None
        self.sent: dict = {}  # worker pid -> the snapshot base it has the texts of (`estimate.for_worker`)
        env = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[k] = "1"
        self._err = open(log_path, "ab") if log_path else None
        self.procs = []
        try:
            for _ in range(max(1, int(procs))):
                p = subprocess.Popen([sys.executable, "-m", "sts_bridge.search"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self._err or subprocess.DEVNULL, env=env, text=True, bufsize=1)
                self.procs.append(p)
                self._write(p, {"op": "init", **init})
                threading.Thread(target=self._read, args=(p,), daemon=True).start()
        except BaseException:
            self.close()  # the workers started so far, and the log
            raise

    @staticmethod
    def _write(p, obj: dict) -> None:
        import json

        p.stdin.write(json.dumps(obj) + "\n")
        p.stdin.flush()

    def _read(self, p) -> None:
        import json

        for line in p.stdout:
            try:
                self.replies.put(json.loads(line))
            except ValueError:
                continue
        self.replies.put({"dead": p.pid})

    def usable(self, n_lines: int) -> bool:
        return self.failure is None and n_lines >= self.MIN_LINES

    def lines(self, snap: dict, kind: int, root_turn: int, v_root: float, seeds: list[int], actions: np.ndarray,
              exit: dict | None = None) -> dict | None:
        """`Lookahead.lines` of ``actions`` split round-robin over the workers (``exit``: the root's pre-fight snapshot,
        `exit_root`, sent with each share); None when the determinizer refused the root. Raises on any failure (the
        caller turns the pool off: `fail`)."""
        import queue

        from .estimate import for_worker

        jid, self.next_id = self.next_id, self.next_id + 1
        live = [p for p in self.procs if p.poll() is None]
        if len(live) < len(self.procs):
            raise RuntimeError(f"{len(self.procs) - len(live)} search worker(s) died")
        n_sh = min(len(live), len(actions))
        shares = [(w, np.arange(len(actions))[w::n_sh]) for w in range(n_sh)]
        for w, pos in shares:
            # (After an adoption the base's texts go to each worker once: `estimate.for_worker`.)
            self._write(live[w], for_worker({"op": "job", "id": jid, **snap, "kind": int(kind), "turn": int(root_turn),
                                             "v": float(v_root), "seeds": [int(x) for x in seeds],
                                             "root_actions": [int(a) for a in actions[pos]], "share": w, "exit": exit},
                                            self.sent, live[w].pid))
        got: dict[int, dict] = {}
        deadline = time.monotonic() + self.TIMEOUT
        while len(got) < len(shares):
            try:
                r = self.replies.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                raise RuntimeError(f"the search workers took more than {self.TIMEOUT:.0f} s") from None
            if "dead" in r:
                raise RuntimeError(f"search worker {r['dead']} died")
            if r.get("id") != jid:
                continue  # a late reply of an earlier, failed job
            if "error" in r:
                raise RuntimeError(f"search worker: {r['error']}")
            got[int(r["share"])] = r
        if any(r.get("refused") for r in got.values()):
            return None
        q, tie, err = np.zeros(len(actions)), np.zeros(len(actions), dtype=bool), np.zeros(len(actions), dtype=bool)
        closed: dict[str, int] = {}
        exits: dict[str, int] | None = None
        for w, pos in shares:
            r = got[w]
            q[pos], tie[pos], err[pos] = r["q"], r["tie"], r["err"]
            for k, v in (r.get("closed") or {}).items():
                closed[k] = closed.get(k, 0) + v
            if r.get("exit") is not None:
                exits = exits or {}
                for k, v in r["exit"].items():
                    exits[k] = exits.get(k, 0) + int(v)
        tot = lambda k: sum(int(r[k]) for r in got.values())  # noqa: E731
        out = {"q": q, "tie": tie, "err": err, "lines": tot("lines"), "plies": tot("plies"),
               "leaves": tot("leaves"), "closed": closed, "workers": len(shares)}
        if exits is not None:
            out["exit"] = exits
        return out

    def fail(self, e: BaseException) -> None:
        """Turns the pool off for the rest of the run (logged), and stops the workers."""
        self.failure = f"{type(e).__name__}: {e}"
        self.log(f"search workers off after a failure ({self.failure}); the search runs in the agent's process")
        self.close()

    def close(self) -> None:
        """Stops the workers (their input closed; killed and reaped after 2 s) and closes the log."""
        for p in self.procs:
            try:
                p.stdin.close()
            except OSError:
                pass
        t = time.monotonic() + 2.0
        for p in self.procs:
            try:
                p.wait(timeout=max(0.0, t - time.monotonic()))
            except Exception:  # noqa: BLE001 - a straggler: killed, then reaped (no zombie)
                p.kill()
                try:
                    p.wait(timeout=5.0)
                except Exception:  # noqa: BLE001
                    pass
        if self._err is not None:
            self._err.close()
            self._err = None


def worker(inp, out) -> int:
    """A search worker's loop (`Pool`): ``init`` (the export, its search settings, the shadow's env
    config and seed), then ``job``s, one reply each."""
    import json

    from .estimate import Mirror, recoverable

    la = mirror = None
    for line in inp:
        line = line.strip()
        if not line:
            continue
        m = json.loads(line)
        if m.get("op") == "init":
            la = Lookahead(load_net(m["model"]), m["kw"], m["cfg"], int(m.get("threads", 1)))
            mirror = Mirror(m["cfg"], int(m["seed"]))
            continue
        try:
            if la is None:
                raise RuntimeError("no init")
            mirror.sync(m)
            r = la.lines(mirror.ep, int(m["kind"]), int(m["turn"]), float(m["v"]), m["seeds"], m["root_actions"], m.get("exit"))
            reply = {"id": m["id"], "share": m["share"], "refused": True} if r is None else {
                "id": m["id"], "share": m["share"], "q": [float(x) for x in r["q"]], "tie": [bool(x) for x in r["tie"]],
                "err": [bool(x) for x in r["err"]],
                "lines": r["lines"], "plies": r["plies"], "leaves": r["leaves"], "closed": r.get("closed", {}),
                "exit": r.get("exit")}
        except BaseException as e:  # noqa: BLE001 - a panic too: reported, and the pool goes off
            if not recoverable(e):
                raise
            if mirror is not None:
                mirror.actions = [-1]  # whatever state the failure left: replay next time
            reply = {"id": m.get("id"), "share": m.get("share"), "error": f"{type(e).__name__}: {e}"}
        out.write(json.dumps(reply) + "\n")
        out.flush()
    return 0


def _worker_main() -> int:
    import os
    import sys

    proto = os.fdopen(os.dup(1), "w", buffering=1)  # stdout is the protocol: anything else goes to stderr
    os.dup2(2, 1)
    return worker(sys.stdin, proto)


# Exports whose own critics were never refit after their policy moved, by the checkpoint's sha256 (``agent.json``'s
# ``source.sha256``; across the switch see `untrained_critics`): a policy-only fit (its parent's critic heads, frozen, under a trunk that moved). Every search
# prices its lines with the network's own critics, and the search such an export inherits from its parent (its own W on
# the macro lines) was never measured for it, so `unsearchable` refuses any search of it, first and by name (not by
# whichever of the inherited settings happens to be unported). **A guard, not a finding that the critics are useless:**
# in the simulator the trainer's combat search with pi3c6's own critics wins (96.58% of VALN's 2,048 with the staged
# macro search on a separate W; notes/research.ideas.md 2026-11-17), so a port of that measured recipe lifts the line on
# purpose. A later policy-only fit made the default needs its line here.
UNTRAINED_CRITICS = {
    "dbdc47ba88b84954889b9ff3e58fc84c89fc4f3b1d7d8e83ab3da9b05284ac71":
        "pi3c6, pi3 after six rounds of combat policy improvement: the policy alone was fit, its critics left as pi3's",
    "384d40688b31511451b7d0da9c339283b779a05b95ea788295e924b53329ad92":
        "pi3c7w, pi3 after seven rounds of combat policy improvement: the policy alone was fit, its critics left as pi3's",
    "fdb4c5b8b519d589155bb65d94d813e5c41cb1bda15ad4ec711f40b158ae92f9":
        "pi3c10, pi3 after ten rounds of combat policy improvement: the policy alone was fit, its critics left as pi3's",
}


def untrained_critics(meta: dict | None) -> str | None:
    """Why an export's own critics count as never refit (`UNTRAINED_CRITICS`), or None. By ``source.sha256``, the
    exported checkpoint's; or, across the switch (`sts_train.migrate_switch`, whose ``migrated_from`` record the export
    copies into ``source``: the docs/research/2026-11-22-multichar/switch/README.md 3.1, 3.4), by
    ``source.migrated_from.sha256``, the pre-switch file's, **for the migrated file itself alone**: every fit carries its
    init's run records, so a refit of a migrated champion (its critics trained) carries ``migrated_from`` too. The two
    are told apart by the model: the record's ``model_sha256`` (the migrated model's digest, written by ``migrate``)
    against the export's ``source.model_sha256`` (the exported model's): equal, the migrated file, refused; different, a
    later fit, not refused for its ancestor (a policy-only fit of it needs its own line, as before). An export that lacks
    either digest cannot be told apart and is refused, saying so (question W6-Q1: the two fields)."""
    src = (meta or {}).get("source") or {}
    who = UNTRAINED_CRITICS.get(str(src.get("sha256")))
    if who:
        return f"the network's own critics were never refit ({who})"
    mf = src.get("migrated_from") or {}
    who = UNTRAINED_CRITICS.get(str(mf.get("sha256")))
    if not who:
        return None
    mine, theirs = src.get("model_sha256"), mf.get("model_sha256")
    if mine and theirs:
        return f"the network's own critics were never refit ({who}; migrated across the switch)" if mine == theirs else None
    return (f"the network was migrated across the switch from a file whose own critics were never refit ({who}), and its "
            "export records no model digest to tell that file from a later fit of it (source.model_sha256 against "
            "source.migrated_from.model_sha256), so its critics count as never refit")


def unsearchable(kw: dict, meta: dict | None = None) -> str | None:
    """Why the bridge cannot run an export's search (`Lookahead` refuses it), or None: with the export's ``meta``, first,
    an export whose own critics were never refit (`UNTRAINED_CRITICS`, `untrained_critics`: any search would read
    them); depth 2 (no
    export uses it), another horizon, the lines' free kills without the turn horizon (as the trainer
    refuses them), the combat reward (its per-combat state follows every step of the trainer's
    episodes; every bridge network trained with the act or run reward), the adaptive expansion of
    the combat roots' worlds (``combat_k_max > 0``: unported), K below 1, a chains mode other than
    ``step`` and ``semi``, the macro HP term without ``semi`` (the trainer refuses it), and with the
    export's ``meta`` (``agent.json``) ``semi`` on a network without the macro critic W,
    ``horizon_turns`` below 1 or above 1 without the turn horizon (the trainer refuses both), and a
    combat exit term other than ``w`` and ``const_diff`` or one the trainer refuses
    (`combat_exit.check_settings`: const_diff without ``chains semi``, with ``c_w`` other than 1, an
    unknown reset item). ``const_diff`` itself is ported (module docs "The combat exit term"). The
    macro lines' rollout leaf (``macro_leaf`` other than ``combat_start``: the trainer's ``fight_end``)
    and the macro roots' prior temperature (``macro_prior_temp`` other than 1) are unported; an export
    from before them has neither. So is the macro roots' acting temperature (``macro_act_temp`` other than None and 1,
    ``ppo.py --search-macro-act-temp``: the trainer's lookahead modes act by ``l / T_ACT + beta * q`` there, the bridge's
    by ``l + beta * q``). So are the macro roots' K by kind (``macro_k_kinds``) and their adaptive expansion
    (``macro_k_max > 0``), the N-fight rollout leaf (``macro_fights > 1``), the dynamic leaf (``macro_rollout_rooms``
    ``to_elite_boss``, refused by name before the rollout leaf it needs), the fork close (``macro_fork``, eval.py's
    ``--search-macro-fork``) and the combat search by room (``combat_hard``, eval.py's ``--search-combat-hard``), both refused by
    name (play-time settings; `sts_train.search`'s module docs "The fork close", "The combat search by room"), the one room close
    (``macro_one_room``, eval.py's ``--search-macro-one-room``: a play-time setting refused by name too; module docs "The one room
    close"), the floors ahead close (``macro_ahead``, eval.py's ``--search-macro-ahead``: refused by name; module docs "The
    floors ahead close"), the second W at the one room close (``macro_w_net``, eval.py's ``--search-macro-w-net``: refused by name
    before it; module docs of that name), and the waypoint close (``macro_waypoint``, refused by
    name too: `sts_train.search`'s module docs "The waypoint close"), the macro cutoff (``macro_delta`` above 0, ``--search-macro-delta``:
    refused by name; `sts_train.search`'s module docs "The macro cutoff (delta)"), and the combat lines' in-line charges
    (``combat_charges``, ``ppo.py --combat-charges``: unported; communication-mod-notes.md), the exit term as the constant
    alone (``combat_exit`` ``const``, ``ppo.py --combat-exit const``: refused by name, since `combat_exit.check_settings` knows
    the term and this search would price it as ``const_diff``) and V trained at the turn starts alone (``v_rows``
    ``turn_start``, ``ppo.py --v-rows turn_start``: this search's lines read V where they stand at the ply bound; refused by
    name), W trained at the map selection screens alone (``w_rows`` ``map``, ``ppo.py --w-rows map``: this search's macro lines
    read W at the next fight's first decision; refused by name, as the one room close such a run trains with is), and the
    win-probability mode of
    the combat search (``combat_v_net``, eval.py's ``--search-combat-v-net``: refused by name; `sts_train.search`'s module
    docs of that name). So is the staged macro search
    (``macro_staged``, ``critic_rows --search-kw``'s key, never an export's own: refused by name; `sts_train.search`'s module
    docs "The staged macro search"). ``w_at_x0`` False without
    ``chains semi`` is refused as the trainer refuses it. The retired DECK_SELECT settings an old export's ``kw`` may hold
    (`sts_train.eval.RETIRED_SEARCH_KEYS`) are not read: every legal option is expanded (module docs)."""
    why = untrained_critics(meta)
    if why:
        return (f"{why}, and the search it inherited, which prices its lines with them, was never measured for it: it plays "
                "greedily in the bridge")
    if int(kw.get("depth", 1)) != 1:
        return f"depth {kw.get('depth')} (the bridge's search has depth 1)"
    if kw.get("macro_staged") is not None:
        return ("the staged macro search (macro_staged, critic_rows --search-kw: a screen and a confirmation after the search at "
                "each macro decision, greedy played unless a switch is confirmed): unported in the bridge, which acts by one "
                "search's argmax")
    if kw.get("combat_charges"):
        return (f"the combat lines' in-line charges (combat_charges {kw.get('combat_charges')!r}, --combat-charges): unported in the "
                "bridge, whose lines price a fight's potions at its exit alone")
    if (kw.get("combat_exit") or "w") == "const":
        # (refused by name, before `check_settings` below, which knows the term: the bridge would price it as const_diff)
        return ("the combat exit term as the constant alone (combat_exit 'const', ppo.py --combat-exit const: a line that leaves "
                "its fight is valued C, with no W): not ported in the bridge, whose lines price an exit c_w * W(y') or C + W(y') - W(y°)")
    if (kw.get("w_rows") or "all") != "all":
        return (f"W trained at the map selection screens alone (w_rows {kw.get('w_rows')!r}, ppo.py --w-rows map: the macro lines "
                "must close at a map selection screen, the one room close): not ported in the bridge, whose macro lines close at "
                "the next fight's first decision and read W there")
    if (kw.get("v_rows") or "all") != "all":
        return (f"V trained at the turn starts alone (v_rows {kw.get('v_rows')!r}, ppo.py --v-rows turn_start: a combat line open at "
                "its ply bound plays on to the turn boundary, so V is read at turn starts alone): not ported in the bridge, whose "
                "lines take V where they stand at the bound")
    if kw.get("macro_waypoint"):
        return ("the waypoint close (macro_waypoint, --search-macro-waypoint 1: a line runs past its fight's end to the next MAP "
                "decision and closes there): unported in the bridge, whose lines close at the next fight's first decision")
    if float(kw.get("macro_delta") or 0.0) > 0:
        return (f"the macro cutoff (macro_delta {kw.get('macro_delta')}, --search-macro-delta: the macro roots' target and acting "
                "score read q_max at every option within delta of the best): unported in the bridge, which acts by l + beta * q")
    if kw.get("macro_fork"):
        return ("the fork close (macro_fork, eval.py --search-macro-fork 1: a line runs through its fights to a MAP fork or a new "
                "act's first map choice and closes there): unported in the bridge, whose lines close at the next fight's first decision")
    if kw.get("macro_ahead"):
        return (f"the floors ahead close (macro_ahead {kw.get('macro_ahead')}, eval.py --search-macro-ahead: a line plays on to the "
                "first map selection screen M floors ahead): unported in the bridge, whose lines close at the next fight's first decision")
    if kw.get("macro_w_net"):
        return (f"the second W at the one room close (macro_w_net {kw.get('macro_w_net')!r}, eval.py --search-macro-w-net: a second "
                "network values the macro lines as win probabilities): unported in the bridge, which holds one network")
    if kw.get("combat_v_net"):
        return (f"the win-probability mode of the combat search (combat_v_net {kw.get('combat_v_net')!r}, eval.py "
                "--search-combat-v-net: a second and a third network value the combat lines as win probabilities, a won fight "
                "by rerolls played to the next map selection screen): unported in the bridge, which holds one network")
    if kw.get("macro_one_room"):
        return ("the one room close (macro_one_room, eval.py --search-macro-one-room 1: a line plays its room out and closes at the "
                "first map selection screen after its root's step): unported in the bridge, whose lines close at the next fight's first decision")
    if kw.get("combat_hard"):
        return (f"the combat search by room (combat_hard {kw.get('combat_hard')!r}, eval.py --search-combat-hard: the ELITE, BOSS and "
                "Act 4 roots with their own K, turns and ply bound): unported in the bridge, whose combat roots share one K and horizon")
    if (kw.get("macro_rollout_rooms") or "all") == "to_elite_boss":
        return ("the dynamic leaf (macro_rollout_rooms 'to_elite_boss', --search-macro-rollout-rooms: a line closes after its first "
                "ELITE or BOSS fight or its N-th fight): unported in the bridge, whose lines close at the next fight's first decision")
    if (kw.get("macro_leaf") or "combat_start") != "combat_start":
        return (f"the macro lines' rollout leaf (macro_leaf {kw.get('macro_leaf')!r}, --search-macro-leaf): unported in the bridge, "
                "whose lines close at the next fight's first decision")
    if float(1.0 if kw.get("macro_prior_temp") is None else kw["macro_prior_temp"]) != 1.0:
        return (f"the macro roots' prior temperature (macro_prior_temp {kw.get('macro_prior_temp')}, --search-macro-prior-temp): "
                "unported in the bridge, whose score is l + beta * q")
    if kw.get("macro_act_temp") is not None and float(kw["macro_act_temp"]) != 1.0:
        return (f"the macro roots' acting temperature (macro_act_temp {kw.get('macro_act_temp')}, --search-macro-act-temp: the "
                "trainer's search acts by l / T_ACT + beta * q there): unported in the bridge, which acts by l + beta * q")
    if kw.get("macro_k_kinds"):
        return (f"the macro roots' K by kind (macro_k_kinds {kw.get('macro_k_kinds')!r}, --search-macro-k-kinds): unported in the "
                "bridge, whose macro roots all take macro_k")
    if int(kw.get("macro_k_max") or 0) > 0:
        return (f"the adaptive expansion of the macro roots' worlds (macro_k_max {kw.get('macro_k_max')}, --search-macro-k-max): "
                "unported in the bridge")
    if int(kw.get("macro_fights") or 1) > 1:
        return (f"the N-fight rollout leaf (macro_fights {kw.get('macro_fights')}, --search-macro-fights): unported in the bridge, "
                "whose lines close at the next fight's first decision")
    if kw.get("horizon", "ply") not in ("ply", "turn"):
        return f"horizon {kw.get('horizon')!r}"
    if kw.get("take_free_kills") and kw.get("horizon", "ply") != "turn":
        return "the lines' free kills need the turn horizon (the trainer refuses them under another)"
    if kw.get("reward", "combat") == "combat":
        return "the combat reward (the bridge's search plays the act and run rewards)"
    if int(1 if kw.get("combat_k") is None else kw["combat_k"]) < 1:
        return f"combat_k {kw.get('combat_k')} (the worlds per combat root: at least 1)"
    if int(kw.get("combat_k_max") or 0) > 0:
        return (f"the adaptive expansion of the combat roots' worlds (combat_k_max {kw.get('combat_k_max')}, "
                "--search-combat-k-max): unported in the bridge")
    turns = 1 if kw.get("horizon_turns") is None else int(kw["horizon_turns"])
    if turns < 1:
        return f"horizon_turns {kw.get('horizon_turns')} (the turns a combat line plays: at least 1)"
    if turns > 1 and kw.get("horizon", "ply") != "turn":
        return f"horizon_turns {turns} without the turn horizon (the trainer refuses it: the ply horizon has no turns)"
    chains = kw.get("chains") or "step"
    if chains not in CHAINS:
        return f"chains {chains!r} (the bridge's search knows {', '.join(CHAINS)})"
    if float(kw.get("macro_hp_scale") or 0.0) and chains != "semi":
        return f"macro_hp_scale {kw.get('macro_hp_scale')} without chains semi (the trainer refuses it)"
    if kw.get("w_at_x0") is not None and not kw["w_at_x0"] and chains != "semi":
        return "w_at_x0 False without chains semi (the two chains' macro critic alone is trained without x0; the trainer refuses it)"
    if chains == "semi" and meta is not None and ((meta.get("model") or {}).get("stacks") or "one") != "shared":
        return "chains semi prices the macro lines with the macro critic W, which this export lacks (--stacks one)"
    exit_ = kw.get("combat_exit") or "w"
    if exit_ != "w":
        from sts_train.combat_exit import DEFAULT_CONST, DEFAULT_RESET, check_settings

        try:
            check_settings(exit_, DEFAULT_CONST if kw.get("combat_exit_const") is None else float(kw["combat_exit_const"]),
                           kw.get("combat_exit_reset") or DEFAULT_RESET, chains, float(1.0 if kw.get("c_w") is None else kw["c_w"]))
        except ValueError as e:
            return f"the combat exit term ({e})"
    return None


def configure(meta: dict, search: str | None = None, k: int | None = None, beta: float | None = None,
              macro_beta: float | None = None, max_plies: int | None = None,
              macro_max_plies: int | None = None, combat_k: int | None = None,
              horizon_turns: int | None = None) -> tuple[dict, str | None, str]:
    """The play-time search of an export (``agent.json``) with ``launch``'s knobs applied: the
    settings (`settings_of`, then ``k`` the out-of-combat worlds, ``beta`` (which ``macro_beta``
    follows unless given or set by the run), ``max_plies``, ``macro_max_plies``, ``combat_k`` the worlds per
    combat root and ``horizon_turns`` the combat lines' turn horizon N (both ported, track E and b239; the
    adaptive expansion ``combat_k_max`` is not)), the kinds searched
    (``search``: ``off`` (None), ``combat``, ``all``, any other ``--search-kinds`` value (a kind list, ``-KIND``
    removing one), or None for the network's own trained setting: its ``--search-kinds`` when its run trained with
    the search, else off; ``"default"`` means None too, the fake game's and an old job's spelling only: ``launch
    --search`` refuses it, `launch.search_spec`), and where the settings came from."""
    kw, src = settings_of(meta)
    trained = kw.get("searched_in_training", ((meta.get("model") or {}).get("args") or {}).get("search"))
    why = unsearchable(kw, meta)
    if search is None or search == "default":
        kinds = kw.get("kinds", "combat") if trained not in (None, "none") and why is None else None
    elif search == "off":
        kinds = None
    elif why is not None:
        raise ValueError(f"this network's search cannot run in the bridge: {why}")
    else:
        kinds = search
    if kinds and not kw.get("w_at_x0", True) and names_macro_kind(kinds):
        # An x0-free macro critic (the trainer's --macro-x0-node 0): the bridge's macro lines close at the next fight's
        # first decision and price W there, which such a network never trained. The default degrades to the combat
        # search; an explicit ask is refused (as the other unported settings: off by default, refused when asked).
        if search in (None, "default"):
            kinds = "combat"
        else:
            raise ValueError(f"this network's macro critic was trained without the fights' first decisions (w_at_x0 False, "
                             f"--macro-x0-node 0), but the bridge's macro lines (--search {kinds}) close at the next fight's "
                             "first decision and price W there: search combat only until the rollout leaf is ported")
    if k is not None:
        kw["macro_k"] = int(k)
    if beta is not None:
        kw["beta"] = float(beta)
    if macro_beta is not None:
        kw["macro_beta"] = float(macro_beta)
    if max_plies is not None:
        kw["max_plies"] = int(max_plies)
    if macro_max_plies is not None:
        kw["macro_max_plies"] = int(macro_max_plies)
    if combat_k is not None:
        kw["combat_k"] = int(combat_k)
    if horizon_turns is not None:
        kw["horizon_turns"] = int(horizon_turns)
    if any(kw.get(k) is not None and int(kw[k]) < 1 for k in ("combat_k", "horizon_turns")):
        raise ValueError(f"search settings out of range: combat K {kw.get('combat_k')}, horizon turns {kw.get('horizon_turns')}")
    if int(kw.get("macro_k", 4)) < 1 or int(kw.get("max_plies", 8)) < 1 or int(kw.get("macro_max_plies", 24)) < 0:
        raise ValueError(f"search settings out of range: K {kw.get('macro_k')}, plies {kw.get('max_plies')}, "
                         f"macro plies {kw.get('macro_max_plies')}")
    return kw, kinds, src


class Player:
    """The bridge's play with search (``launch --search``): ``choose(sh) -> action`` is the network's
    greedy action (`net.Net.greedy`) at a decision whose kind is not searched, else the search's
    (`Lookahead`). ``kinds`` (``combat``, ``all`` or a kind list; `parse_kinds`' codes, never MATCH_GAME's: a Match and
    Keep decision is always the network's), ``seed`` (`root_seeds`), ``kw``
    (`configure`); ``procs`` worker processes for the lines (`Pool`; 0: all in this process), which
    need ``model`` (the export's path) and ``game_seed`` (the shadow's, for their mirrors).
    ``log(msg)`` gets one line per fallback. ``records`` keeps one entry per decision for `summary`;
    ``last`` is the latest searched decision's `Result`."""

    def __init__(self, net, kw: dict, cfg: dict, kinds: str = "all", seed: int = 0, procs: int = 0, model=None,
                 game_seed: int | None = None, threads: int = 2, log=None, log_path=None, source: str = "export"):
        self.net, self.kw, self.seed, self.source = net, dict(kw), int(seed), source
        self.la = Lookahead(net, kw, cfg, threads)
        # The combat exit term's pre-fight snapshot of this player's episode (module docs): every
        # decision's row observed, searched or not; None without the term.
        self.exit_track = self.la.exit_tracker()
        self.kinds_spec = kinds
        self.kinds = parse_kinds(kinds, self.la.kind_names)
        self.log = log or (lambda m: None)
        self.records: list[dict] = []
        self.failures: list[dict] = []
        self.last: Result | None = None
        self.procs = int(procs)
        self.pool = None
        self.pool_error: str | None = None
        if self.procs > 0:
            if model is None or game_seed is None:
                raise ValueError("search worker processes need the export's path and the game's seed")
            try:
                self.pool = Pool({"model": str(model), "kw": self.kw, "cfg": cfg, "seed": int(game_seed)}, self.procs,
                                 log=self.log, log_path=log_path)
            except Exception as e:  # noqa: BLE001 - the workers did not start: the search runs in this process
                self.pool_error = f"{type(e).__name__}: {e}"
                self.log(f"search workers off: they did not start ({self.pool_error}); the search runs in the agent's process")

    def __call__(self, sh) -> int:
        obs = sh.observation()
        if self.exit_track is not None:  # every decision of the episode, before anything can fail (module docs)
            exit_observe(self.exit_track, obs)
        mask = sh.mask()
        ml, v = self.net.forward(obs, mask)
        kind = int(np.asarray(obs["scalars"])[0, self.la.col_kind])
        if kind not in self.kinds:
            self.records.append({"kind": self.la.kind_names[kind], "searched": False})
            return greedy(ml)
        if kind in self.la.macro_codes and self.la.forced(mask):  # a forced row under the afterstate nodes: the network acts
            self.records.append({"kind": self.la.kind_names[kind], "searched": False, "forced": True})
            return greedy(ml)
        snap = None
        if self.pool is not None and self.pool.failure is None:
            from .estimate import recoverable, snapshot

            try:
                snap = snapshot(sh, [list(r) for r in sh.rng_sets])
            except BaseException as e:  # noqa: BLE001 - a panic too: the workers go off, the search runs here
                if not recoverable(e):
                    raise
                self.pool.fail(e)
        return self.act(sh.env, obs, ml, v, kind, len(sh.actions), snap)

    def act(self, episode, obs: dict, ml, v, kind: int, decision: int, snap: dict | None = None) -> int:
        """The search's action at a decision (``ml``, ``v``: the network's), or the network's greedy
        one when the search fails (logged and counted). Under the combat exit term the root's
        pre-fight snapshot is the tracker's (`__call__` observed the decision first)."""
        from .estimate import recoverable

        K = self.la.macro_k if self.la.is_macro(kind) else 1
        try:
            exit = exit_root(self.exit_track) if self.exit_track is not None else None
            res = self.la.search(episode, obs, ml, v, root_seeds(self.seed, decision, K), self.pool, snap, exit)
        except BaseException as e:  # noqa: BLE001 - a Rust panic too: this decision is the network's
            if not recoverable(e):
                raise
            a = greedy(ml)
            self.failures.append({"decision": decision, "kind": self.la.kind_names[kind], "error": f"{type(e).__name__}: {e}"})
            self.records.append({"kind": self.la.kind_names[kind], "searched": False, "failed": True})
            self.log(f"search failed at decision {decision} ({self.la.kind_names[kind]}): {type(e).__name__}: {e}; "
                     "the network's action")
            return a
        self.last = res
        rec = {"kind": res.kind, "searched": res.searched, "refused": not res.searched,
               "seconds": res.seconds, "leaves": res.leaves, "changed": res.action != res.policy_action}
        if res.extra.get("exit"):
            rec["exit"] = res.extra["exit"]
        self.records.append(rec)
        return res.action

    def hud(self) -> dict:
        """What the HUD shows of the search (`hud.panel`): the kinds, the mean seconds of the last 20
        searched decisions and the last one's, the fallbacks."""
        recent = [r["seconds"] for r in self.records[-200:] if r.get("searched")][-20:]
        last = self.records[-1] if self.records else {}
        return {"kinds": self.kinds_spec, "mean_s": float(np.mean(recent)) if recent else None,
                "last_s": last.get("seconds"), "last_searched": bool(last.get("searched")), "failures": len(self.failures)}

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()

    def summary(self) -> dict:
        """The search's settings and its cost over the decisions so far (``result.json``'s
        ``search``)."""
        recs = self.records
        searched = [r for r in recs if r.get("searched")]
        by_kind: dict[str, dict] = {}
        for r in searched:
            k = by_kind.setdefault(r["kind"], {"n": 0, "seconds": [], "changed": 0})
            k["n"] += 1
            k["seconds"].append(r["seconds"])
            k["changed"] += bool(r.get("changed"))
        kinds = {
            name: {"n": d["n"], "changed": d["changed"], "median_s": round(float(np.median(d["seconds"])), 4),
                   "p90_s": round(float(np.percentile(d["seconds"], 90)), 4), "total_s": round(float(np.sum(d["seconds"])), 2)}
            for name, d in sorted(by_kind.items())
        }
        sec = [r["seconds"] for r in searched]
        exits = None
        if self.exit_track is not None:  # the combat exit term's counts over the run (module docs)
            exits = {k[5:]: sum(int((r.get("exit") or {}).get(k[5:], 0)) for r in searched) for k in EXIT_STATS}
        return {
            "kinds": self.kinds_spec, "seed": self.seed, "procs": self.procs, "source": self.source,
            **({"exit": exits} if exits is not None else {}),
            "settings": {k: v for k, v in self.kw.items() if k not in TRAINING_ONLY},
            "decisions": len(recs), "searched": len(searched),
            "changed": sum(bool(r.get("changed")) for r in searched),
            "refused": sum(bool(r.get("refused")) for r in recs),
            "failures": len(self.failures), "failure_list": self.failures[:20],
            "pool_failure": self.pool_error if self.pool is None else self.pool.failure,
            "seconds": round(float(sum(sec)), 2),
            "median_s": round(float(np.median(sec)), 4) if sec else None,
            "p90_s": round(float(np.percentile(sec, 90)), 4) if sec else None,
            "leaves": int(sum(r["leaves"] for r in searched)),
            "per_kind": kinds,
        }


if __name__ == "__main__":
    import sys

    sys.exit(_worker_main())
