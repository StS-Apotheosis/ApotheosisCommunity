"""The shadow engine: our env and engine running the real game's seed alongside it.

Two views of one deterministic run, both from ``sts_env``:

- **the env** (``EnvEpisode``: one env slot, the machinery ``VecEnv`` steps, a Neow start at the
  run's seed and ascension): the policy's observation and legal mask, and the env conventions
  (masks, auto-steps) applied by construction, exactly as in training;
- **the engine replica** (``EngineEpisode``, the lockstep episode): the env's engine inputs
  replayed one at a time, which gives the decision kind, the legal inputs and the canonical state
  before and after every input. The bridge sends each input to the real game and compares.

After every agent action the env's new engine inputs (the action's own and every input the env
auto-applied after it) are the tail of its input log. ``set_rng`` sets a stream in both, the
bridge's resync from the real game after a frame-time hazard; ``set_card_cost`` sets a card's cost
fields in both, its soul-race repair (`agent.SoulRace`).

**A fight end's tail cut** (docs/DEVIATIONS.md §1 class 2; `agent.tail_cut_resync`): once every
monster is dying, the real game's death timer runs against the queue behind the kill, and when it
expires first ``endBattle`` drops the rest (Reaper's heal behind two Thorns hits and Charon's
Ashes); the engine drains the queue first (R-DEATH). Once the bridge knows where the game's
timer cut the queue it records the cut (``cut_sets``: armed before the agent action that ended the
fight, both engines' bridge-only ``set_tail_cut``), and `rebuild_env` replays the env's actions
with it.

**The Courier's restock** (DESIGN §4.12 R-COURIER): the real game draws the restocked card's index
from the unseeded ``MathUtils.random``, the engine from its own seeded ``logic_unseeded``. Once the
bridge knows the game's value it adds an override (``unseeded_overrides``: draw ``n`` returns
``k``, both engines' bridge-only ``set_unseeded_overrides``) and `rebuild_env` replays the env's
actions from its seed with every override and every ``set_rng`` and ``set_card_cost`` at the point
it was taken: the episode the policy would have played on a game that drew those values.

**Adopting the game's state** (the recovery, notes/communication-mod-notes.md "Recovering after losing
track"; `Shadow.adopt`): when the bridge has lost track of the real game, the mod writes the game's
state in the canonical format and the env and the replica both load it (``EnvEpisode.adopt``,
``EngineEpisode.adopt``). From then on the shadow is an episode that starts at that state: ``base``
holds what was loaded (the state, the side values and the hints, three JSON texts that describe the
adopted env completely), ``actions`` and every recorded set start again from there, ``offset`` counts
the agent actions before it, and `rebuild_env` replays from the base instead of from Neow.

**Where the shadow stops** (``stop``, the engine's protocol name): ``"act_end"`` (the default)
plays an act episode, Act 1 from Neow to the boss relic (the engine's ``ACT_END``) or a death;
``"none"`` (M5, ``launch --full-run``) a run episode, from Neow through the act transitions to the
run's ``VICTORY`` (the VictoryRoom after the Act-3 boss, after both at A20) or a death.

**The final act** (``final_act``; the bridge's heart runs, the user's default since 2026-10-07):
the env (``sts.final_act``) and the replica (``EngineEpisode(..., final_act=True)``) run with
``Settings.isFinalActAvailable`` on, as the real game does with the profile's three ``_WIN`` prefs
(`gamedir`): the keys (Recall, the burning elite's emerald key, a chest's sapphire key), and with all
three at the Act-3 boss SpireHeart's door into TheEnding, the run's ``VICTORY`` then the Heart's
death in the TrueVictoryRoom. Off (``launch --act3-only``), every config and episode is the one the
bridge played before (the API's default here: a caller names the final act).

**The class** (the multi-character port's step S9): the env's config may name ``sts.character``
(absent: the Ironclad); the replica is built as the same class (``EngineEpisode(...,
character)``), and ``Shadow.character`` names it. The real game is started as that class (`agent.start_command`,
branch ``mc/bridge-chars``): a network's class is its export's (``agent.json``'s ``env_config``), a random policy's
the job's (`with_character`, ``launch --character``).

**Match and Keep's solver** (``match_solver``, a W network; the mod's played run always has one: ``launch`` refuses
without it, and `agent.run_shadow` refuses a job without it): the env runs ``sts.match_game_solver`` (the engine's
``match_game`` module: an expectimax over the board's public belief in place of the lowest-position rule) and
`MatchValues` sets each event's value table on arrival at the event's first decision (the map click's afterstate,
before the first flip), recorded in ``match_sets`` and replayed by `rebuild_env` as the other sets are. Training and
evaluation play the rule: their configs leave the key out (the env's default, false), as does a `Shadow` built without
``match_solver`` outside the mod; the bridge's lookahead copies (`match_values.no_match_solver`) play the rule too,
holding no table for a later event.
"""

from __future__ import annotations

import copy
import json

import numpy as np

from sts_env._native import EngineEpisode, EnvEpisode

from .match_values import MatchValues
from .recover import decision_index, input_index  # noqa: F401 - the run's indexes across adoptions (re-exported)

_MASK64 = (1 << 64) - 1


# The env's episode of each place the shadow stops (the engine's protocol names).
EPISODE = {"act_end": "act", "none": "run"}

# The base config of a shadow given none (`env_config`): the stage-1 run's.
DEFAULT_BASE = {"sts": {"episode": "act", "content": "masked:implemented"}, "stall_turns": 20}


def character_of(cfg: dict | None) -> str:
    """The class an env config plays (``sts.character``; absent: the Ironclad)."""
    return ((cfg or {}).get("sts") or {}).get("character", "ironclad")


def with_character(base: dict | None, character: str) -> dict | None:
    """``base`` (an env config, or None for `DEFAULT_BASE`) playing ``character`` (an env name: ``sts.character``): the
    Ironclad leaves ``base`` as it is (a config that names no class is the Ironclad's, byte for byte), another class is
    written into a copy."""
    if character == "ironclad" and character_of(base) == "ironclad":
        return base
    cfg = copy.deepcopy(base if base is not None else DEFAULT_BASE)
    cfg.setdefault("sts", {})["character"] = character
    return cfg


def env_config(ascension: int, base: dict | None = None, stop: str = "act_end", final_act: bool = False,
               free_kill: bool | None = None) -> dict:
    """The env config of a Neow start at ``ascension``: ``base`` (a run's env config, e.g. the
    exported network's ``agent.json["env_config"]``; by default the stage-1 run's) with every
    episode from Neow, an act episode for ``stop`` ``"act_end"`` and a run episode for ``"none"``
    (a checkpoint of either kind plays either: an act checkpoint never saw Acts 2-3, a run
    checkpoint's Act 1 is the same game). The scenario sampler's keys are dropped: a Neow start
    never reads them, and their file lives on the training box. ``sts.final_act`` is the shadow's
    ``final_act`` whatever ``base`` says (a heart-run checkpoint plays an act3-only run too), off
    written as ``false`` (the env's own default plays the final act in act and run episodes since
    track HEART-ROWS; module docs). ``free_kill`` True turns the env's free-kill export on
    (``sts.free_kill``: the HUD's detector, `sts_bridge.hud`; no network input, the detector plays
    only clones); None keeps ``base``'s. The caps are ``base``'s (a run checkpoint records the
    training defaults, the decision cap 3,000 and the turn cap 30 since 2026-10-12): the mirror
    plays by the same rules as training and evaluation, and a real fight that passes the cap ends
    the shadow TRUNCATED, a loss, which the user chose over a bridge-only exception (the run is
    then abandoned in the game; notes/communication-mod-notes.md "The decision cap"). The key
    forfeit (``sts.key_forfeit``, schema 1.25, a training rule) is always off: the real game plays a
    run on whether or not its keys can still be held, and the evaluation never forfeits either. The
    rules of play are ``base``'s, its keys or their absence kept as they are: a key left out plays the
    env's default, on for all four since 2026-11-01 (Match and Keep by rule since 2026-10-31), as in
    every other component, and only an explicit ``false`` turns a rule off. The reward-potion convention
    (``sts.auto_claim_potions``, 2026-10-20): the env claims each reward potion a free slot can hold as an
    auto-step, and the claim reaches the real game as the gold claim does (an engine input of
    `take_inputs`). The convention of no potion verbs at DECK_SELECT (``sts.deck_select_no_potions``,
    2026-10-27): a mask-only rule the env applies, so the shadow's mask and ``potions`` table
    (`EnvEpisode.observation`, the player's and the search's) leave USE_POTION and DISCARD_POTION out at
    a card grid, and the bridge never sends a potion input there; the engine's legal set and the inputs
    taken are the same. The afterstate nodes (``sts.afterstate_nodes``, 2026-10-28): out of combat the
    forced steps are the network's decisions with one counted action (the search never roots one), whose
    inputs are those the env applied by itself before. Match and Keep by rule (``sts.match_game_auto``):
    the env's picks are auto-steps the translator sends through its board."""
    if stop not in EPISODE:
        raise ValueError(f"stop {stop!r}: \"act_end\" (Act 1) or \"none\" (the whole run)")
    cfg = copy.deepcopy(base if base is not None else DEFAULT_BASE)
    sts = cfg.setdefault("sts", {})
    if sts.get("episode") not in ("act", "run"):
        raise ValueError("the shadow plays act or run episodes (episode = \"act\" or \"run\")")
    sts["episode"] = EPISODE[stop]
    for k in ("sampler", "scenarios", "scenario_pick"):
        sts.pop(k, None)
    sts["neow_fraction"] = 1.0
    sts["neow_ascension"] = [ascension]
    sts["final_act"] = bool(final_act)  # written either way: the env's own default plays it (HEART-ROWS)
    if free_kill is not None:
        sts["free_kill"] = bool(free_kill)
    sts.pop("key_forfeit", None)  # a training rule: the real game never forfeits (module docs)
    return cfg


def match_solver_refusal(cfg: dict) -> str | None:
    """Why the installed engine or ``cfg`` cannot run Match and Keep's solver (module docs), or None: an engine wheel
    from before the solver (the v1.1.0 release's) lacks the config key and the episode's table and switch."""
    missing = [n for n in ("set_match_values", "match_game_solver", "match_game_pools") if not hasattr(EnvEpisode, n)]
    if missing:
        return (f"the installed engine has no Match and Keep solver (EnvEpisode lacks {', '.join(missing)}): rebuild the "
                "engine from this checkout (README.md, \"Building from source\")")
    sts = cfg.get("sts") or {}
    if sts.get("match_game_auto") is False:
        return "the config plays Match and Keep's picks itself (sts.match_game_auto false): the solver drives the auto-steps"
    if sts.get("afterstate_nodes") is False:
        return ("the config auto-applies Match and Keep's intro (sts.afterstate_nodes false): the board would flip before "
                "the event's table could be set")
    return None


def with_match_solver(cfg: dict) -> dict:
    """``cfg`` with ``sts.match_game_solver`` on (a copy); raises RuntimeError naming the gap where the installed
    engine or the config cannot run it (`match_solver_refusal`)."""
    why = match_solver_refusal(cfg)
    if why is not None:
        raise RuntimeError(why)
    out = copy.deepcopy(cfg)
    out.setdefault("sts", {})["match_game_solver"] = True
    return out


class Shadow:
    """The env and the engine replica at one seed (the game's long) and ascension, played to
    ``stop``, with the final act on or off (``final_act``; module docs) and the free-kill export
    as ``free_kill`` says (`env_config`)."""

    def __init__(self, seed: int, ascension: int, env_base: dict | None = None, stop: str = "act_end",
                 final_act: bool = False, free_kill: bool | None = None, match_solver=None):
        self.seed_u64 = seed & _MASK64
        self.seed = self.seed_u64 - (1 << 64) if self.seed_u64 >> 63 else self.seed_u64
        self.ascension = ascension
        self.stop = stop
        self.final_act = final_act
        self.cfg = env_config(ascension, env_base, stop, final_act, free_kill)
        # Match and Keep's solver (module docs): ``match_solver`` the W network that prices each event's cards.
        self.match = MatchValues(match_solver) if match_solver is not None else None
        if self.match is not None:
            self.cfg = with_match_solver(self.cfg)
        # Every value table set (`MatchValues`) as (agent actions taken then, {java_id: value}): replayed as `rng_sets`.
        self.match_sets: list[tuple[int, dict[str, float]]] = []
        content = self.cfg["sts"].get("content", "exact")
        self.env = EnvEpisode(self.cfg, self.seed_u64)
        self._obs = self.env.observation()
        self.actions: list[int] = []
        # The replica embarks as the env's class (``sts.character``, absent: the Ironclad), so a
        # Neow start of another class has its twin (`EngineEpisode`'s ``character``).
        self.character = character_of(self.cfg)
        self.replica = EngineEpisode(self.seed, ascension, content, stop, final_act, self.character)
        self.taken = 0  # engine inputs of the env already taken (`take_inputs`)
        self.resyncs: list[dict] = []
        # Every `set_rng` as (agent actions taken then, name, s0, s1, counter): `rebuild_env`
        # replays them where they were taken.
        self.rng_sets: list[tuple[int, str, int, int, int]] = []
        # Every `set_card_cost` (the soul-race repair) as (agent actions taken then, pile, index,
        # cost, cost_for_turn, is_cost_modified, is_cost_modified_for_turn): replayed as `rng_sets`.
        self.card_sets: list[tuple[int, str, int, int, int, bool, bool]] = []
        # Every tail cut (`agent.tail_cut_resync`) as (agent actions taken before the action that
        # ended the fight, the action-manager updates the fight end's tail got): the cut is armed
        # there (`EnvEpisode.set_tail_cut`), replayed as `rng_sets`.
        self.cut_sets: list[tuple[int, int]] = []
        # The Courier's draws the real game made otherwise: (draw index, value), set on both.
        self.unseeded_overrides: list[tuple[int, int]] = []
        self.rebuilds = 0  # `rebuild_env` calls
        # The steps taken as a human's move (`step`'s ``unmasked`` and ``input``; `sts_bridge.advisor`), by index in
        # ``actions``: (unmasked, the input in place of the action's own or None). `rebuild_env` replays them the same way.
        self.unmasked: dict[int, tuple[bool, str | None]] = {}
        # The state the shadow last adopted (`adopt`): (state, extras, hints) as JSON texts, None while it has
        # followed the game from Neow; the agent actions taken before it; one record per adoption.
        self.base: tuple[str, str, str] | None = None
        self.offset = 0
        self.inputs_offset = 0  # the engine inputs the replica had applied before the last adoption, summed (`input_index`)
        self.adoptions: list[dict] = []
        self._arrive()

    def _arrive(self) -> None:
        """At each new decision: Match and Keep's table where the event's first decision is reached (module docs)."""
        if self.match is None or self.env.done:
            return
        table = self.match.at_decision(self.env, self._obs, self._obs["mask"])
        if table is not None:
            self.match_sets.append((len(self.actions), table))

    @property
    def done(self) -> bool:
        """The env's episode ended (terminal or truncated: a cap or the stall rule)."""
        return self.env.done

    @property
    def truncated(self) -> bool:
        return self.env.truncated

    @property
    def terminal(self) -> str | None:
        """The env's TERMINAL outcome (``DEATH``, ``ACT_END``; a run's ``VICTORY``), ``None``
        before it or truncated."""
        return self.env.terminal

    @property
    def inputs(self) -> list[str]:
        """Every engine input the env has applied, in order."""
        return self.env.inputs()

    def mask(self) -> np.ndarray:
        """The legal mask of the env's current decision (``ACTION_COUNT`` bytes)."""
        return self._obs["mask"][0]

    def observation(self) -> dict[str, np.ndarray]:
        """The env's observation tables at the current decision (batch dimension 1)."""
        return self._obs

    def step(self, action: int, unmasked: bool = False, input: str | None = None) -> None:
        """Takes one agent action in the env; its engine inputs are then ``take_inputs()``. For the advisor (a
        human's move in the real game; `EnvEpisode.step`'s arguments, recorded in ``self.unmasked``): ``unmasked``,
        an action the engine allows though an env convention masks it; ``input``, the engine input the action
        applies in place of its own (another copy of a grid's identical cards)."""
        if self.done:
            raise RuntimeError("the env's episode is over")
        if not unmasked and not self.mask()[action]:
            raise ValueError(f"action {action} is masked out")
        human = unmasked or input is not None
        ended = self.env.step(int(action), unmasked, input) if human else self.env.step(int(action))
        if human:
            self.unmasked[len(self.actions)] = (unmasked, input)
        self.actions.append(int(action))
        if not ended:
            self._obs = self.env.observation()
            self._arrive()

    def take_inputs(self) -> list[str]:
        """The env's engine inputs not taken yet, in order (the replica has not applied them)."""
        inputs = self.env.inputs()
        new = inputs[self.taken :]
        self.taken = len(inputs)
        return new

    def set_rng(self, name: str, s0: int, s1: int, counter: int) -> None:
        """Sets RNG stream ``name`` (a Java field name) in the env's game and the replica: the
        bridge's resync from the real game after a frame-time hazard. The env must not have
        applied inputs past the replica's (``take_inputs`` all applied), or those inputs ran on the
        old stream."""
        self.env.set_rng(name, s0, s1, counter)
        self.replica.set_rng(name, s0, s1, counter)
        self.rng_sets.append((len(self.actions), name, s0, s1, counter))

    def set_card_cost(self, pile: str, index: int, cost: int, cost_for_turn: int, is_cost_modified: bool,
                      is_cost_modified_for_turn: bool) -> None:
        """Sets the cost fields of the card at ``index`` of the player's ``pile`` (``hand``,
        ``draw``, ``discard``, ``exhaust``: the canonical state's lists) in the env's game and the
        replica, and refreshes the policy's view (the env's mask and observation): the bridge's
        soul-race repair (`agent.SoulRace`). The env must be at the replica's decision (no env
        input past the replica's), or the pile is another state's; an env whose episode ended there
        (a cap or the stall rule) has no decision left and takes nothing."""
        self.replica.set_card_cost(pile, index, cost, cost_for_turn, is_cost_modified, is_cost_modified_for_turn)
        if self.env.done:
            return
        self.env.set_card_cost(pile, index, cost, cost_for_turn, is_cost_modified, is_cost_modified_for_turn)
        self.card_sets.append((len(self.actions), pile, index, cost, cost_for_turn, is_cost_modified,
                               is_cost_modified_for_turn))
        self._obs = self.env.observation()

    def adopt(self, state_json: str, extras_json: str, unsent: int = 0) -> list[str]:
        """The env and the replica become the game ``state_json`` describes (a canonical state, the real game's,
        with ``extras_json`` the values it leaves out), at its decision: the bridge's recovery after it lost
        track. What the env still knew and the state does not hold (the monsters' seen moves, the known
        draw-pile cards: `EnvEpisode.hints_json`) is carried over where it provably still applies. Raises
        ``ValueError`` and changes nothing when the state is refused (``unsupported ...``: outside the reader's
        scope, e.g. a screen up, so try a later moment; ``malformed ...``); a state the replica takes and the env
        does not (a refusal, or an engine error in the env's auto chain after its game was replaced) raises
        ``RuntimeError`` with the replica and the env both put back: nothing changed. Afterwards ``take_inputs()`` are the
        inputs of the env's auto chain at the adopted decision, if any (as after a step), ``actions`` and the
        recorded sets start again and ``offset`` counts the actions before, but for the last ``unsent`` of them (the
        agent's own action whose input never reached the game: the bridge's recovery after it failed there); the
        replica's own dump
        (``replica.state_json()``) is the state adopted when the load is exact, which the caller compares.
        Returns what could not be carried over or rebuilt (the env's bookkeeping, by name)."""
        hints = self.env.hints_json(state_json)
        before, inputs_before = self.replica.copy(), list(self.env.inputs())
        applied = self.replica.step
        approximate = set(self.replica.adopt(state_json, extras_json, hints))
        try:
            ended, more = self.env.adopt(state_json, extras_json, hints)
        except BaseException as e:
            # Both halves go back to where they stood: nothing changed. The env is unchanged after a refusal (a
            # ValueError: more potion slots than its layout holds); after an engine error in its auto chain (a
            # RuntimeError) its game was replaced and its episode is over, so it is replayed as `rebuild_env` replays it
            # (its input log, its config and an ended episode included: a copy has none of the three) and checked.
            self.replica = before
            if not isinstance(e, ValueError):
                env = self._replay(self.unseeded_overrides)
                if env.inputs() != inputs_before:
                    raise RuntimeError(f"the env could not be put back after a failed adoption ({e})") from e
                self.env = env
            if isinstance(e, ValueError):
                raise RuntimeError(f"the env refused a state the replica took: {e}") from e
            raise
        self.base = (state_json, extras_json, hints)
        self.offset += len(self.actions) - unsent
        self.inputs_offset += applied
        self.actions = []
        self.unmasked = {}
        self.rng_sets, self.card_sets, self.cut_sets = [], [], []
        self.match_sets = []
        self.unseeded_overrides = []
        self.taken = 0
        if not ended:
            self._obs = self.env.observation()
            self._arrive()
        approximate |= set(more)
        self.adoptions.append({"at": self.offset, "inputs": self.inputs_offset, "approximate": sorted(approximate)})
        return sorted(approximate)

    def sets(self) -> list[tuple]:
        """Every `set_rng`, `set_card_cost`, tail cut and Match and Keep table in the order to replay them, each with
        the agent action count it came after (``rng_sets``', ``card_sets``', ``cut_sets``' and ``match_sets``' entries;
        at one count the RNG sets first, then the cards', then the cut's arming, then the table: the four touch
        different fields)."""
        order = {"rng": 0, "card": 1, "cut": 2, "match": 3}
        return sorted([("rng", *r) for r in self.rng_sets] + [("card", *c) for c in self.card_sets]
                      + [("cut", *c) for c in self.cut_sets] + [("match", *m) for m in self.match_sets],
                      key=lambda e: (e[1], order[e[0]]))

    def rebuild_env(self, overrides: list[tuple[int, int]]) -> EnvEpisode:
        """A new env of this seed and config, at the adopted state if there is one (``base``), with the
        unseeded ``overrides`` (`EnvEpisode.set_unseeded_overrides`) set from its start, then this env's actions
        (those since the base) replayed with every
        `set_rng`, `set_card_cost` and tail cut at the point it was taken (`sets`): exactly the
        episode a game that drew those values and cut those fight ends would have given the same
        actions (each override changes only its own draw). The inputs
        the replica has applied must come out the same (a ``RuntimeError`` otherwise; an action
        the rebuilt env refuses raises too, and so does a tail cut whose action ended no fight with
        its queue still busy). Changes nothing here: `use_env` adopts it."""
        env = self._replay(overrides)
        applied = self.replica.step
        if env.inputs()[:applied] != self.env.inputs()[:applied]:
            raise RuntimeError(f"the rebuilt env's first {applied} inputs differ from the env's")
        return env

    def _replay(self, overrides: list[tuple[int, int]]) -> EnvEpisode:
        """`rebuild_env`'s env before its check against the replica: this seed and config, the base, ``overrides``, the
        actions since the base with every set where it was taken."""
        env = EnvEpisode(self.cfg, self.seed_u64)
        if self.base is not None:
            env.adopt(*self.base)  # the episode starts at the adopted state (module docs)
        env.set_unseeded_overrides(overrides)
        apply = {"rng": env.set_rng, "card": env.set_card_cost, "cut": env.set_tail_cut, "match": env.set_match_values}
        sets = iter(self.sets())
        nxt = next(sets, None)
        for j, a in enumerate(self.actions + [None]):
            armed = False
            while nxt is not None and nxt[1] == j:
                apply[nxt[0]](*nxt[2:])
                armed = armed or nxt[0] == "cut"
                nxt = next(sets, None)
            if a is None:
                break
            if env.done:
                raise RuntimeError(f"the rebuilt env ended after {j} of {len(self.actions)} actions")
            if j in self.unmasked:
                env.step(a, *self.unmasked[j])
            else:
                env.step(a)
            if armed and env.tail_cut() != {"left": None, "cut": True}:
                raise RuntimeError(f"the rebuilt env's action {j} did not end a fight under its tail cut")
        return env

    def use_env(self, env: EnvEpisode, overrides: list[tuple[int, int]]) -> None:
        """Adopts ``env`` (`rebuild_env`'s, under ``overrides``): its inputs past the replica's
        are then `take_inputs`'s, and the observation is its decision's."""
        self.env = env
        self.unseeded_overrides = list(overrides)
        self.taken = self.replica.step
        if not env.done:
            self._obs = env.observation()
            self._arrive()
        self.rebuilds += 1

    def env_rng(self) -> dict:
        """The env's game's 13 RNG streams, ``{java name: (s0, s1, counter)}``."""
        return self.env.rng()

    def replica_state(self) -> dict:
        return json.loads(self.replica.state_json())


def heart_killed(state: dict) -> bool:
    """Whether a run's VICTORY state (canonical) is the Heart's death: the TrueVictoryRoom (TheEnding,
    act 4), not Act 3's VictoryRoom."""
    return state["room"]["class"].rsplit(".", 1)[-1] == "TrueVictoryRoom"


def simulate(seed: int, ascension: int, choose, env_base: dict | None = None, stop: str = "act_end",
             final_act: bool = False, free_kill: bool | None = None, match_solver=None) -> dict:
    """The simulator's prediction for a seed: the env alone plays the run with ``choose(shadow)
    -> action`` to its end (``stop``, ``final_act``: module docs). Returns the terminal (``DEATH``,
    ``ACT_END``, a run's ``VICTORY``, or ``TRUNCATED``), the agent decisions, the engine inputs, and
    the floor and HP at the end (from the replica), and for a run (``stop`` ``"none"``) the act and,
    under the final act, whether the Heart died (``heart_killed``). ``free_kill``: `env_config`'s; ``match_solver``:
    `Shadow`'s (the played run's, so the prediction plays Match and Keep as the game will)."""
    sh = Shadow(seed, ascension, env_base, stop, final_act, free_kill, match_solver)
    while not sh.done:
        sh.step(choose(sh))
    for x in sh.take_inputs():
        sh.replica.act(x)
    st = sh.replica_state()
    out = {
        # A cap or the stall rule ends the env's episode while the game goes on.
        "terminal": "TRUNCATED" if sh.truncated or sh.terminal is None else sh.terminal,
        "decisions": len(sh.actions),
        "inputs": len(sh.inputs),
        "floor": st["run"]["floor"],
        "hp": st["player"]["hp"],
    }
    if stop != "act_end":
        out["act"] = st["run"]["act"]
        if final_act:
            out["heart_killed"] = out["terminal"] == "VICTORY" and heart_killed(st)
    return out
