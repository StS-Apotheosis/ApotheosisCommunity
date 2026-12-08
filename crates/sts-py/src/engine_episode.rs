//! `EngineEpisode`: the engine's lockstep episode ([`sts_engine::episode::Episode`]) for Python.
//!
//! A run from Neow that applies one protocol input at a time (protocol.md §7) and exposes what
//! the oracle protocol's step result carries: the decision kind, its legal inputs and the
//! canonical state (canonical_state.md). The golden test's shadow (`python/sts_bridge`) replays
//! the env's engine inputs on it, one by one, to send each to the real game and compare the
//! game's state after every input.

use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sts_engine::episode::Episode;
use sts_engine::export_line::RunStart;
use sts_engine::game::{Game, Stop};
use sts_engine::trace::TraceOpts;
use sts_env::sts::StsConfig;

#[pyclass(module = "sts_env._native", name = "EngineEpisode")]
pub struct PyEngineEpisode {
    ep: Episode,
}

#[pymethods]
impl PyEngineEpisode {
    /// The `new_run` start (protocol.md §4.4) at `seed` (the game's long) and `ascension`, played
    /// to `stop` (`"act_end"`, the default: the act's end, which the bridge's shadow of an act
    /// episode needs; `"none"`: the whole run, a run episode's, M5), under `content` as the env's
    /// `sts.content` spells it; settled to its first decision. `final_act` (default off): the
    /// run's `Settings.isFinalActAvailable`, as the env's `sts.final_act` sets it for a Neow start
    /// (`dungeons::new_run_opts`; the bridge's heart runs). `character` (default `"ironclad"`) is
    /// the run's class as the env's `sts.character` names it (`RunStart::class`, so a replica of
    /// another class's episode embarks as that class); an unknown name raises `ValueError`.
    #[new]
    #[pyo3(signature = (seed, ascension, content="masked:implemented", stop="act_end", final_act=false, character="ironclad"))]
    fn new(
        seed: i64,
        ascension: i32,
        content: &str,
        stop: &str,
        final_act: bool,
        character: &str,
    ) -> PyResult<Self> {
        let class = sts_env::sts::parse_character(character).map_err(PyValueError::new_err)?;
        let mask = StsConfig::parse_content(content).map_err(PyValueError::new_err)?;
        let stop = match Stop::from_protocol_name(stop) {
            Some(s @ (Stop::ActEnd | Stop::Never)) => s,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "stop {stop:?}: \"act_end\" or \"none\" (a run from Neow plays on past its \
                     first fight)"
                )));
            }
        };
        let run = RunStart {
            seed,
            ascension,
            survival: false,
            final_act,
            class,
        };
        let ep = Episode::run_start(&run, mask.as_deref(), stop, TraceOpts::NONE)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { ep })
    }

    /// Applies one input of the current legal list (byte for byte) and settles to the next
    /// decision. Raises `ValueError` on an illegal input or an engine error.
    fn act(&mut self, input: &str) -> PyResult<()> {
        self.ep
            .act(input)
            .map(|_| ())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Inputs applied so far.
    #[getter]
    fn step(&self) -> u64 {
        self.ep.last().step
    }

    /// The decision kind's protocol name (`COMBAT_TURN`, `MAP`, ..., `TERMINAL`).
    #[getter]
    fn kind(&self) -> &'static str {
        self.ep.last().kind.protocol_name()
    }

    /// The terminal outcome's protocol name (`DEATH`, `ACT_END`, `VICTORY`), `None` before the
    /// end.
    #[getter]
    fn outcome(&self) -> Option<&'static str> {
        self.ep.last().outcome.map(|o| o.protocol_name())
    }

    /// The legal inputs, sorted by byte order; empty at TERMINAL.
    #[getter]
    fn legal(&self) -> Vec<String> {
        self.ep.last().legal.clone()
    }

    /// The canonical state at the current decision, as canonical JSON bytes (a `str`).
    fn state_json(&self) -> String {
        self.ep.last().state.to_canonical()
    }

    /// The values the canonical state leaves out and a reader needs beside it
    /// (`sts_engine::canonical::load::extras`: what the bridge mod writes with a state), as
    /// canonical JSON.
    fn extras_json(&self) -> String {
        sts_engine::canonical::load::extras(&self.ep.game).to_canonical()
    }

    /// The golden test's bridge only (its recovery): the episode becomes one standing at the
    /// canonical state `state_json` (the real game's, written by the bridge mod; `extras_json`
    /// the values it leaves out, `extras_json()`'s keys; `hints_json` what a replica still knew,
    /// `EnvEpisode.hints_json`'s text, default none), of this episode's run
    /// (`Episode::adopt_with`). `step` restarts at 0; `state_json()` is then the loaded game's own
    /// dump, equal to the state given when the load is exact (the caller compares). Returns what
    /// could not be carried over or rebuilt (the env's bookkeeping; `Loaded::approximate`).
    /// Raises `ValueError` and changes nothing when the state is refused: the message starts
    /// with `unsupported` for a state outside the reader's scope (a screen up, an action in
    /// progress: try again at a later moment), with `malformed` for one that is not canonical.
    #[pyo3(signature = (state_json, extras_json, hints_json=None))]
    fn adopt(
        &mut self,
        state_json: &str,
        extras_json: &str,
        hints_json: Option<&str>,
    ) -> PyResult<Vec<&'static str>> {
        let (state, extra, hints) = parse_state(state_json, extras_json, hints_json)?;
        let (ep, approximate) = Episode::adopt_with(&self.ep.game, &state, &extra, &hints)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.ep = ep;
        Ok(approximate)
    }

    /// Sets RNG stream `name` (a Java field name, one of the 13 `AbstractDungeon` streams) to
    /// the generator state `(s0, s1)` and `counter`, and re-dumps the current state.
    fn set_rng(&mut self, name: &str, s0: i64, s1: i64, counter: i32) -> PyResult<()> {
        let s = crate::env_episode::stream_named(name)?;
        *self.ep.game.rng.get_mut(s) = sts_engine::rng::StsRandom::from_state(s0, s1, counter);
        self.ep.redump();
        Ok(())
    }

    /// Sets the cost fields of the card at `index` of the player's `pile` (`"hand"`, `"draw"`,
    /// `"discard"` or `"exhaust"`, as the canonical state lists them: the draw pile's index 0 is
    /// its bottom) to `cost`, `cost_for_turn`, `is_cost_modified` and
    /// `is_cost_modified_for_turn`, and re-reads the decision (its legal inputs, state and hash).
    /// The golden test's bridge only: its soul-race repair adopts the real game's values for a
    /// card whose visual-only soul landed at another time than the engine's (python/sts_bridge/
    /// agent.py `SoulRace`). Nothing else changes. Raises `ValueError` for an unknown pile and
    /// `IndexError` past its end.
    #[pyo3(signature = (pile, index, cost, cost_for_turn, is_cost_modified, is_cost_modified_for_turn))]
    fn set_card_cost(
        &mut self,
        pile: &str,
        index: usize,
        cost: i32,
        cost_for_turn: i32,
        is_cost_modified: bool,
        is_cost_modified_for_turn: bool,
    ) -> PyResult<()> {
        set_card_cost(
            &mut self.ep.game,
            pile,
            index,
            CardCost {
                cost,
                cost_for_turn,
                is_cost_modified,
                is_cost_modified_for_turn,
            },
        )?;
        self.ep.refresh();
        Ok(())
    }

    /// The card arena handles (`CardRef`, never reused within an episode: Java object identity) of
    /// the player's combat piles, `{"hand", "draw", "discard", "exhaust", "limbo": [handle, ...]}` in
    /// the canonical state's order. The canonical state never exports them (its ordinals are the
    /// state's own); the bridge's fake game (python/sts_bridge/tests/fake_game.py) gives each card
    /// a stable uuid from them, as the real game's are.
    fn card_handles<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let p = &self.ep.game.player;
        let d = PyDict::new(py);
        for (name, pile) in [
            ("hand", &p.hand),
            ("draw", &p.draw),
            ("discard", &p.discard),
            ("exhaust", &p.exhaust),
            ("limbo", &p.limbo),
        ] {
            d.set_item(name, pile.iter().map(|r| r.0).collect::<Vec<u32>>())?;
        }
        Ok(d)
    }

    /// The state hash (FNV-1a-64 of the canonical bytes, 16 hex digits).
    #[getter]
    fn hash(&self) -> String {
        sts_engine::canonical::hash_hex(self.ep.last().hash())
    }

    /// An independent copy of the episode at its current decision (the bridge's Courier resync
    /// tries each candidate draw on a copy taken before the purchase).
    fn copy(&self) -> Self {
        Self {
            ep: self.ep.clone(),
        }
    }

    /// R-COURIER's `logic_unseeded` draws of the episode's game (`sts_engine::draw::
    /// UnseededDraws`): `{"count": draws made (the next draw's index), "last_range": the latest
    /// draw's range (its value in 0..=range) or None, "overrides": [(n, k)]}`.
    fn unseeded<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        unseeded_dict(py, &self.ep.game.unseeded)
    }

    /// Sets the overrides of R-COURIER's draws: `(n, k)`, draw `n` (as `unseeded()["count"]`
    /// counts them) returns `k` in place of the stream's value (the stream still draws). The
    /// golden test's bridge only: the value the real game's unseeded Courier restock drew
    /// (DESIGN §4.12 R-COURIER). A draw already made is not redone. Replaces any earlier list.
    fn set_unseeded_overrides(&mut self, overrides: Vec<(u32, i32)>) {
        let o = &mut self.ep.game.unseeded.overrides;
        o.clear();
        o.extend(overrides);
    }

    /// Arms (`updates` an int: the next fight end's tail gets that many more calls of the action
    /// manager's `update()`, then the pending deaths and escapes finalise with the queue still
    /// busy and `endBattle` drops the rest) or disarms (`None`) the cut of a fight's post-kill
    /// tail (`sts_engine::game::TailCut`). The golden test's bridge only: the real game's death
    /// timer can expire while the queue behind a kill is still busy (docs/DEVIATIONS.md §1 class
    /// 2), and the bridge's tail-cut resync replays the input that ended the fight with each
    /// cut until the state is the game's (python/sts_bridge/agent.py `tail_cut_resync`). One
    /// fight end per arming.
    #[pyo3(signature = (updates))]
    fn set_tail_cut(&mut self, updates: Option<u32>) {
        self.ep.game.tail_cut.arm(updates);
    }

    /// The cut of a fight's post-kill tail: `{"left": the armed cut's calls left or None,
    /// "cut": whether the last armed fight end dropped a busy queue (False: its tail drained
    /// first, the fight ended as unarmed; False too from an arming until its fight end)}`.
    fn tail_cut<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        tail_cut_dict(py, self.ep.game.tail_cut)
    }
}

/// `tail_cut()`'s dict (`EngineEpisode`'s and `EnvEpisode`'s).
pub(crate) fn tail_cut_dict<'py>(
    py: Python<'py>,
    t: sts_engine::game::TailCut,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("left", t.left)?;
    d.set_item("cut", t.cut)?;
    Ok(d)
}

/// The four cost fields `set_card_cost` writes (`EngineEpisode`'s and `EnvEpisode`'s).
pub(crate) struct CardCost {
    pub cost: i32,
    pub cost_for_turn: i32,
    pub is_cost_modified: bool,
    pub is_cost_modified_for_turn: bool,
}

/// Writes `c` into the card at `index` of the player's `pile` (`hand`, `draw`, `discard`,
/// `exhaust`) of `g`: the bridge's soul-race repair (shared with `EnvEpisode`).
pub(crate) fn set_card_cost(g: &mut Game, pile: &str, index: usize, c: CardCost) -> PyResult<()> {
    let p = &g.player;
    let list = match pile {
        "hand" => &p.hand,
        "draw" => &p.draw,
        "discard" => &p.discard,
        "exhaust" => &p.exhaust,
        _ => {
            return Err(PyValueError::new_err(format!(
                "pile {pile:?}: \"hand\", \"draw\", \"discard\" or \"exhaust\""
            )));
        }
    };
    let Some(&r) = list.get(index) else {
        return Err(PyIndexError::new_err(format!(
            "{pile} index {index}: the pile holds {} cards",
            list.len()
        )));
    };
    let card = &mut g.cards[r];
    card.cost = c.cost;
    card.cost_for_turn = c.cost_for_turn;
    card.is_cost_modified = c.is_cost_modified;
    card.is_cost_modified_for_turn = c.is_cost_modified_for_turn;
    Ok(())
}

/// [`PyEngineEpisode::unseeded`]'s dict (shared with `EnvEpisode`).
pub(crate) fn unseeded_dict<'py>(
    py: Python<'py>,
    u: &sts_engine::draw::UnseededDraws,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("count", u.count)?;
    d.set_item("last_range", u.last_range)?;
    d.set_item("overrides", u.overrides.clone())?;
    Ok(d)
}

/// A canonical state, its side values and the hints (null for none) from their JSON texts
/// (`adopt`'s arguments); `ValueError` (`malformed ...`) for text that is not JSON.
#[allow(clippy::type_complexity)]
pub(crate) fn parse_state(
    state_json: &str,
    extras_json: &str,
    hints_json: Option<&str>,
) -> PyResult<(
    sts_engine::canonical::Value,
    sts_engine::canonical::Value,
    sts_engine::canonical::Value,
)> {
    let parse = |what: &str, text: &str| {
        sts_engine::canonical::json::parse(text)
            .map_err(|e| PyValueError::new_err(format!("malformed {what}: {e:?}")))
    };
    Ok((
        parse("state", state_json)?,
        parse("extras", extras_json)?,
        match hints_json {
            Some(h) => parse("hints", h)?,
            None => sts_engine::canonical::Value::Null,
        },
    ))
}
