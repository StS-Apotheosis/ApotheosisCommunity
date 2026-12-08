//! `EnvEpisode`: one env episode of the real game, stepped by hand (the golden test's shadow).
//!
//! The env's own machinery for one slot, as `export_episode` drives it (an [`EnvSlot`] with the
//! env and game configs, the single-legal auto-applies and the `auto` policies), kept alive
//! between calls: the observation and mask of each decision, the engine inputs the episode has
//! applied (auto-applied ones included), and [`PyEnvEpisode::set_rng`], which the bridge uses to
//! resynchronise an RNG stream from the real game after a frame-time hazard. No autoreset: the
//! episode's end state stays until the object is dropped.
//!
//! The state edits, all through `sts_env::sts::edit` (whose functions `sts_env.replay_games`' world
//! ops call too, but `set_act_boss`, which has no world op yet): the doors' (`obtain_potion`, `set_hp`, `clear_potions`, `set_next_monsters`;
//! tools/doors/), the deck, potion and max-HP edits (`add_card`, `remove_card`, `upgrade_card`,
//! `downgrade_card`, `remove_potion`, `set_max_hp`, with the `deck()` reader and `edit_pools()`;
//! the perturbed pre-Heart states of `sts_train.heart_perturb`) and the act's boss
//! (`set_act_boss`). They reach states the real game reaches by other routes or not at all (Sozu
//! bypassed, no HP hooks, a card downgraded, any monster list, another seed's boss). **Edited
//! states may be training data** (the user's decision, 2026-10-20; notes/design.md "Perturbed
//! pre-Heart states (2026-10-20)"): `heart_perturb` plays them out and its rows train the macro
//! critic. Never for the replay checks or the bridge: an edited episode replays from no export
//! line.
//!
//! **Engine panics** in the state edits, `determinize` and `settle` are caught (as `step` catches
//! them): they raise `RuntimeError` ("engine error: ...") and end the episode (the game may be
//! half-updated), never pyo3's `PanicException` (a `BaseException` a caller's `except Exception`
//! misses: `sts_train.heart_perturb` skips such a variant).
//!
//! [`PyEnvEpisode::copy`] and [`PyEnvEpisode::determinize`] are the search pool's clone and root
//! determinizer for one episode (`EnvSlot::copy_episode_from`, `EnvSlot::determinize`): the
//! bridge's HUD steps copies to name actions and rolls determinized copies out for its win
//! estimates; neither touches the episode it was copied from.

use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sts_engine::generated::ids::{CardId, EncounterId, PotionId};
use sts_engine::rng::{Stream, StsRandom};
use sts_env::buffers::RingStore;
use sts_env::config::EnvConfig;
use sts_env::schema::TableSpec;
use sts_env::slot::EnvSlot;
use sts_env::sts::edit::{self, EditError};
use sts_env::sts::{StsConfig, StsGame};
use sts_env::{EnvGame, schema};

use crate::{GameConfig, IllegalActionError, parse_config};

/// One of the 13 `AbstractDungeon` streams by its Java field name.
pub(crate) fn stream_named(name: &str) -> PyResult<Stream> {
    Stream::ALL
        .into_iter()
        .find(|s| s.java_name() == name)
        .ok_or_else(|| PyValueError::new_err(format!("no RNG stream named {name:?}")))
}

#[pyclass(module = "sts_env._native", name = "EnvEpisode", unsendable)]
pub struct PyEnvEpisode {
    slot: EnvSlot<StsGame>,
    /// The game config, for `copy` (whose slot runs the pool's: `EnvGame::pool_config`).
    sts: StsConfig,
    cfg: EnvConfig,
    ring: RingStore,
    ended: bool,
}

fn table<'py, T: numpy::Element + Copy>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    spec: &TableSpec,
    data: &[T],
) -> PyResult<()> {
    let mut shape = vec![1];
    shape.extend_from_slice(spec.shape);
    d.set_item(spec.name, PyArray1::from_slice(py, data).reshape(shape)?)
}

impl PyEnvEpisode {
    /// The episode's slot, live (`None` after its end), for `VecEnvCore.load_episode`.
    pub(crate) fn live_slot(&self) -> Option<&EnvSlot<StsGame>> {
        (!self.ended).then_some(&self.slot)
    }

    /// A live episode from a replay's slot and ring (`sts_env.replay_episodes`): `cfg` the env
    /// config as `new` plays it ([`EnvConfig::episode`]: one start attempt, illegal actions
    /// refused, no crash repros), `sts` the game config the slot runs.
    pub(crate) fn from_replay(
        slot: EnvSlot<StsGame>,
        ring: RingStore,
        sts: StsConfig,
        cfg: EnvConfig,
    ) -> Self {
        Self {
            slot,
            sts,
            cfg,
            ring,
            ended: false,
        }
    }
}

#[pymethods]
impl PyEnvEpisode {
    /// The episode `seed` plays under `config` (the `VecEnv` config; the real game only),
    /// settled to its first agent decision. Refuses a seed that spells a trial name, a start that
    /// ends before any agent decision, and a broken start.
    #[new]
    #[pyo3(signature = (config, seed))]
    fn new(config: Option<&Bound<'_, PyDict>>, seed: u64) -> PyResult<Self> {
        let (env, game) = parse_config(config)?;
        let GameConfig::Sts(sts) = game else {
            return Err(PyValueError::new_err(
                "EnvEpisode needs the real game (game='sts')",
            ));
        };
        env.validate().map_err(PyValueError::new_err)?;
        sts.validate().map_err(PyValueError::new_err)?;
        if !StsGame::seed_allowed(seed) {
            return Err(PyValueError::new_err(format!(
                "seed {seed:#x} spells a trial name; no episode plays it"
            )));
        }
        let cfg = env.episode();
        let mut slot = EnvSlot::<StsGame>::new(0, 0, &sts);
        slot.set_seed_queue(&[seed]);
        let mut ring = RingStore::new(1, 1);
        {
            let mut view = ring.view();
            let (mut out, _) = view.slot(0, None);
            let mut row = out.row(0);
            slot.reset_into(&mut row, &cfg);
        }
        if let Some(why) = &slot.broken {
            return Err(PyValueError::new_err(format!("seed {seed:#x}: {why}")));
        }
        Ok(Self {
            slot,
            sts,
            cfg,
            ring,
            ended: false,
        })
    }

    /// A copy of the episode at its current decision (the search pool's clone,
    /// `EnvSlot::copy_episode_from`): the same observation, and the same steps from here under the
    /// search pool's game config (`EnvGame::pool_config`: the free-kill detector off, so the copy's
    /// later observations hold 0 in `scalars` 53-59). Its input log starts empty, so after a step
    /// `inputs()` holds that step's engine inputs alone. This episode is left as it was. Raises
    /// after the episode's end.
    fn copy(&self) -> PyResult<Self> {
        if self.ended {
            return Err(PyRuntimeError::new_err(
                "the episode is over: nothing to copy",
            ));
        }
        let sts = StsGame::pool_config(&self.sts);
        let mut slot = EnvSlot::<StsGame>::new(0, 0, &sts);
        slot.copy_episode_from(&self.slot);
        Ok(Self {
            slot,
            sts,
            cfg: self.cfg.clone(),
            ring: self.ring.clone(),
            ended: false,
        })
    }

    /// Resamples the episode's hidden state from `seed` (the search pool's root determinizer,
    /// `EnvSlot::determinize`: the draw order the public tracker does not know, every RNG stream,
    /// the run's unseen lists, pools and pre-rolls; nothing public moves, so the observation and
    /// mask stay). Meant for a `copy`: the HUD's rollouts never read the true hidden state.
    /// Raises `ValueError` where the determinizer refuses (a Runic Dome combat whose hidden rolls were not recorded, e.g. loaded mid-combat), leaving
    /// the episode as it was, and `RuntimeError` after the episode's end or on an engine panic
    /// (the episode then over).
    fn determinize(&mut self, seed: u64) -> PyResult<()> {
        if self.ended {
            return Err(PyRuntimeError::new_err("the episode is over"));
        }
        self.guarded(|e| e.slot.determinize(seed).map_err(PyValueError::new_err))
    }

    /// The current decision's observation tables and mask, shaped as one `VecEnv` ring slot
    /// (`[1, ...]`, the env's dtypes); fresh copies. Raises after the episode's end (the tables
    /// then hold no decision).
    fn observation<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        if self.ended {
            return Err(PyRuntimeError::new_err(
                "the episode is over: no decision to observe",
            ));
        }
        let d = PyDict::new(py);
        let o = &self.ring.obs;
        table(py, &d, &schema::T_SCALARS, &o.scalars)?;
        table(py, &d, &schema::T_CARDS, &o.cards)?;
        table(py, &d, &schema::T_CARDS_B, &o.cards_b)?;
        table(py, &d, &schema::T_HAND_DMG, &o.hand_dmg)?;
        table(py, &d, &schema::T_MONSTERS, &o.monsters)?;
        table(py, &d, &schema::T_POWERS, &o.powers)?;
        table(py, &d, &schema::T_POTIONS, &o.potions)?;
        table(py, &d, &schema::T_OPTIONS, &o.options)?;
        table(py, &d, &schema::T_RELICS, &o.relics)?;
        table(py, &d, &schema::T_MAP, &o.map)?;
        table(py, &d, &schema::T_MASK, &o.mask)?;
        table(py, &d, &schema::T_PATHS, &o.paths)?;
        table(py, &d, &schema::T_BAGS, &o.bags)?;
        table(py, &d, &schema::T_CARDS_DRAW, &o.cards_draw)?;
        table(py, &d, &schema::T_NEXT_HAND, &o.next_hand)?;
        table(py, &d, &schema::T_ACT_DECK, &o.act_deck)?;
        table(py, &d, &schema::T_ORBS, &o.orbs)?;
        table(py, &d, &schema::T_COUNTS, &o.counts)?;
        table(py, &d, &schema::T_HASHES, &o.hashes)?;
        Ok(d)
    }

    /// Every flat action whose engine input the engine allows at the current decision, whatever
    /// the env's conventions mask, as `(action, input)` (the input's protocol string). The golden
    /// test's bridge only (the advisor, python/sts_bridge/advisor.py: the moves a human can make
    /// in the real game). Empty after the episode's end.
    fn engine_actions(&mut self) -> Vec<(u16, String)> {
        if self.ended {
            return Vec::new();
        }
        self.slot
            .game
            .engine_actions()
            .into_iter()
            .map(|(a, i)| (a, i.to_string()))
            .collect()
    }

    /// Takes one agent action (no autoreset); `True` when the episode ended (terminated or
    /// truncated). Raises `IllegalActionError` on a masked-out action, `RuntimeError` on an
    /// engine error or after the end. `unmasked` (the golden test's bridge only: a human's move in
    /// the real game, `engine_actions`): the action is taken when the engine allows its input,
    /// whatever the env's conventions mask; the env's auto chain then runs as after any step.
    /// `input` (the bridge only): an engine input (protocol string) the action applies in place of
    /// its own, e.g. the pick of another of several identical grid cards, which have one action
    /// between them; `ValueError` unless the engine allows it at this decision.
    #[pyo3(signature = (action, unmasked=false, input=None))]
    fn step(&mut self, action: i32, unmasked: bool, input: Option<&str>) -> PyResult<bool> {
        if self.ended {
            return Err(PyRuntimeError::new_err("the episode is over"));
        }
        // Checked before anything is changed: a refused call leaves the decision as it was.
        let open = self.slot.is_legal(action)
            || (unmasked
                && u16::try_from(action)
                    .is_ok_and(|a| self.slot.game.engine_actions().iter().any(|&(b, _)| b == a)));
        if !open {
            return Err(IllegalActionError::new_err(format!(
                "action {action} is masked out"
            )));
        }
        if let Some(text) = input {
            let parsed: sts_engine::input::Input = text
                .parse()
                .map_err(|e| PyValueError::new_err(format!("{e}")))?;
            if !self.slot.game.override_next_input(action as u16, parsed) {
                return Err(PyValueError::new_err(format!(
                    "the engine does not allow {text:?} in place of action {action}'s own input at this decision"
                )));
            }
        }
        if !self.slot.is_legal(action) {
            self.slot.game.unmask(action as u16);
            self.slot.reread_mask();
        }
        let ended = {
            let mut view = self.ring.view();
            let (mut out, _) = view.slot(0, None);
            let mut row = out.row(0);
            match self.slot.step_no_reset(action, &mut row, &self.cfg) {
                Ok(ended) => ended,
                Err(m) => {
                    // A caught panic leaves the game half-updated: the episode is over.
                    self.ended = true;
                    return Err(PyRuntimeError::new_err(format!("engine error: {m}")));
                }
            }
        };
        self.ended = ended;
        Ok(ended)
    }

    /// The episode ended.
    #[getter]
    fn done(&self) -> bool {
        self.ended
    }

    /// The episode was cut (a truncation: a cap that is not a loss, `caps_lose` off; an engine
    /// error or UNIMPLEMENTED). The env's own losses (the stall rule, the within-turn guard, a cap
    /// under `caps_lose`, the revive fights' cap) end it terminated instead, with no engine
    /// terminal (`terminal` is `None`); in both cases the game goes on.
    #[getter]
    fn truncated(&self) -> bool {
        self.ring.truncated[0] == 1
    }

    /// The engine's TERMINAL outcome (`"DEATH"`, `"ACT_END"`), `None` before the end or after a
    /// truncation.
    #[getter]
    fn terminal(&self) -> Option<&'static str> {
        self.slot.game.terminal_outcome()
    }

    /// Every engine input the episode applied, in order (protocol strings; auto-applied ones
    /// included), from index `start` on (default 0: all of them; past the end: none). A caller
    /// that takes the new inputs after each step passes how many it has, instead of copying the
    /// whole history every time.
    #[pyo3(signature = (start=0))]
    fn inputs(&self, start: usize) -> Vec<String> {
        self.slot
            .game
            .inputs()
            .iter()
            .skip(start)
            .map(|i| i.to_string())
            .collect()
    }

    /// The 13 `AbstractDungeon` streams of the episode's game, `{java name: [s0, s1, counter]}`
    /// as the canonical state's `rng` spells them.
    fn rng<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let bundle = self.slot.game.rng();
        for s in Stream::ALL {
            let r = bundle.get(s);
            let (s0, s1) = r.state();
            d.set_item(s.java_name(), (s0, s1, r.counter))?;
        }
        Ok(d)
    }

    /// The free-kill detector at the current decision (notes/design.md "The free-kill rule";
    /// computed whatever `sts.free_kill` says; tools and tests): `{"at_turn": bool, "raw": [the
    /// raw set's engine inputs], "set": [the set's PLAY slots after the rule-off conditions],
    /// "rule_off": the condition's description or None, "end_turn_exempt": bool, "exempt": [the
    /// PLAY slots the counter relics exempt], "words": the seven ints the env writes into scalars
    /// 53-59 with the flag on}`.
    fn free_kill<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let r = self.slot.game.free_kill();
        let d = PyDict::new(py);
        d.set_item("at_turn", r.summary.at_turn)?;
        d.set_item(
            "raw",
            r.raw.iter().map(|i| i.to_string()).collect::<Vec<_>>(),
        )?;
        d.set_item("set", r.slots)?;
        d.set_item("exempt", r.exempt_slots)?;
        d.set_item("rule_off", r.summary.rule_off.map(|x| x.describe()))?;
        d.set_item("end_turn_exempt", r.summary.end_turn_exempt)?;
        d.set_item(
            "words",
            [
                r.words.plays[0],
                r.words.plays[1],
                r.words.plays[2],
                r.words.flags,
                r.words.exempt[0],
                r.words.exempt[1],
                r.words.exempt[2],
            ],
        )?;
        Ok(d)
    }

    /// Sets RNG stream `name` (a Java field name, one of the 13 `AbstractDungeon` streams) to
    /// the generator state `(s0, s1)` and `counter`, as the canonical state spells them.
    fn set_rng(&mut self, name: &str, s0: i64, s1: i64, counter: i32) -> PyResult<()> {
        let s = stream_named(name)?;
        self.slot
            .game
            .set_rng(s, StsRandom::from_state(s0, s1, counter));
        Ok(())
    }

    /// R-COURIER's `logic_unseeded` draws of the episode's game (`sts_engine::draw::
    /// UnseededDraws`): `{"count": draws made (the next draw's index), "last_range": the latest
    /// draw's range (its value in 0..=range) or None, "overrides": [(n, k)]}`.
    fn unseeded<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::engine_episode::unseeded_dict(py, self.slot.game.unseeded())
    }

    /// Sets the cost fields of the card at `index` of the player's `pile` (`"hand"`, `"draw"`,
    /// `"discard"` or `"exhaust"`: `EngineEpisode.set_card_cost`'s), then re-reads the decision:
    /// the legal mask and the observation. The golden test's bridge only (its soul-race repair,
    /// python/sts_bridge/agent.py `SoulRace`). Raises `ValueError` for an unknown pile,
    /// `IndexError` past its end and `RuntimeError` after the episode's end.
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
        if self.ended {
            return Err(PyRuntimeError::new_err("the episode is over"));
        }
        crate::engine_episode::set_card_cost(
            self.slot.game.game_mut(),
            pile,
            index,
            crate::engine_episode::CardCost {
                cost,
                cost_for_turn,
                is_cost_modified,
                is_cost_modified_for_turn,
            },
        )?;
        let mut view = self.ring.view();
        let (mut out, _) = view.slot(0, None);
        let mut row = out.row(0);
        self.slot.refresh_decision(&mut row.obs, &self.cfg);
        Ok(())
    }

    /// Obtains potion `java_id` (its Java `ID`, e.g. `"SteroidPotion"` for the Flex Potion) into
    /// the first empty potion slot, as `AbstractPlayer.obtainPotion` does
    /// (`sts_env::sts::edit::obtain_potion`; Sozu is the game's callers' check and is not consulted
    /// here), then re-reads the decision: the legal mask and the observation. An analysis tool's
    /// state edit (the Heart-door potion test, 2026-10-16): the state is one the game reaches only
    /// by obtaining the potion there. Returns `False`, the episode unchanged, with every slot full.
    /// Raises `ValueError` for an unknown id, an unported one, or one outside the episode's class's pool (the
    /// Ironclad's for an Ironclad episode) and `RuntimeError` after the episode's end.
    fn obtain_potion(&mut self, java_id: &str) -> PyResult<bool> {
        if self.ended {
            return Err(PyRuntimeError::new_err("the episode is over"));
        }
        let id = PotionId::from_java_id(java_id).ok_or_else(|| {
            PyValueError::new_err(format!("no potion with the Java id {java_id:?}"))
        })?;
        // The config's door, in its order: an unported potion (a stub of the class's own pool
        // would truncate the episode when used), then another character's (the port's steps S2
        // and S9: the game's class).
        if !sts_engine::potions::is_implemented(id) {
            return Err(PyValueError::new_err(format!(
                "potion {java_id:?} is not ported"
            )));
        }
        let class = self.slot.game.game().player.class;
        if !sts_env::sts::class_potion(class, id) {
            return Err(PyValueError::new_err(format!(
                "potion {java_id:?} is not in the {}'s pool",
                sts_env::sts::character_title(class)
            )));
        }
        self.guarded(|e| {
            let ok = edit::obtain_potion(e.slot.game.game_mut(), id);
            if ok {
                e.refresh();
            }
            Ok(ok)
        })
    }

    /// Sets the next hallway fights (`sts_env::sts::edit::set_next_monsters`): the hidden front of
    /// the act's monster list (`monsterList`, which every MONSTER room, and every `?` room that
    /// rolls a fight, pops from; after the live head when a hallway room is current) becomes
    /// `names` (encounter keys as the game spells them, e.g. `"Snake Plant"`), replacing as many
    /// entries as given and appending past the list's end. Any key is accepted, an elite's, a
    /// boss's or another act's included: a sequence the game cannot produce is the caller's
    /// choice. An analysis tool's edit of hidden state (the Snake Plant counterfactual at a shop,
    /// 2026-10-16): meant for a determinized copy, after `determinize` (which regenerates the
    /// list). Raises `ValueError` for an unknown key and `RuntimeError` after the episode's end.
    fn set_next_monsters(&mut self, names: Vec<String>) -> PyResult<()> {
        if self.ended {
            return Err(PyRuntimeError::new_err("the episode is over"));
        }
        let ids = names
            .iter()
            .map(|n| {
                EncounterId::from_java_id(n)
                    .ok_or_else(|| PyValueError::new_err(format!("no encounter named {n:?}")))
            })
            .collect::<PyResult<Vec<_>>>()?;
        edit::set_next_monsters(self.slot.game.game_mut(), &ids);
        Ok(())
    }

    /// Makes `name` the act's boss (`sts_env::sts::edit::set_act_boss`; an encounter key as the
    /// game spells it, e.g. `"Champ"`), then re-reads the decision: `bossKey` (the map's icon,
    /// the observation's `scalars.act_boss_id`, the monsters the boss room spawns) and the boss
    /// list's head agree (`name` swaps places with the old head). `name` must be one of the act's
    /// bosses still in its list (Act 2's `"Automaton"`, `"Champ"`, `"Collector"`; the current
    /// boss is a no-op). An analysis tool's synthetic edit (one deck against each of an act's
    /// bosses from the same pre-boss state, 2026-10-27). At A20 in Act 3 it sets the first boss;
    /// the second stays hidden, another of the act's (the list's second entry as it was, or the
    /// old first boss where that entry was `name`). With `determinize`, either order keeps the
    /// edited boss (the boss is public), and in either A20's second Act-3 boss is a uniform draw
    /// from the other two. Raises `ValueError` for an unknown key, a key outside the act's
    /// bosses, in combat, or once the act's boss room has been entered (its fight, rewards and
    /// chest), the episode unchanged; `RuntimeError` after the episode's end.
    fn set_act_boss(&mut self, name: &str) -> PyResult<()> {
        self.live()?;
        let id = EncounterId::from_java_id(name)
            .ok_or_else(|| PyValueError::new_err(format!("no encounter named {name:?}")))?;
        self.guarded(|e| {
            edit::set_act_boss(e.slot.game.game_mut(), id).map_err(edit_err)?;
            e.refresh();
            Ok(())
        })
    }

    /// The act's hidden monster list as encounter keys, front first (analysis only).
    fn monster_list(&self) -> Vec<String> {
        self.slot
            .game
            .game()
            .monster_list
            .iter()
            .map(|e| e.java_id().to_string())
            .collect()
    }

    /// Sets the player's current HP to `hp`, clamped to `1..=max HP`
    /// (`sts_env::sts::edit::set_hp`), then re-reads the decision. Out of combat only (`ValueError`
    /// in combat, where the bloodied hooks would be skipped: set HP before the fight). An analysis
    /// tool's state edit (the evaluator's calibration at the Heart's door, 2026-10-16:
    /// GauntletNet's fights start from full max HP). Raises `RuntimeError` after the episode's end.
    fn set_hp(&mut self, hp: i32) -> PyResult<()> {
        self.live()?;
        self.guarded(|e| {
            edit::set_hp(e.slot.game.game_mut(), hp).map_err(edit_err)?;
            e.refresh();
            Ok(())
        })
    }

    /// Empties every potion slot (`AbstractPlayer.removePotion` on each: the slot becomes a
    /// `PotionSlot`; `sts_env::sts::edit::clear_potions`), then re-reads the decision. An analysis
    /// tool's state edit (GauntletNet's fights have no potions). Raises `RuntimeError` after the
    /// episode's end.
    fn clear_potions(&mut self) -> PyResult<()> {
        self.live()?;
        edit::clear_potions(self.slot.game.game_mut());
        self.refresh();
        Ok(())
    }

    /// The master deck in order, one dict per card: `id` (its Java `cardID`), `upgrades`
    /// (`timesUpgraded`), `misc`, `can_upgrade` (`canUpgrade()`: `upgrade_card` takes it),
    /// `purgeable` (not Necronomicurse, Curse of the Bell or Ascender's Bane) and `bottled` (in a
    /// bottle). The index the deck edits take.
    fn deck<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        edit::deck(self.slot.game.game())
            .into_iter()
            .map(|c| {
                let d = PyDict::new(py);
                d.set_item("id", c.id.java_id())?;
                d.set_item("upgrades", c.upgrades)?;
                d.set_item("misc", c.misc)?;
                d.set_item("can_upgrade", c.can_upgrade)?;
                d.set_item("purgeable", c.purgeable)?;
                d.set_item("bottled", c.bottled)?;
                Ok(d)
            })
            .collect()
    }

    /// Obtains card `java_id` (its Java `cardID`, e.g. `"Inflame"`) upgraded `upgrades` times as
    /// a card reward's pick obtains it (`sts_env::sts::edit::add_card`: the `FastCardObtainEffect`,
    /// so Omamori, the eggs, Ceramic Fish and Darkstone Periapt act), then re-reads the decision.
    /// `False` when Omamori negated it (a curse). Out of combat and with no grid open only
    /// (`ValueError`: a DECK_SELECT's rows are master-deck indices); `ValueError` for an unknown or
    /// unported id or an upgrade `canUpgrade()` refuses (the episode untouched); `RuntimeError`
    /// after the episode's end. Under `auto_claim_potions` follow the edits with `settle()`.
    #[pyo3(signature = (java_id, upgrades=0))]
    fn add_card(&mut self, java_id: &str, upgrades: i32) -> PyResult<bool> {
        self.live()?;
        let id = CardId::from_java_id(java_id).ok_or_else(|| {
            PyValueError::new_err(format!("no card with the Java id {java_id:?}"))
        })?;
        self.guarded(|e| {
            let ok = edit::add_card(e.slot.game.game_mut(), id, upgrades).map_err(edit_err)?;
            e.refresh();
            Ok(ok)
        })
    }

    /// The cards each Match and Keep category can hold on this run, `{kind: [java_id, ...]}`
    /// (`sts_env::sts::match_game::pools`): the cards a `set_match_values` table must price. The
    /// pools are public (the run's class, ascension and card pools), never the board's deal.
    fn match_game_pools<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (kind, pool) in self.slot.game.match_game_pools() {
            let ids: Vec<&str> = pool.iter().map(|c| c.java_id()).collect();
            d.set_item(format!("{kind:?}"), ids)?;
        }
        Ok(d)
    }

    /// Whether the room's event is Match and Keep (public once the room is entered): where
    /// `set_match_values` must run before the board's first flip.
    #[getter]
    fn in_match_and_keep(&self) -> bool {
        self.slot.game.in_match_and_keep()
    }

    /// The run's floor (`AbstractDungeon.floorNum`, counted across acts): the floor a
    /// `set_match_values` table is stamped with, so one table per event room.
    #[getter]
    fn floor(&self) -> i32 {
        self.slot.game.game().floor_num
    }

    /// Sets the Match and Keep value table for the current floor, `{java_id: value}` (the value
    /// of the card as obtained; `StsConfig::match_game_solver` refuses without it). `ValueError`
    /// for an unknown id or a non-finite value; `RuntimeError` after the episode's end.
    fn set_match_values(&mut self, values: std::collections::HashMap<String, f64>) -> PyResult<()> {
        self.live()?;
        let mut cards = std::collections::HashMap::with_capacity(values.len());
        for (j, v) in values {
            let id = CardId::from_java_id(&j)
                .ok_or_else(|| PyValueError::new_err(format!("no card with the Java id {j:?}")))?;
            if !v.is_finite() {
                return Err(PyValueError::new_err(format!("{j:?} is valued {v}")));
            }
            cards.insert(id, v);
        }
        self.slot.game.set_match_values(cards);
        Ok(())
    }

    /// The solver's Match and Keep flips since the value table was set, in order:
    /// `[(input, position, values)]`, `input` the flip's index in `inputs()`, `values` per board
    /// position the event's value if that card is flipped next (the table's units: the kept pairs'
    /// worth plus the solver's expected gains; `None` for a card not face down). The pick holds the
    /// maximum. Empty with the solver off.
    fn match_game_trace(&self) -> Vec<(usize, usize, Vec<Option<f64>>)> {
        self.slot
            .game
            .match_game_trace()
            .iter()
            .map(|f| (f.at, f.pick, f.values.clone()))
            .collect()
    }

    /// `StsConfig::match_game_solver` for this episode from here on, and for its later `copy`s:
    /// the bridge's played episode turns it on, its lookahead copies turn it off (they play Match
    /// and Keep by the rule, holding no table for a floor they reach). `ValueError` turning it on
    /// without `match_game_auto` (the solver drives the auto-steps alone).
    #[getter]
    fn match_game_solver(&self) -> bool {
        self.slot.game.match_game_solver()
    }

    #[setter]
    fn set_match_game_solver(&mut self, on: bool) -> PyResult<()> {
        if on && !self.sts.match_game_auto {
            return Err(PyValueError::new_err(
                "match_game_solver needs match_game_auto: the solver picks Match and Keep's auto-steps",
            ));
        }
        self.sts.match_game_solver = on;
        self.slot.game.set_match_game_solver(on);
        Ok(())
    }

    /// Removes the master deck's card at `index` (`masterDeck.removeCard`: Parasite's max HP, the
    /// relics' `onMasterDeckChange`, a bottled card kept by its relic), then re-reads the decision;
    /// returns the removed card's id. Any card (the caller picks among `deck()`'s; Necronomicurse's
    /// copy back is not ported: `sts_env::sts::edit`). Out of combat and with no grid open only
    /// (`ValueError`); `IndexError` past the deck's end; `RuntimeError` after the end.
    fn remove_card(&mut self, index: usize) -> PyResult<&'static str> {
        self.live()?;
        self.guarded(|e| {
            let id = edit::remove_card(e.slot.game.game_mut(), index).map_err(edit_err)?;
            e.refresh();
            Ok(id.java_id())
        })
    }

    /// Upgrades the master deck's card at `index` once (the smith's `upgrade()`), then re-reads
    /// the decision. `ValueError` where `canUpgrade()` is false, in combat or with a grid open;
    /// `IndexError` past the deck's end; `RuntimeError` after the end.
    fn upgrade_card(&mut self, index: usize) -> PyResult<()> {
        self.live()?;
        self.guarded(|e| {
            edit::upgrade_card(e.slot.game.game_mut(), index).map_err(edit_err)?;
            e.refresh();
            Ok(())
        })
    }

    /// A synthetic edit (no Java counterpart): the master deck's card at `index` becomes a fresh
    /// copy one upgrade lower (`CardLibrary.getCopy(id, timesUpgraded - 1, misc)`), keeping the
    /// object's identity and bottle marks (`sts_env::sts::edit::downgrade_card`), then re-reads the
    /// decision. `ValueError` on a card never upgraded, in combat or with a grid open; `IndexError`
    /// past the deck's end; `RuntimeError` after the end.
    fn downgrade_card(&mut self, index: usize) -> PyResult<()> {
        self.live()?;
        self.guarded(|e| {
            edit::downgrade_card(e.slot.game.game_mut(), index).map_err(edit_err)?;
            e.refresh();
            Ok(())
        })
    }

    /// Empties potion slot `slot` (`AbstractPlayer.removePotion`), then re-reads the decision;
    /// returns the potion it held (its Java id) or `None` for an empty slot. `IndexError` past the
    /// belt's end; `RuntimeError` after the end.
    fn remove_potion(&mut self, slot: usize) -> PyResult<Option<&'static str>> {
        self.live()?;
        self.guarded(|e| {
            let held = edit::remove_potion(e.slot.game.game_mut(), slot).map_err(edit_err)?;
            e.refresh();
            Ok(held.map(|p| p.java_id()))
        })
    }

    /// A synthetic edit (no hook runs): the max HP becomes `max_hp` (at least 1), the current HP
    /// clamped to it, then the decision is re-read. Out of combat only (`ValueError`);
    /// `RuntimeError` after the end.
    fn set_max_hp(&mut self, max_hp: i32) -> PyResult<()> {
        self.live()?;
        self.guarded(|e| {
            edit::set_max_hp(e.slot.game.game_mut(), max_hp).map_err(edit_err)?;
            e.refresh();
            Ok(())
        })
    }

    /// The values the canonical state leaves out (`EngineEpisode.extras_json`), of the episode's
    /// game.
    fn extras_json(&self) -> String {
        sts_engine::canonical::load::extras(self.slot.game.game()).to_canonical()
    }

    /// The golden test's bridge only (its recovery): what this episode still knows that the
    /// canonical state `state_json` does not hold (`StsGame::hints`: the monsters' seen moves, the
    /// known draw-pile cards, HP lost this combat, while it provably still describes the state),
    /// as canonical JSON, for `adopt` here and in every copy of the episode. `ValueError` for
    /// text that is not JSON.
    fn hints_json(&self, state_json: &str) -> PyResult<String> {
        let state = sts_engine::canonical::json::parse(state_json)
            .map_err(|e| PyValueError::new_err(format!("malformed state: {e:?}")))?;
        Ok(self.slot.game.hints(&state).to_canonical())
    }

    /// The golden test's bridge only (its recovery): the episode's game becomes the one the
    /// canonical state `state_json` holds (`EngineEpisode.adopt`'s arguments and errors;
    /// `StsGame::adopt`), then the decision is settled as a step's end settles it (the mask, the
    /// env's auto chain, the observation): `inputs()` restarts and lists the chain's inputs, if
    /// any. An episode that had ended (a cap while the real game played on) is live again at the
    /// state's decision. Returns `(ended, approximate)`: whether the chain ended the episode, and
    /// what could not be carried over or rebuilt. A refusal (`ValueError`) changes nothing;
    /// `RuntimeError` on an engine panic in the chain (the episode then over).
    #[pyo3(signature = (state_json, extras_json, hints_json=None))]
    fn adopt(
        &mut self,
        state_json: &str,
        extras_json: &str,
        hints_json: Option<&str>,
    ) -> PyResult<(bool, Vec<&'static str>)> {
        let (state, extra, hints) =
            crate::engine_episode::parse_state(state_json, extras_json, hints_json)?;
        let approximate = self
            .slot
            .game
            .adopt(&state, &extra, &hints)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.slot.reset_guards();
        self.ended = false;
        let r = {
            let mut view = self.ring.view();
            let (mut out, _) = view.slot(0, None);
            let mut row = out.row(0);
            self.slot.settle_decision(&mut row, &self.cfg)
        };
        match r {
            Ok(ended) => {
                self.ended = ended;
                Ok((ended, approximate))
            }
            Err(m) => {
                self.ended = true;
                Err(PyRuntimeError::new_err(format!("engine error: {m}")))
            }
        }
    }

    /// Runs the env's auto chain at the current decision, as a step's end runs it (the game's
    /// forced actions, the single-legal auto-applies, the caps; `EnvSlot::settle_decision`), then
    /// re-reads the decision; `True` when the chain ended the episode. For after the edits: a
    /// potion removed at a reward screen under `auto_claim_potions` leaves a potion item the rule
    /// claims at once, as it would have before the decision (`inputs()` lists the chain's inputs).
    /// A no-op at a settled decision no edit touched. The chain's end is written as a step's
    /// (`done`, `truncated` and `terminal` read it). `RuntimeError` after the episode's end, and on
    /// an engine panic in the chain (the episode then over, as after `step`'s).
    fn settle(&mut self) -> PyResult<bool> {
        self.live()?;
        let r = {
            let mut view = self.ring.view();
            let (mut out, _) = view.slot(0, None);
            let mut row = out.row(0);
            self.slot.settle_decision(&mut row, &self.cfg)
        };
        match r {
            Ok(ended) => {
                self.ended = ended;
                Ok(ended)
            }
            Err(m) => {
                self.ended = true;
                Err(PyRuntimeError::new_err(format!("engine error: {m}")))
            }
        }
    }

    /// The content a perturbation draws from (`sts_env::sts::edit::pools_for`), as Java ids in
    /// the game's order: `{"cards": {"COMMON": [...], "UNCOMMON": [...], "RARE": [...]}` (the
    /// class's card pools), `"curses": [...]` (`CardLibrary.getCurse`'s draw), `"potions":
    /// {"COMMON": [...], "UNCOMMON": [...], "RARE": [...]}` (`PotionHelper.getPotions(class)`)`}`.
    /// `character` names the class as `sts.character` does (default the Ironclad: the pools
    /// before the argument existed); an unknown name raises `ValueError` with the list of names.
    #[staticmethod]
    #[pyo3(signature = (character=None))]
    fn edit_pools<'py>(py: Python<'py>, character: Option<&str>) -> PyResult<Bound<'py, PyDict>> {
        let class = match character {
            None => sts_engine::generated::enums::PlayerClass::Ironclad,
            Some(c) => sts_env::sts::parse_character(c).map_err(PyValueError::new_err)?,
        };
        let p = edit::pools_for(class);
        let rarities = ["COMMON", "UNCOMMON", "RARE"];
        let cards = PyDict::new(py);
        let potions = PyDict::new(py);
        for (k, r) in rarities.into_iter().enumerate() {
            cards.set_item(
                r,
                p.cards[k].iter().map(|c| c.java_id()).collect::<Vec<_>>(),
            )?;
            potions.set_item(
                r,
                p.potions[k].iter().map(|c| c.java_id()).collect::<Vec<_>>(),
            )?;
        }
        let d = PyDict::new(py);
        d.set_item("cards", cards)?;
        d.set_item(
            "curses",
            p.curses.iter().map(|c| c.java_id()).collect::<Vec<_>>(),
        )?;
        d.set_item("potions", potions)?;
        Ok(d)
    }

    /// Sets the overrides of R-COURIER's draws: `(n, k)`, draw `n` (as `unseeded()["count"]`
    /// counts them) returns `k` in place of the stream's value (the stream still draws). The
    /// golden test's bridge only (its Courier resync rebuilds this episode from its actions with
    /// them); a draw already made is not redone. Replaces any earlier list.
    fn set_unseeded_overrides(&mut self, overrides: Vec<(u32, i32)>) {
        self.slot.game.set_unseeded_overrides(&overrides);
    }

    /// Arms (`updates` an int) or disarms (`None`) the cut of a fight's post-kill tail
    /// (`EngineEpisode.set_tail_cut`'s): the next fight end's tail gets `updates` more calls of
    /// the action manager's `update()` before its pending deaths finalise. The golden test's
    /// bridge only (its tail-cut resync rebuilds this episode from its actions with the cut armed
    /// before the action that ended the fight). One fight end per arming.
    #[pyo3(signature = (updates))]
    fn set_tail_cut(&mut self, updates: Option<u32>) {
        self.slot.game.set_tail_cut(updates);
    }

    /// The cut of a fight's post-kill tail (`EngineEpisode.tail_cut`'s dict).
    fn tail_cut<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::engine_episode::tail_cut_dict(py, self.slot.game.tail_cut())
    }
}

/// An edit's refusal as Python sees it: `IndexError` past an end, else `ValueError`.
fn edit_err(e: EditError) -> PyErr {
    match e {
        EditError::Index(_) => PyIndexError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

impl PyEnvEpisode {
    /// Runs `f` with an engine panic caught (module docs): `RuntimeError` ("engine error: ..."),
    /// the episode over.
    fn guarded<T>(&mut self, f: impl FnOnce(&mut Self) -> PyResult<T>) -> PyResult<T> {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&mut *self))) {
            Ok(r) => r,
            Err(p) => {
                self.ended = true;
                let msg = p
                    .downcast_ref::<&str>()
                    .map(|s| s.to_string())
                    .or_else(|| p.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "non-string panic payload".into());
                Err(PyRuntimeError::new_err(format!("engine error: {msg}")))
            }
        }
    }

    /// `RuntimeError` after the episode's end (the edits' guard).
    fn live(&self) -> PyResult<()> {
        if self.ended {
            Err(PyRuntimeError::new_err("the episode is over"))
        } else {
            Ok(())
        }
    }

    /// Re-reads the current decision (the legal mask and the observation) after a state edit.
    fn refresh(&mut self) {
        let mut view = self.ring.view();
        let (mut out, _) = view.slot(0, None);
        let mut row = out.row(0);
        self.slot.refresh_decision(&mut row.obs, &self.cfg);
    }
}
