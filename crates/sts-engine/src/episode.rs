//! Java: (none) — one combat episode driven the way the oracle protocol drives the jar
//! (docs/contracts/protocol.md §4.5-§5): `scenario` settles to the first decision, each `act`
//! applies one input and settles to the next; every step result has the decision, the sorted
//! legal inputs, the state hash (and state), and the trace windows. This is what the lockstep
//! driver compares against the oracle's step results.

use std::fmt;
use std::sync::OnceLock;

use crate::canonical::dump::{Ordinals, OrphanRegistry, dump};
use crate::canonical::json::{Value, fnv1a64, hash_hex};
use crate::content::ContentMask;
use crate::export_line::RunStart;
use crate::game::{EngineError, Game, Outcome, SURVIVAL_HP, Stop};
use crate::input::{self, Input};
use crate::settle::{self, Decision, DecisionKind};
use crate::spec::{CombatSpec, SpecError, start_combat_in};
use crate::trace::TraceOpts;

/// One step result (protocol.md §5), minus the transport fields (`prov`, `cmd`, `id`, `frames`).
#[derive(Clone, Debug)]
pub struct StepResult {
    /// Inputs applied in this episode so far.
    pub step: u64,
    pub kind: DecisionKind,
    pub outcome: Option<Outcome>,
    /// The legal inputs, sorted by byte order; empty at TERMINAL.
    pub legal: Vec<String>,
    /// [`Self::hash`], once asked for: writing the canonical bytes costs as much as the step
    /// itself on a large state, and most steps of a lockstep replay never read the hash.
    hash: OnceLock<u64>,
    pub state: Value,
    /// Dequeue records since the previous step result (empty without the `trace` feature).
    pub trace: Vec<Value>,
    /// RNG records since the previous step result (empty without the `trace` feature).
    pub rng: Vec<Value>,
}

impl PartialEq for StepResult {
    /// The hash is a function of `state`, so whether it was computed yet does not count.
    fn eq(&self, o: &Self) -> bool {
        (
            self.step,
            self.kind,
            self.outcome,
            &self.legal,
            &self.state,
            &self.trace,
            &self.rng,
        ) == (
            o.step, o.kind, o.outcome, &o.legal, &o.state, &o.trace, &o.rng,
        )
    }
}

impl Eq for StepResult {}

impl StepResult {
    /// FNV-1a-64 of the canonical bytes of `state`, computed the first time it is asked for.
    pub fn hash(&self) -> u64 {
        *self
            .hash
            .get_or_init(|| fnv1a64(self.state.to_canonical().as_bytes()))
    }

    /// The step result's JSON fields (`step`, `decision`, `hash`, `counters`, and `state`,
    /// `trace`, `rng` when asked for).
    pub fn to_json(&self, with_state: bool, with_trace: bool, with_rng: bool) -> Value {
        let mut decision = vec![
            ("kind", Value::str(self.kind.protocol_name())),
            (
                "legal",
                Value::Arr(self.legal.iter().map(|s| Value::str(s)).collect()),
            ),
        ];
        if let Some(o) = self.outcome {
            decision.push(("outcome", Value::str(o.protocol_name())));
        }
        let mut v = vec![
            ("step", Value::Int(self.step as i64)),
            ("decision", Value::obj(decision)),
            ("hash", Value::Str(hash_hex(self.hash()))),
            ("counters", Value::obj::<&str>([])),
        ];
        if with_state {
            v.push(("state", self.state.clone()));
        }
        if with_trace {
            v.push(("trace", Value::Arr(self.trace.clone())));
        }
        if with_rng {
            v.push(("rng", Value::Arr(self.rng.clone())));
        }
        Value::obj(v)
    }
}

/// Why an episode request failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EpisodeError {
    Spec(SpecError),
    /// Not a legal input at the current decision (the oracle's `illegal_input`; state unchanged).
    IllegalInput(String),
    /// `act` after TERMINAL (the oracle's `no_episode`).
    NoEpisode,
    /// The engine stopped on an internal error.
    Engine(EngineError),
}

impl fmt::Display for EpisodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EpisodeError::Spec(e) => write!(f, "{e}"),
            EpisodeError::IllegalInput(s) => write!(f, "illegal_input: {s:?}"),
            EpisodeError::NoEpisode => f.write_str("no_episode"),
            EpisodeError::Engine(e) => write!(f, "engine error: {e:?}"),
        }
    }
}

impl std::error::Error for EpisodeError {}

/// A `survival` run's start (protocol.md §4.4 `survival`; notes/design.md "M5 verification
/// route"): the player's `maxHealth` and `currentHealth` become [`SURVIVAL_HP`], and the episode
/// is a survival one ([`crate::game::EngineConfig::survival`]). Called on the run the dungeon's
/// constructor returned, before the first pass: the oracle's point is the first frame boundary
/// with the episode's dungeon (`Settle.run`, where O9's `atDungeonBuilt` runs), which in the jar
/// follows `getDungeon` with nothing between (J:core/CardCrawlGame.java:692-713). So it comes
/// after the run start's A14 max-HP loss and A6 90% start (`dungeon_transition_setup`'s Act-1
/// branch, J:dungeons/AbstractDungeon.java:2715-2725), which it overrides, and nothing between
/// those and this point reads HP: the rest of the constructor (the monster, boss, event and
/// shrine lists, the card pools, the starter deck, the potions, the blights, the relic pools,
/// the special events, the level chances, the map, `changeBGM`'s `miscRng` draw) and NeowRoom's
/// `new NeowEvent(false)` and `onEnterRoom()` (J:neow/NeowRoom.java:8-12, NeowEvent.java:55-101)
/// read neither field. Neow's options read max HP when they are built (`NeowReward`'s
/// `hp_bonus`, J:neow/NeowReward.java:40, 53), in `blessing()` after the first input.
pub fn survival_start(g: &mut Game) {
    g.cfg.survival = true;
    g.player.c.max_hp = SURVIVAL_HP;
    g.player.c.hp = SURVIVAL_HP;
}

/// A live combat episode.
#[derive(Clone, Debug)]
pub struct Episode {
    pub game: Game,
    registry: OrphanRegistry,
    step: u64,
    last: StepResult,
    /// The current decision was settled by [`Episode::act_lean`]: `last.state` is not written
    /// yet ([`Episode::ensure_state`] writes it).
    state_pending: bool,
}

impl Episode {
    /// The `scenario` command with both traces recorded (when the `trace` feature is on).
    pub fn scenario(spec: &CombatSpec) -> Result<Episode, EpisodeError> {
        Self::scenario_with(spec, TraceOpts::ALL)
    }

    /// The `scenario` command: SetupOp, then settle to the first decision. `trace` is the
    /// protocol's `opts.trace` / `opts.rng_trace`.
    pub fn scenario_with(spec: &CombatSpec, trace: TraceOpts) -> Result<Episode, EpisodeError> {
        Self::scenario_in(spec, None, trace)
    }

    /// [`Episode::scenario_with`] under the request's `content` (protocol.md §4.3.1; `None`:
    /// exact): [`start_combat_in`].
    pub fn scenario_in(
        spec: &CombatSpec,
        content: Option<&ContentMask>,
        trace: TraceOpts,
    ) -> Result<Episode, EpisodeError> {
        let game = start_combat_in(spec, content, trace).map_err(EpisodeError::Spec)?;
        Self::start(game)
    }

    /// The `new_run` command (protocol.md §4.4; M3): a run at `seed` and `ascension` under
    /// `content`, played to `stop` (`ActEnd` for Act 1, `CombatEnd` for the first fight, `Never`
    /// for the whole run: M5), settled to its first decision (NEOW). The game is track A's
    /// [`Game::new_run`]. [`Episode::run_start`] with `survival` off.
    pub fn run(
        seed: i64,
        ascension: i32,
        content: Option<&ContentMask>,
        stop: Stop,
        trace: TraceOpts,
    ) -> Result<Episode, EpisodeError> {
        let run = RunStart::ironclad(seed, ascension);
        Self::run_start(&run, content, stop, trace)
    }

    /// The `new_run` command with all its run fields ([`RunStart`], protocol.md §4.4): as
    /// [`Episode::run`], and under `survival` (test-only, M5) the player's max HP and HP are
    /// [`SURVIVAL_HP`] from the end of the dungeon's constructor on, before the first pass
    /// ([`survival_start`]), and `auto_win` is legal at its COMBAT_TURN decisions. Under
    /// `final_act` the run's `Settings.isFinalActAvailable` is on
    /// ([`crate::dungeons::new_run_opts`]). The run is embarked as [`RunStart::class`]
    /// ([`crate::dungeons::new_run_as`]).
    pub fn run_start(
        run: &RunStart,
        content: Option<&ContentMask>,
        stop: Stop,
        trace: TraceOpts,
    ) -> Result<Episode, EpisodeError> {
        let (seed, ascension) = (run.seed, run.ascension);
        // A trial-name seed is refused as the oracle's `refused_seed` (protocol.md §9.2).
        if let Some(name) = crate::helpers::seed_helper::trial_name(seed) {
            return Err(EpisodeError::Spec(SpecError::RefusedSeed(format!(
                "seed {seed} spells the trial name {name}"
            ))));
        }
        // The traces of a `new_run` start at the Embark glue (traces.md §1): the constructor's
        // draws are recorded (track A's `Game::new_run`; a mask that closes Act 1 leaves the
        // game with `error` set, which `settle` reports as the episode's end).
        let final_act = crate::game::FinalAct {
            available: run.final_act,
            ..crate::game::FinalAct::default()
        };
        let mut game =
            crate::dungeons::new_run_as(run.class, seed, ascension, content, trace, final_act);
        game.cfg.stop = stop;
        if run.survival {
            survival_start(&mut game);
        }
        Self::start(game)
    }

    /// A scenario row played as an act (M3 plan, notes/archive/m3.review.md item 1: the node rule):
    /// `spec` with `stop = act_end` and the map node `node` (`None` for a boss spec, which uses
    /// the map's boss node), under `content`. `spec.stop` and `spec.node` are overwritten.
    pub fn scenario_run(
        spec: &CombatSpec,
        node: Option<(i32, i32)>,
        content: Option<&ContentMask>,
        trace: TraceOpts,
    ) -> Result<Episode, EpisodeError> {
        let mut spec = spec.clone();
        spec.stop = Stop::ActEnd;
        spec.node = node;
        Self::scenario_in(&spec, content, trace)
    }

    /// An episode at the state `state` of the run `run` is a game of
    /// ([`crate::canonical::load::load`]: its scope, and what a loaded game does not carry
    /// over), `extra` the values the state leaves out (`load::extras`). The episode stands at
    /// the state's decision with step 0; its step result's hash is the hash of `state` when the
    /// load is exact, which the caller checks.
    pub fn adopt(
        run: &Game,
        state: &Value,
        extra: &Value,
    ) -> Result<Episode, crate::canonical::load::LoadError> {
        Self::adopted(crate::canonical::load::load(run, state, extra)?)
    }

    /// [`Episode::adopt`] with the hints of a replica ([`crate::canonical::load::load_with`]; null
    /// for none). With the episode, what could not be carried or rebuilt
    /// (`Loaded::approximate`).
    pub fn adopt_with(
        run: &Game,
        state: &Value,
        extra: &Value,
        hints: &Value,
    ) -> Result<(Episode, Vec<&'static str>), crate::canonical::load::LoadError> {
        let loaded = crate::canonical::load::load_with(run, state, extra, hints)?;
        let approximate = loaded.approximate.clone();
        Ok((Self::adopted(loaded)?, approximate))
    }

    fn adopted(
        loaded: crate::canonical::load::Loaded,
    ) -> Result<Episode, crate::canonical::load::LoadError> {
        let registry = OrphanRegistry::seeded(&loaded.game, &loaded.orphans);
        let mut e = Episode {
            game: loaded.game,
            registry,
            state_pending: false,
            step: 0,
            last: StepResult {
                step: 0,
                kind: DecisionKind::Terminal,
                outcome: None,
                legal: Vec::new(),
                hash: OnceLock::new(),
                state: Value::Null,
                trace: Vec::new(),
                rng: Vec::new(),
            },
        };
        let passes = e.game.passes;
        e.settle().map_err(|err| {
            crate::canonical::load::LoadError::unsupported(format!(
                "the loaded game does not settle: {err}"
            ))
        })?;
        // A state the reader takes stands at a decision: the loaded game must be at one as it
        // is (a pass would mean something was pending: a death, a relic's fly-in, a turn's end),
        // and of the two kinds in scope.
        if e.game.passes != passes
            || !matches!(e.last.kind, DecisionKind::Map | DecisionKind::CombatTurn)
        {
            return Err(crate::canonical::load::LoadError::unsupported(format!(
                "the state is not at a decision the reader takes (the loaded game went on {} \
                 passes to {})",
                e.game.passes - passes,
                e.last.kind.protocol_name()
            )));
        }
        Ok(e)
    }

    /// Settles a game fresh out of [`crate::spec::start_combat`] (e.g. after adjusting its `cfg`) to its
    /// first decision.
    pub fn start(game: Game) -> Result<Episode, EpisodeError> {
        let mut e = Episode {
            game,
            registry: OrphanRegistry::new(),
            state_pending: false,
            step: 0,
            last: StepResult {
                step: 0,
                kind: DecisionKind::Terminal,
                outcome: None,
                legal: Vec::new(),
                hash: OnceLock::new(),
                state: Value::Null,
                trace: Vec::new(),
                rng: Vec::new(),
            },
        };
        e.settle()?;
        Ok(e)
    }

    fn settle(&mut self) -> Result<(), EpisodeError> {
        self.settle_with(true)
    }

    /// Settles to the next decision; without `with_state`, the dump point updates the orphan
    /// registry ([`OrphanRegistry::observe`]) and the state is left unwritten.
    fn settle_with(&mut self, with_state: bool) -> Result<(), EpisodeError> {
        let d = settle::run_until_decision(&mut self.game);
        let (kind, outcome) = match d {
            Decision::Terminal(o) => (DecisionKind::Terminal, Some(o)),
            Decision::Error(e) => return Err(EpisodeError::Engine(e)),
            d => (d.kind().expect("a non-terminal decision has a kind"), None),
        };
        let legal = if kind == DecisionKind::Terminal {
            Vec::new()
        } else {
            input::legal_strings(&self.game)
        };
        let state = if with_state {
            dump(&self.game, &mut self.registry)
        } else {
            self.registry.observe(&self.game);
            Value::Null
        };
        self.state_pending = !with_state;
        self.last = StepResult {
            step: self.step,
            kind,
            outcome,
            legal,
            hash: OnceLock::new(),
            state,
            trace: self.game.trace.take_dequeue(),
            rng: self.game.trace.take_rng(),
        };
        Ok(())
    }

    /// Re-dumps the current decision's state (and its hash) from the game, after the caller
    /// changed the game in place (the bridge's RNG resync); the decision itself is unchanged.
    pub fn redump(&mut self) {
        self.last.state = dump(&self.game, &mut self.registry);
        self.last.hash = OnceLock::new();
        self.state_pending = false;
    }

    /// Writes the current decision's state after [`Self::act_lean`] (a no-op otherwise): the
    /// state [`Self::act`] would have written, byte for byte, since the registry was updated at
    /// the dump point as a dump updates it.
    pub fn ensure_state(&mut self) {
        if self.state_pending {
            self.redump();
        }
    }

    /// Whether the current state is unwritten ([`Self::act_lean`]): `last().state` is then
    /// `null` and `last().hash()` is not the state's until [`Self::ensure_state`].
    pub fn state_pending(&self) -> bool {
        self.state_pending
    }

    /// The card ordinals of the current decision: the numbering its state has (or would have),
    /// for readers of `game` that name cards as the state does.
    pub fn ordinals(&self) -> Ordinals {
        Ordinals::of(&self.game, &self.registry)
    }

    /// Re-reads the current decision after the caller changed the game in place in a way that can
    /// move its legal inputs (the golden test's bridge: a card's cost, `EngineEpisode.
    /// set_card_cost`): the legal list (none at TERMINAL), then the state and its hash
    /// ([`Self::redump`]). The decision kind is unchanged.
    pub fn refresh(&mut self) {
        if self.last.kind != DecisionKind::Terminal {
            self.last.legal = input::legal_strings(&self.game);
        }
        self.redump();
    }

    /// The current step result (the `scenario` response, or the latest `act`'s).
    pub fn last(&self) -> &StepResult {
        &self.last
    }

    /// Whether the episode has reached TERMINAL.
    pub fn is_over(&self) -> bool {
        self.last.kind == DecisionKind::Terminal
    }

    /// The `act` command: one input from the current legal list, byte for byte, then settle.
    pub fn act(&mut self, input: &str) -> Result<&StepResult, EpisodeError> {
        self.act_with(input, true)
    }

    /// [`Self::act`] without writing the new decision's state, for a reader of `game` itself
    /// (with [`Self::ordinals`]): the decision, its legal inputs and the traces are as `act`'s;
    /// [`Self::ensure_state`] writes the state when it is wanted after all.
    pub fn act_lean(&mut self, input: &str) -> Result<&StepResult, EpisodeError> {
        self.act_with(input, false)
    }

    fn act_with(&mut self, input: &str, with_state: bool) -> Result<&StepResult, EpisodeError> {
        if self.is_over() {
            return Err(EpisodeError::NoEpisode);
        }
        if !self.last.legal.iter().any(|s| s == input) {
            return Err(EpisodeError::IllegalInput(input.to_string()));
        }
        let parsed: Input = input
            .parse()
            .map_err(|_| EpisodeError::IllegalInput(input.to_string()))?;
        input::apply_input(&mut self.game, parsed)
            .map_err(|_| EpisodeError::IllegalInput(input.to_string()))?;
        self.step += 1;
        self.settle_with(with_state)?;
        Ok(&self.last)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `new_run`'s traces start at the Embark glue (traces.md §1): the constructor's draws
    /// (`generateSeeds`, the map, the lists, the pools) are in the first step's RNG records, as
    /// the oracle records them from `Runs.embark` on. The game is built as `Episode::run` builds
    /// it (`dungeons::new_run_traced`); the episode itself stops at the Neow room until track D
    /// lands, so the records are read off the game.
    #[test]
    #[cfg_attr(not(feature = "trace"), ignore)]
    fn a_new_runs_first_step_records_the_constructors_draws() {
        let mut g = crate::dungeons::new_run_traced(7, 0, None, TraceOpts::ALL);
        assert_eq!(g.error, None);
        let rng = g.trace.take_rng();
        assert!(!rng.is_empty(), "no RNG records at step 0");
        let streams: Vec<&str> = rng
            .iter()
            .filter_map(|r| r.get("stream").and_then(Value::as_str))
            .collect();
        for s in ["mapRng", "monsterRng", "relicRng"] {
            assert!(streams.contains(&s), "{s} missing from {streams:?}");
        }
        // `stop = none` (M5) starts like any run, at Neow.
        let e = Episode::run(7, 0, None, Stop::Never, TraceOpts::ALL).unwrap();
        assert_eq!(e.game.cfg.stop, Stop::Never);
    }

    /// The step hash is the FNV-1a-64 of the current state's canonical bytes whenever it is read,
    /// though it is computed only when asked for: after `act`, and after a `redump` that moved the
    /// state, unread or read before.
    #[test]
    fn the_hash_is_the_current_states_whenever_it_is_read() {
        let canon = |e: &Episode| fnv1a64(e.last().state.to_canonical().as_bytes());
        let mut e = Episode::run(7, 0, None, Stop::Never, TraceOpts::NONE).unwrap();
        assert_eq!(e.last().hash(), canon(&e));
        for _ in 0..3 {
            let input = e.last().legal[0].clone();
            e.act(&input).unwrap();
        }
        assert_eq!(e.last().hash(), canon(&e));
        let before = e.last().hash();
        *e.game.rng.get_mut(crate::rng::Stream::CardRng) =
            crate::rng::StsRandom::from_state(1, 2, 3);
        e.redump();
        assert_ne!(e.last().hash(), before);
        assert_eq!(e.last().hash(), canon(&e));
        let copy = e.clone();
        assert_eq!(copy.last(), e.last());
        assert_eq!(copy.last().hash(), e.last().hash());
    }

    /// A final-act run (protocol.md §4.4 `final_act`): `isFinalActAvailable` is on from the
    /// `CHAR_SELECT` point, and the state carries `run.final_act` (canonical_state.md §6); with
    /// the flag off the run and its state are the plain run's, byte for byte.
    #[test]
    fn a_final_act_run_dumps_its_keys_and_an_off_run_does_not() {
        let plain = Episode::run(7, 0, None, Stop::Never, TraceOpts::NONE).unwrap();
        let off = RunStart {
            seed: 7,
            ascension: 0,
            survival: false,
            final_act: false,
            class: crate::generated::enums::PlayerClass::Ironclad,
        };
        let off = Episode::run_start(&off, None, Stop::Never, TraceOpts::NONE).unwrap();
        assert_eq!(plain.last.hash(), off.last.hash());
        assert!(
            plain
                .last
                .state
                .get("run")
                .unwrap()
                .get("final_act")
                .is_none()
        );
        assert!(!plain.game.final_act.available);
        let run = RunStart {
            seed: 7,
            ascension: 0,
            survival: false,
            final_act: true,
            class: crate::generated::enums::PlayerClass::Ironclad,
        };
        let on = Episode::run_start(&run, None, Stop::Never, TraceOpts::NONE).unwrap();
        assert!(on.game.final_act.available && !on.game.final_act.door_opens());
        let fa = on.last.state.get("run").unwrap().get("final_act").unwrap();
        for k in ["has_emerald_key", "has_ruby_key", "has_sapphire_key"] {
            assert_eq!(fa.get(k), Some(&Value::Bool(false)), "{k}");
        }
        assert!(fa.get("emerald_nodes").is_some());
    }

    /// A survival run (protocol.md §4.4 `survival`; M5, test-only): at its first decision (NEOW)
    /// the player has SURVIVAL_HP max HP and HP, in place of A14's 75 and A6's 90% start
    /// (J:dungeons/AbstractDungeon.java:2715-2725, which still ran: A10's Ascender's Bane is in
    /// the deck); everything else is the plain run's, and `auto_win` is legal only in combat.
    #[test]
    fn a_survival_run_starts_at_survival_hp() {
        let plain = Episode::run(7, 20, None, Stop::ActEnd, TraceOpts::NONE).unwrap();
        let run = RunStart {
            seed: 7,
            ascension: 20,
            survival: true,
            final_act: false,
            class: crate::generated::enums::PlayerClass::Ironclad,
        };
        let surv = Episode::run_start(&run, None, Stop::ActEnd, TraceOpts::NONE).unwrap();
        let (p, s) = (&plain.game.player, &surv.game.player);
        assert_eq!((p.c.max_hp, p.c.hp), (75, 68));
        assert_eq!((s.c.max_hp, s.c.hp), (SURVIVAL_HP, SURVIVAL_HP));
        assert!(surv.game.cfg.survival && !plain.game.cfg.survival);
        let bane = |g: &Game| {
            g.player
                .master_deck
                .iter()
                .any(|c| c.id == crate::generated::ids::CardId::AscendersBane)
        };
        assert!(bane(&plain.game) && bane(&surv.game));
        assert_eq!(surv.last().kind, DecisionKind::Neow);
        assert_eq!(surv.last().legal, plain.last().legal);
        assert!(!surv.last().legal.iter().any(|i| i == "auto_win"));
        // Only the HP fields differ in the state.
        let (mut a, b) = (plain.last().state.clone(), surv.last().state.clone());
        let player = |v: &mut Value| -> Option<()> {
            let Value::Obj(m) = v else { return None };
            let Some(Value::Obj(p)) = m.get_mut("player") else {
                return None;
            };
            p.insert("hp".into(), Value::Int(SURVIVAL_HP as i64));
            p.insert("max_hp".into(), Value::Int(SURVIVAL_HP as i64));
            Some(())
        };
        player(&mut a).expect("a player block with hp and max_hp");
        assert_eq!(a, b);
    }
}
