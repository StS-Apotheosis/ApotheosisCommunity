//! The contract between the env layer and a game it drives.
//!
//! [`EnvGame`] is what `VecEnvCore` needs from a game: reset from a seed, a legality mask in the
//! flat layout, apply-and-settle, a public-only encoder, and a few stats. The real game,
//! [`crate::sts::StsGame`] (`sts-engine` behind [`crate::sts::PublicView`]), is the default; the
//! placeholder [`crate::toy::ToyGame`] stays as a test fixture of the env machinery.
//!
//! Division of labour (DESIGN §7.3, §7.7, §8):
//! - the **game** owns the rules: legality (UI rules), running to the next decision, the
//!   `events` deltas it knows about, the public encoding, `hand_dmg`;
//! - the **env** owns everything generic: action validation, illegal-action handling, the
//!   single-legal auto-apply and AutoConfig chain, decision/turn caps, the no-forward-progress
//!   rule (on the game's progress signature), seeding, same-step autoreset, `ep_stats`, the final
//!   pool, panic isolation, and the `auto_steps`, `illegal`, `final_overflow` and `stalled` event
//!   columns.

use crate::buffers::ObsRow;
use crate::layout::Action;
use crate::schema::{DecisionKind, Outcome, STATIC_TABLES, TableSpec};

/// Where an episode stands after an `apply`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ongoing,
    /// A true end (`terminated = 1`): victory, death, combat end in combat curricula, StopAt.
    Terminated(Outcome),
    /// A cut (`truncated = 1`): the episode could have continued; Python bootstraps V from the
    /// final observation.
    Truncated(Outcome),
}

impl Status {
    pub fn is_done(self) -> bool {
        !matches!(self, Status::Ongoing)
    }
}

/// The new-best progress rule's bests so far in the current combat
/// ([`crate::config::EnvConfig::stall_best`], [`EnvGame::progress_best`]): the lowest summed HP of
/// the non-gone monsters, the lowest player HP, the highest max HP, block (as the progress
/// signature caps it, 300) and Strength (as the env's rule caps it, 50). The slot keeps it (the
/// search pool copies it with the rule's count).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProgressBest {
    pub monster_hp: i64,
    pub hp: i32,
    pub max_hp: i32,
    pub block: i32,
    pub strength: i32,
}

/// Per-episode numbers the env copies into `ep_stats` at a done step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GameStats {
    pub floor: i32,
    pub act: i32,
    pub turns: i32,
    /// Logical passes of the engine (DESIGN §4.3) this episode; a diagnostic, never a reward.
    pub passes: i32,
    pub deck_size: i32,
    pub relics: i32,
    pub hp: i32,
    /// The max HP at the end (`ep_stats.max_hp`, schema 1.4).
    pub max_hp: i32,
    pub content_mask_id: i32,
    /// How the episode was drawn (`ep_stats` 16–19; 0 where a game has no such notion): the
    /// encounter id column value (`ids.lock` index + 1), the starting HP and max HP, and the
    /// sampler code (`schema::E_SAMPLER`).
    pub encounter_id: i32,
    pub start_hp: i32,
    pub start_max_hp: i32,
    pub sampler_id: i32,
    /// The episode's ascension level (`ep_stats.ascension`, schema 1.5; 0 for the toy fixture).
    pub ascension: i32,
    /// The scenario file row the episode plays plus one (`ep_stats.scenario`, schema 1.6); 0 for
    /// the other samplers and the toy fixture.
    pub scenario: i32,
    /// The Act-2 exam (schema 1.12; `sts::exam`): its encounter's id column value (`ids.lock`
    /// index + 1) once the episode entered it, else 0; the HP and max HP the run carried into it
    /// (after the heal), else 0.
    pub exam_encounter_id: i32,
    pub exam_hp: i32,
    pub exam_max_hp: i32,
    /// Where the episode started (schema 1.13): its act and floor (the real game: the spec's,
    /// after the act episodes' node rule; act 1 and floor 0 for a run from Neow; 0 for the toy
    /// fixture).
    pub start_act: i32,
    pub start_floor: i32,
    /// The encounter of the episode's last combat (schema 1.13; the real game: Java's
    /// `lastCombatMetricKey`, its id column value, `ids.lock` index + 1), 0 before any.
    pub last_encounter_id: i32,
    /// The run ended VICTORY in Act 4's TrueVictoryRoom (schema 1.16; the real game under the
    /// final act: the Corrupt Heart killed), as 1; 0 otherwise (a VICTORY in Act 3's VictoryRoom
    /// included) and for the toy fixture.
    pub heart_killed: i32,
    /// At a FORFEIT end (schema 1.25, the real game's `sts.key_forfeit`), the keys the forfeit's
    /// step made unobtainable as bits (1 ruby, 2 emerald, 4 sapphire); 0 at every other end and
    /// for the toy fixture.
    pub forfeit_keys: i32,
}

/// Owned static per-id tables (`env.static_tables()`), all `i16`, shaped as in
/// [`STATIC_TABLES`].
#[derive(Clone, Debug)]
pub struct StaticTables {
    pub tables: Vec<(&'static TableSpec, Vec<i16>)>,
}

impl StaticTables {
    /// All tables, zero-filled.
    pub fn zeroed() -> Self {
        Self {
            tables: STATIC_TABLES
                .iter()
                .map(|t| (*t, vec![0i16; t.elems()]))
                .collect(),
        }
    }

    /// Table `name` as a flat slice (C order).
    pub fn get_mut(&mut self, name: &str) -> &mut [i16] {
        let (_, v) = self
            .tables
            .iter_mut()
            .find(|(t, _)| t.name == name)
            .unwrap_or_else(|| panic!("no static table {name}"));
        v
    }

    /// Sets `table[row][col]` of a 2-D table.
    pub fn set(&mut self, name: &str, row: usize, col: usize, v: i16) {
        let spec = STATIC_TABLES.iter().find(|t| t.name == name).unwrap();
        let width = *spec.shape.last().unwrap();
        assert!(col < width && row * width < spec.elems());
        self.get_mut(name)[row * width + col] = v;
    }
}

/// A game the env can drive. One instance per env slot; instances share nothing.
///
/// Every method must be deterministic given the seed and the action sequence, and must not
/// allocate in steady state (reuse `Vec` capacity). Hidden information (draw order, RNG
/// state, the seed, unrevealed rewards) must never reach [`EnvGame::encode`].
pub trait EnvGame: Send + Sized + 'static {
    type Config: Clone + Send + Sync + std::fmt::Debug;

    /// Short name, reported in `schema()["game"]` and crash repros.
    const NAME: &'static str;

    /// A game in no particular state; [`EnvGame::reset`] is always called before use.
    fn new(cfg: &Self::Config) -> Self;

    /// The configuration the search pool's slots are built from ([`crate::search`]): the env's
    /// own by default. A game may switch off work that only the env's own decisions need: the
    /// real game's free-kill export (`StsConfig::free_kill`), which the trainer reads at the
    /// search's roots alone, from the env's own observations.
    fn pool_config(cfg: &Self::Config) -> Self::Config {
        cfg.clone()
    }

    /// Called once on a search-pool slot's game when the pool builds the slot (from
    /// [`EnvGame::pool_config`]). Default: nothing. The real game keeps its `paths` records per
    /// worker thread there (schema 1.19).
    fn mark_pool_slot(&mut self) {}

    /// The search's free-kill probe at the current decision (track FK-3b; the real game's
    /// `StsGame::free_kill_probe`): `out` (four ints) gets the free-kill set as packed PLAY words
    /// and the probe's flags, `policy` the action the line's policy chose, `audit` the full
    /// detector whatever the prefilter says. It must not change the game. Default: zeros (no
    /// notion of it).
    fn free_kill_probe(&mut self, policy: i32, audit: bool, out: &mut [i32]) {
        let _ = (policy, audit);
        out.fill(0);
    }

    /// Starts a new episode from `seed`, settled at its first decision. The env then runs its
    /// auto chain (single-legal auto-apply, AutoConfig); an episode that ends in that chain
    /// before any agent decision is counted as empty and skipped.
    fn reset(&mut self, seed: u64);

    /// Whether this game plays `seed` at all. The env skips (and consumes) seeds a game refuses,
    /// from the training stream and from seed queues alike: Slay the Spire replaces a seed that
    /// spells a trial name, so those are excluded everywhere (DESIGN §8 "Seeding").
    fn seed_allowed(seed: u64) -> bool {
        let _ = seed;
        true
    }

    /// The current decision kind; `Terminal` once the episode is over.
    fn decision_kind(&self) -> DecisionKind;

    /// Writes the legality mask (`ACTION_COUNT` bytes, 1 = legal) for the current decision.
    /// All zero when the episode is over; at least one legal action otherwise. `&mut` only for
    /// the game's own scratch buffers: it must not change the game state.
    fn legal_mask(&mut self, mask: &mut [u8]);

    /// Applies a legal action and runs to the next decision point, adding its deltas to
    /// `events` (the `[EVENTS]` row, columns from `schema::ev`).
    fn apply(&mut self, action: Action, events: &mut [i32]) -> Status;

    /// Writes the public observation into every table of `obs` except `mask` and `hand_dmg`,
    /// which the env writes. Rows past the live ones must be zeroed. The env overwrites
    /// `scalars[decision_kind]` and `scalars[schema_version]` afterwards. `&mut` only for the
    /// game's own scratch buffers (grouping sorts): it must not change the game state.
    fn encode(&mut self, obs: &mut ObsRow<'_>);

    /// `hand_dmg` (§7.5), called only at COMBAT_TURN when enabled. Takes `&mut self` because
    /// the real `calculateCardDamage` mutates and restores card fields.
    fn hand_dmg(&mut self, out: &mut [i16]) {
        out.fill(-1);
    }

    /// The preview's counters ([`crate::preview::tally`]: `TALLY_COLS` ints, cumulative over
    /// the episode; the search pool exports them per slot, `VecEnvCore::pool_tally`, and the
    /// preview's diff reads a step as the difference between a child's and its root's). Public
    /// counts of what happened whose specifics are hidden or random (draws, shuffles, random
    /// cards, random hits, autoplays, random costs, deaths prevented, hits per creature by
    /// type). Default: zeros (a game with no such notion). It must not change the game.
    fn preview_tally(&self, out: &mut [i32]) {
        out.fill(0);
    }

    /// The world-dependence signature of the game for a search over determinized copies
    /// ([`crate::search`], `VecEnvCore::pool_world_sig`; the real game's
    /// `sts_engine::world::world_sig`): two words that are equal for a determinized root and a line
    /// played from it exactly when the line read nothing a determinization resamples (no draw on
    /// a stream, no stream re-created from the seed, no read of a hidden structure), so that the
    /// same line from every other determinization of the root is the same byte for byte. Into
    /// `out`: 2 words, or with `detail` the game's components ([`EnvGame::world_detail_names`]
    /// words: which stream, which structure, which kind of read). Hidden state goes into it:
    /// **never an observation**, the search alone reads it. It must not change the game. `false`
    /// (nothing written) for a game with no such notion, whose lines a search must then treat as
    /// depending on the world.
    fn world_sig(&self, detail: bool, out: &mut [u64]) -> bool {
        let _ = (detail, out);
        false
    }

    /// Whether the game is stopped: every step of it from here on is an engine error (the real
    /// game's `sts_engine::world::stopped`, `Game::error` set). A determinization can stop one
    /// world's game alone (a regeneration that fails), which the signature of that world's root
    /// does not show and no other world's line can speak for: a search that plays one world for
    /// all asks this of every determinized root slot (`VecEnvCore::pool_stopped`). `false` for a
    /// game with no such state.
    fn stopped(&self) -> bool {
        false
    }

    /// The names of [`EnvGame::world_sig`]'s detail words (empty: no such notion).
    fn world_detail_names() -> &'static [&'static str] {
        &[]
    }

    /// Player turns started in the **current combat** (1 at a combat's first decision; 0
    /// outside combat). The env ends the episode with `TURN_CAP` once it exceeds `turn_cap` (a
    /// truncation, or a loss scored as a death under `caps_lose`), or in a revive fight
    /// ([`Self::revive_fight`]) `revive_turn_cap` (always a loss): combats have a turn cap
    /// (DESIGN §0 (d)), so a full run with many combats is never cut by it.
    fn combat_turn(&self) -> u32;

    /// The combat's progress signature, for the env's no-forward-progress rule
    /// ([`crate::config::EnvConfig::stall_turns`]): the values whose change counts as progress,
    /// written into `out` after clearing it (reuse its capacity: no allocation in steady state).
    /// The env reads it at the first decision of each player turn and ends the combat as
    /// `STALLED` once it has gone `stall_turns` turns unchanged. Public values only: the count of
    /// unchanged turns is in the observation. Returns false for a game with no such notion; the
    /// rule then never fires.
    fn progress_signature(&self, out: &mut Vec<i32>) -> bool {
        let _ = out;
        false
    }

    /// The new-best rule ([`crate::config::EnvConfig::stall_best`]): whether this turn's progress
    /// signature `cur` is progress over the previous turn's `prev` in the same combat, updating
    /// `best`, the bests so far. With `first` (`cur` is the combat's first reading) it sets `best`
    /// from `cur` and returns false. The default is the change-based rule (`cur != prev`).
    fn progress_best(
        &self,
        prev: &[i32],
        cur: &[i32],
        best: &mut ProgressBest,
        first: bool,
    ) -> bool {
        let _ = best;
        !first && prev != cur
    }

    /// The current combat is one of the fights whose monsters revive through 0 HP, which the
    /// new-best rule cannot baseline (the real game: Awakened One's rebirth, the 3 Darklings'
    /// Regrow): there [`Self::progress_best`] stays change-based and the env's
    /// [`crate::config::EnvConfig::revive_turn_cap`] applies.
    fn revive_fight(&self) -> bool {
        false
    }

    fn stats(&self) -> GameStats;

    /// Copies `src`'s episode into this game (the search pool's clone, DESIGN §14): afterwards
    /// the two play on identically. The configuration need not be copied (`self` was built from
    /// the same one) and scratch buffers may be left alone; reuse capacity where it matters. Logs
    /// that only an export or a crash repro reads may start empty (a pool slot writes neither).
    fn copy_episode_from(&mut self, src: &Self);

    /// Resamples the hidden state from `seed` (DESIGN §14's determinization): the draw order the
    /// player has not seen, the RNG streams; nothing public moves, so the mask and the
    /// observation stay. `Err` when the state cannot be determinized faithfully (a Runic Dome
    /// combat whose hidden rolls were not recorded) or the game has no notion of it.
    fn determinize(&mut self, seed: u64) -> Result<(), String> {
        let _ = seed;
        Err(format!("{} has no determinization", Self::NAME))
    }

    /// §7.3 exception: true while an item exists that only full potion slots make illegal, so
    /// DISCARD_POTION counts as a real option for the single-legal auto-apply test.
    fn discard_potion_counts(&self) -> bool {
        false
    }

    /// Whether the single-legal rule (§7.3: a decision with one counted legal action is applied
    /// by the env, `EnvConfig::single_legal_auto`) applies at the current decision. `true` by
    /// default, everywhere; a game's own convention may keep a decision for the agent (the real
    /// game's `sts.afterstate_nodes`: out of combat every screen is a decision, one legal action
    /// or many). Read under the `Agent` auto policy alone: `FirstLegal` and `Random` take their
    /// action regardless, and the game's forced actions ([`EnvGame::forced_action`]) come first.
    fn single_legal_auto(&self) -> bool {
        true
    }

    /// An action the env's conventions apply by themselves at the current decision (DESIGN §6
    /// "Environment conventions": a gold or stolen-gold reward is claimed, not chosen, and under
    /// `sts.auto_claim_potions` a potion reward a free slot can hold; a closed chest is opened, a
    /// non-boss one only without Cursed Key; under `sts.match_game_auto` Match and Keep's pick, the
    /// lowest face-down position; under `sts.secret_portal_decline` the Secret Portal's leave
    /// button), before the single-legal test;
    /// the env counts it in `events.auto_steps` like any auto-step. It must be legal. `None` where
    /// no convention applies (every decision of a game without them).
    fn forced_action(&mut self) -> Option<Action> {
        None
    }

    /// Fills the static per-id tables for this game's content.
    fn static_tables(cfg: &Self::Config) -> StaticTables {
        let _ = cfg;
        StaticTables::zeroed()
    }

    /// Game-specific fields for a crash repro (an object whose keys are merged into it), e.g.
    /// the episode's spec and content mode (M1 plan TE-3). Called only when a repro is written.
    fn repro_extra(&self) -> Option<serde_json::Value> {
        None
    }
}
