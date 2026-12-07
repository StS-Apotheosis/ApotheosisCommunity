//! Batch replay of recorded games (the trace format's observation path,
//! docs/research/2026-10-21-trace-format-design.md §3-§4): a game is its env config, its seed and
//! the flat action the agent took at each decision; the env is deterministic, so replaying the
//! actions gives back every decision's observation tables.
//!
//! [`replay_games`] drives an [`EnvSlot`] exactly as [`super::export::export_episode`] does
//! (`reset_into` with the env config forced to one start attempt, `is_legal`, `step_no_reset`;
//! the single-legal auto-applies and the `auto` policies run inside the step as in training),
//! over many games in parallel on a rayon pool of its own (games are the work items; the pool is
//! kept between calls and rebuilt only when the thread count changes), and copies each wanted
//! decision's tables into the caller's rows.
//!
//! **The config is followed as given,** observation-only flags included: `sts.free_kill` (the
//! free-kill words, `scalars` 53-59; measured at ~40% of a run decision's replay cost, 11.05
//! against 6.75 µs) and `hand_dmg` (the `hand_dmg` table). Neither changes the trajectory, so a
//! caller whose consumer never reads those columns may turn them off (the replayed rows then
//! differ from the recording's there and in the derived `hashes`); a loader for a network trained
//! with the free-kill words must keep them. `crash_dir` is forced off (no crash repros), with one start attempt and
//! illegal actions refused, as export.rs plays.
//!
//! **Indexing.** Game `g`'s actions are `actions[offsets[g]..offsets[g + 1]]` (a list column's
//! flat layout); decision `t` of game `g` is the state before its action `t` is applied, so a
//! decision index equals an action index. `want[offsets[g] + t]` selects decision `t`'s row
//! (`None`: every decision). The rows are ordered by game (the order of `seeds`), then by `t`;
//! [`ReplayGame::first_row`] is each game's first. v1 has no row for the state after a game's
//! last action (the end state, or the next decision of a partial record).
//!
//! **Worlds** ([`Worlds`]: a derived game, `sts_train.heart_perturb`'s and
//! `sts_train.decision_branches`' worlds): a base game's state at its decision `base_t`, edited,
//! settled and determinized, then played on. Per game, all optional (a game with none of them is
//! a natural game, replayed as above):
//!
//! 1. after the reset, the **prefix** (the base's first `base_t` actions; the world's `seed` is the
//!    base's) is played as the main loop plays (`is_legal`, `step_no_reset`), writing **no rows**
//!    (they are the base's decisions); [`ReplayStatus::PrefixFailed`] at an illegal action, a
//!    panic, an action after the episode's end, or a prefix whose last action ended it (`t` the
//!    prefix's length: a world starts at a decision);
//! 2. the **edits**, a JSON list of ops applied in order ([`Op`]'s variants list them with their
//!    keys; other keys of an op are ignored): the [`super::edit`] functions, each followed by
//!    `refresh_decision` (the mask and the observation re-read, as `EnvEpisode`'s edits re-read
//!    them), and `settle` (`settle_decision`: the env's auto chain at the edited decision, as
//!    `EnvEpisode.settle` runs it). A settle that ends the episode leaves the world no decision:
//!    its end (outcome, done flags) is the game's, so a world with actions is then
//!    [`ReplayStatus::EndedEarly`] at `t` 0 and a world with none is [`ReplayStatus::Ok`]; any op
//!    after that end, and a determinization, fail (as `EnvEpisode` refuses an ended episode);
//! 3. the **determinization** (`EnvSlot::determinize(det_seed)`, after the edits, as
//!    heart_perturb's worlds are made; nothing public moves, so the observation is not re-read);
//! 4. the world's own actions, with `want` and the rows as for a natural game.
//!
//! Malformed JSON, an unknown op, a missing or ill-typed key, an unknown id, an edit's refusal
//! ([`super::edit::EditError`]), an op after the end, a panic in an op, and the determinizer's
//! refusal (a Runic Dome combat whose hidden rolls were not
//! recorded) or panic fail the game with [`ReplayStatus::EditFailed`], `t`
//! the op's index (0 for text that is not a JSON list; the determinization counts as op
//! `ops.len()`). `set_next_monsters` edits the hidden monster list, which a determinization
//! regenerates: it holds in a world without `det_seed` only.
//!
//! **The configs.** The whole world runs under the replay's configs, while the producers edit
//! and settle on an `EnvEpisode.copy()`, which runs the search pool's game config
//! (`EnvGame::pool_config`: the free-kill detector off) until the world is loaded into a `VecEnv`
//! slot. The difference reaches a row only where a copy re-encodes a COMBAT_TURN decision (an
//! edit's re-read or a settle there: `scalars` 53-59 are zero but at a COMBAT_TURN): the world's
//! first row, from the copy, then holds zeros where the replay writes the words.
//!
//! **Statuses** ([`ReplayStatus`], with [`ReplayGame::t`]): every game gets one, and a failing
//! game never stops the others. The rows of the decisions a game reached are written, decision
//! `t`'s included when its action was refused (illegal) or panicked; the rows after are zeros. An
//! engine panic ends the game as the env's `ENGINE_ERROR` row does: outcome `ENGINE_ERROR`,
//! truncated. A world that fails before its first decision (`NoStart`, `PrefixFailed`,
//! `EditFailed`) writes no row and reports no end (outcome 0, no done flag).
//!
//! **Episodes** ([`replay_episodes`]): the same replay of natural games to a stop per game, with
//! no rows written, keeping each game's slot and ring where it stopped: the live states that
//! `sts_env.replay_episodes` returns as `EnvEpisode`s for `VecEnv.load_episode` (a batch of
//! roots rebuilt off the GIL, in parallel, instead of a Python loop of `EnvEpisode.step`).
//!
//! **Follow-up (measured, not built):** encoding straight into the output row (the step encodes
//! into a one-row ring and the wanted rows are copied out; a step that skips the encode of
//! unwanted decisions would help a sparse `want`).

use super::edit::{self, EditError};
use super::{StsConfig, StsGame};
use crate::buffers::{ObsBlock, RingStore, StepRow};
use crate::config::EnvConfig;
use crate::game::EnvGame;
use crate::schema::Outcome;
use crate::slot::EnvSlot;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use serde_json::Value;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};
use sts_engine::generated::enums::PlayerClass;
use sts_engine::generated::ids::{CardId, EncounterId, PotionId};

/// How a game's replay ended (`status` in Python; [`ReplayGame::t`] says where).
#[repr(i8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayStatus {
    /// Every action applied, and the episode ended at the last one (`t` = n).
    Ok = 0,
    /// Action `t` is not legal at its decision.
    Illegal = 1,
    /// The engine panicked applying action `t` (or the replay itself failed there).
    EngineError = 2,
    /// The episode ended before the actions did: `t` is the first action past its end (the
    /// number of decisions it had).
    EndedEarly = 3,
    /// The seed spells a trial name ([`StsGame::seed_allowed`]) or the start broke (an episode
    /// that ends or panics before its first agent decision); `t` = 0, no rows written.
    NoStart = 4,
    /// The actions ended before the episode did: still running after the last action (a partial
    /// record; `t` = n).
    Unfinished = 5,
    /// A world's prefix could not be played (module docs "Worlds"): `t` is the prefix action that
    /// was illegal, panicked or came after the episode's end (the prefix's length when its last
    /// action ended it); no rows written.
    PrefixFailed = 6,
    /// A world's edits or determinization failed (module docs "Worlds"): `t` is the failing op's
    /// index (0 for text that is not a JSON list; the determinization is op `ops.len()`); no rows
    /// written.
    EditFailed = 7,
}

/// The world inputs of a batch (module docs "Worlds"), each per game and optional: `None` for the
/// whole batch, or an empty entry for a game, means none. [`Worlds::default`] replays natural
/// games.
#[derive(Clone, Copy, Debug, Default)]
pub struct Worlds<'a> {
    /// The base's actions before each world, flat, with their `G + 1` offsets (`actions`'
    /// layout): game `g`'s are `prefix.0[prefix.1[g]..prefix.1[g + 1]]`.
    pub prefix: Option<(&'a [i32], &'a [i64])>,
    /// Each game's edits, a JSON list of ops (`None` or an empty string: no edits).
    pub edits: Option<&'a [Option<&'a str>]>,
    /// Each game's determinization seed (`None`: the true hidden state).
    pub det_seeds: Option<&'a [Option<u64>]>,
}

/// One game's world inputs ([`Worlds`], sliced).
#[derive(Clone, Copy, Debug, Default)]
struct World<'a> {
    prefix: &'a [i32],
    edits: Option<&'a str>,
    det_seed: Option<u64>,
}

/// One op of a world's `edits` (module docs "Worlds"), with its JSON keys. The ids are Java ids
/// (`CardId`, `PotionId`, `EncounterId::from_java_id`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    /// `{"op": "set_hp", "hp": N}`: [`edit::set_hp`].
    SetHp(i32),
    /// `{"op": "set_max_hp", "max_hp": N}`: [`edit::set_max_hp`].
    SetMaxHp(i32),
    /// `{"op": "remove_potion", "slot": i}`: [`edit::remove_potion`] (an empty slot is no error).
    RemovePotion(usize),
    /// `{"op": "obtain_potion", "id": "<Java potion id>"}`: [`edit::obtain_potion`] (a full belt
    /// is no error).
    ObtainPotion(PotionId),
    /// `{"op": "add_card", "id": "<Java card id>", "upgrades": k}` (`upgrades` optional, 0):
    /// [`edit::add_card`] (Omamori's negation is no error).
    AddCard(CardId, i32),
    /// `{"op": "remove_card", "index": i}`: [`edit::remove_card`].
    RemoveCard(usize),
    /// `{"op": "upgrade_card", "index": i}`: [`edit::upgrade_card`].
    UpgradeCard(usize),
    /// `{"op": "downgrade_card", "index": i}`: [`edit::downgrade_card`].
    DowngradeCard(usize),
    /// `{"op": "clear_potions"}`: [`edit::clear_potions`].
    ClearPotions,
    /// `{"op": "set_next_monsters", "names": ["<encounter key>", ...]}`:
    /// [`edit::set_next_monsters`].
    SetNextMonsters(Vec<EncounterId>),
    /// `{"op": "settle"}`: the env's auto chain (`EnvSlot::settle_decision`).
    Settle,
}

/// Parses a world's `edits` (module docs "Worlds"): `Err((index, why))` names the first op that
/// does not parse (index 0 for text that is not a JSON list). The Ironclad's ([`parse_ops_as`]).
pub fn parse_ops(json: &str) -> Result<Vec<Op>, (usize, String)> {
    parse_ops_as(json, PlayerClass::Ironclad)
}

/// [`parse_ops`] for a game of `class` (the world's base game's `Player::class`): an
/// `obtain_potion` op outside the class's potion pool is refused (`super::class_potion`).
pub fn parse_ops_as(json: &str, class: PlayerClass) -> Result<Vec<Op>, (usize, String)> {
    let v: Value =
        serde_json::from_str(json).map_err(|e| (0, format!("the edits are not JSON: {e}")))?;
    let list = v
        .as_array()
        .ok_or_else(|| (0, "the edits must be a JSON list of ops".to_string()))?;
    list.iter()
        .enumerate()
        .map(|(i, op)| parse_op(op, class).map_err(|e| (i, e)))
        .collect()
}

fn parse_op(v: &Value, class: PlayerClass) -> Result<Op, String> {
    let o = v.as_object().ok_or("an op must be a JSON object")?;
    let name = o
        .get("op")
        .and_then(Value::as_str)
        .ok_or("an op needs a string \"op\"")?;
    let int = |k: &str| -> Result<i64, String> {
        o.get(k)
            .and_then(Value::as_i64)
            .ok_or_else(|| format!("{name} needs an integer {k:?}"))
    };
    let int32 = |k: &str| -> Result<i32, String> {
        let x = int(k)?;
        i32::try_from(x).map_err(|_| format!("{name}: {k} {x} is out of range"))
    };
    let index = |k: &str| -> Result<usize, String> {
        let x = int(k)?;
        usize::try_from(x).map_err(|_| format!("{name}: {k} {x} is negative"))
    };
    let id = |k: &str| -> Result<&str, String> {
        o.get(k)
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{name} needs a string {k:?}"))
    };
    Ok(match name {
        "set_hp" => Op::SetHp(int32("hp")?),
        "set_max_hp" => Op::SetMaxHp(int32("max_hp")?),
        "remove_potion" => Op::RemovePotion(index("slot")?),
        "obtain_potion" => {
            let s = id("id")?;
            let p = PotionId::from_java_id(s)
                .ok_or_else(|| format!("no potion with the Java id {s:?}"))?;
            // The config's door, in its order (as the Python `obtain_potion`): an unported
            // potion (a stub of the class's own pool), then another character's (the port's
            // steps S2 and S9: the game's class).
            if !sts_engine::potions::is_implemented(p) {
                return Err(format!("potion {s:?} is not ported"));
            }
            if !super::class_potion(class, p) {
                return Err(format!(
                    "potion {s:?} is not in the {}'s pool",
                    super::character_title(class)
                ));
            }
            Op::ObtainPotion(p)
        }
        "add_card" => {
            let s = id("id")?;
            let c =
                CardId::from_java_id(s).ok_or_else(|| format!("no card with the Java id {s:?}"))?;
            let upgrades = if o.contains_key("upgrades") {
                int32("upgrades")?
            } else {
                0
            };
            Op::AddCard(c, upgrades)
        }
        "remove_card" => Op::RemoveCard(index("index")?),
        "upgrade_card" => Op::UpgradeCard(index("index")?),
        "downgrade_card" => Op::DowngradeCard(index("index")?),
        "clear_potions" => Op::ClearPotions,
        "set_next_monsters" => {
            let names = o
                .get("names")
                .and_then(Value::as_array)
                .ok_or("set_next_monsters needs a list \"names\"")?;
            Op::SetNextMonsters(
                names
                    .iter()
                    .map(|n| {
                        n.as_str()
                            .and_then(EncounterId::from_java_id)
                            .ok_or_else(|| format!("set_next_monsters: no encounter named {n}"))
                    })
                    .collect::<Result<_, _>>()?,
            )
        }
        "settle" => Op::Settle,
        other => return Err(format!("unknown op {other:?}")),
    })
}

/// Applies `op` to the slot's episode (module docs "Worlds"): an edit then the decision re-read,
/// or the auto chain; `Ok(true)` when the chain ended the episode.
fn apply_op(
    slot: &mut EnvSlot<StsGame>,
    row: &mut StepRow<'_>,
    cfg: &EnvConfig,
    op: &Op,
) -> Result<bool, String> {
    if *op == Op::Settle {
        return slot.settle_decision(row, cfg);
    }
    let g = slot.game.game_mut();
    let r: Result<(), EditError> = match op {
        Op::SetHp(hp) => edit::set_hp(g, *hp),
        Op::SetMaxHp(m) => edit::set_max_hp(g, *m),
        Op::RemovePotion(i) => edit::remove_potion(g, *i).map(drop),
        Op::ObtainPotion(id) => {
            edit::obtain_potion(g, *id);
            Ok(())
        }
        Op::AddCard(id, upgrades) => edit::add_card(g, *id, *upgrades).map(drop),
        Op::RemoveCard(i) => edit::remove_card(g, *i).map(drop),
        Op::UpgradeCard(i) => edit::upgrade_card(g, *i),
        Op::DowngradeCard(i) => edit::downgrade_card(g, *i),
        Op::ClearPotions => {
            edit::clear_potions(g);
            Ok(())
        }
        Op::SetNextMonsters(ids) => {
            edit::set_next_monsters(g, ids);
            Ok(())
        }
        Op::Settle => unreachable!("handled above"),
    };
    r.map_err(|e| e.to_string())?;
    slot.refresh_decision(&mut row.obs, cfg);
    Ok(false)
}

/// One game's result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayGame {
    pub status: ReplayStatus,
    /// The action index the status refers to, or the game's action count.
    pub t: i32,
    /// The game's first row in the output.
    pub first_row: i64,
    /// The env's outcome code where the episode ended (`schema::Outcome`), 0 if it did not;
    /// `ENGINE_ERROR` (with `truncated`) after an engine panic, as the env's row has it.
    pub outcome: u8,
    pub terminated: bool,
    pub truncated: bool,
}

/// Each game's first row and, last, the row count: `G + 1` prefix sums of the wanted decisions.
/// Checks `offsets` (`G + 1` nondecreasing indices into `actions`) and `want` (one per action,
/// nonzero = wanted).
pub fn first_rows(
    offsets: &[i64],
    n_actions: usize,
    want: Option<&[u8]>,
) -> Result<Vec<i64>, String> {
    let Some(&first) = offsets.first() else {
        return Err("offsets needs G + 1 entries".into());
    };
    if first < 0 || offsets.windows(2).any(|w| w[1] < w[0]) {
        return Err("offsets must be nondecreasing from >= 0".into());
    }
    if *offsets.last().unwrap() as u64 > n_actions as u64 {
        return Err(format!(
            "offsets end at {}, past the {n_actions} actions",
            offsets.last().unwrap()
        ));
    }
    if let Some(w) = want
        && w.len() != n_actions
    {
        return Err(format!(
            "want has {} entries, one per action ({n_actions}) expected",
            w.len()
        ));
    }
    let mut rows = Vec::with_capacity(offsets.len());
    let mut r = 0i64;
    rows.push(0);
    for w2 in offsets.windows(2) {
        let (a, b) = (w2[0] as usize, w2[1] as usize);
        r += match want {
            None => (b - a) as i64,
            Some(w) => w[a..b].iter().filter(|&&x| x != 0).count() as i64,
        };
        rows.push(r);
    }
    Ok(rows)
}

/// The replay's pool, kept between calls (a loader calls per small batch: building a pool costs
/// 0.14-3.7 ms by thread count), rebuilt when a call asks for another thread count. Held by
/// `Arc`, so a call that started on a pool keeps it while another replaces it.
static POOL: Mutex<Option<(usize, Arc<rayon::ThreadPool>)>> = Mutex::new(None);

/// The cached pool of `threads` threads ([`POOL`]).
fn pool(threads: usize) -> Result<Arc<rayon::ThreadPool>, String> {
    let mut cached = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((n, p)) = cached.as_ref()
        && *n == threads
    {
        return Ok(Arc::clone(p));
    }
    let p = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("sts-replay-{i}"))
            .build()
            .map_err(|e| format!("thread pool: {e}"))?,
    );
    *cached = Some((threads, Arc::clone(&p)));
    Ok(p)
}

/// Replays game `g` = (`seeds[g]`, `actions[offsets[g]..offsets[g + 1]]`) under `env`/`sts` for
/// every game, writing each wanted decision's tables into `out` (rows ordered by game then
/// decision, see the module docs; `want` nonzero = wanted; a table left empty in `out` is not
/// written, and `scalars` and `mask` must be held when any row is wanted). `worlds` makes games
/// derived worlds (module docs "Worlds"; [`Worlds::default`]: natural games). `num_threads` sizes
/// the pool (default: the machine's available parallelism, as `VecEnvCore`'s; kept between calls).
/// The output is the same for any thread count. Errors only on arguments that do not fit
/// together; a game's own failure is its status.
#[allow(clippy::too_many_arguments)]
pub fn replay_games(
    env: &EnvConfig,
    sts: &StsConfig,
    seeds: &[u64],
    actions: &[i32],
    offsets: &[i64],
    want: Option<&[u8]>,
    worlds: &Worlds<'_>,
    out: ObsBlock<'_>,
    num_threads: Option<usize>,
) -> Result<Vec<ReplayGame>, String> {
    env.validate()?;
    sts.validate()?;
    let n_games = seeds.len();
    if offsets.len() != n_games + 1 {
        return Err(format!(
            "offsets has {} entries for {n_games} games (G + 1 expected)",
            offsets.len(),
        ));
    }
    if let Some((prefix, prefix_offsets)) = worlds.prefix {
        if prefix_offsets.len() != n_games + 1 {
            return Err(format!(
                "prefix_offsets has {} entries for {n_games} games (G + 1 expected)",
                prefix_offsets.len(),
            ));
        }
        first_rows(prefix_offsets, prefix.len(), None).map_err(|e| format!("prefix_{e}"))?;
    }
    if let Some(e) = worlds.edits
        && e.len() != n_games
    {
        return Err(format!("edits has {} entries for {n_games} games", e.len()));
    }
    if let Some(d) = worlds.det_seeds
        && d.len() != n_games
    {
        return Err(format!(
            "det_seeds has {} entries for {n_games} games",
            d.len()
        ));
    }
    let world_of = |g: usize| World {
        prefix: worlds
            .prefix
            .map_or(&[][..], |(p, o)| &p[o[g] as usize..o[g + 1] as usize]),
        edits: worlds.edits.and_then(|e| e[g]),
        det_seed: worlds.det_seeds.and_then(|d| d[g]),
    };
    let rows = first_rows(offsets, actions.len(), want)?;
    let total = *rows.last().unwrap() as usize;
    out.check_held_len(total)?;
    if total > 0 && (out.scalars.is_empty() || out.mask.is_empty()) {
        return Err("out needs the scalars and mask tables".into());
    }
    // As export.rs: one attempt (a start that ends before its first agent decision is the
    // game's failure, not a skip to the next seed), illegal actions refused before the step.
    let cfg = env.episode();
    let mut games: Vec<ReplayGame> = rows[..seeds.len()]
        .iter()
        .map(|&first_row| ReplayGame {
            status: ReplayStatus::Ok,
            t: 0,
            first_row,
            outcome: 0,
            terminated: false,
            truncated: false,
        })
        .collect();
    let mut items = Vec::with_capacity(seeds.len());
    let mut rest = out;
    for (g, res) in games.iter_mut().enumerate() {
        let (mine, tail) = rest.split_held_at((rows[g + 1] - rows[g]) as usize);
        rest = tail;
        items.push((g, mine, res));
    }
    let threads = num_threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
        .max(1);
    let pool = pool(threads)?;
    let new_slot = || (EnvSlot::<StsGame>::new(0, 0, sts), RingStore::new(1, 1));
    pool.install(|| {
        // A slot and a one-row ring per rayon job, reused across its games (each reset starts
        // afresh, as a VecEnv slot's autoreset does).
        items
            .into_par_iter()
            .for_each_init(new_slot, |(slot, ring), (g, mut out, res)| {
                let (a, b) = (offsets[g] as usize, offsets[g + 1] as usize);
                let w = want.map(|w| &w[a..b]);
                let world = world_of(g);
                let r = catch_unwind(AssertUnwindSafe(|| {
                    replay_one(
                        slot,
                        ring,
                        &cfg,
                        seeds[g],
                        world,
                        &actions[a..b],
                        w,
                        &mut out,
                        res,
                    )
                }));
                if r.is_err() {
                    // The replay itself panicked (not the engine's step, which is caught
                    // inside): the game's rows are zeros, `t` where it got to.
                    engine_error(res);
                    zero_rows(&mut out, 0);
                }
                if matches!(
                    res.status,
                    ReplayStatus::EngineError
                        | ReplayStatus::PrefixFailed
                        | ReplayStatus::EditFailed
                ) || slot.broken.is_some()
                {
                    // A panic may leave the game half-updated (and a failed world, edited, is
                    // not worth a check): the next game gets a fresh slot.
                    (*slot, *ring) = new_slot();
                }
            });
    });
    Ok(games)
}

/// One game of [`replay_episodes`]: its result and, when the game is still running after its
/// stop (`status` [`ReplayStatus::Unfinished`]), the live episode: its slot (the game config as
/// given) and its one-row ring holding the decision after the stop's last action, as
/// `EnvEpisode(config, seed)` stepped through those actions holds them.
pub struct ReplayedEpisode {
    pub game: ReplayGame,
    pub episode: Option<(EnvSlot<StsGame>, RingStore)>,
}

/// Replays game `g` = (`seeds[g]`, the first `stops[g]` of `actions[offsets[g]..offsets[g + 1]]`;
/// `stops` `None`: all of them) under `env`/`sts` for every game, in parallel on the replay's
/// pool ([`replay_games`]' machinery and statuses, its `num_threads`, no rows written), and keeps
/// each game's episode where it stopped: the states that `sts_env.replay_episodes` hands to
/// Python as `EnvEpisode`s (`VecEnv.load_episode`'s input), built off the GIL. A game is live at
/// its stop when its status is [`ReplayStatus::Unfinished`] (the actions ran out before the
/// episode did); every other status leaves it no episode (`Ok`: it ended at the stop's last
/// action). The slot runs the config as given (no `EnvGame::pool_config`) under
/// [`EnvConfig::episode`] (one start attempt, illegal actions refused, no crash repros), as
/// `EnvEpisode::new` plays and as the binding hands the episode on; its input log and
/// applied-action history are the replay's own, so the episode equals the one stepped by hand.
/// Errors only on arguments that do not fit together.
pub fn replay_episodes(
    env: &EnvConfig,
    sts: &StsConfig,
    seeds: &[u64],
    actions: &[i32],
    offsets: &[i64],
    stops: Option<&[i64]>,
    num_threads: Option<usize>,
) -> Result<Vec<ReplayedEpisode>, String> {
    env.validate()?;
    sts.validate()?;
    let n_games = seeds.len();
    if offsets.len() != n_games + 1 {
        return Err(format!(
            "offsets has {} entries for {n_games} games (G + 1 expected)",
            offsets.len(),
        ));
    }
    first_rows(offsets, actions.len(), None)?;
    let len = |g: usize| (offsets[g + 1] - offsets[g]) as usize;
    if let Some(s) = stops {
        if s.len() != n_games {
            return Err(format!("stops has {} entries for {n_games} games", s.len()));
        }
        if let Some(g) = (0..n_games).find(|&g| s[g] < 0 || s[g] as usize > len(g)) {
            return Err(format!(
                "stops[{g}] = {} is outside 0..={} (game {g}'s actions)",
                s[g],
                len(g)
            ));
        }
    }
    let stop = |g: usize| stops.map_or(len(g), |s| s[g] as usize);
    let cfg = env.episode();
    // No rows wanted: one zero per action of the longest game, shared.
    let zeros = vec![0u8; (0..n_games).map(stop).max().unwrap_or(0)];
    let threads = num_threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
        .max(1);
    let pool = pool(threads)?;
    Ok(pool.install(|| {
        (0..n_games)
            .into_par_iter()
            .map(|g| {
                // A fresh slot and ring per game: they leave with its episode.
                let mut slot = EnvSlot::<StsGame>::new(0, 0, sts);
                let mut ring = RingStore::new(1, 1);
                let mut res = ReplayGame {
                    status: ReplayStatus::Ok,
                    t: 0,
                    first_row: 0,
                    outcome: 0,
                    terminated: false,
                    truncated: false,
                };
                let a = offsets[g] as usize;
                let n = stop(g);
                let r = catch_unwind(AssertUnwindSafe(|| {
                    replay_one(
                        &mut slot,
                        &mut ring,
                        &cfg,
                        seeds[g],
                        World::default(),
                        &actions[a..a + n],
                        Some(&zeros[..n]),
                        &mut ObsBlock::empty(),
                        &mut res,
                    )
                }));
                if r.is_err() {
                    engine_error(&mut res);
                }
                let live =
                    r.is_ok() && res.status == ReplayStatus::Unfinished && slot.broken.is_none();
                ReplayedEpisode {
                    game: res,
                    episode: live.then_some((slot, ring)),
                }
            })
            .collect()
    }))
}

/// Ends `res` as the env's `ENGINE_ERROR` row ends an episode (`EnvSlot::step`'s panic path):
/// truncated, outcome `ENGINE_ERROR`.
fn engine_error(res: &mut ReplayGame) {
    res.status = ReplayStatus::EngineError;
    res.outcome = Outcome::EngineError as u8;
    res.terminated = false;
    res.truncated = true;
}

/// Zeroes `out`'s rows from `from` on.
fn zero_rows(out: &mut ObsBlock<'_>, from: usize) {
    for r in from..out.len() {
        out.row_held(r).zero();
    }
}

/// Fails a world before its first decision (module docs "Worlds"): `status` at `t`, no rows, no
/// end reported.
fn fail_world(res: &mut ReplayGame, out: &mut ObsBlock<'_>, status: ReplayStatus, t: usize) {
    res.status = status;
    res.t = t as i32;
    res.outcome = 0;
    res.terminated = false;
    res.truncated = false;
    zero_rows(out, 0);
}

/// One game's replay into its rows `out` (export.rs's loop, after the world's prefix, edits and
/// determinization: module docs "Worlds"); the result into `res`.
#[allow(clippy::too_many_arguments)]
fn replay_one(
    slot: &mut EnvSlot<StsGame>,
    ring: &mut RingStore,
    cfg: &EnvConfig,
    seed: u64,
    world: World<'_>,
    actions: &[i32],
    want: Option<&[u8]>,
    out: &mut ObsBlock<'_>,
    res: &mut ReplayGame,
) {
    let mut view = ring.view();
    let (mut blk, _) = view.slot(0, None);
    let mut row = blk.row(0);
    // Checked first: the slot's seed queue would skip a refused seed for the training stream's.
    if !StsGame::seed_allowed(seed) {
        res.status = ReplayStatus::NoStart;
        zero_rows(out, 0);
        return;
    }
    slot.set_seed_queue(&[seed]);
    slot.reset_into(&mut row, cfg);
    if slot.broken.is_some() {
        res.status = ReplayStatus::NoStart;
        zero_rows(out, 0);
        return;
    }
    debug_assert_eq!(slot.seed(), seed);
    let mut ended = false;
    // A world (module docs "Worlds"): the base's prefix, no rows written.
    for (k, &a) in world.prefix.iter().enumerate() {
        if ended || !slot.is_legal(a) {
            return fail_world(res, out, ReplayStatus::PrefixFailed, k);
        }
        match slot.step_no_reset(a, &mut row, cfg) {
            Err(_) => return fail_world(res, out, ReplayStatus::PrefixFailed, k),
            Ok(e) => ended = e,
        }
    }
    if ended {
        return fail_world(res, out, ReplayStatus::PrefixFailed, world.prefix.len());
    }
    // Its edits, each op caught (an engine panic fails the world, and its slot is replaced).
    let mut n_ops = 0;
    if let Some(json) = world.edits.filter(|j| !j.trim().is_empty()) {
        let class = slot.game.game().player.class;
        let ops = match parse_ops_as(json, class) {
            Ok(ops) => ops,
            Err((i, _)) => return fail_world(res, out, ReplayStatus::EditFailed, i),
        };
        n_ops = ops.len();
        for (i, op) in ops.iter().enumerate() {
            if ended {
                return fail_world(res, out, ReplayStatus::EditFailed, i);
            }
            match catch_unwind(AssertUnwindSafe(|| apply_op(slot, &mut row, cfg, op))) {
                Ok(Ok(e)) => ended = e,
                Ok(Err(_)) | Err(_) => {
                    return fail_world(res, out, ReplayStatus::EditFailed, i);
                }
            }
        }
        if ended {
            // A settle ended the episode: its end is the world's (the main loop sees it).
            res.terminated = *row.terminated == 1;
            res.truncated = *row.truncated == 1;
            res.outcome = *row.outcome;
        }
    }
    // Its determinization, after the edits (op `n_ops`).
    if let Some(det) = world.det_seed {
        let r = (!ended)
            .then(|| catch_unwind(AssertUnwindSafe(|| slot.determinize(det))))
            .and_then(Result::ok);
        if !matches!(r, Some(Ok(()))) {
            return fail_world(res, out, ReplayStatus::EditFailed, n_ops);
        }
    }
    let mut next = 0; // the next row of `out`
    res.status = ReplayStatus::Ok;
    for (t, &a) in actions.iter().enumerate() {
        res.t = t as i32;
        if ended {
            res.status = ReplayStatus::EndedEarly;
            break;
        }
        // The ring row holds decision t's observation (the reset's, or the last step's).
        if want.is_none_or(|w| w[t] != 0) {
            out.row_held(next).copy_held_from(&row.obs.as_ref());
            next += 1;
        }
        if !slot.is_legal(a) {
            res.status = ReplayStatus::Illegal;
            break;
        }
        match slot.step_no_reset(a, &mut row, cfg) {
            Err(_) => {
                engine_error(res);
                break;
            }
            Ok(false) => {}
            Ok(true) => {
                ended = true;
                res.terminated = *row.terminated == 1;
                res.truncated = *row.truncated == 1;
                res.outcome = *row.outcome;
            }
        }
    }
    if res.status == ReplayStatus::Ok {
        res.t = actions.len() as i32;
        if !ended {
            res.status = ReplayStatus::Unfinished;
        }
    }
    zero_rows(out, next);
}
