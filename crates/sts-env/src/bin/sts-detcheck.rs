//! `sts-detcheck`: the run-level determinizer's continuation campaign
//! (docs/research/2026-10-04-stage3-design.md §2.5 T4b, D6 (c)): determinized roots of act
//! episodes at every decision kind, each validated and then played on by the random policy to
//! the end, with the engine errors, the content stops and the kinds reached counted, and the
//! determinizer's cost and allocations measured.
//!
//! `sts-detcheck [FILE] [--roots N] [--base-seed S] [--content exact|masked:implemented]
//! [--neow-fraction F] [--every K] [--threads T] [--stall-turns T] [--episode act|run]
//! [--line-plies N]` plays act episodes (or with `--episode run` run episodes, M5: `stop =
//! none`, the decision cap `RANDOM_PLAY_DECISION_CAP`) of
//! seeds `S..` (the file's rows as acts under `--content`, or runs from Neow for
//! `--neow-fraction` of them; without a file every episode starts at Neow) with a seeded
//! uniformly random legal policy through the env's own slot, and at every `K`-th agent
//! decision takes a root: a pool clone of the episode (`EnvSlot::copy_episode_from`),
//! determinized with a seed of its own (the first call's time and allocations are the cold
//! cost: a fresh clone's vectors sit at their exact capacity (a reused slot's keep their own); a second clone determinized twice
//! gives the warm cost, which must allocate nothing), checked by `determinize::validate`, then
//! stepped with `EnvSlot::step_leaf` (the pool's step: a panic becomes an `ENGINE_ERROR` row)
//! under the random policy until the act ends (the run wins), dies, is cut by a cap or by
//! `--line-plies` (default 4,000; 15,000 for runs), stops on content, or errs. The exit code is 1
//! when a root fails the validator, a line errs, or a line stops on content in Act 1 under a mask
//! (`UNIMPLEMENTED`: Act 1 is exact-content clean, and a masked run never reaches unported
//! content in it; a later act's stop, where a run meets content not ported yet or an act the mask
//! closes, is counted apart). A root the determinizer refuses (a Runic Dome combat it did not see
//! start) is counted and skipped. The roots are counted by act (Acts 2-3: a run's later acts, the City's and the
//! Beyond's lists and boss list regenerated). `--immortal` refills the episode's HP
//! to a 300 maximum before
//! every action (the lines are not refilled), so the random policy reaches the boss and its
//! treasure room (BOSS_RELIC and CHEST roots). Run it on the server with `--profile opt`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use sts_engine::determinize::validate;
use sts_env::buffers::RingStore;
use sts_env::config::EnvConfig;
use sts_env::game::EnvGame;
use sts_env::schema::{E_DECISION_KIND, Outcome};
use sts_env::seed::{SplitMix, splitmix64};
use sts_env::slot::EnvSlot;
use sts_env::sts::{Episode, Sampler, ScenarioPick, Scenarios, StsConfig, StsGame};

const USAGE: &str = "usage: sts-detcheck [FILE] [--roots N] [--base-seed S] \
                     [--content exact|masked:implemented] [--neow-fraction F] [--every K] \
                     [--threads T] [--stall-turns T] [--episode act|run] [--line-plies N] \
                     [--immortal]";

/// Salt of the policy's stream (the same as `sts-scenarios episodes`, so the same seeds play the
/// same episodes).
const POLICY_SALT: u64 = 0x6570_6973_6f64_6573; // "episodes"
/// Salt of the roots' determinization seeds.
const DET_SALT: u64 = 0x6465_7463_6865_636b; // "detcheck"
/// Salt of the lines' policy stream (the random play after the root).
const LINE_SALT: u64 = 0x6c69_6e65_5f72_6e67; // "line_rng"

// A counting allocator that counts on the calling thread only while it asks for it (the
// engine's own gate, `crates/sts-engine/tests/it/alloc.rs`), so the threads' counts never mix.
struct Counting;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

fn bump() {
    if COUNTING.with(Cell::get) {
        ALLOCS.with(|c| c.set(c.get() + 1));
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        bump();
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        bump();
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        bump();
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Runs `f` with this thread's allocations counted and timed: (result, allocations, ns).
fn measured<R>(f: impl FnOnce() -> R) -> (R, u64, u64) {
    let a0 = ALLOCS.with(Cell::get);
    COUNTING.with(|c| c.set(true));
    let t = Instant::now();
    let r = f();
    let ns = t.elapsed().as_nanos() as u64;
    COUNTING.with(|c| c.set(false));
    (r, ALLOCS.with(Cell::get) - a0, ns)
}

/// How a line from a root ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Close {
    ActEnd,
    Victory,
    Death,
    Cap,
    Unimplemented,
    /// `UNIMPLEMENTED` past Act 1 (a run's later act: content not ported, or closed by the mask).
    LaterActStop,
    EngineError,
    Other,
    /// Still going after the step bound.
    Unfinished,
}

impl Close {
    fn of(outcome: u8) -> Close {
        match outcome {
            o if o == Outcome::ActEnd as u8 => Close::ActEnd,
            o if o == Outcome::Victory as u8 => Close::Victory,
            o if o == Outcome::Death as u8 => Close::Death,
            o if o == Outcome::TurnCap as u8
                || o == Outcome::DecisionCap as u8
                || o == Outcome::Stalled as u8 =>
            {
                Close::Cap
            }
            o if o == Outcome::Unimplemented as u8 => Close::Unimplemented,
            o if o == Outcome::EngineError as u8 => Close::EngineError,
            _ => Close::Other,
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Close::ActEnd => "ACT_END",
            Close::Victory => "VICTORY",
            Close::Death => "DEATH",
            Close::Cap => "capped",
            Close::Unimplemented => "UNIMPLEMENTED",
            Close::LaterActStop => "UNIMPLEMENTED past Act 1",
            Close::EngineError => "ENGINE_ERROR",
            Close::Other => "other",
            Close::Unfinished => "unfinished",
        }
    }
}

/// One thread's tallies.
#[derive(Default)]
struct Tally {
    episodes: u64,
    empty: u64,
    roots: u64,
    refused: u64,
    /// Roots by act (1-3).
    acts: [u64; 4],
    kinds: BTreeMap<&'static str, u64>,
    ends: BTreeMap<Close, u64>,
    kinds_reached: BTreeMap<&'static str, u64>,
    plies: Vec<u32>,
    cold_ns: Vec<u64>,
    cold_allocs: u64,
    warm_ns: Vec<u64>,
    warm_allocs: u64,
    /// The first roots whose warm call allocated: where to look.
    warm_alloc_roots: Vec<String>,
    invalid: u64,
    problems: Vec<String>,
    errors: Vec<String>,
}

impl Tally {
    fn merge(&mut self, o: Tally) {
        self.episodes += o.episodes;
        self.empty += o.empty;
        self.roots += o.roots;
        self.refused += o.refused;
        for (a, b) in self.acts.iter_mut().zip(o.acts) {
            *a += b;
        }
        for (k, v) in o.kinds {
            *self.kinds.entry(k).or_default() += v;
        }
        for (k, v) in o.ends {
            *self.ends.entry(k).or_default() += v;
        }
        for (k, v) in o.kinds_reached {
            *self.kinds_reached.entry(k).or_default() += v;
        }
        self.plies.extend(o.plies);
        self.cold_ns.extend(o.cold_ns);
        self.cold_allocs += o.cold_allocs;
        self.warm_ns.extend(o.warm_ns);
        self.warm_allocs += o.warm_allocs;
        self.warm_alloc_roots.extend(o.warm_alloc_roots);
        self.invalid += o.invalid;
        self.problems.extend(o.problems);
        self.errors.extend(o.errors);
    }
}

fn kind_name(code: u8) -> &'static str {
    E_DECISION_KIND
        .values
        .get(code as usize)
        .copied()
        .unwrap_or("?")
}

fn random_legal(slot: &EnvSlot<StsGame>, rng: &mut SplitMix) -> Option<i32> {
    let m = slot.mask();
    let legal = m.iter().filter(|&&b| b != 0).count() as u64;
    if legal == 0 {
        return None;
    }
    let mut k = rng.below(legal);
    for (a, &b) in m.iter().enumerate() {
        if b != 0 {
            if k == 0 {
                return Some(a as i32);
            }
            k -= 1;
        }
    }
    unreachable!()
}

/// A root taken at the episode's current decision: determinized (timed cold, then warm on a
/// second clone), validated, played on. `line` and `warm` are the thread's spare slots.
fn root(
    c: &Campaign<'_>,
    slot: &EnvSlot<StsGame>,
    line: &mut EnvSlot<StsGame>,
    warm: &mut EnvSlot<StsGame>,
    ring: &mut RingStore,
    det_seed: u64,
    t: &mut Tally,
) {
    let (cfg, max_plies) = (c.env, c.line_plies);
    line.copy_episode_from(slot);
    let (r, allocs, ns) = measured(|| line.determinize(det_seed));
    if r.is_err() {
        t.refused += 1;
        return;
    }
    t.roots += 1;
    t.acts[(line.game.game().act_num as usize).min(3)] += 1;
    t.cold_ns.push(ns);
    t.cold_allocs += allocs;
    *t.kinds
        .entry(kind_name(line.game.decision_kind() as u8))
        .or_default() += 1;
    // Warm: a second clone, determinized twice, the second call measured.
    warm.copy_episode_from(slot);
    warm.determinize(det_seed)
        .expect("the first call accepted it");
    let (_, allocs, ns) = measured(|| warm.determinize(det_seed ^ 1));
    t.warm_ns.push(ns);
    t.warm_allocs += allocs;
    if allocs > 0 && t.warm_alloc_roots.len() < 5 {
        let g = warm.game.game();
        t.warm_alloc_roots.push(format!(
            "seed {} at {} in a {:?} ({} allocations; event {:?}, chest {}, shop screen opened {:?})",
            slot.seed(),
            kind_name(warm.game.decision_kind() as u8),
            g.room.class,
            allocs,
            g.room.event.as_deref().map(|e| e.id),
            g.room.chest.is_some(),
            g.room.shop.map(|s| s.screen_opened),
        ));
    }
    let problems = validate(line.game.game());
    if !problems.is_empty() {
        t.invalid += 1;
        if t.problems.len() < 5 {
            let g = line.game.game();
            t.problems.push(format!(
                "seed {} at {} (floor {}, record {:?}, list {:?}): {}",
                slot.seed(),
                kind_name(line.game.decision_kind() as u8),
                g.floor_num,
                g.det.monster,
                &g.monster_list[..g.monster_list.len().min(4)],
                problems.join("; ")
            ));
        }
    }
    // The line: the random policy to the end.
    let mut rng = SplitMix(splitmix64(det_seed ^ LINE_SALT));
    let mut view = ring.view();
    let (mut out, _) = view.slot(0, None);
    let mut row = out.row(0);
    let mut plies = 0u32;
    let mut end = Close::Unfinished;
    while plies < max_plies {
        let Some(a) = random_legal(line, &mut rng) else {
            end = Close::Other;
            break;
        };
        line.step_leaf(a, &mut row, cfg);
        plies += 1;
        if let Some(why) = &line.broken {
            end = Close::EngineError;
            if t.errors.len() < 5 {
                t.errors
                    .push(format!("seed {} ply {plies}: {why}", slot.seed()));
            }
            break;
        }
        if *row.terminated != 0 || *row.truncated != 0 {
            end = match Close::of(*row.outcome) {
                Close::Unimplemented if line.game.game().act_num > 1 => Close::LaterActStop,
                e => e,
            };
            break;
        }
        *t.kinds_reached
            .entry(kind_name(line.game.decision_kind() as u8))
            .or_default() += 1;
    }
    *t.ends.entry(end).or_default() += 1;
    t.plies.push(plies);
}

/// The campaign's fixed parameters, shared by the threads.
struct Campaign<'a> {
    env: &'a EnvConfig,
    /// A root at every `every`-th agent decision.
    every: u64,
    /// The episode's HP refilled before every action (`--immortal`).
    immortal: bool,
    /// The most plies a line plays (`--line-plies`).
    line_plies: u32,
    /// Roots still to take.
    budget: &'a AtomicU64,
}

/// Plays `seed`'s episode, taking a root at every `every`-th decision until the budget is
/// spent.
fn play(
    c: &Campaign<'_>,
    seed: u64,
    slots: &mut [EnvSlot<StsGame>; 3],
    ring: &mut RingStore,
    t: &mut Tally,
) -> Result<(), String> {
    let (env, every, immortal, budget) = (c.env, c.every, c.immortal, c.budget);
    let [slot, line, warm] = slots;
    slot.set_seed_queue(&[seed]);
    {
        let mut view = ring.view();
        let (mut out, _) = view.slot(0, None);
        let mut row = out.row(0);
        slot.reset_into(&mut row, env);
    }
    if let Some(why) = &slot.broken {
        if slot.empty_episodes > 0 && slot.start_errors == 0 {
            t.empty += 1;
            return Ok(());
        }
        return Err(format!("seed {seed}: {why}"));
    }
    t.episodes += 1;
    let mut rng = SplitMix(splitmix64(seed ^ POLICY_SALT));
    let mut decisions = 0u64;
    loop {
        if decisions.is_multiple_of(every) {
            if budget.load(Ordering::Relaxed) == 0 {
                return Ok(());
            }
            budget.fetch_sub(1, Ordering::Relaxed);
            let det_seed = splitmix64(seed ^ DET_SALT ^ (decisions << 32));
            root(c, slot, line, warm, ring, det_seed, t);
        }
        decisions += 1;
        if immortal {
            let gm = slot.game.game_mut();
            gm.player.c.max_hp = 300;
            gm.player.c.hp = 300;
        }
        let a =
            random_legal(slot, &mut rng).ok_or_else(|| format!("seed {seed}: no legal action"))?;
        let ended = {
            let mut view = ring.view();
            let (mut out, _) = view.slot(0, None);
            let mut row = out.row(0);
            slot.step_no_reset(a, &mut row, env)
                .map_err(|e| format!("seed {seed}: {e}"))?
        };
        if ended {
            return Ok(());
        }
    }
}

fn opt<'a>(args: &'a [String], name: &str) -> Result<Option<&'a str>, String> {
    match args.iter().position(|a| a == name) {
        Some(i) => args
            .get(i + 1)
            .map(|s| Some(s.as_str()))
            .ok_or_else(|| format!("{name} needs a value")),
        None => Ok(None),
    }
}

fn num<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> Result<T, String> {
    match opt(args, name)? {
        Some(s) => s.parse().map_err(|_| format!("{name}: bad value {s:?}")),
        None => Ok(default),
    }
}

fn percentile(sorted: &[u64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let k = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[k.min(sorted.len() - 1)] as f64
}

fn cost_line(name: &str, ns: &mut [u64]) -> String {
    ns.sort_unstable();
    let mean = ns.iter().sum::<u64>() as f64 / ns.len().max(1) as f64;
    format!(
        "{name}: mean {:.1} us, p50 {:.1}, p90 {:.1}, p99 {:.1}, max {:.1} over {} calls",
        mean / 1e3,
        percentile(ns, 0.5) / 1e3,
        percentile(ns, 0.9) / 1e3,
        percentile(ns, 0.99) / 1e3,
        ns.last().copied().unwrap_or(0) as f64 / 1e3,
        ns.len()
    )
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return;
    }
    match run(&args) {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(e) => {
            eprintln!("sts-detcheck: {e}");
            std::process::exit(2);
        }
    }
}

fn run(args: &[String]) -> Result<bool, String> {
    let file = args
        .iter()
        .enumerate()
        .find(|(i, a)| !a.starts_with("--") && (*i == 0 || !args[i - 1].starts_with("--")))
        .map(|(_, a)| a.clone());
    let roots: u64 = num(args, "--roots", 1000)?;
    let base: u64 = num(args, "--base-seed", 1)?;
    let every: u64 = num(args, "--every", 5)?;
    let threads: usize = num(args, "--threads", 16)?;
    let stall_turns: u32 = num(args, "--stall-turns", 20)?;
    let content =
        StsConfig::parse_content(opt(args, "--content")?.unwrap_or("masked:implemented"))?;
    let neow_fraction: f32 = num(
        args,
        "--neow-fraction",
        if file.is_some() { 0.5 } else { 1.0 },
    )?;
    let immortal = args.iter().any(|a| a == "--immortal");
    let episode = Episode::parse(opt(args, "--episode")?.unwrap_or("act"))?;
    if !episode.plays_on() {
        return Err("--episode: act or run".into());
    }
    let line_plies: u32 = num(
        args,
        "--line-plies",
        if episode == Episode::Run {
            15_000
        } else {
            4000
        },
    )?;
    if every == 0 {
        return Err("--every must be >= 1".into());
    }
    let t0 = Instant::now();
    let sts = match &file {
        // Without the final act, whatever the env's default (the check as it was built; the
        // final act's roots are `tests/it/sts_final_det.rs`'s).
        Some(f) => StsConfig {
            episode,
            neow_fraction,
            final_act: Some(false),
            content,
            sampler: Sampler::File {
                pick: ScenarioPick::Random,
            },
            scenarios: Some(Scenarios::load(Path::new(f), None)?),
            ..StsConfig::default()
        },
        None => StsConfig {
            episode,
            neow_fraction: 1.0,
            final_act: Some(false),
            content,
            ..StsConfig::default()
        },
    };
    sts.validate()?;
    let env = EnvConfig {
        stall_turns,
        decision_cap: if episode == Episode::Run {
            sts_env::sts::RANDOM_PLAY_DECISION_CAP
        } else {
            EnvConfig::default().decision_cap
        },
        max_start_attempts: 1,
        raise_on_illegal: true,
        crash_dir: None,
        ..EnvConfig::default()
    };
    env.validate()?;
    println!(
        "sts-detcheck: {} roots of {} episodes at every {every}th decision from seeds {base}.., \
         content {}, neow fraction {}, {threads} threads{}{}",
        roots,
        episode.name(),
        sts.content
            .as_ref()
            .map_or("exact".to_string(), |_| "masked".to_string()),
        sts.neow_fraction,
        file.as_ref().map_or(String::new(), |f| format!(
            ", rows of {f} (loaded in {:.1} s)",
            t0.elapsed().as_secs_f64()
        )),
        if immortal { ", immortal episodes" } else { "" }
    );

    let budget = AtomicU64::new(roots);
    let campaign = Campaign {
        env: &env,
        every,
        immortal,
        line_plies,
        budget: &budget,
    };
    let next = AtomicU64::new(0);
    let skipped = AtomicU64::new(0);
    let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let t0 = Instant::now();
    let mut total = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads.max(1))
            .map(|_| {
                s.spawn(|| {
                    let mut t = Tally::default();
                    let mut slots = [
                        EnvSlot::<StsGame>::new(0, 0, &sts),
                        EnvSlot::<StsGame>::new(1, 0, &sts),
                        EnvSlot::<StsGame>::new(2, 0, &sts),
                    ];
                    let mut ring = RingStore::new(1, 1);
                    while budget.load(Ordering::Relaxed) > 0 {
                        let seed = base.wrapping_add(next.fetch_add(1, Ordering::Relaxed));
                        if !StsGame::seed_allowed(seed) {
                            skipped.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        if let Err(e) = play(&campaign, seed, &mut slots, &mut ring, &mut t) {
                            let mut errs = errors.lock().unwrap_or_else(|e| e.into_inner());
                            if errs.len() < 10 {
                                errs.push(e);
                            }
                        }
                    }
                    t
                })
            })
            .collect();
        let mut total = Tally::default();
        for h in hs {
            total.merge(h.join().expect("a campaign thread panicked"));
        }
        total
    });
    let secs = t0.elapsed().as_secs_f64();
    let errors = errors.into_inner().unwrap_or_else(|e| e.into_inner());
    println!(
        "{} roots from {} episodes ({} empty, {} trial seeds skipped) in {secs:.1} s; {} roots refused \
         (a Runic Dome combat not seen to start)",
        total.roots,
        total.episodes,
        total.empty,
        skipped.load(Ordering::Relaxed),
        total.refused
    );
    println!(
        "roots by kind: {:?}; by act 1/2/3: {:?}",
        total.kinds,
        &total.acts[1..]
    );
    println!(
        "  {}",
        cost_line("determinize cold (a fresh clone)", &mut total.cold_ns)
    );
    println!(
        "  {}",
        cost_line("determinize warm (the second call)", &mut total.warm_ns)
    );
    println!(
        "  allocations: cold {:.2} per call, warm {} in total (must be 0)",
        total.cold_allocs as f64 / total.roots.max(1) as f64,
        total.warm_allocs
    );
    println!(
        "validator: {} of {} roots with problems{}",
        total.invalid,
        total.roots,
        if total.problems.is_empty() {
            String::new()
        } else {
            format!("; first: {}", total.problems.join(" | "))
        }
    );
    let ends: Vec<String> = total
        .ends
        .iter()
        .map(|(e, n)| format!("{} {n}", e.name()))
        .collect();
    total.plies.sort_unstable();
    let plies: Vec<u64> = total.plies.iter().map(|&p| p as u64).collect();
    println!(
        "lines: {}; plies mean {:.1}, p50 {}, max {}",
        ends.join(", "),
        plies.iter().sum::<u64>() as f64 / plies.len().max(1) as f64,
        percentile(&plies, 0.5),
        plies.last().copied().unwrap_or(0)
    );
    println!(
        "decisions reached along the lines: {:?}",
        total.kinds_reached
    );
    for r in &total.warm_alloc_roots {
        println!("  warm allocation: {r}");
    }
    for e in &total.errors {
        println!("  engine error: {e}");
    }
    for e in &errors {
        println!("  episode error: {e}");
    }
    let engine_errors = total.ends.get(&Close::EngineError).copied().unwrap_or(0);
    let unimplemented = total.ends.get(&Close::Unimplemented).copied().unwrap_or(0);
    let masked = sts.content.is_some();
    let ok = engine_errors == 0
        && total.invalid == 0
        && errors.is_empty()
        && total.warm_allocs == 0
        && (!masked || unimplemented == 0);
    println!(
        "{}: {engine_errors} engine errors, {} invalid roots, {unimplemented} content stops, {} warm allocations",
        if ok { "PASS" } else { "FAIL" },
        total.invalid,
        total.warm_allocs
    );
    Ok(ok)
}
