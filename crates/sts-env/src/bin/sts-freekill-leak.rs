//! `sts-freekill-leak`: the free-kill rule's leak test (notes/design.md "The free-kill rule":
//! "the set must be the same on the real state and on determinized copies"). Plays episodes
//! through the env's own slot with a seeded policy, and at every COMBAT_TURN agent decision
//! computes the free-kill detector's findings (`sts_engine::free_kill::Detector`: the raw set,
//! the rule-off condition, END TURN's exemption) on the real state and on `--dets` determinized
//! copies (`sts_engine::determinize::determinize`, each with a seed of its own), which must agree
//! exactly. The aiRng gotcha (`sts_engine::free_kill` module docs): every play whose clone drew
//! `aiRng` before its kill is rerun `--ai-seeds` times (default 4) with only that stream reseeded,
//! and its membership must not change. The determinized copies resample every RNG stream too
//! (`determinize_run`: each of the 13 at `new Random(S_D, counter)`), besides the draw pile's
//! hidden order. Prints the counts and every disagreement (first 20); exit 1 on any.
//!
//! ```text
//! sts-freekill-leak [FILE] [--states N] [--dets K] [--base-seed S] [--threads T]
//!     [--episode combat|act|run] [--neow-ascension A,..] [--policy attack|random]
//!     [--content MODE] [--immortal] [--final-act 0|1] [--ai-seeds K]
//! ```
//!
//! With `FILE` (a scenario file) each episode plays a random row as `--episode` (default
//! `combat`); without, runs from Neow (`--episode run`, levels `--neow-ascension`, default 0,20).
//! `--policy attack` (the default) plays an attack card at COMBAT_TURN with probability 0.8 when
//! one is legal, else a uniformly random legal action, so fights reach near-kill states;
//! `random` is uniform throughout. `--immortal` refills HP to 300 before every action (Neow runs
//! then reach Acts 2-3). `--final-act` sets `sts.final_act` (default: the env's, on for act and
//! run episodes, except off for act or run episodes from a FILE whose rows carry no keys). States
//! with no determinizer, or in combat under Runic Dome (kept out so counts stay comparable with
//! earlier reports), are counted and skipped. Run it on the server with `--profile opt`.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use sts_engine::Game;
use sts_engine::characters::abstract_player::has_relic;
use sts_engine::determinize;
use sts_engine::free_kill::{self, Detector, HiddenRead, RunState, Summary, Verdict};
use sts_engine::generated::enums::{CardType, RoomPhase};
use sts_engine::generated::ids::RelicId;
use sts_engine::input::Input;
use sts_engine::rng::{Stream, StsRandom};
use sts_env::buffers::RingStore;
use sts_env::config::EnvConfig;
use sts_env::game::EnvGame;
use sts_env::layout::{Action, PLAY_BASE, USE_POTION_BASE};
use sts_env::schema::DecisionKind;
use sts_env::seed::{SplitMix, splitmix64};
use sts_env::slot::EnvSlot;
use sts_env::sts::{Episode, Sampler, ScenarioPick, Scenarios, StsConfig, StsGame};

const USAGE: &str = "usage: sts-freekill-leak [FILE] [--states N] [--dets K] [--base-seed S] \
                     [--threads T] [--episode combat|act|run] [--neow-ascension A,..] \
                     [--policy attack|random] [--content MODE] [--immortal] [--final-act 0|1] \
                     [--ai-seeds K]";

const POLICY_SALT: u64 = 0x6670_6b5f_706f_6c79; // "fpk_poly"
const DET_SALT: u64 = 0x6670_6b5f_6465_7473; // "fpk_dets"
const AI_SALT: u64 = 0x6670_6b5f_6169_726e; // "fpk_airn"

#[derive(Default)]
struct Tally {
    episodes: u64,
    states: u64,
    refused: u64,
    nonempty_raw: u64,
    rule_off: u64,
    exempt: u64,
    plays: u64,
    free: u64,
    post_kill: u64,
    dets: u64,
    disagreements: u64,
    /// The aiRng gotcha's check: plays that drew `aiRng` before their kill, their reseeded reruns,
    /// the reruns whose membership changed, and those whose verdict changed at all.
    ai_plays: u64,
    ai_free: u64,
    ai_reruns: u64,
    ai_membership_changed: u64,
    ai_verdict_changed: u64,
    /// Which plays and monsters drew `aiRng` before a kill (counts by "card vs monsters").
    ai_kinds: BTreeMap<String, u64>,
    by_act: [u64; 5],
    by_level: BTreeMap<i32, u64>,
    verdicts: BTreeMap<String, u64>,
    rule_off_reasons: BTreeMap<String, u64>,
    examples: Vec<String>,
}

impl Tally {
    fn merge(&mut self, o: Tally) {
        self.episodes += o.episodes;
        self.states += o.states;
        self.refused += o.refused;
        self.nonempty_raw += o.nonempty_raw;
        self.rule_off += o.rule_off;
        self.exempt += o.exempt;
        self.plays += o.plays;
        self.free += o.free;
        self.post_kill += o.post_kill;
        self.dets += o.dets;
        self.disagreements += o.disagreements;
        self.ai_plays += o.ai_plays;
        self.ai_free += o.ai_free;
        self.ai_reruns += o.ai_reruns;
        self.ai_membership_changed += o.ai_membership_changed;
        self.ai_verdict_changed += o.ai_verdict_changed;
        for (k, v) in o.ai_kinds {
            *self.ai_kinds.entry(k).or_default() += v;
        }
        for (a, b) in self.by_act.iter_mut().zip(o.by_act) {
            *a += b;
        }
        for (k, v) in o.by_level {
            *self.by_level.entry(k).or_default() += v;
        }
        for (k, v) in o.verdicts {
            *self.verdicts.entry(k).or_default() += v;
        }
        for (k, v) in o.rule_off_reasons {
            *self.rule_off_reasons.entry(k).or_default() += v;
        }
        self.examples.extend(o.examples);
    }
}

fn verdict_class(v: Verdict) -> String {
    match v {
        Verdict::Free => "free".into(),
        Verdict::Havoc => "havoc".into(),
        Verdict::NotWon(_) => "not won".into(),
        Verdict::Hidden(HiddenRead::Rng(s)) => format!("hidden {s}"),
        Verdict::Hidden(HiddenRead::DrawTop) => "hidden draw".into(),
        Verdict::Changed(c) => format!("changed {}", c.name()),
        Verdict::Illegal => "illegal".into(),
    }
}

/// The findings to compare: the raw set, the rule-off condition, END TURN's exemption and the
/// counter relics' exempt plays.
type Findings = (Summary, Vec<Input>, Vec<Input>);

fn findings(det: &mut Detector, g: &Game) -> Findings {
    let s = det.compute(g, false, false);
    (s, det.raw.clone(), det.exempt.clone())
}

fn policy(slot: &EnvSlot<StsGame>, rng: &mut SplitMix, attack: bool) -> Option<i32> {
    let m = slot.mask();
    let pick = |rng: &mut SplitMix, ok: &dyn Fn(usize) -> bool| -> Option<i32> {
        let n = (0..m.len()).filter(|&a| m[a] != 0 && ok(a)).count() as u64;
        if n == 0 {
            return None;
        }
        let k = rng.below(n) as usize;
        (0..m.len())
            .filter(|&a| m[a] != 0 && ok(a))
            .nth(k)
            .map(|a| a as i32)
    };
    if attack && slot.game.decision_kind() == DecisionKind::CombatTurn && rng.below(5) < 4 {
        let g = slot.game.game();
        let is_attack = |a: usize| {
            if !(PLAY_BASE as usize..USE_POTION_BASE as usize).contains(&a) {
                return false;
            }
            let Some(Action::Play { hand, .. }) = Action::decode(a as u16) else {
                return false;
            };
            g.player
                .hand
                .get(hand as usize)
                .is_some_and(|&c| g.cards[c].card_type() == CardType::Attack)
        };
        if let Some(a) = pick(rng, &is_attack) {
            return Some(a);
        }
    }
    pick(rng, &|_| true)
}

struct Campaign<'a> {
    env: &'a EnvConfig,
    dets: u64,
    /// Reseeded reruns per play that drew `aiRng` before its kill (`--ai-seeds`).
    ai_seeds: u64,
    attack: bool,
    immortal: bool,
    budget: &'a AtomicU64,
}

fn play(
    c: &Campaign<'_>,
    seed: u64,
    slot: &mut EnvSlot<StsGame>,
    det: &mut Detector,
    games: &mut (Game, Game),
    ring: &mut RingStore,
    t: &mut Tally,
) -> Result<(), String> {
    // A determinized copy, and the scratch game the aiRng reruns clone into.
    let (copy, scratch) = (&mut games.0, &mut games.1);
    slot.set_seed_queue(&[seed]);
    {
        let mut view = ring.view();
        let (mut out, _) = view.slot(0, None);
        let mut row = out.row(0);
        slot.reset_into(&mut row, c.env);
    }
    if let Some(why) = &slot.broken {
        if slot.empty_episodes > 0 && slot.start_errors == 0 {
            return Ok(());
        }
        return Err(format!("seed {seed}: {why}"));
    }
    t.episodes += 1;
    let mut rng = SplitMix(splitmix64(seed ^ POLICY_SALT));
    let mut decisions = 0u64;
    loop {
        if slot.game.decision_kind() == DecisionKind::CombatTurn {
            if c.budget.load(Ordering::Relaxed) == 0 {
                return Ok(());
            }
            c.budget.fetch_sub(1, Ordering::Relaxed);
            let g = slot.game.game();
            let refused = !determinize::supports(g)
                || (g.room.phase == RoomPhase::Combat && has_relic(g, RelicId::RunicDome));
            if refused {
                t.refused += 1;
            } else {
                t.states += 1;
                t.by_act[(g.act_num as usize).min(4)] += 1;
                *t.by_level.entry(g.ascension_level).or_default() += 1;
                let s = det.compute(g, false, true);
                let real: Findings = (s, det.raw.clone(), det.exempt.clone());
                t.nonempty_raw += u64::from(!real.1.is_empty());
                t.free += real.1.len() as u64;
                t.post_kill += det.post_kill as u64;
                t.exempt += u64::from(s.end_turn_exempt);
                if let Some(r) = s.rule_off {
                    t.rule_off += 1;
                    *t.rule_off_reasons.entry(r.describe()).or_default() += 1;
                }
                for &(_, v) in &det.verdicts {
                    t.plays += 1;
                    *t.verdicts.entry(verdict_class(v)).or_default() += 1;
                }
                // The aiRng gotcha (module docs): each play that drew `aiRng` before its kill,
                // rerun with only the clone's `aiRng` reseeded, keeps its membership.
                let ai: Vec<(Input, Verdict)> = det
                    .verdicts
                    .iter()
                    .copied()
                    .filter(|(i, _)| det.ai_reads.contains(i))
                    .collect();
                for (input, v) in ai {
                    t.ai_plays += 1;
                    if let Input::Play { hand, .. } = input {
                        let mut mons: Vec<&str> = g
                            .mons
                            .list
                            .iter()
                            .filter(|m| !m.c.is_dead && !m.escaped)
                            .map(|m| m.id.java_id())
                            .collect();
                        mons.sort_unstable();
                        mons.dedup();
                        let key = format!(
                            "{} vs {}",
                            g.cards[g.player.hand[hand]].id.java_id(),
                            mons.join("+")
                        );
                        *t.ai_kinds.entry(key).or_default() += 1;
                    }
                    t.ai_free += u64::from(v.is_free());
                    for k in 0..c.ai_seeds {
                        copy.clone_from(g);
                        *copy.rng.get_mut(Stream::AiRng) = StsRandom::new(splitmix64(
                            seed ^ AI_SALT ^ (decisions << 20) ^ k,
                        )
                            as i64);
                        let w = free_kill::play_verdict(copy, scratch, input, &RunState::of(copy));
                        t.ai_reruns += 1;
                        if w.is_free() != v.is_free() {
                            t.ai_membership_changed += 1;
                            if t.examples.len() < 20 {
                                t.examples.push(format!(
                                    "seed {seed} decision {decisions}: {input} with aiRng reseeded: {v:?} became {w:?}"
                                ));
                            }
                        }
                        t.ai_verdict_changed += u64::from(w != v);
                    }
                }
                for k in 0..c.dets {
                    copy.clone_from(g);
                    let ds = splitmix64(seed ^ DET_SALT ^ (decisions << 20) ^ k);
                    determinize::determinize(copy, ds).expect("a non-Dome root determinizes");
                    let other = findings(det, copy);
                    t.dets += 1;
                    if other != real {
                        t.disagreements += 1;
                        if t.examples.len() < 20 {
                            t.examples.push(format!(
                                "seed {seed} decision {decisions} (act {} floor {} turn {}), det \
                                 {k}: real {:?} raw {:?}; determinized {:?} raw {:?}",
                                g.act_num,
                                g.floor_num,
                                g.am.turn,
                                real.0,
                                real.1.iter().map(|i| i.to_string()).collect::<Vec<_>>(),
                                other.0,
                                other.1.iter().map(|i| i.to_string()).collect::<Vec<_>>()
                            ));
                        }
                    }
                }
            }
        }
        decisions += 1;
        if c.immortal {
            let gm = slot.game.game_mut();
            gm.player.c.max_hp = 300;
            gm.player.c.hp = 300;
        }
        let a = policy(slot, &mut rng, c.attack)
            .ok_or_else(|| format!("seed {seed}: no legal action"))?;
        let ended = {
            let mut view = ring.view();
            let (mut out, _) = view.slot(0, None);
            let mut row = out.row(0);
            slot.step_no_reset(a, &mut row, c.env)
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

fn run(args: &[String]) -> Result<bool, String> {
    let file = args
        .iter()
        .enumerate()
        .find(|(i, a)| !a.starts_with("--") && (*i == 0 || !args[i - 1].starts_with("--")))
        .map(|(_, a)| a.clone());
    let states: u64 = num(args, "--states", 2000)?;
    let dets: u64 = num(args, "--dets", 3)?;
    let ai_seeds: u64 = num(args, "--ai-seeds", 4)?;
    let base: u64 = num(args, "--base-seed", 1)?;
    let threads: usize = num(args, "--threads", 16)?;
    let attack = match opt(args, "--policy")?.unwrap_or("attack") {
        "attack" => true,
        "random" => false,
        p => return Err(format!("--policy {p:?}: attack or random")),
    };
    let immortal = args.iter().any(|a| a == "--immortal");
    let content =
        StsConfig::parse_content(opt(args, "--content")?.unwrap_or("masked:implemented"))?;
    let levels: Vec<i32> = opt(args, "--neow-ascension")?
        .unwrap_or("0,20")
        .split(',')
        .map(|x| x.parse().map_err(|_| format!("--neow-ascension: {x:?}")))
        .collect::<Result<_, _>>()?;
    let episode = Episode::parse(opt(args, "--episode")?.unwrap_or(if file.is_some() {
        "combat"
    } else {
        "run"
    }))?;
    let final_act = match opt(args, "--final-act")? {
        Some("1") => Some(true),
        Some("0") => Some(false),
        Some(x) => return Err(format!("--final-act {x:?}: 0 or 1")),
        // Row starts from a plain (keyless) scenario file cannot play the final act.
        None => (file.is_some() && episode.plays_on()).then_some(false),
    };
    let t0 = Instant::now();
    let mut sts = match &file {
        Some(f) => StsConfig {
            episode,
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
            neow_ascension: levels,
            content,
            ..StsConfig::default()
        },
    };
    if final_act.is_some() {
        sts.final_act = final_act;
    }
    sts.validate()?;
    let env = EnvConfig {
        stall_turns: 20,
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
        "sts-freekill-leak: {states} COMBAT_TURN states of {} episodes from seeds {base}.., {dets} \
         determinizations each, policy {}, {threads} threads{}{}",
        episode.name(),
        if attack { "attack" } else { "random" },
        file.as_ref().map_or(String::new(), |f| format!(
            ", rows of {f} (loaded in {:.1} s)",
            t0.elapsed().as_secs_f64()
        )),
        if immortal { ", immortal" } else { "" }
    );
    let budget = AtomicU64::new(states);
    let campaign = Campaign {
        env: &env,
        dets,
        ai_seeds,
        attack,
        immortal,
        budget: &budget,
    };
    let next = AtomicU64::new(0);
    let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let t0 = Instant::now();
    let total = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads.max(1))
            .map(|_| {
                s.spawn(|| {
                    let mut t = Tally::default();
                    let mut slot = EnvSlot::<StsGame>::new(0, 0, &sts);
                    let mut det = Detector::new();
                    let mut games = (Game::new(0), Game::new(0));
                    let mut ring = RingStore::new(1, 1);
                    while budget.load(Ordering::Relaxed) > 0 {
                        let seed = base.wrapping_add(next.fetch_add(1, Ordering::Relaxed));
                        if !StsGame::seed_allowed(seed) {
                            continue;
                        }
                        if let Err(e) = play(
                            &campaign, seed, &mut slot, &mut det, &mut games, &mut ring, &mut t,
                        ) {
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
            total.merge(h.join().expect("a leak-test thread panicked"));
        }
        total
    });
    let errors = errors.into_inner().unwrap_or_else(|e| e.into_inner());
    println!(
        "{} states ({} refused: Runic Dome or no determinizer) from {} episodes in {:.1} s; by act \
         1/2/3/4 {:?}; by level {:?}",
        total.states,
        total.refused,
        total.episodes,
        t0.elapsed().as_secs_f64(),
        &total.by_act[1..],
        total.by_level
    );
    println!(
        "  states with a non-empty raw set {}, rule off {}, END TURN exempt {}; {} plays judged, \
         {} free ({} of them read hidden state after the kill)",
        total.nonempty_raw, total.rule_off, total.exempt, total.plays, total.free, total.post_kill
    );
    println!("  verdicts: {:?}", total.verdicts);
    println!("  rule-off reasons: {:?}", total.rule_off_reasons);
    println!(
        "  {} determinized comparisons, {} disagreements",
        total.dets, total.disagreements
    );
    println!(
        "  aiRng gotcha: {} plays drew aiRng before their kill ({} of them free), {} reruns with aiRng \
         reseeded: {} membership changes, {} verdict changes",
        total.ai_plays,
        total.ai_free,
        total.ai_reruns,
        total.ai_membership_changed,
        total.ai_verdict_changed
    );
    let mut kinds: Vec<_> = total.ai_kinds.iter().collect();
    kinds.sort_by(|a, b| b.1.cmp(a.1));
    println!(
        "  aiRng plays, most frequent: {:?}",
        &kinds[..kinds.len().min(12)]
    );
    for e in &total.examples {
        println!("  DISAGREE {e}");
    }
    for e in &errors {
        println!("  episode error: {e}");
    }
    let ok = total.disagreements == 0 && total.ai_membership_changed == 0 && errors.is_empty();
    println!("{}", if ok { "PASS" } else { "FAIL" });
    Ok(ok)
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
            eprintln!("sts-freekill-leak: {e}");
            std::process::exit(2);
        }
    }
}
