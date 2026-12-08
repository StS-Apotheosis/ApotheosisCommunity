//! `sts-freekill`: the free-kill detector's replay (notes/design.md "The free-kill rule";
//! `sts_engine::free_kill`). Replays an episode input by input and prints, at every COMBAT_TURN
//! decision, the player, the monsters, the hand, the raw free-kill set, the rule-off verdict and
//! its reason, END TURN's exemption and the input taken; `--verbose` adds every legal play's
//! verdict (why it is out).
//!
//! ```text
//! sts-freekill --bridge DIR [--content MODE] [--floor F] [--verbose]
//! sts-freekill FILE [--line N] [--floor F] [--verbose]
//! ```
//!
//! - `--bridge DIR`: a golden-test run (`runs/bridge/<run>/`): `job.json`'s seed (`seed_long`),
//!   ascension, `stop` and `final_act` (absent: off, an `--act3-only` run) start a run from Neow
//!   (`Episode::run_start`, the bridge's replica), and `steps.ndjson`'s engine inputs (`input`)
//!   replay it; each step's `hash` (the replica's state after the input) is checked, so a replay
//!   that leaves the recorded run says so; `result.json`'s RNG resyncs (a Discovery hazard's) are
//!   applied after their input, as the shadow did. `--content` is the env's content mode (default
//!   `masked:implemented`, the bridge env's).
//! - `FILE`: env export lines (`sts_engine::export_line`), one episode per line (`--line N`, from
//!   1, picks one; default all), a `run` line from Neow or a spec line (its `stop` and `node`),
//!   under the line's own content.
//! - `--floor F` prints only floor F's decisions.

use std::collections::HashSet;
use std::process::ExitCode;

use sts_engine::canonical::json::hash_hex;
use sts_engine::content::ContentMask;
use sts_engine::episode::Episode;
use sts_engine::export_line::{Content, ExportLine, RunStart};
use sts_engine::free_kill::{Detector, Verdict};
use sts_engine::game::{Game, Stop};
use sts_engine::input::Input;
use sts_engine::rng::{Stream, StsRandom};
use sts_engine::settle::DecisionKind;
use sts_engine::spec::CombatSpec;
use sts_engine::trace::TraceOpts;
use sts_env::sts::StsConfig;

const USAGE: &str = "usage: sts-freekill --bridge DIR [--content MODE] [--floor F] [--verbose]\n       \
                     sts-freekill FILE [--line N] [--floor F] [--verbose]";

struct Opts {
    floor: Option<i32>,
    verbose: bool,
}

/// One episode to replay: its start, its inputs, and the recorded hash after each (bridge runs).
struct Replay {
    name: String,
    episode: Episode,
    inputs: Vec<String>,
    hashes: Vec<Option<String>>,
    /// The bridge's RNG resyncs (`result.json`'s `resyncs`): after input `n` (1-based), stream
    /// `name` takes the game's state `(s0, s1, counter)`, as the shadow did.
    resyncs: Vec<(usize, Stream, i64, i64, i32)>,
}

fn card_name(g: &Game, c: sts_engine::cards::CardRef) -> String {
    let card = &g.cards[c];
    let plus = match card.times_upgraded {
        0 => String::new(),
        1 => "+".to_string(),
        n => format!("+{n}"),
    };
    format!("{}{plus}", card.id.java_id())
}

fn play_name(g: &Game, i: Input) -> String {
    match i {
        Input::Play { hand, target } => {
            let c = card_name(g, g.player.hand[hand]);
            match target {
                Some(k) => format!("{c} -> {} (t{k})", g.mons.list[k].id.java_id()),
                None => c,
            }
        }
        other => other.to_string(),
    }
}

fn verdict_text(v: Verdict) -> String {
    match v {
        Verdict::Free => "FREE".to_string(),
        Verdict::Havoc => "Havoc (never)".to_string(),
        Verdict::NotWon(Some(k)) => format!("not won (next {})", k.protocol_name()),
        Verdict::NotWon(None) => "not won (engine error)".to_string(),
        Verdict::Hidden(r) => format!("won, hidden read: {r:?}"),
        Verdict::Changed(ch) => format!("won, {} changed", ch.name()),
        Verdict::Illegal => "illegal".to_string(),
    }
}

fn print_decision(g: &Game, det: &mut Detector, step: u64, taken: &str, o: &Opts) {
    let s = det.compute(g, false, o.verbose);
    let p = &g.player;
    println!(
        "floor {} turn {} (input {}): HP {}/{} block {} energy {}",
        g.floor_num, g.am.turn, step, p.c.hp, p.c.max_hp, p.c.block, p.energy
    );
    for (k, m) in g.mons.list.iter().enumerate() {
        if m.c.is_dead || m.escaped {
            continue;
        }
        let powers: Vec<String> =
            m.c.powers
                .iter()
                .map(|&pw| format!("{} {}", g.powers[pw].id.java_id(), g.powers[pw].amount))
                .collect();
        println!(
            "  t{k} {} {}/{} block {}{}{} [{}]",
            m.id.java_id(),
            m.c.hp,
            m.c.max_hp,
            m.c.block,
            if m.c.half_dead { " half-dead" } else { "" },
            if m.c.is_dying { " dying" } else { "" },
            powers.join(", ")
        );
    }
    let hand: Vec<String> = p
        .hand
        .iter()
        .enumerate()
        .map(|(h, &c)| format!("{h}:{}({})", card_name(g, c), g.cards[c].cost_for_turn))
        .collect();
    println!("  hand: {}", hand.join("  "));
    let potions: Vec<String> = p
        .potions
        .iter()
        .map(|q| {
            q.as_ref()
                .map_or("-".to_string(), |q| q.id.java_id().to_string())
        })
        .collect();
    println!(
        "  potions: [{}]; piles: draw {}, discard {}, exhaust {}",
        potions.join(", "),
        p.draw.len(),
        p.discard.len(),
        p.exhaust.len()
    );
    let raw: Vec<String> = det.raw.iter().map(|&i| play_name(g, i)).collect();
    println!("  raw set: {{{}}}", raw.join(", "));
    if !det.exempt.is_empty() {
        let ex: Vec<String> = det.exempt.iter().map(|&i| play_name(g, i)).collect();
        println!("  exempt (counter relics): {{{}}}", ex.join(", "));
    }
    println!(
        "  verdict: {}; END TURN exempt: {}",
        match s.rule_off {
            Some(r) => format!("rule off: {}", r.describe()),
            None => "rule on".to_string(),
        },
        if s.end_turn_exempt { "yes" } else { "no" }
    );
    if o.verbose {
        for &(i, v) in &det.verdicts {
            println!("    {} [{i}]: {}", play_name(g, i), verdict_text(v));
        }
    }
    println!("  taken: {taken}");
}

fn replay(r: &mut Replay, o: &Opts) -> Result<(), String> {
    println!("== {}", r.name);
    let mut det = Detector::new();
    let mut reported = false;
    for (i, input) in r.inputs.iter().enumerate() {
        let g = &r.episode.game;
        if r.episode.last().kind == DecisionKind::CombatTurn
            && o.floor.is_none_or(|f| f == g.floor_num)
        {
            print_decision(g, &mut det, r.episode.last().step, input, o);
        }
        r.episode
            .act(input)
            .map_err(|e| format!("input {} ({input:?}): {e}", i + 1))?;
        let mut resynced = false;
        for &(n, stream, s0, s1, counter) in &r.resyncs {
            if n == i + 1 {
                *r.episode.game.rng.get_mut(stream) = StsRandom::from_state(s0, s1, counter);
                resynced = true;
            }
        }
        if resynced {
            r.episode.redump();
        }
        if let Some(Some(want)) = r.hashes.get(i) {
            let got = hash_hex(r.episode.last().hash());
            if &got != want && !reported {
                println!(
                    "!! the replay left the recorded run after input {} ({input}): hash {got}, \
                     recorded {want}",
                    i + 1
                );
                reported = true;
            }
        }
    }
    println!(
        "== end: {} after {} inputs{}",
        r.episode.last().kind.protocol_name(),
        r.inputs.len(),
        if reported {
            ""
        } else if r.hashes.iter().any(Option::is_some) {
            " (every recorded hash matched)"
        } else {
            ""
        }
    );
    Ok(())
}

fn bridge(dir: &str, content: &str) -> Result<Replay, String> {
    let read = |f: &str| {
        std::fs::read_to_string(format!("{dir}/{f}")).map_err(|e| format!("{dir}/{f}: {e}"))
    };
    let job: serde_json::Value =
        serde_json::from_str(&read("job.json")?).map_err(|e| format!("job.json: {e}"))?;
    let seed = job["seed_long"].as_i64().ok_or("job.json: no seed_long")?;
    let ascension = job["ascension"].as_i64().ok_or("job.json: no ascension")? as i32;
    let stop = Stop::from_protocol_name(job["stop"].as_str().unwrap_or("act_end"))
        .ok_or("job.json: bad stop")?;
    let final_act = job["final_act"].as_bool().unwrap_or(false);
    let mask = StsConfig::parse_content(content)?;
    let run = RunStart {
        seed,
        ascension,
        survival: false,
        final_act,
        class: sts_engine::generated::enums::PlayerClass::Ironclad,
    };
    let episode = Episode::run_start(&run, mask.as_deref(), stop, TraceOpts::NONE)
        .map_err(|e| e.to_string())?;
    let mut inputs = Vec::new();
    let mut hashes = Vec::new();
    for (n, line) in read("steps.ndjson")?.lines().enumerate() {
        let v: serde_json::Value =
            serde_json::from_str(line).map_err(|e| format!("steps.ndjson:{}: {e}", n + 1))?;
        inputs.push(
            v["input"]
                .as_str()
                .ok_or_else(|| format!("steps.ndjson:{}: no input", n + 1))?
                .to_string(),
        );
        hashes.push(v["hash"].as_str().map(str::to_string));
    }
    // The shadow's RNG resyncs after a frame-time hazard (Discovery; `sts_bridge.agent`).
    let mut resyncs = Vec::new();
    if let Ok(text) = std::fs::read_to_string(format!("{dir}/result.json")) {
        let res: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("result.json: {e}"))?;
        for x in res["resyncs"].as_array().into_iter().flatten() {
            let name = x["stream"]
                .as_str()
                .ok_or("result.json: resync without a stream")?;
            let stream = Stream::ALL
                .into_iter()
                .find(|s| s.java_name() == name)
                .ok_or_else(|| format!("result.json: no stream {name:?}"))?;
            let g = &x["game"];
            let n = x["input"]
                .as_u64()
                .ok_or("result.json: resync without an input")? as usize;
            resyncs.push((
                n,
                stream,
                g[0].as_i64().ok_or("result.json: bad game state")?,
                g[1].as_i64().ok_or("result.json: bad game state")?,
                g[2].as_i64().ok_or("result.json: bad game state")? as i32,
            ));
        }
    }
    Ok(Replay {
        name: format!(
            "{dir}: seed {seed}, A{ascension}, stop {}, final_act {final_act}, content {content}",
            stop.protocol_name()
        ),
        episode,
        inputs,
        hashes,
        resyncs,
    })
}

fn export_line(n: usize, text: &str) -> Result<Replay, String> {
    let line = ExportLine::parse(text).map_err(|e| format!("line {n}: {}", e.message))?;
    let mask: Option<ContentMask> = match &line.content {
        Content::Exact => None,
        Content::Masked { bits } => {
            Some(ContentMask::from_base64(bits).map_err(|e| format!("line {n}: {e}"))?)
        }
    };
    let episode = match &line.run {
        Some(run) => Episode::run_start(run, mask.as_ref(), line.stop, TraceOpts::NONE),
        None => {
            let spec = CombatSpec::from_json(&line.spec).map_err(|e| format!("line {n}: {e}"))?;
            Episode::scenario_in(&spec, mask.as_ref(), TraceOpts::NONE)
        }
    }
    .map_err(|e| format!("line {n}: {e}"))?;
    Ok(Replay {
        name: format!("line {n}"),
        episode,
        hashes: vec![None; line.inputs.len()],
        resyncs: Vec::new(),
        inputs: line.inputs,
    })
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut o = Opts {
        floor: None,
        verbose: false,
    };
    let (mut bridge_dir, mut file, mut content, mut pick) =
        (None, None, "masked:implemented".to_string(), None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || {
            it.next()
                .cloned()
                .ok_or(format!("{a} needs a value\n{USAGE}"))
        };
        match a.as_str() {
            "--bridge" => bridge_dir = Some(val()?),
            "--content" => content = val()?,
            "--floor" => o.floor = Some(val()?.parse().map_err(|e| format!("--floor: {e}"))?),
            "--line" => {
                pick = Some(
                    val()?
                        .parse::<usize>()
                        .map_err(|e| format!("--line: {e}"))?,
                )
            }
            "--verbose" => o.verbose = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            f if !f.starts_with('-') && file.is_none() => file = Some(f.to_string()),
            other => return Err(format!("unknown argument {other:?}\n{USAGE}")),
        }
    }
    match (bridge_dir, file) {
        (Some(d), None) => replay(&mut bridge(&d, &content)?, &o),
        (None, Some(f)) => {
            let text = std::fs::read_to_string(&f).map_err(|e| format!("{f}: {e}"))?;
            let mut seen = HashSet::new();
            for (i, l) in text
                .lines()
                .enumerate()
                .filter(|(_, l)| !l.trim().is_empty())
            {
                let n = i + 1;
                if pick.is_some_and(|p| p != n) || !seen.insert(n) {
                    continue;
                }
                replay(&mut export_line(n, l)?, &o)?;
            }
            Ok(())
        }
        _ => Err(USAGE.to_string()),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("sts-freekill: {e}");
            ExitCode::FAILURE
        }
    }
}
