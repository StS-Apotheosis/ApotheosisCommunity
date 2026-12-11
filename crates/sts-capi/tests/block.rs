//! The C ABI against the canonical state it copies: along played runs, every block field equals
//! the same field of the canonical JSON the episode writes, and failures leave the episode as
//! it was. Run with `cargo test --profile opt -p sts-capi`.

use std::ffi::{CString, c_char};

use sts_capi::*;
use sts_engine::canonical::json::{Value, parse};

/// A run of `seed` played by a fixed pseudo-random legal input at each decision, as handles.
struct Walk {
    ep: *mut StsEpisode,
    rng: u64,
}

impl Walk {
    fn new(seed: i64) -> Walk {
        let stop = CString::new("none").unwrap();
        let ep = unsafe {
            sts_episode_new(
                seed,
                20,
                std::ptr::null(),
                stop.as_ptr(),
                true,
                std::ptr::null(),
            )
        };
        assert!(!ep.is_null(), "{}", last_error());
        Walk {
            ep,
            rng: seed as u64 | 1,
        }
    }

    fn legal(&self) -> Vec<String> {
        let mut buf = vec![0u8; 1 << 16];
        let n = unsafe { sts_episode_legal(self.ep, buf.as_mut_ptr() as *mut c_char, buf.len()) };
        String::from_utf8(buf[..n as usize].to_vec())
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect()
    }

    fn pick(&mut self) -> Option<String> {
        let legal = self.legal();
        if legal.is_empty() {
            return None;
        }
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        let ends: Vec<&String> = legal.iter().filter(|s| s.as_str() != "end").collect();
        let pool = if ends.is_empty() {
            legal.iter().collect()
        } else {
            ends
        };
        Some(pool[(self.rng % pool.len() as u64) as usize].clone())
    }

    fn state(&self) -> Value {
        let n =
            unsafe { sts_episode_state_json(self.ep, std::ptr::null(), std::ptr::null_mut(), 0) };
        let mut buf = vec![0u8; n as usize];
        let m = unsafe {
            sts_episode_state_json(
                self.ep,
                std::ptr::null(),
                buf.as_mut_ptr() as *mut c_char,
                buf.len(),
            )
        };
        assert_eq!(n, m);
        parse(std::str::from_utf8(&buf).unwrap()).unwrap()
    }
}

impl Drop for Walk {
    fn drop(&mut self) {
        unsafe { sts_episode_free(self.ep) };
    }
}

fn last_error() -> String {
    let mut buf = vec![0u8; 4096];
    let n = unsafe { sts_last_error(buf.as_mut_ptr() as *mut c_char, buf.len()) };
    String::from_utf8_lossy(&buf[..n as usize]).into_owned()
}

fn name(id: u32) -> String {
    let mut buf = vec![0u8; 256];
    let n = unsafe { sts_name(id, buf.as_mut_ptr() as *mut c_char, buf.len()) };
    assert!(n >= 0, "name id {id}: {}", last_error());
    String::from_utf8(buf[..n as usize].to_vec()).unwrap()
}

fn new_block() -> Box<StsStateBlock> {
    // SAFETY: an all-zero block is a valid value (integers only).
    unsafe { Box::new(std::mem::zeroed()) }
}

fn as_bytes(b: &mut StsStateBlock) -> (*mut u8, usize) {
    (
        b as *mut StsStateBlock as *mut u8,
        std::mem::size_of::<StsStateBlock>(),
    )
}

fn int(v: &Value, path: &[&str]) -> i64 {
    let mut x = v;
    for k in path {
        x = x.get(k).unwrap_or_else(|| panic!("no {path:?}"));
    }
    x.as_i64().unwrap()
}

fn str_or_empty(v: &Value) -> String {
    v.as_str().unwrap_or("").to_string()
}

fn ords(v: &Value) -> Vec<i32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().map_or(-1, |o| o as i32))
        .collect()
}

fn pile(p: &StsPile) -> Vec<i32> {
    p.ord[..p.n as usize].to_vec()
}

fn pile_of(a: &[i32], n: u32) -> Vec<i32> {
    a[..n as usize].to_vec()
}

/// The protocol text of a parsed legal input, rebuilt through the engine's own `Input`.
fn legal_text(l: &StsLegal) -> String {
    use sts_engine::input::Input;
    let a = || usize::try_from(l.a).unwrap();
    let t = || usize::try_from(l.b).ok();
    let input = match l.verb {
        v if v == StsVerb::Play as u32 => Input::Play {
            hand: a(),
            target: t(),
        },
        v if v == StsVerb::End as u32 => Input::End,
        v if v == StsVerb::PickHand as u32 => Input::PickHand(a()),
        v if v == StsVerb::PickGrid as u32 => Input::PickGrid(a()),
        v if v == StsVerb::PickChoice as u32 => Input::PickChoice(a()),
        v if v == StsVerb::Confirm as u32 => Input::Confirm,
        v if v == StsVerb::Skip as u32 => Input::Skip,
        v if v == StsVerb::Potion as u32 => Input::Potion {
            slot: a(),
            target: t(),
        },
        v if v == StsVerb::DiscardPotion as u32 => Input::DiscardPotion(a()),
        v if v == StsVerb::Opt as u32 => Input::Opt(a()),
        v if v == StsVerb::AutoWin as u32 => Input::AutoWin,
        v => panic!("verb {v}"),
    };
    input.to_string()
}

/// The block's fields that have a canonical twin, checked against `st`.
fn check(b: &StsStateBlock, st: &Value, legal: &[String], at: &str) {
    assert_eq!(b.header.magic, STS_BLOCK_MAGIC);
    assert_eq!(b.header.layout_hash, sts_layout_hash());
    let p = st.get("player").unwrap();
    assert_eq!(b.player.hp as i64, int(p, &["hp"]), "{at}");
    assert_eq!(b.player.max_hp as i64, int(p, &["max_hp"]), "{at}");
    assert_eq!(b.player.gold as i64, int(p, &["gold"]), "{at}");
    assert_eq!(b.player.energy as i64, int(p, &["energy"]), "{at}");
    assert_eq!(b.player.block as i64, int(p, &["block"]), "{at}");
    for (k, got) in [
        ("master_deck", &b.player.master_deck),
        ("hand", &b.player.hand),
        ("draw", &b.player.draw),
        ("discard", &b.player.discard),
        ("exhaust", &b.player.exhaust),
        ("limbo", &b.player.limbo),
    ] {
        assert_eq!(pile(got), ords(p.get(k).unwrap()), "{at} player.{k}");
    }
    let powers = p.get("powers").unwrap().as_array().unwrap();
    assert_eq!(b.player.n_powers as usize, powers.len(), "{at}");
    for (i, pw) in powers.iter().enumerate() {
        assert_eq!(
            name(b.player.powers[i].id),
            str_or_empty(pw.get("id").unwrap()),
            "{at}"
        );
        assert_eq!(
            b.player.powers[i].amount as i64,
            int(pw, &["amount"]),
            "{at}"
        );
    }
    let relics = p.get("relics").unwrap().as_array().unwrap();
    assert_eq!(b.player.n_relics as usize, relics.len());
    for (i, r) in relics.iter().enumerate() {
        assert_eq!(
            name(b.player.relics[i].id),
            str_or_empty(r.get("id").unwrap()),
            "{at}"
        );
        assert_eq!(
            b.player.relics[i].counter as i64,
            int(r, &["counter"]),
            "{at}"
        );
    }
    let potions = p.get("potions").unwrap().as_array().unwrap();
    for (i, s) in potions.iter().enumerate() {
        let want = s.get("id").map(str_or_empty).unwrap_or_default();
        assert_eq!(name(b.player.potions[i]), want, "{at} potion {i}");
    }
    let cards = st.get("cards").unwrap().as_array().unwrap();
    assert_eq!(b.n_cards as usize, cards.len(), "{at}");
    for (i, c) in cards.iter().enumerate() {
        assert_eq!(
            name(b.cards[i].id),
            str_or_empty(c.get("id").unwrap()),
            "{at} card {i}"
        );
        assert_eq!(
            b.cards[i].times_upgraded as i64,
            int(c, &["times_upgraded"]),
            "{at}"
        );
        assert_eq!(
            b.cards[i].cost_for_turn as i64,
            int(c, &["cost_for_turn"]),
            "{at}"
        );
    }
    let mons = st.get("monsters").unwrap().as_array().unwrap();
    assert_eq!(b.n_monsters as usize, mons.len(), "{at}");
    for (i, m) in mons.iter().enumerate() {
        let got = &b.monsters[i];
        assert_eq!(name(got.id), str_or_empty(m.get("id").unwrap()), "{at}");
        assert_eq!(got.hp as i64, int(m, &["hp"]), "{at}");
        assert_eq!(got.block as i64, int(m, &["block"]), "{at}");
        assert_eq!(got.next_move as i64, int(m, &["next_move"]), "{at}");
        assert_eq!(
            got.n_powers as usize,
            m.get("powers").unwrap().as_array().unwrap().len()
        );
    }
    let rng = st.get("rng").unwrap().as_object().unwrap();
    for (i, (k, s)) in rng.iter().enumerate() {
        assert_eq!(name(b.rng[i].name), *k, "{at}");
        if let Some(a) = s.as_array() {
            let want: Vec<i64> = a.iter().map(|x| x.as_i64().unwrap()).collect();
            assert_eq!(
                vec![b.rng[i].s0, b.rng[i].s1, b.rng[i].counter],
                want,
                "{at} rng {k}"
            );
        }
    }
    let run = st.get("run").unwrap();
    assert_eq!(b.run.floor as i64, int(run, &["floor"]), "{at}");
    assert_eq!(b.run.act as i64, int(run, &["act"]), "{at}");
    let ui = st.get("ui").unwrap();
    assert_eq!(
        name(b.ui.screen),
        str_or_empty(ui.get("screen").unwrap()),
        "{at}"
    );
    assert_eq!(b.ui.shop_present == 1, ui.get("shop").is_some(), "{at}");
    assert_eq!(b.ui.grid_present == 1, ui.get("grid").is_some(), "{at}");
    if let Some(c) = ui.get("combat_reward") {
        let items = c.get("rewards").unwrap().as_array().unwrap();
        assert_eq!(b.ui.n_rewards as usize, items.len(), "{at}");
        for (i, it) in items.iter().enumerate() {
            let got = &b.ui.rewards[i];
            assert_eq!(
                name(got.kind),
                str_or_empty(it.get("type").unwrap()),
                "{at}"
            );
            assert_eq!(
                name(got.relic),
                str_or_empty(it.get("relic").unwrap()),
                "{at}"
            );
            assert_eq!(
                name(got.potion),
                str_or_empty(it.get("potion").unwrap()),
                "{at}"
            );
            assert_eq!(got.gold as i64, int(it, &["gold"]), "{at}");
        }
    }
    if let Some(s) = ui.get("shop") {
        assert_eq!(
            pile_of(&b.ui.shop_colored, b.ui.n_shop_colored),
            ords(s.get("colored_cards").unwrap())
        );
        assert_eq!(
            pile_of(&b.ui.shop_colorless, b.ui.n_shop_colorless),
            ords(s.get("colorless_cards").unwrap())
        );
        for (key, got, n) in [
            ("relics", &b.ui.shop_relics, b.ui.n_shop_relics),
            ("potions", &b.ui.shop_potions, b.ui.n_shop_potions),
        ] {
            let items = s.get(key).unwrap().as_array().unwrap();
            assert_eq!(n as usize, items.len(), "{at} shop {key}");
            for (i, it) in items.iter().enumerate() {
                assert_eq!(name(got[i].id), str_or_empty(it.get("id").unwrap()), "{at}");
                assert_eq!(got[i].price as i64, int(it, &["price"]), "{at}");
                assert_eq!(
                    got[i].is_purchased == 1,
                    it.get("is_purchased").unwrap().as_bool().unwrap()
                );
            }
        }
    }
    let room = st.get("room").unwrap();
    assert_eq!(
        name(b.room.class),
        str_or_empty(room.get("class").unwrap()),
        "{at}"
    );
    match room.get("event").filter(|e| !e.is_null()) {
        Some(e) => {
            assert_eq!(
                name(b.room.event_class),
                str_or_empty(e.get("class").unwrap()),
                "{at}"
            );
            assert_eq!(
                b.room.event_screen_num as i64,
                int(e, &["screen_num"]),
                "{at}"
            );
        }
        None => assert_eq!(b.room.event_present, 0, "{at}"),
    }
    assert_eq!(b.n_legal as usize, legal.len(), "{at}");
    for (i, s) in legal.iter().enumerate() {
        assert_eq!(legal_text(&b.legal[i]), *s, "{at} legal[{i}]");
    }
}

#[test]
fn every_block_matches_the_canonical_state_along_played_runs() {
    let mut block = new_block();
    let mut kinds = std::collections::BTreeSet::new();
    for seed in 1..=6 {
        let mut w = Walk::new(seed);
        let (out, cap) = as_bytes(&mut block);
        assert_eq!(
            unsafe { sts_episode_fill(w.ep, out, cap) },
            cap as i64,
            "{}",
            last_error()
        );
        check(
            &block,
            &w.state(),
            &w.legal(),
            &format!("seed {seed} start"),
        );
        for step in 0..1500 {
            let Some(input) = w.pick() else { break };
            let (out, cap) = as_bytes(&mut block);
            let n = unsafe { sts_episode_act(w.ep, input.as_ptr(), input.len(), out, cap) };
            assert_eq!(
                n,
                cap as i64,
                "seed {seed} step {step} {input}: {}",
                last_error()
            );
            kinds.insert(name(block.header.kind));
            check(
                &block,
                &w.state(),
                &w.legal(),
                &format!("seed {seed} step {step} {input}"),
            );
        }
    }
    for k in ["COMBAT_TURN", "MAP", "COMBAT_REWARD", "CARD_REWARD"] {
        assert!(kinds.contains(k), "the walks never reached {k}: {kinds:?}");
    }
}

/// Five whole runs a bot played from Neow at Ascension 20 with the final act (tests/data/runs.txt:
/// `seed <long>`, then the run's inputs): every block along them matches the canonical state.
#[test]
fn every_block_matches_the_canonical_state_along_recorded_runs() {
    let text = include_str!("data/runs.txt");
    let mut block = new_block();
    let mut w: Option<Walk> = None;
    let (mut runs, mut steps) = (0, 0);
    for line in text.lines() {
        if let Some(seed) = line.strip_prefix("seed ") {
            w = Some(Walk::new(seed.parse().unwrap()));
            runs += 1;
            continue;
        }
        let w = w.as_ref().expect("a seed line first");
        let (out, cap) = as_bytes(&mut block);
        let n = unsafe { sts_episode_act(w.ep, line.as_ptr(), line.len(), out, cap) };
        assert_eq!(
            n,
            cap as i64,
            "run {runs} step {steps} {line}: {}",
            last_error()
        );
        check(
            &block,
            &w.state(),
            &w.legal(),
            &format!("run {runs} step {steps} {line}"),
        );
        steps += 1;
    }
    assert_eq!((runs, steps), (5, 6459));
    assert_eq!(name(block.header.kind), "TERMINAL");
}

/// A recorded Greedy run (sts-trace Greedy5M-001 p09, game 11389671144122145140; the env's
/// inputs, tests/data/long_fight_run.txt) whose Reptomancer fight lists 25 monsters, the dead
/// daggers included: every step fills a block, and the room's list is copied whole.
#[test]
fn a_respawners_long_fight_fits_the_block() {
    let text = include_str!("data/long_fight_run.txt");
    let mut lines = text.lines();
    let seed = lines.next().unwrap().strip_prefix("seed ").unwrap();
    let w = Walk::new(seed.parse().unwrap());
    let mut block = new_block();
    let (mut steps, mut most) = (0, 0);
    for line in lines {
        let (out, cap) = as_bytes(&mut block);
        let n = unsafe { sts_episode_act(w.ep, line.as_ptr(), line.len(), out, cap) };
        assert_eq!(n, cap as i64, "step {steps} {line}: {}", last_error());
        if block.n_monsters > most {
            most = block.n_monsters;
            check(
                &block,
                &w.state(),
                &w.legal(),
                &format!("step {steps} {line}"),
            );
        }
        steps += 1;
    }
    assert_eq!((steps, most), (2047, 25));
}

/// A recorded Greedy run (sts-trace Greedy5M-001 p16, game 15708406830410485833; the env's
/// inputs, tests/data/long_exhaust_run.txt) whose act-4 fight loops Corruption and Dead Branch
/// until the run's 3000-input cap: the exhaust pile reaches 725 cards and the state 771, past
/// ABI 2's 256 and 384. Every step fills a block, and the piles are copied whole.
#[test]
fn a_loop_that_exhausts_hundreds_of_cards_fits_the_block() {
    let text = include_str!("data/long_exhaust_run.txt");
    let mut lines = text.lines();
    let seed = lines.next().unwrap().strip_prefix("seed ").unwrap();
    let w = Walk::new(seed.parse().unwrap());
    let mut block = new_block();
    let (mut steps, mut most, mut cards) = (0, 0, 0);
    for line in lines {
        let (out, cap) = as_bytes(&mut block);
        let n = unsafe { sts_episode_act(w.ep, line.as_ptr(), line.len(), out, cap) };
        assert_eq!(n, cap as i64, "step {steps} {line}: {}", last_error());
        cards = cards.max(block.n_cards);
        if block.player.exhaust.n > most {
            most = block.player.exhaust.n;
            if most % 100 == 0 || most == 257 {
                check(
                    &block,
                    &w.state(),
                    &w.legal(),
                    &format!("step {steps} {line}"),
                );
            }
        }
        steps += 1;
    }
    check(&block, &w.state(), &w.legal(), "the last step");
    assert_eq!((steps, most, cards), (3000, 725, 771));
}

#[test]
fn an_illegal_input_is_refused_and_changes_nothing() {
    let w = Walk::new(3);
    let before = hash(&w);
    let bad = "play 99 t9";
    let n = unsafe { sts_episode_act(w.ep, bad.as_ptr(), bad.len(), std::ptr::null_mut(), 0) };
    assert_eq!(n, StsStatus::IllegalInput as i64);
    assert!(last_error().contains("illegal_input"), "{}", last_error());
    assert_eq!(hash(&w), before);
    assert_eq!(unsafe { sts_episode_step(w.ep) }, 0);
}

fn hash(w: &Walk) -> u64 {
    let mut h = 0u64;
    assert_eq!(
        unsafe { sts_episode_hash(w.ep, &mut h) },
        StsStatus::Ok,
        "{}",
        last_error()
    );
    h
}

/// After a step panicked, every entry point that takes the handle refuses it by name, rather
/// than read a half-updated game.
#[test]
fn a_broken_handle_is_refused_by_every_entry_point() {
    let w = Walk::new(4);
    let input = w.legal()[0].clone();
    unsafe { poison_for_test(w.ep) };
    let panic = StsStatus::Panic as i64;
    let refused = || assert!(last_error().contains("unusable"), "{}", last_error());
    let mut block = new_block();
    let (out, cap) = as_bytes(&mut block);
    assert_eq!(unsafe { sts_episode_fill(w.ep, out, cap) }, panic);
    refused();
    let n = unsafe { sts_episode_act(w.ep, input.as_ptr(), input.len(), out, cap) };
    assert_eq!(n, panic);
    refused();
    let mut buf = vec![0u8; 1 << 16];
    let text = buf.as_mut_ptr() as *mut c_char;
    let n = unsafe { sts_episode_state_json(w.ep, std::ptr::null(), text, buf.len()) };
    assert_eq!(n, panic);
    refused();
    assert_eq!(unsafe { sts_episode_legal(w.ep, text, buf.len()) }, panic);
    refused();
    assert_eq!(unsafe { sts_episode_step(w.ep) }, panic);
    refused();
    let mut h = 7u64;
    assert_eq!(unsafe { sts_episode_hash(w.ep, &mut h) }, StsStatus::Panic);
    assert_eq!(h, 7, "a refused hash leaves its output untouched");
    refused();
    let stream = CString::new("cardRng").unwrap();
    let s = unsafe { sts_episode_set_rng(w.ep, stream.as_ptr(), 1, 2, 3) };
    assert_eq!(s, StsStatus::Panic);
    refused();
    assert!(unsafe { sts_episode_copy(w.ep) }.is_null());
    refused();
}

#[test]
fn a_short_or_misaligned_buffer_is_refused_by_name() {
    let w = Walk::new(3);
    let mut buf = vec![0u64; sts_block_size() / 8 + 1];
    let out = buf.as_mut_ptr() as *mut u8;
    let short = unsafe { sts_episode_fill(w.ep, out, sts_block_size() - 1) };
    assert_eq!(short, StsStatus::Buffer as i64);
    assert!(last_error().contains("bytes"), "{}", last_error());
    let skewed = unsafe { sts_episode_fill(w.ep, out.add(4), sts_block_size()) };
    assert_eq!(skewed, StsStatus::Buffer as i64);
}

#[test]
fn a_copy_steps_apart_from_its_original() {
    let mut w = Walk::new(5);
    let copy = unsafe { sts_episode_copy(w.ep) };
    let input = w.pick().unwrap();
    let n = unsafe { sts_episode_act(w.ep, input.as_ptr(), input.len(), std::ptr::null_mut(), 0) };
    assert_eq!(n, 0, "{}", last_error());
    assert_eq!(unsafe { sts_episode_step(copy) }, 0);
    assert_eq!(unsafe { sts_episode_step(w.ep) }, 1);
    unsafe { sts_episode_free(copy) };
}

#[test]
fn a_part_of_the_state_is_written_by_its_path() {
    let w = Walk::new(2);
    let whole = w.state();
    let path = CString::new("player.relics").unwrap();
    let mut buf = vec![0u8; 1 << 16];
    let n = unsafe {
        sts_episode_state_json(
            w.ep,
            path.as_ptr(),
            buf.as_mut_ptr() as *mut c_char,
            buf.len(),
        )
    };
    let part = parse(std::str::from_utf8(&buf[..n as usize]).unwrap()).unwrap();
    assert_eq!(&part, whole.get("player").unwrap().get("relics").unwrap());
    let nowhere = CString::new("player.nowhere").unwrap();
    let n = unsafe { sts_episode_state_json(w.ep, nowhere.as_ptr(), std::ptr::null_mut(), 0) };
    assert_eq!(n, StsStatus::BadArgument as i64);
}

#[test]
fn the_engine_vocabularies_have_name_ids_from_the_start() {
    let count = sts_name_count();
    assert!(count > 500, "only {count} names");
    assert_eq!(name(0), "");
    let mut buf = [0u8; 8];
    assert_eq!(
        unsafe { sts_name(u32::MAX, buf.as_mut_ptr() as *mut c_char, 8) },
        StsStatus::BadArgument as i64
    );
}

#[test]
fn the_layout_json_names_the_root_and_its_size() {
    let n = unsafe { sts_layout_json(std::ptr::null_mut(), 0) };
    let mut buf = vec![0u8; n as usize];
    unsafe { sts_layout_json(buf.as_mut_ptr() as *mut c_char, buf.len()) };
    let v = parse(std::str::from_utf8(&buf).unwrap()).unwrap();
    assert_eq!(v.get("root").unwrap().as_str(), Some("StsStateBlock"));
    assert_eq!(
        v.get("size").unwrap().as_i64(),
        Some(sts_block_size() as i64)
    );
    assert_eq!(
        sts_engine::canonical::json::fnv1a64(&buf),
        sts_layout_hash()
    );
}

/// The committed header declares every exported function (regenerate it with cbindgen after a
/// change: cbindgen.toml).
#[test]
fn the_header_declares_every_exported_function() {
    let src = [include_str!("../src/lib.rs"), include_str!("../src/env.rs")].concat();
    let header = include_str!("../include/sts_engine.h");
    let mut found = 0;
    for line in src.lines() {
        if let Some(rest) = line.split("extern \"C\" fn ").nth(1) {
            let name = rest.split('(').next().unwrap();
            assert!(
                header.contains(&format!("{name}(")),
                "{name} is not in include/sts_engine.h"
            );
            found += 1;
        }
    }
    assert!(found >= 25, "only {found} exported functions found");
}

/// The reference episode of a walk: the same run, stepped by `act`, whose state is written at
/// every decision and filled into a block through the canonical state ([`fill`]).
fn reference(seed: i64) -> sts_engine::episode::Episode {
    let run = sts_engine::export_line::RunStart {
        seed,
        ascension: 20,
        survival: false,
        final_act: true,
        class: sts_env::sts::parse_character("ironclad").unwrap(),
    };
    let mask = sts_env::sts::StsConfig::parse_content("masked:implemented").unwrap();
    sts_engine::episode::Episode::run_start(
        &run,
        mask.as_deref(),
        sts_engine::game::Stop::Never,
        sts_engine::trace::TraceOpts::NONE,
    )
    .unwrap()
}

/// The handle's block (filled from the game, its state never written) is the reference's block
/// (filled from the canonical state), byte for byte.
fn same_block(w: &Walk, r: &sts_engine::episode::Episode, at: &str) {
    let mut direct = new_block();
    let (out, cap) = as_bytes(&mut direct);
    assert_eq!(
        unsafe { sts_episode_fill(w.ep, out, cap) },
        cap as i64,
        "{at}: {}",
        last_error()
    );
    let mut canonical = new_block();
    fill(r.last(), &mut canonical).unwrap_or_else(|e| panic!("{at}: {e}"));
    let (a, n) = as_bytes(&mut direct);
    let (b, _) = as_bytes(&mut canonical);
    let (a, b) = unsafe {
        (
            std::slice::from_raw_parts(a, n),
            std::slice::from_raw_parts(b, n),
        )
    };
    if a != b {
        let i = a.iter().zip(b).position(|(x, y)| x != y).unwrap();
        panic!("{at}: the blocks differ first at byte {i}");
    }
}

/// Along the six walks and the five recorded runs, a handle that never writes its state (`act`
/// fills the block from the game) gives the block the canonical path gives, byte for byte.
#[test]
fn the_block_from_the_game_is_the_block_from_the_canonical_state() {
    let mut steps = 0;
    for seed in 1..=6 {
        let mut w = Walk::new(seed);
        let mut r = reference(seed);
        same_block(&w, &r, &format!("seed {seed} start"));
        for step in 0..1500 {
            let Some(input) = w.pick() else { break };
            let n = unsafe {
                sts_episode_act(w.ep, input.as_ptr(), input.len(), std::ptr::null_mut(), 0)
            };
            assert_eq!(n, 0, "{}", last_error());
            r.act(&input).unwrap();
            same_block(&w, &r, &format!("seed {seed} step {step} {input}"));
            steps += 1;
        }
    }
    let text = include_str!("data/runs.txt");
    let mut cur: Option<(Walk, sts_engine::episode::Episode)> = None;
    let mut recorded = 0;
    for line in text.lines() {
        if let Some(seed) = line.strip_prefix("seed ") {
            let seed: i64 = seed.parse().unwrap();
            cur = Some((Walk::new(seed), reference(seed)));
            continue;
        }
        let (w, r) = cur.as_mut().expect("a seed line first");
        let n =
            unsafe { sts_episode_act(w.ep, line.as_ptr(), line.len(), std::ptr::null_mut(), 0) };
        assert_eq!(n, 0, "{}", last_error());
        r.act(line).unwrap();
        same_block(w, r, &format!("recorded step {recorded} {line}"));
        recorded += 1;
    }
    assert_eq!(recorded, 6459);
    assert!(steps >= 500, "{steps} walk steps");
}

/// After `act` the state is written on first read, and is the state `act` with the state
/// written gives, hash included.
#[test]
fn the_state_written_late_is_the_state_written_at_once() {
    let mut w = Walk::new(8);
    let mut r = reference(8);
    for step in 0..300 {
        let Some(input) = w.pick() else { break };
        let n =
            unsafe { sts_episode_act(w.ep, input.as_ptr(), input.len(), std::ptr::null_mut(), 0) };
        assert_eq!(n, 0, "{}", last_error());
        r.act(&input).unwrap();
        // Read the state every seventh step only: the others are never written.
        if step % 7 == 0 {
            assert_eq!(hash(&w), r.last().hash(), "step {step}");
            assert_eq!(w.state(), r.last().state, "step {step}");
        }
    }
}
