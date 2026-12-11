//! The view (ABI 3 and later) against the block and the canonical state: along played and recorded
//! runs the view's block is `sts_episode_fill`'s byte for byte, a region's generation moves
//! exactly when its bytes do, the event's fields are the JSON path's, and a view belongs to one
//! handle. Run with `cargo test --profile opt -p sts-capi`.

use std::ffi::{CString, c_char};

use sts_capi::*;
use sts_engine::canonical::json::{Value, parse};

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
        text(|p, cap| unsafe { sts_episode_legal(self.ep, p, cap) })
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

    fn act(&self, input: &str) {
        let n = unsafe {
            sts_episode_act(
                self.ep,
                input.as_ptr(),
                input.len(),
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(n, 0, "{input}: {}", last_error());
    }

    fn view(&self) -> &'static StsView {
        let v = unsafe { sts_episode_view(self.ep) };
        assert!(!v.is_null(), "{}", last_error());
        unsafe { &*v }
    }

    fn json(&self, path: &str) -> Value {
        let path = CString::new(path).unwrap();
        parse(&text(|p, cap| unsafe {
            sts_episode_state_json(self.ep, path.as_ptr(), p, cap)
        }))
        .unwrap()
    }
}

impl Drop for Walk {
    fn drop(&mut self) {
        unsafe { sts_episode_free(self.ep) };
    }
}

fn text(f: impl Fn(*mut c_char, usize) -> i64) -> String {
    let n = f(std::ptr::null_mut(), 0);
    assert!(n >= 0, "{}", last_error());
    let mut buf = vec![0u8; n as usize];
    assert_eq!(f(buf.as_mut_ptr() as *mut c_char, buf.len()), n);
    String::from_utf8(buf).unwrap()
}

fn last_error() -> String {
    let mut buf = vec![0u8; 4096];
    let n = unsafe { sts_last_error(buf.as_mut_ptr() as *mut c_char, buf.len()) };
    String::from_utf8_lossy(&buf[..n as usize]).into_owned()
}

fn name(id: u32) -> String {
    text(|p, cap| unsafe { sts_name(id, p, cap) })
}

fn bytes<T>(x: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(x as *const T as *const u8, std::mem::size_of::<T>()) }
}

fn concat(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

/// Each region's bytes, in [`StsRegion`] order.
fn regions(v: &StsView) -> Vec<Vec<u8>> {
    let b = &v.block;
    vec![
        bytes(&b.header).to_vec(),
        bytes(&b.run).to_vec(),
        bytes(&b.rng).to_vec(),
        bytes(&b.player).to_vec(),
        concat(&[bytes(&b.n_monsters), bytes(&b.monsters)]),
        concat(&[bytes(&b.n_cards), bytes(&b.cards)]),
        bytes(&b.ui).to_vec(),
        bytes(&b.room).to_vec(),
        concat(&[bytes(&b.n_legal), bytes(&b.legal)]),
        bytes(&v.event).to_vec(),
    ]
}

fn filled(w: &Walk) -> Box<StsStateBlock> {
    let mut b: Box<StsStateBlock> = unsafe { Box::new(std::mem::zeroed()) };
    let n = unsafe {
        sts_episode_fill(
            w.ep,
            &mut *b as *mut StsStateBlock as *mut u8,
            sts_block_size(),
        )
    };
    assert_eq!(n, sts_block_size() as i64, "{}", last_error());
    b
}

fn tag_of(v: Option<&Value>) -> (u32, i64) {
    match v {
        None => (StsFieldTag::Absent as u32, 0),
        Some(Value::Null) => (StsFieldTag::Null as u32, 0),
        Some(x) => (StsFieldTag::Value as u32, x.as_i64().unwrap_or(-7)),
    }
}

/// The view's event fields against `room.event.f` as JSON.
fn check_event(w: &Walk, v: &StsView, at: &str) {
    let e = &v.event;
    assert_eq!(e.present, v.block.room.event_present, "{at}");
    if e.present == 0 {
        assert_eq!(bytes(e), bytes(&StsEventFields::default()), "{at}");
        return;
    }
    let f = w.json("room.event.f");
    let (t, n) = tag_of(f.get("screenNum"));
    assert_eq!(e.screen_num_tag, t, "{at} screenNum");
    assert_eq!(e.screen_num as i64, n, "{at} screenNum");
    match f.get("screen") {
        None => assert_eq!(e.screen_tag, StsFieldTag::Absent as u32, "{at}"),
        Some(Value::Null) => assert_eq!(e.screen_tag, StsFieldTag::Null as u32, "{at}"),
        Some(s) => {
            assert_eq!(e.screen_tag, StsFieldTag::Value as u32, "{at}");
            assert_eq!(Some(name(e.screen).as_str()), s.as_str(), "{at} screen");
        }
    }
    let chosen = f.get("chosenCard").filter(|c| !c.is_null());
    let (t, n) = tag_of(chosen);
    assert_eq!(e.chosen_card_tag, t, "{at} chosenCard");
    assert_eq!(e.chosen_card as i64, n, "{at} chosenCard");
    assert_eq!(e.has_cards, f.get("cards").is_some() as u32, "{at} cards");
}

/// Checks the view after a step: its block is the fill's, each generation moved exactly when its
/// region's bytes did, and its event fields are the JSON path's. Returns the regions that moved.
fn check(w: &Walk, before: &[Vec<u8>], gens: &[u64], at: &str) -> Vec<bool> {
    let v = w.view();
    assert_eq!(v.magic, STS_VIEW_MAGIC, "{at}");
    assert_eq!(
        bytes(&v.block),
        bytes(&*filled(w)),
        "{at}: the view's block is not the fill's"
    );
    let now = regions(v);
    let mut moved = vec![false; STS_VIEW_REGIONS];
    for r in 0..STS_VIEW_REGIONS {
        moved[r] = now[r] != before[r];
        assert_eq!(
            v.generation[r] != gens[r],
            moved[r],
            "{at}: region {r}'s generation and bytes disagree"
        );
    }
    check_event(w, v, at);
    moved
}

fn walk_checked(
    w: &Walk,
    inputs: impl Iterator<Item = String>,
    label: &str,
) -> (usize, Vec<usize>) {
    let mut before = regions(w.view());
    let mut gens = w.view().generation.to_vec();
    let mut moved_count = vec![0; STS_VIEW_REGIONS];
    let mut steps = 0;
    for input in inputs {
        w.act(&input);
        let moved = check(w, &before, &gens, &format!("{label} step {steps} {input}"));
        for (r, m) in moved.into_iter().enumerate() {
            moved_count[r] += m as usize;
        }
        before = regions(w.view());
        gens = w.view().generation.to_vec();
        steps += 1;
    }
    (steps, moved_count)
}

#[test]
fn the_view_is_the_fill_along_played_runs_and_moves_only_changed_regions() {
    let mut total = 0;
    let mut moved = vec![0; STS_VIEW_REGIONS];
    for seed in 1..=6 {
        let mut w = Walk::new(seed);
        assert_eq!(bytes(&w.view().block), bytes(&*filled(&w)));
        let mut inputs = Vec::new();
        for _ in 0..1500 {
            let Some(x) = w.pick() else { break };
            inputs.push(x.clone());
            w.act(&x);
        }
        let w2 = Walk::new(seed);
        let (n, m) = walk_checked(&w2, inputs.into_iter(), &format!("seed {seed}"));
        total += n;
        for r in 0..STS_VIEW_REGIONS {
            moved[r] += m[r];
        }
    }
    assert!(total > 300, "only {total} steps");
    assert_eq!(
        moved[StsRegion::Header as usize],
        total,
        "the step moves every time"
    );
    assert!(
        moved[StsRegion::Cards as usize] < total,
        "the cards never stood still: {moved:?}"
    );
}

/// The five recorded runs (tests/data/runs.txt) pass Neow and events: every event field is the
/// JSON path's.
#[test]
fn the_view_is_the_fill_along_recorded_runs_and_its_event_fields_are_the_jsons() {
    let text = include_str!("data/runs.txt");
    let mut runs: Vec<(i64, Vec<String>)> = Vec::new();
    for line in text.lines() {
        if let Some(seed) = line.strip_prefix("seed ") {
            runs.push((seed.parse().unwrap(), Vec::new()));
        } else {
            runs.last_mut().unwrap().1.push(line.to_string());
        }
    }
    let (mut steps, mut events) = (0, 0);
    for (i, (seed, inputs)) in runs.into_iter().enumerate() {
        let w = Walk::new(seed);
        let (n, m) = walk_checked(&w, inputs.into_iter(), &format!("run {i}"));
        steps += n;
        events += m[StsRegion::Event as usize];
    }
    assert_eq!(steps, 6459);
    assert!(events > 20, "the event fields moved only {events} times");
}

/// The run whose exhaust pile reaches 725 cards (tests/data/long_exhaust_run.txt): the view's
/// piles, compared and copied up to their counts, stay the fill's.
#[test]
fn the_view_is_the_fill_while_a_pile_holds_hundreds_of_cards() {
    let text = include_str!("data/long_exhaust_run.txt");
    let mut lines = text.lines();
    let seed: i64 = lines
        .next()
        .unwrap()
        .strip_prefix("seed ")
        .unwrap()
        .parse()
        .unwrap();
    let w = Walk::new(seed);
    let (n, m) = walk_checked(&w, lines.map(str::to_string), "long exhaust");
    assert_eq!(n, 3000);
    assert!(m[StsRegion::Player as usize] > 1000, "{m:?}");
    assert_eq!(w.view().block.player.exhaust.n, 725);
}

#[test]
fn the_block_layout_is_abi_3s_and_the_library_reports_abi_4() {
    assert_eq!(sts_abi_version(), 4);
    assert_eq!(
        sts_layout_hash(),
        11225523094746472097,
        "the block's layout changed"
    );
    assert_eq!(sts_block_size(), 535704);
    assert_eq!(sts_view_size(), std::mem::size_of::<StsView>());
    let json = text(|p, cap| unsafe { sts_view_layout_json(p, cap) });
    assert_eq!(
        sts_engine::canonical::json::fnv1a64(json.as_bytes()),
        sts_view_layout_hash()
    );
    let v = parse(&json).unwrap();
    assert_eq!(v.get("root").unwrap().as_str(), Some("StsView"));
    assert_eq!(
        v.get("block_layout_hash").unwrap().as_str(),
        Some(sts_layout_hash().to_string().as_str())
    );
    let w = Walk::new(9);
    assert_eq!(w.view().view_layout_hash, sts_view_layout_hash());
    assert_eq!(w.view().view_size as usize, sts_view_size());
}

#[test]
fn a_view_is_stable_and_belongs_to_one_handle() {
    let mut w = Walk::new(5);
    let v = w.view() as *const StsView;
    let x = w.pick().unwrap();
    w.act(&x);
    assert_eq!(w.view() as *const StsView, v, "the pointer moved");
    let copy = Walk {
        ep: unsafe { sts_episode_copy(w.ep) },
        rng: 3,
    };
    let cv = copy.view();
    assert_ne!(cv as *const StsView, v);
    assert_ne!(cv.view_id, w.view().view_id);
    assert_eq!(bytes(&cv.block), bytes(&w.view().block));
    let before = bytes(&w.view().block).to_vec();
    let y = copy.legal()[0].clone();
    copy.act(&y);
    assert_eq!(
        bytes(&w.view().block),
        before.as_slice(),
        "a copy's step moved the original's view"
    );
    assert_eq!(bytes(&copy.view().block), bytes(&*filled(&copy)));
}

#[test]
fn an_illegal_input_leaves_the_view_as_it_was() {
    let w = Walk::new(3);
    let before = bytes(w.view()).to_vec();
    let bad = "play 99 t9";
    let n = unsafe { sts_episode_act(w.ep, bad.as_ptr(), bad.len(), std::ptr::null_mut(), 0) };
    assert_eq!(n, StsStatus::IllegalInput as i64);
    assert_eq!(bytes(w.view()), before.as_slice());
}

#[test]
fn set_rng_rewrites_the_view() {
    let w = Walk::new(4);
    let gens = w.view().generation;
    let stream = CString::new("cardRng").unwrap();
    let s = unsafe { sts_episode_set_rng(w.ep, stream.as_ptr(), 11, 22, 33) };
    assert_eq!(s, StsStatus::Ok, "{}", last_error());
    let v = w.view();
    assert_ne!(
        v.generation[StsRegion::Rng as usize],
        gens[StsRegion::Rng as usize]
    );
    assert_eq!(
        v.generation[StsRegion::Cards as usize],
        gens[StsRegion::Cards as usize]
    );
    assert_eq!(bytes(&v.block), bytes(&*filled(&w)));
}

#[test]
fn a_broken_handle_has_no_view() {
    let w = Walk::new(4);
    unsafe { poison_for_test(w.ep) };
    assert!(unsafe { sts_episode_view(w.ep) }.is_null());
    assert!(last_error().contains("unusable"), "{}", last_error());
}

#[test]
fn the_name_table_is_every_name_in_id_order() {
    let w = Walk::new(2);
    let _ = w.view();
    let count = sts_name_count();
    let table = text(|p, cap| unsafe { sts_name_table(0, p, cap) });
    let names: Vec<&str> = table.split_terminator('\0').collect();
    assert!(names.len() >= count as usize);
    for (id, s) in names.iter().enumerate().take(count as usize) {
        assert_eq!(*s, name(id as u32), "id {id}");
    }
    let tail = text(|p, cap| unsafe { sts_name_table(1, p, cap) });
    assert!(tail.split_terminator('\0').count() >= names.len() - 1);
    assert_eq!(
        text(|p, cap| unsafe { sts_name_table(u32::MAX, p, cap) }),
        ""
    );
}
