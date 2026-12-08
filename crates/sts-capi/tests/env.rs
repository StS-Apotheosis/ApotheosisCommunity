//! The env half of the C ABI against the Python binding's `EnvEpisode`: episodes recorded from
//! Python (tests/data/env_runs.txt) replay through the C functions with the same observations,
//! input logs, engine actions and ends; refusals leave the episode as it was. Run with
//! `cargo test --profile opt -p sts-capi`.
//!
//! The recording (`tests/data/record_env.py`, run against the Python extension of the same tree)
//! keeps digests, not bytes: `sum((b[i] + 1) * splitmix64(i)) mod 2^64` over each value's bytes.

use std::ffi::{CString, c_char};

use sts_capi::*;

fn last_error() -> String {
    let mut buf = vec![0u8; 4096];
    let n = unsafe { sts_last_error(buf.as_mut_ptr() as *mut c_char, buf.len()) };
    String::from_utf8_lossy(&buf[..n as usize]).into_owned()
}

fn splitmix(i: u64) -> u64 {
    let mut z = i.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn digest(b: &[u8]) -> String {
    let h = b.iter().enumerate().fold(0u64, |h, (i, &x)| {
        h.wrapping_add((x as u64 + 1).wrapping_mul(splitmix(i as u64)))
    });
    format!("{h:016x}")
}

/// The text a C function writes, after asking it for the length.
fn text(f: impl Fn(*mut c_char, usize) -> i64) -> String {
    let n = f(std::ptr::null_mut(), 0);
    assert!(n >= 0, "{}", last_error());
    let mut buf = vec![0u8; n as usize];
    assert_eq!(f(buf.as_mut_ptr() as *mut c_char, buf.len()), n);
    String::from_utf8(buf).unwrap()
}

struct Env(*mut StsEnv);

impl Env {
    fn new(config: &str, seed: u64) -> Env {
        let c = CString::new(config).unwrap();
        let e = unsafe { sts_env_new(c.as_ptr(), seed) };
        assert!(!e.is_null(), "{}", last_error());
        Env(e)
    }

    fn table(&self, name: &str) -> Vec<u8> {
        let c = CString::new(name).unwrap();
        let mut buf = vec![0u8; 1 << 20];
        let n = unsafe { sts_env_observation(self.0, c.as_ptr(), buf.as_mut_ptr(), buf.len()) };
        assert!(n >= 0, "{name}: {}", last_error());
        buf.truncate(n as usize);
        buf
    }

    fn obs(&self, tables: &[&str]) -> Vec<u8> {
        tables.iter().flat_map(|t| self.table(t)).collect()
    }

    fn inputs(&self, from: usize) -> String {
        text(|o, c| unsafe { sts_env_inputs_since(self.0, from, o, c) })
    }

    fn input_count(&self) -> usize {
        let n = unsafe { sts_env_input_count(self.0) };
        assert!(n >= 0, "{}", last_error());
        n as usize
    }

    fn engine_actions(&self) -> String {
        text(|o, c| unsafe { sts_env_engine_actions(self.0, o, c) })
    }

    fn step(&self, action: i32) -> i32 {
        unsafe { sts_env_step(self.0, action, false, std::ptr::null()) }
    }

    fn done(&self) -> bool {
        unsafe { sts_env_done(self.0) == 1 }
    }
}

impl Drop for Env {
    fn drop(&mut self) {
        unsafe { sts_env_free(self.0) };
    }
}

/// Every recorded step replays with the Python binding's observation, inputs, engine actions,
/// done and truncated; and every 25th step, a copy taking the same action matches too.
#[test]
fn the_c_env_replays_the_python_env_step_for_step() {
    let data = include_str!("data/env_runs.txt");
    let mut lines = data.lines();
    let tables_line = lines.next().unwrap();
    let tables: Vec<&str> = tables_line
        .strip_prefix("tables ")
        .unwrap()
        .split(' ')
        .collect();
    let (mut episodes, mut steps, mut copies) = (0, 0, 0);
    let mut config = "";
    let mut env: Option<Env> = None;
    let mut copy_expect: Option<Vec<String>> = None;
    for line in lines {
        let f: Vec<&str> = line.split(' ').collect();
        match f[0] {
            "config" => config = &line[7..],
            "seed" => {
                env = Some(Env::new(config, f[1].parse().unwrap()));
                episodes += 1;
            }
            "start" => {
                let e = env.as_ref().unwrap();
                assert_eq!(digest(&e.obs(&tables)), f[1], "{config}: first observation");
                assert_eq!(digest(e.inputs(0).as_bytes()), f[2]);
                assert_eq!(e.input_count().to_string(), f[3]);
            }
            "c" => copy_expect = Some(f[1..].iter().map(|s| s.to_string()).collect()),
            "end" => {
                let e = env.as_ref().unwrap();
                assert!(e.done() || steps > 0);
                let terminal = text(|o, c| unsafe { sts_env_terminal(e.0, o, c) });
                let expect = if f[2] == "-" { "" } else { f[2] };
                assert_eq!(terminal, expect, "{config}: terminal");
                env = None;
            }
            _ => {
                let e = env.as_ref().unwrap();
                let action: i32 = f[0].parse().unwrap();
                let at = format!("{config} step {steps} action {action}");
                if let Some(c) = copy_expect.take() {
                    let copy = Env(unsafe { sts_env_copy(e.0) });
                    assert!(!copy.0.is_null(), "{}", last_error());
                    assert_eq!(copy.input_count(), 0, "a copy's log starts empty");
                    assert!(copy.step(action) >= 0, "{at}: {}", last_error());
                    let od = if copy.done() {
                        "-".to_string()
                    } else {
                        digest(&copy.obs(&tables))
                    };
                    assert_eq!(od, c[0], "{at}: copy observation");
                    assert_eq!(digest(copy.inputs(0).as_bytes()), c[1], "{at}: copy inputs");
                    copies += 1;
                }
                let have = e.input_count();
                let ended = e.step(action);
                assert!(ended >= 0, "{at}: {}", last_error());
                assert_eq!(ended.to_string(), f[1], "{at}: done");
                let truncated = unsafe { sts_env_truncated(e.0) };
                assert_eq!(truncated.to_string(), f[2], "{at}: truncated");
                let od = if ended == 1 {
                    "-".to_string()
                } else {
                    digest(&e.obs(&tables))
                };
                assert_eq!(od, f[3], "{at}: observation");
                let new = e.inputs(have);
                assert_eq!(digest(new.as_bytes()), f[4], "{at}: inputs");
                assert_eq!(new.lines().count().to_string(), f[5], "{at}: input count");
                assert_eq!(
                    digest(e.engine_actions().as_bytes()),
                    f[6],
                    "{at}: engine actions"
                );
                steps += 1;
            }
        }
    }
    assert_eq!(
        episodes,
        data.lines().filter(|l| l.starts_with("seed ")).count()
    );
    assert!(episodes >= 10, "{episodes} episodes");
    assert!(
        steps > 1000 && copies > 40,
        "{steps} steps, {copies} copies"
    );
}

/// The tables JSON lists the Python binding's tables, and each table's bytes are its size.
#[test]
fn the_tables_json_gives_each_tables_size() {
    let json = text(|o, c| unsafe { sts_env_tables_json(o, c) });
    let v = sts_engine::canonical::json::parse(&json).unwrap();
    let Some(list) = v.as_array() else {
        panic!("{json}")
    };
    assert_eq!(list.len(), 19);
    let e = Env::new("null", 3);
    for t in list {
        let name = t.get("name").unwrap().as_str().unwrap();
        let bytes = t.get("bytes").unwrap().as_i64().unwrap();
        assert_eq!(e.table(name).len() as i64, bytes, "{name}");
    }
    let mask = e.table("mask");
    assert!(mask.contains(&1), "a decision has a legal action");
}

/// JSON and key/value configs go through one parser: the same config gives the same episode.
#[test]
fn a_key_value_config_is_the_json_config() {
    let json = Env::new(
        r#"{"sts": {"episode": "run", "ascension": 20, "neow_fraction": 1}, "auto": {"MAP": "first_legal"}}"#,
        21,
    );
    let keys = [
        "sts.episode",
        "sts.ascension",
        "sts.neow_fraction",
        "auto.MAP",
    ];
    let values = ["run", "20", "1", "first_legal"];
    let ks: Vec<CString> = keys.iter().map(|k| CString::new(*k).unwrap()).collect();
    let vs: Vec<CString> = values.iter().map(|k| CString::new(*k).unwrap()).collect();
    let kp: Vec<*const c_char> = ks.iter().map(|c| c.as_ptr()).collect();
    let vp: Vec<*const c_char> = vs.iter().map(|c| c.as_ptr()).collect();
    let kv = Env(unsafe { sts_env_new_kv(kp.as_ptr(), vp.as_ptr(), kp.len(), 21) });
    assert!(!kv.0.is_null(), "{}", last_error());
    let tables = ["scalars", "cards", "mask", "map"];
    assert_eq!(json.obs(&tables), kv.obs(&tables));
    assert_eq!(json.inputs(0), kv.inputs(0));
}

#[test]
fn a_bad_config_is_refused_by_name() {
    for (config, why) in [
        (r#"{"bogus": 1}"#, "unknown config key \"bogus\""),
        (r#"{"sts": {"ascension": true}}"#, "not a bool"),
        (r#"{"game": "toy"}"#, "real game"),
        ("{", "config JSON"),
    ] {
        let c = CString::new(config).unwrap();
        assert!(unsafe { sts_env_new(c.as_ptr(), 1) }.is_null(), "{config}");
        assert!(last_error().contains(why), "{config}: {}", last_error());
    }
    let k = CString::new("sts.episode").unwrap();
    let null: *const c_char = std::ptr::null();
    let e = unsafe { sts_env_new_kv(&k.as_ptr(), &null, 1, 1) };
    assert!(e.is_null());
    assert!(
        last_error().contains("null key or value"),
        "{}",
        last_error()
    );
}

/// A masked-out action and a disallowed input override are refused with the decision unchanged.
#[test]
fn an_illegal_step_is_refused_and_changes_nothing() {
    let e = Env::new(r#"{"sts": {"episode": "combat"}}"#, 5);
    let mask = e.table("mask");
    let illegal = mask.iter().position(|&m| m == 0).unwrap() as i32;
    let legal = mask.iter().position(|&m| m == 1).unwrap() as i32;
    let before = (e.table("scalars"), e.input_count());
    assert_eq!(e.step(illegal), StsStatus::IllegalInput as i32);
    assert!(last_error().contains("masked out"), "{}", last_error());
    assert_eq!(e.step(-1), StsStatus::IllegalInput as i32);
    let bogus = CString::new("not an input").unwrap();
    let s = unsafe { sts_env_step(e.0, legal, false, bogus.as_ptr()) };
    assert_eq!(s, StsStatus::BadArgument as i32, "{}", last_error());
    assert_eq!((e.table("scalars"), e.input_count()), before);
    assert!(e.step(legal) >= 0, "{}", last_error());
}

/// After the end: no observation, no copy, no step; the input log and the end flags remain.
#[test]
fn an_ended_episode_refuses_what_needs_a_decision() {
    let e = Env::new(r#"{"sts": {"episode": "combat"}, "decision_cap": 3}"#, 9);
    let mut n = 0;
    while !e.done() {
        let a = e.table("mask").iter().position(|&m| m == 1).unwrap() as i32;
        assert!(e.step(a) >= 0, "{}", last_error());
        n += 1;
        assert!(n < 100);
    }
    let mut buf = vec![0u8; 1 << 16];
    let t = CString::new("mask").unwrap();
    let r = unsafe { sts_env_observation(e.0, t.as_ptr(), buf.as_mut_ptr(), buf.len()) };
    assert_eq!(r, StsStatus::Engine as i64);
    assert!(last_error().contains("over"), "{}", last_error());
    assert!(unsafe { sts_env_copy(e.0) }.is_null());
    assert_eq!(e.step(0), StsStatus::Engine as i32);
    assert_eq!(e.engine_actions(), "");
    assert!(e.input_count() > 0);
    assert_eq!(unsafe { sts_env_truncated(e.0) }, 1);
    assert_eq!(text(|o, c| unsafe { sts_env_terminal(e.0, o, c) }), "");
}

#[test]
fn an_unknown_table_or_a_short_buffer_is_refused() {
    let e = Env::new("null", 2);
    let t = CString::new("nope").unwrap();
    let mut buf = vec![0u8; 16];
    let r = unsafe { sts_env_observation(e.0, t.as_ptr(), buf.as_mut_ptr(), buf.len()) };
    assert_eq!(r, StsStatus::BadArgument as i64);
    let t = CString::new("scalars").unwrap();
    let r = unsafe { sts_env_observation(e.0, t.as_ptr(), buf.as_mut_ptr(), buf.len()) };
    assert_eq!(r, StsStatus::Buffer as i64);
    assert!(last_error().contains("bytes"), "{}", last_error());
}

/// A null or broken handle is refused by every entry point that takes one.
#[test]
fn a_broken_handle_is_refused_by_every_entry_point() {
    let null: *mut StsEnv = std::ptr::null_mut();
    assert_eq!(unsafe { sts_env_done(null) }, StsStatus::BadArgument as i32);
    assert!(unsafe { sts_env_copy(null) }.is_null());
    unsafe { sts_env_free(null) };
    let e = Env::new("null", 4);
    unsafe { poison_env_for_test(e.0) };
    let panic = StsStatus::Panic as i64;
    let refused = || assert!(last_error().contains("unusable"), "{}", last_error());
    assert_eq!(e.step(0) as i64, panic);
    refused();
    assert_eq!(unsafe { sts_env_done(e.0) } as i64, panic);
    refused();
    assert_eq!(unsafe { sts_env_truncated(e.0) } as i64, panic);
    refused();
    assert_eq!(unsafe { sts_env_input_count(e.0) }, panic);
    refused();
    let mut buf = vec![0u8; 1 << 16];
    let out = buf.as_mut_ptr() as *mut c_char;
    assert_eq!(
        unsafe { sts_env_inputs_since(e.0, 0, out, buf.len()) },
        panic
    );
    refused();
    assert_eq!(
        unsafe { sts_env_engine_actions(e.0, out, buf.len()) },
        panic
    );
    refused();
    let t = CString::new("mask").unwrap();
    let r = unsafe { sts_env_observation(e.0, t.as_ptr(), buf.as_mut_ptr(), buf.len()) };
    assert_eq!(r, panic);
    refused();
    assert!(unsafe { sts_env_copy(e.0) }.is_null());
    refused();
}
