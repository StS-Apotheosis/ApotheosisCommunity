//! The env half of the C ABI: an `StsEnv` is one env episode ([`sts_env::episode::EnvEpisode`],
//! the Python binding's `EnvEpisode`), stepped by flat action, with the env's observation tables,
//! its mask and its engine input log.
//!
//! The config is the Python binding's `config` dict as JSON, or as `(key, value)` pairs, read by
//! the same parser (`sts_env::config_source`). Failures, panics and broken handles behave as in
//! the episode API: a status or a negative count, the message in `sts_last_error`.

use std::ffi::c_char;

use sts_env::config::EnvConfig;
use sts_env::config_source::{GameConfig, parse_config_json, parse_config_pairs};
use sts_env::episode::{EnvEpisode, StepError};
use sts_env::schema::OBS_TABLES;

use crate::{StsStatus, fail, guarded, str_arg, write_text};

/// An env episode handle.
pub struct StsEnv {
    ep: EnvEpisode,
    /// Why the handle is unusable: a panic outside the engine's own guard.
    broken: Option<String>,
}

impl StsEnv {
    fn live(&self) -> Result<(), StsStatus> {
        match &self.broken {
            None => Ok(()),
            Some(why) => Err(fail(
                StsStatus::Panic,
                format!("the env is unusable: {why}"),
            )),
        }
    }

    /// Refuses once the episode is over, as the Python binding does where no decision is left.
    fn open(&self, what: &str) -> Result<(), StsStatus> {
        if self.ep.ended {
            return Err(fail(
                StsStatus::Engine,
                format!("the episode is over: {what}"),
            ));
        }
        Ok(())
    }
}

unsafe fn env_ref<'a>(env: *const StsEnv) -> Result<&'a StsEnv, StsStatus> {
    // SAFETY: the caller passes null or a live handle.
    let e = unsafe { env.as_ref() }.ok_or_else(|| fail(StsStatus::BadArgument, "null env"))?;
    e.live()?;
    Ok(e)
}

unsafe fn env_mut<'a>(env: *mut StsEnv) -> Result<&'a mut StsEnv, StsStatus> {
    // SAFETY: the caller passes null or a live handle it does not share during the call.
    let e = unsafe { env.as_mut() }.ok_or_else(|| fail(StsStatus::BadArgument, "null env"))?;
    e.live()?;
    Ok(e)
}

fn make(parse: impl FnOnce() -> Result<(EnvConfig, GameConfig), String>, seed: u64) -> *mut StsEnv {
    let made = guarded(Err(StsStatus::Panic), || {
        let (env, game) = parse().map_err(|e| fail(StsStatus::BadArgument, e))?;
        EnvEpisode::new(env, game, seed).map_err(|e| fail(StsStatus::BadArgument, e))
    });
    match made {
        Ok(ep) => Box::into_raw(Box::new(StsEnv { ep, broken: None })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// The env episode `seed` plays under `config_json` (null: every default), settled to its first
/// agent decision, as the Python binding's `EnvEpisode(config, seed)`. The JSON is the `config`
/// dict: `{"sts": {"episode": "run", "ascension": 20}, "auto": {"MAP": "first_legal"}}`. Returns
/// null on failure ([`crate::sts_last_error`]); free with [`sts_env_free`].
///
/// # Safety
/// `config_json` is null or NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_env_new(config_json: *const c_char, seed: u64) -> *mut StsEnv {
    let json = match unsafe { str_arg(config_json, "null", "config") } {
        Ok(j) => j,
        Err(_) => return std::ptr::null_mut(),
    };
    make(|| parse_config_json(json), seed)
}

/// As [`sts_env_new`], with the config as `n` pairs `keys[i] = values[i]`: a key is a dotted
/// path of tables (`"sts.episode"`, `"auto.MAP"`), a value is JSON text (`20`, `true`, `[0, 20]`)
/// or else a bare string (`run`).
///
/// # Safety
/// `keys` and `values` each hold `n` NUL-terminated strings (null only when `n` is 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_env_new_kv(
    keys: *const *const c_char,
    values: *const *const c_char,
    n: usize,
    seed: u64,
) -> *mut StsEnv {
    if n > 0 && (keys.is_null() || values.is_null()) {
        fail(StsStatus::BadArgument, "null keys or values");
        return std::ptr::null_mut();
    }
    let mut pairs = Vec::with_capacity(n);
    for i in 0..n {
        // SAFETY: the caller's arrays hold `n` entries.
        let (k, v) = unsafe { (*keys.add(i), *values.add(i)) };
        if k.is_null() || v.is_null() {
            fail(StsStatus::BadArgument, format!("null key or value at {i}"));
            return std::ptr::null_mut();
        }
        match unsafe { (str_arg(k, "", "key"), str_arg(v, "", "value")) } {
            (Ok(k), Ok(v)) => pairs.push((k, v)),
            _ => return std::ptr::null_mut(),
        }
    }
    make(|| parse_config_pairs(pairs), seed)
}

/// Frees a handle from [`sts_env_new`], [`sts_env_new_kv`] or [`sts_env_copy`]; null is a no-op.
///
/// # Safety
/// `env` is null or a live handle, not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_env_free(env: *mut StsEnv) {
    if !env.is_null() {
        // SAFETY: a live handle from Box::into_raw.
        drop(unsafe { Box::from_raw(env) });
    }
}

/// A copy at the current decision, as the Python binding's `EnvEpisode.copy` (the search pool's
/// clone: the same observation, later steps under the pool's game config, the free-kill
/// detector off). Its input log starts empty. Null on failure, and after the episode's end.
///
/// # Safety
/// `env` is null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_env_copy(env: *const StsEnv) -> *mut StsEnv {
    let Ok(e) = (unsafe { env_ref(env) }) else {
        return std::ptr::null_mut();
    };
    let made = guarded(Err(StsStatus::Panic), || {
        e.ep.copy().map_err(|m| fail(StsStatus::Engine, m))
    });
    match made {
        Ok(ep) => Box::into_raw(Box::new(StsEnv { ep, broken: None })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Takes flat action `action` (no autoreset), as the Python binding's `EnvEpisode.step`: returns
/// 1 when the episode ended, 0 when a decision waits, or a negative [`StsStatus`].
/// `STS_STATUS_ILLEGAL_INPUT` (a masked-out action) and `STS_STATUS_BAD_ARGUMENT` (an `input`
/// the engine does not allow) leave the decision as it was; `STS_STATUS_ENGINE` is an engine
/// error, which ends the episode, or a step after the end. `unmasked` takes the action when the
/// engine allows its input whatever the env masks; `input` (null: none) is a protocol input
/// applied in place of the action's own.
///
/// # Safety
/// `env` is null or a live handle; `input` is null or NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_env_step(
    env: *mut StsEnv,
    action: i32,
    unmasked: bool,
    input: *const c_char,
) -> i32 {
    let e = match unsafe { env_mut(env) } {
        Ok(e) => e,
        Err(s) => return s as i32,
    };
    let input = if input.is_null() {
        None
    } else {
        match unsafe { str_arg(input, "", "input") } {
            Ok(i) => Some(i),
            Err(s) => return s as i32,
        }
    };
    let stepped = guarded(Err(StsStatus::Panic), || {
        e.ep.step(action, unmasked, input).map_err(|err| {
            let status = match err {
                StepError::Illegal(_) => StsStatus::IllegalInput,
                StepError::BadInput(_) => StsStatus::BadArgument,
                StepError::Over | StepError::Engine(_) => StsStatus::Engine,
            };
            fail(status, err.to_string())
        })
    });
    match stepped {
        Ok(ended) => ended as i32,
        Err(StsStatus::Panic) => {
            e.broken = Some(format!("a panic in step({action})"));
            StsStatus::Panic as i32
        }
        Err(s) => s as i32,
    }
}

/// 1 when the episode ended, 0 when a decision waits, or a negative [`StsStatus`].
///
/// # Safety
/// `env` is null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_env_done(env: *const StsEnv) -> i32 {
    match unsafe { env_ref(env) } {
        Ok(e) => e.ep.ended as i32,
        Err(s) => s as i32,
    }
}

/// 1 when the episode was cut (a truncation), else 0, or a negative [`StsStatus`]; as the Python
/// binding's `EnvEpisode.truncated`.
///
/// # Safety
/// `env` is null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_env_truncated(env: *const StsEnv) -> i32 {
    match unsafe { env_ref(env) } {
        Ok(e) => (e.ep.ring.truncated[0] == 1) as i32,
        Err(s) => s as i32,
    }
}

/// The engine's TERMINAL outcome as its protocol name (`"DEATH"`, `"COMBAT_WON"`, `"ACT_END"`,
/// `"VICTORY"`, ...), copied into `out[..cap]` when it fits; returns its length: 0 before the end
/// and after a truncation (where the Python binding's `EnvEpisode.terminal` is `None`), or a
/// negative [`StsStatus`].
///
/// # Safety
/// `env` is null or a live handle; `out` is null or holds `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_env_terminal(env: *const StsEnv, out: *mut c_char, cap: usize) -> i64 {
    match unsafe { env_ref(env) } {
        Ok(e) => unsafe { write_text(e.ep.slot.game.terminal_outcome().unwrap_or(""), out, cap) },
        Err(s) => s as i64,
    }
}

/// How many engine inputs the episode has applied (its log's length; a copy's log starts at the
/// copy), or a negative [`StsStatus`].
///
/// # Safety
/// `env` is null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_env_input_count(env: *const StsEnv) -> i64 {
    match unsafe { env_ref(env) } {
        Ok(e) => e.ep.inputs().len() as i64,
        Err(s) => s as i64,
    }
}

/// The engine inputs the episode applied from index `from` on (auto-applied ones included;
/// past the end: none), as protocol strings each followed by `\n`, copied into `out[..cap]` when
/// they fit; returns their length, or a negative [`StsStatus`]. A caller that reads the new
/// inputs after each step passes how many it has read.
///
/// # Safety
/// `env` is null or a live handle; `out` is null or holds `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_env_inputs_since(
    env: *const StsEnv,
    from: usize,
    out: *mut c_char,
    cap: usize,
) -> i64 {
    let e = match unsafe { env_ref(env) } {
        Ok(e) => e,
        Err(s) => return s as i64,
    };
    guarded(StsStatus::Panic as i64, || {
        let mut text = String::new();
        for i in e.ep.inputs().iter().skip(from) {
            text.push_str(&i.to_string());
            text.push('\n');
        }
        unsafe { write_text(&text, out, cap) }
    })
}

/// Every flat action whose engine input the engine allows at the current decision, whatever the
/// env masks, as lines `"<action> <input>\n"` (the Python binding's `engine_actions`), copied
/// into `out[..cap]` when they fit; returns their length (0 after the end), or a negative
/// [`StsStatus`].
///
/// # Safety
/// `env` is null or a live handle; `out` is null or holds `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_env_engine_actions(
    env: *mut StsEnv,
    out: *mut c_char,
    cap: usize,
) -> i64 {
    let e = match unsafe { env_mut(env) } {
        Ok(e) => e,
        Err(s) => return s as i64,
    };
    guarded(StsStatus::Panic as i64, || {
        let mut text = String::new();
        for (a, i) in e.ep.engine_actions() {
            text.push_str(&format!("{a} {i}\n"));
        }
        unsafe { write_text(&text, out, cap) }
    })
}

/// The observation table `table` of the current decision (a name of [`sts_env_tables_json`]:
/// `"scalars"`, `"cards"`, ..., `"mask"`), one ring slot's values in the env's dtype,
/// little-endian and C order, written into `out` (at least the table's bytes); returns the bytes
/// written, or a negative [`StsStatus`]. Refused after the episode's end.
///
/// # Safety
/// `env` is null or a live handle; `table` is NUL-terminated; `out` is null or holds `cap`
/// writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_env_observation(
    env: *const StsEnv,
    table: *const c_char,
    out: *mut u8,
    cap: usize,
) -> i64 {
    let e = match unsafe { env_ref(env) } {
        Ok(e) => e,
        Err(s) => return s as i64,
    };
    if table.is_null() {
        return fail(StsStatus::BadArgument, "null table name") as i64;
    }
    let name = match unsafe { str_arg(table, "", "table") } {
        Ok(n) => n,
        Err(s) => return s as i64,
    };
    let Some(spec) = OBS_TABLES.iter().find(|t| t.name == name) else {
        return fail(
            StsStatus::BadArgument,
            format!("no observation table {name:?}"),
        ) as i64;
    };
    if let Err(s) = e.open("no decision to observe") {
        return s as i64;
    }
    let bytes = spec.bytes();
    if out.is_null() || cap < bytes {
        return fail(
            StsStatus::Buffer,
            format!("table {name:?} needs {bytes} bytes; got {cap} at {out:p}"),
        ) as i64;
    }
    guarded(StsStatus::Panic as i64, || {
        // SAFETY: checked non-null and at least `bytes` long.
        let out = unsafe { std::slice::from_raw_parts_mut(out, bytes) };
        match e.ep.ring.obs.write_le(name, out) {
            Some(n) => n as i64,
            None => fail(StsStatus::Shape, format!("table {name:?} has no storage")) as i64,
        }
    })
}

/// The observation tables' layouts as JSON, in canonical order: `[{"name", "dtype" (numpy's
/// spelling: "<i4", "<i2", "|u1"), "shape" (one slot's, without the env axis), "bytes"}]`,
/// copied into `out[..cap]` when it fits; returns its length.
///
/// # Safety
/// `out` is null or holds `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_env_tables_json(out: *mut c_char, cap: usize) -> i64 {
    let tables: Vec<String> = OBS_TABLES
        .iter()
        .map(|t| {
            let shape: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
            format!(
                "{{\"name\":\"{}\",\"dtype\":\"{}\",\"shape\":[{}],\"bytes\":{}}}",
                t.name,
                t.dtype.numpy(),
                shape.join(","),
                t.bytes()
            )
        })
        .collect();
    unsafe { write_text(&format!("[{}]", tables.join(",")), out, cap) }
}

/// Marks the handle unusable, as a panic outside the engine's guard does: for the refusal
/// tests. Not part of the C ABI.
///
/// # Safety
/// `env` is a live handle.
#[doc(hidden)]
pub unsafe fn poison_env_for_test(env: *mut StsEnv) {
    // SAFETY: the caller's live handle.
    unsafe { (*env).broken = Some("poisoned by a test".into()) };
}
