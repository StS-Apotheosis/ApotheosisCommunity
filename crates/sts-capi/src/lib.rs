//! `sts_capi` (libsts_capi.so, libsts_capi.a): the C ABI of the engine's lockstep episode ([`sts_engine::episode::Episode`]),
//! for C and C++ consumers that step the engine with no Python in between. The header is
//! `include/sts_engine.h` (cbindgen; see `cbindgen.toml`).
//!
//! An `StsEpisode` is a run from Neow driven one protocol input at a time (protocol.md §7), as
//! the Python binding's `EngineEpisode` drives it. After each step a caller asks for the state
//! as an [`StsStateBlock`] (`sts_episode_fill`, or `sts_episode_act` in the same call): a
//! fixed-layout copy of the canonical state's main fields, written into the caller's buffer with
//! no JSON in between (block.rs has the layout, `sts_layout_json` has it as data). The full
//! canonical state, or any part of it, is still there as JSON (`sts_episode_state_json`).
//!
//! ABI 3 (`sts_abi_version`) added, beside ABI 2's functions, a view per handle
//! (`sts_episode_view`, view.rs): the library's own block, rewritten in place by every step, with
//! a generation per region, so a caller reads no copy and re-reads only what changed; and the
//! name table in one call (`sts_name_table`), so a caller maps ids, never strings, per step.
//! ABI 4 changes no function: its block (`STS_ABI_VERSION` 3) holds 4096 cards per pile.
//!
//! Every function returns a status (or a count, negative on failure) instead of unwinding: a
//! failure's message is `sts_last_error`, per thread. A panic inside the engine is caught and
//! returned as `STS_STATUS_PANIC`, and a handle whose step panicked refuses every later call.
//! Handles are not shared between threads by the library: a caller that does so serialises the
//! calls on one handle itself.
//!
//! Linking: the static library carries the Rust runtime and its own global allocator
//! (mimalloc). Two Rust static libraries in one binary collide on the runtime's symbols, so a
//! host that already links other Rust code loads the shared library instead.

use std::cell::RefCell;
use std::ffi::{CStr, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};

use sts_engine::episode::Episode;
use sts_engine::export_line::RunStart;
use sts_engine::game::Stop;
use sts_engine::trace::TraceOpts;
use sts_env::sts::StsConfig;

/// The library's allocator, as the Python binding's (crates/sts-py): a step allocates and frees
/// many small blocks, and glibc's malloc made `act` about 40% slower than the extension module's.
/// It serves the library's own allocations only; the caller's stay with the caller's allocator.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

pub mod block;
pub mod env;
mod fill;
mod fill_game;
pub mod layout;
mod names;
pub mod view;

pub use block::*;
pub use env::*;
pub use fill::{FillError, fill};
pub use fill_game::fill_game;
pub use view::*;

/// A function's outcome; a failed call's message is [`sts_last_error`].
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StsStatus {
    Ok = 0,
    /// A required pointer is null, a string is not UTF-8, or an argument is out of range.
    BadArgument = -1,
    /// The input is not one of the decision's legal inputs (the episode did not change).
    IllegalInput = -2,
    /// The engine stopped on an internal error, or the episode is over.
    Engine = -3,
    /// The caller's buffer is too small or misaligned for what the call writes.
    Buffer = -4,
    /// A list of the state is longer than its block capacity (the message names the field).
    Capacity = -5,
    /// The state lacks a field the block reads: an engine and a block layout that do not match.
    Shape = -6,
    /// The engine panicked; the handle must not be used again.
    Panic = -7,
}

thread_local! {
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn fail(status: StsStatus, msg: impl Into<String>) -> StsStatus {
    LAST_ERROR.with(|e| *e.borrow_mut() = msg.into());
    status
}

/// Runs `f`, turning a panic into `StsStatus::Panic`.
fn guarded<T>(on_panic: T, f: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(p) => {
            let msg = p
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| p.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "a panic with no message".into());
            fail(StsStatus::Panic, format!("engine panic: {msg}"));
            on_panic
        }
    }
}

/// The UTF-8 string at `p`, or `default` for a null pointer.
unsafe fn str_arg<'a>(
    p: *const c_char,
    default: &'a str,
    what: &str,
) -> Result<&'a str, StsStatus> {
    if p.is_null() {
        return Ok(default);
    }
    // SAFETY: the caller passes a NUL-terminated string that outlives the call.
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| fail(StsStatus::BadArgument, format!("{what} is not UTF-8")))
}

/// Copies `text` into `out[..cap]` when it fits; returns its length either way.
unsafe fn write_text(text: &str, out: *mut c_char, cap: usize) -> i64 {
    if !out.is_null() && text.len() <= cap {
        // SAFETY: the caller's buffer holds `cap` bytes.
        unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), out as *mut u8, text.len()) };
    }
    text.len() as i64
}

/// An episode handle.
pub struct StsEpisode {
    ep: Episode,
    /// Why the handle is unusable: a panic in `act` may have left the game half-updated.
    broken: Option<String>,
    /// The handle's view, from its first `sts_episode_view` on; a copy starts without one.
    view: Option<ViewStore>,
}

impl StsEpisode {
    fn new(ep: Episode) -> Self {
        Self {
            ep,
            broken: None,
            view: None,
        }
    }

    /// Rewrites the view (when the handle has one) to the current decision. A failure marks it
    /// invalid (`magic` 0) until a later refresh succeeds.
    fn refresh_view(&mut self) -> StsStatus {
        let Some(v) = self.view.as_mut() else {
            return StsStatus::Ok;
        };
        match v.refresh(&self.ep) {
            Ok(()) => {
                v.set_valid(true);
                StsStatus::Ok
            }
            Err(err) => {
                v.set_valid(false);
                fill_failure(err)
            }
        }
    }

    /// `Err(STS_STATUS_PANIC)` naming the earlier panic once a step panicked.
    fn live(&self) -> Result<(), StsStatus> {
        match &self.broken {
            None => Ok(()),
            Some(why) => Err(fail(
                StsStatus::Panic,
                format!("the episode is unusable: {why}"),
            )),
        }
    }
}

/// The handle at `ep`: refused when null or when an earlier step panicked.
unsafe fn handle<'a>(ep: *const StsEpisode) -> Result<&'a StsEpisode, StsStatus> {
    // SAFETY: the caller passes null or a live handle.
    let e = unsafe { ep.as_ref() }.ok_or_else(|| fail(StsStatus::BadArgument, "null episode"))?;
    e.live()?;
    Ok(e)
}

/// The handle at `ep` with its current state written: `act` leaves the state unwritten (the
/// block is filled from the game), so the readers of the state write it on first use. That
/// caches a value the handle already stands for, so it takes the `const` handle. A panic while
/// writing it leaves the handle unusable, as one in `act` does.
unsafe fn handle_with_state<'a>(ep: *const StsEpisode) -> Result<&'a StsEpisode, StsStatus> {
    unsafe { handle(ep) }?;
    // SAFETY: a live handle from Box::into_raw, which the caller does not use elsewhere during
    // the call; no reference to it is held here.
    let e = unsafe { &mut *(ep as *mut StsEpisode) };
    if e.ep.state_pending() {
        let status = guarded(StsStatus::Panic, || {
            e.ep.ensure_state();
            StsStatus::Ok
        });
        if status == StsStatus::Panic {
            e.broken = Some("a panic while writing the state".into());
            return Err(status);
        }
    }
    Ok(e)
}

/// The message of the calling thread's last failure, copied into `out[..cap]` when it fits (not
/// NUL-terminated); returns its length in bytes.
///
/// # Safety
/// `out` is null or holds `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_last_error(out: *mut c_char, cap: usize) -> i64 {
    LAST_ERROR.with(|e| unsafe { write_text(&e.borrow(), out, cap) })
}

/// A run from Neow at `seed` (the game's long) and `ascension`, settled to its first decision,
/// as the Python binding's `EngineEpisode(seed, ascension, content, stop, final_act, character)`
/// makes it. `content` (null: `"masked:implemented"`), `stop` (null: `"act_end"`; `"none"` plays
/// the whole run) and `character` (null: `"ironclad"`) are the env's spellings. Returns null on
/// failure ([`sts_last_error`]); free the handle with [`sts_episode_free`].
///
/// # Safety
/// Each string is null or NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_episode_new(
    seed: i64,
    ascension: i32,
    content: *const c_char,
    stop: *const c_char,
    final_act: bool,
    character: *const c_char,
) -> *mut StsEpisode {
    let made = guarded(Err(StsStatus::Panic), || {
        let content = unsafe { str_arg(content, "masked:implemented", "content") }?;
        let stop = unsafe { str_arg(stop, "act_end", "stop") }?;
        let character = unsafe { str_arg(character, "ironclad", "character") }?;
        let class = sts_env::sts::parse_character(character)
            .map_err(|e| fail(StsStatus::BadArgument, e))?;
        let mask =
            StsConfig::parse_content(content).map_err(|e| fail(StsStatus::BadArgument, e))?;
        let stop = match Stop::from_protocol_name(stop) {
            Some(s @ (Stop::ActEnd | Stop::Never)) => s,
            _ => {
                return Err(fail(
                    StsStatus::BadArgument,
                    format!("stop {stop:?}: \"act_end\" or \"none\""),
                ));
            }
        };
        let run = RunStart {
            seed,
            ascension,
            survival: false,
            final_act,
            class,
        };
        Episode::run_start(&run, mask.as_deref(), stop, TraceOpts::NONE)
            .map_err(|e| fail(StsStatus::Engine, e.to_string()))
    });
    match made {
        Ok(ep) => Box::into_raw(Box::new(StsEpisode::new(ep))),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Frees a handle from [`sts_episode_new`] or [`sts_episode_copy`]; null is a no-op.
///
/// # Safety
/// `ep` is null or a live handle, not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_episode_free(ep: *mut StsEpisode) {
    if !ep.is_null() {
        // SAFETY: a live handle from Box::into_raw.
        drop(unsafe { Box::from_raw(ep) });
    }
}

/// An independent copy of the episode at its current decision; null on failure.
///
/// # Safety
/// `ep` is a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_episode_copy(ep: *const StsEpisode) -> *mut StsEpisode {
    let Some(e) = (unsafe { ep.as_ref() }) else {
        fail(StsStatus::BadArgument, "null episode");
        return std::ptr::null_mut();
    };
    if e.live().is_err() {
        return std::ptr::null_mut();
    }
    guarded(std::ptr::null_mut(), || {
        Box::into_raw(Box::new(StsEpisode::new(e.ep.clone())))
    })
}

/// The block's size in bytes: the least `cap` [`sts_episode_fill`] takes.
#[unsafe(no_mangle)]
pub extern "C" fn sts_block_size() -> usize {
    std::mem::size_of::<StsStateBlock>()
}

/// FNV-1a-64 of [`sts_layout_json`]'s text; the block header carries it too.
#[unsafe(no_mangle)]
pub extern "C" fn sts_layout_hash() -> u64 {
    layout::layout_hash()
}

/// The block's layout as JSON (every struct's fields: name, offset, type, count, size), copied
/// into `out[..cap]` when it fits; returns its length.
///
/// # Safety
/// `out` is null or holds `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_layout_json(out: *mut c_char, cap: usize) -> i64 {
    unsafe { write_text(layout::layout_json(), out, cap) }
}

/// The text of name id `id` (a block's string field), copied into `out[..cap]` when it fits;
/// returns its length, or `STS_STATUS_BAD_ARGUMENT` for an id no block has used.
///
/// # Safety
/// `out` is null or holds `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_name(id: u32, out: *mut c_char, cap: usize) -> i64 {
    names::names().with_text(id, |t| match t {
        Some(t) => unsafe { write_text(t, out, cap) },
        None => fail(
            StsStatus::BadArgument,
            format!("name id {id}: never assigned"),
        ) as i64,
    })
}

/// How many name ids exist so far; ids `0..count` are valid for [`sts_name`]. The engine's id
/// vocabularies come first, so a consumer can map them all at load.
#[unsafe(no_mangle)]
pub extern "C" fn sts_name_count() -> u32 {
    names::names().len() as u32
}

/// Writes the block of the episode's current decision into `out` (`cap` bytes, 8-byte aligned,
/// at least [`sts_block_size`]); returns the bytes written, or a negative [`StsStatus`]. Card
/// ordinals in the block are valid within this block only.
///
/// # Safety
/// `ep` is a live handle; `out` is null or holds `cap` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_episode_fill(ep: *const StsEpisode, out: *mut u8, cap: usize) -> i64 {
    let Some(e) = (unsafe { ep.as_ref() }) else {
        return fail(StsStatus::BadArgument, "null episode") as i64;
    };
    guarded(StsStatus::Panic as i64, || unsafe {
        fill_into(e, out, cap)
    })
}

unsafe fn fill_into(e: &StsEpisode, out: *mut u8, cap: usize) -> i64 {
    if let Err(s) = e.live() {
        return s as i64;
    }
    let size = std::mem::size_of::<StsStateBlock>();
    if out.is_null()
        || cap < size
        || !(out as usize).is_multiple_of(std::mem::align_of::<StsStateBlock>())
    {
        return fail(
            StsStatus::Buffer,
            format!("the block needs {size} bytes at 8-byte alignment; got {cap} at {out:p}"),
        ) as i64;
    }
    // SAFETY: checked non-null, large enough and aligned; any bytes are a valid block.
    let block = unsafe { &mut *(out as *mut StsStateBlock) };
    match fill_game(&e.ep, block) {
        Ok(()) => size as i64,
        Err(err) => fill_failure(err) as i64,
    }
}

fn fill_failure(err: FillError) -> StsStatus {
    match err {
        FillError::Capacity { .. } => fail(StsStatus::Capacity, err.to_string()),
        FillError::Shape(_) => fail(StsStatus::Shape, err.to_string()),
    }
}

/// Applies `input` (`len` bytes, one of the decision's legal inputs byte for byte) and settles
/// to the next decision; then rewrites the handle's view when it has one ([`sts_episode_view`]),
/// and when `out` is not null writes the new decision's block as [`sts_episode_fill`] does.
/// Returns the bytes written (0 with `out` null), or a negative [`StsStatus`]:
/// `STS_STATUS_ILLEGAL_INPUT` leaves the episode (and its view) as it was.
///
/// # Safety
/// `ep` is a live handle; `input` holds `len` bytes; `out` is null or holds `cap` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_episode_act(
    ep: *mut StsEpisode,
    input: *const u8,
    len: usize,
    out: *mut u8,
    cap: usize,
) -> i64 {
    let Some(e) = (unsafe { ep.as_mut() }) else {
        return fail(StsStatus::BadArgument, "null episode") as i64;
    };
    if input.is_null() {
        return fail(StsStatus::BadArgument, "null input") as i64;
    }
    // SAFETY: the caller's input holds `len` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(input, len) };
    let Ok(input) = std::str::from_utf8(bytes) else {
        return fail(StsStatus::BadArgument, "input is not UTF-8") as i64;
    };
    if let Err(s) = e.live() {
        return s as i64;
    }
    use sts_engine::episode::EpisodeError;
    let stepped = guarded(Err(StsStatus::Panic), || match e.ep.act_lean(input) {
        Ok(_) => Ok(()),
        Err(err @ EpisodeError::IllegalInput(_)) => {
            Err(fail(StsStatus::IllegalInput, err.to_string()))
        }
        Err(err) => Err(fail(StsStatus::Engine, err.to_string())),
    });
    match stepped {
        Err(StsStatus::Panic) => {
            e.broken = Some(format!("a panic in act({input:?})"));
            StsStatus::Panic as i64
        }
        Err(s) => s as i64,
        Ok(()) => {
            let viewed = guarded(StsStatus::Panic, || e.refresh_view());
            if viewed == StsStatus::Panic {
                e.broken = Some(format!("a panic refreshing the view after act({input:?})"));
            }
            if viewed != StsStatus::Ok {
                return viewed as i64;
            }
            if out.is_null() {
                return 0;
            }
            guarded(StsStatus::Panic as i64, || unsafe {
                fill_into(e, out, cap)
            })
        }
    }
}

/// The C ABI's version ([`STS_CAPI_VERSION`]): 3 or more for a library with the view
/// ([`sts_episode_view`]) and [`sts_name_table`]. A library without this function is ABI 2.
#[unsafe(no_mangle)]
pub extern "C" fn sts_abi_version() -> u32 {
    STS_CAPI_VERSION
}

/// The view's size in bytes (`sizeof(StsView)`).
#[unsafe(no_mangle)]
pub extern "C" fn sts_view_size() -> usize {
    std::mem::size_of::<StsView>()
}

/// FNV-1a-64 of [`sts_view_layout_json`]; every view carries it too. It names the block's layout
/// hash, so it changes with the block's layout as well as the view's.
#[unsafe(no_mangle)]
pub extern "C" fn sts_view_layout_hash() -> u64 {
    layout::view_layout_hash()
}

/// The view's layout as JSON (its own structs' fields, and the block's layout hash), copied into
/// `out[..cap]` when it fits; returns its length.
///
/// # Safety
/// `out` is null or holds `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_view_layout_json(out: *mut c_char, cap: usize) -> i64 {
    unsafe { write_text(layout::view_layout_json(), out, cap) }
}

/// The handle's view of its current decision (view.rs): made on the first call, then the same
/// pointer for the handle's life, freed by [`sts_episode_free`]. Its contents are rewritten by
/// every later [`sts_episode_act`] and [`sts_episode_set_rng`] on this handle, never by a call on
/// another handle; a copy has its own view. Null on failure ([`sts_last_error`]).
///
/// # Safety
/// `ep` is a live handle the caller does not use elsewhere during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_episode_view(ep: *mut StsEpisode) -> *const StsView {
    if unsafe { handle(ep) }.is_err() {
        return std::ptr::null();
    }
    // SAFETY: `handle` checked it is a live handle; the caller owns it for the call.
    let e = unsafe { &mut *ep };
    if e.view.is_none() {
        let made = guarded(Err(StsStatus::Panic), || {
            ViewStore::new(&e.ep).map_err(fill_failure)
        });
        match made {
            Ok(v) => e.view = Some(v),
            Err(_) => return std::ptr::null(),
        }
    }
    let v = e.view.as_ref().expect("the view was just made");
    if !v.is_valid() {
        fail(
            StsStatus::Capacity,
            "the view's last refresh failed; it is invalid until a step refills it",
        );
        return std::ptr::null();
    }
    v.view() as *const StsView
}

/// The texts of name ids `from..sts_name_count()`, each followed by a NUL byte, copied into
/// `out[..cap]` when they fit; returns their length in bytes (count the NULs for the ids). Ids
/// never change within a process, so a caller loads the table once and asks again only from the
/// first id it does not have.
///
/// # Safety
/// `out` is null or holds `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_name_table(from: u32, out: *mut c_char, cap: usize) -> i64 {
    let text = names::names().table_from(from);
    unsafe { write_text(&text, out, cap) }
}

/// The canonical state of the current decision as canonical JSON (canonical_state.md), whole
/// (`path` null or empty) or the part at a dotted `path` of object keys (`"room.event.f"`,
/// `"ui"`), copied into `out[..cap]` when it fits; returns its length, or a negative
/// [`StsStatus`] (`STS_STATUS_BAD_ARGUMENT` for a path the state does not have). For what the
/// block leaves out; a consumer that reads only the block never pays for the JSON.
///
/// # Safety
/// `ep` is a live handle; `path` is null or NUL-terminated; `out` is null or holds `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_episode_state_json(
    ep: *const StsEpisode,
    path: *const c_char,
    out: *mut c_char,
    cap: usize,
) -> i64 {
    let e = match unsafe { handle_with_state(ep) } {
        Ok(e) => e,
        Err(s) => return s as i64,
    };
    let path = match unsafe { str_arg(path, "", "path") } {
        Ok(p) => p,
        Err(s) => return s as i64,
    };
    guarded(StsStatus::Panic as i64, || {
        let mut v = &e.ep.last().state;
        for key in path.split('.').filter(|k| !k.is_empty()) {
            match v.get(key) {
                Some(x) => v = x,
                None => {
                    return fail(StsStatus::BadArgument, format!("the state has no {path:?}"))
                        as i64;
                }
            }
        }
        unsafe { write_text(&v.to_canonical(), out, cap) }
    })
}

/// Writes the state hash of the current decision (FNV-1a-64 of the canonical bytes, as the
/// step result's `hash`) to `*out`; returns `STS_STATUS_OK`, or a failure with `*out` untouched.
///
/// # Safety
/// `ep` is null or a live handle; `out` is null or points to a writable `uint64_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_episode_hash(ep: *const StsEpisode, out: *mut u64) -> StsStatus {
    let e = match unsafe { handle_with_state(ep) } {
        Ok(e) => e,
        Err(s) => return s,
    };
    if out.is_null() {
        return fail(StsStatus::BadArgument, "null hash output");
    }
    guarded(StsStatus::Panic, || {
        let h = e.ep.last().hash();
        // SAFETY: checked non-null; the caller's `uint64_t`.
        unsafe { *out = h };
        StsStatus::Ok
    })
}

/// Inputs applied in the episode so far, or a negative [`StsStatus`].
///
/// # Safety
/// `ep` is null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_episode_step(ep: *const StsEpisode) -> i64 {
    match unsafe { handle(ep) } {
        Ok(e) => e.ep.last().step as i64,
        Err(s) => s as i64,
    }
}

/// The legal inputs of the current decision as text, each followed by `\n`, copied into
/// `out[..cap]` when they fit; returns their length, or a negative [`StsStatus`]. The block's
/// `legal` has them parsed.
///
/// # Safety
/// `ep` is a live handle; `out` is null or holds `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_episode_legal(
    ep: *const StsEpisode,
    out: *mut c_char,
    cap: usize,
) -> i64 {
    let e = match unsafe { handle(ep) } {
        Ok(e) => e,
        Err(s) => return s as i64,
    };
    let mut text = String::new();
    for s in &e.ep.last().legal {
        text.push_str(s);
        text.push('\n');
    }
    unsafe { write_text(&text, out, cap) }
}

/// Sets RNG stream `name` (a Java field name, one of the 13 `AbstractDungeon` streams; the
/// block's 14th entry, `neowRng`, is not settable) to the generator state `(s0, s1)` and
/// `counter`, and re-reads the current state, as the Python binding's `EngineEpisode.set_rng`.
/// A panic here leaves the handle unusable, as one in `act` does.
///
/// # Safety
/// `ep` is a live handle; `name` is NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sts_episode_set_rng(
    ep: *mut StsEpisode,
    name: *const c_char,
    s0: i64,
    s1: i64,
    counter: i32,
) -> StsStatus {
    if let Err(s) = unsafe { handle(ep) } {
        return s;
    }
    // SAFETY: `handle` checked it is non-null; the caller owns it for the call.
    let e = unsafe { &mut *ep };
    if name.is_null() {
        return fail(StsStatus::BadArgument, "null stream name");
    }
    let name = match unsafe { str_arg(name, "", "name") } {
        Ok(n) => n,
        Err(s) => return s,
    };
    let Some(&stream) = sts_engine::rng::Stream::ALL
        .iter()
        .find(|s| s.java_name() == name)
    else {
        return fail(StsStatus::BadArgument, format!("no RNG stream {name:?}"));
    };
    let status = guarded(StsStatus::Panic, || {
        *e.ep.game.rng.get_mut(stream) = sts_engine::rng::StsRandom::from_state(s0, s1, counter);
        e.ep.redump();
        e.refresh_view()
    });
    if status == StsStatus::Panic {
        e.broken = Some(format!("a panic in set_rng({name:?})"));
    }
    status
}

/// Marks the handle unusable, as a panic inside a step does: for the refusal tests, which
/// cannot make the engine panic on purpose. Not part of the C ABI.
///
/// # Safety
/// `ep` is a live handle.
#[doc(hidden)]
pub unsafe fn poison_for_test(ep: *mut StsEpisode) {
    // SAFETY: the caller's live handle.
    unsafe { (*ep).broken = Some("poisoned by a test".into()) };
}
