//! The state view (C ABI 3 and later): a handle's own [`StsStateBlock`], kept by the library and rewritten
//! in place by every step, with a generation per region so a caller re-reads only the regions
//! that changed. The view's block is the block `sts_episode_fill` writes at the same decision,
//! byte for byte; it adds the event's private fields a reader needed JSON for
//! ([`StsEventFields`]).
//!
//! Lifetime and validity: `sts_episode_view` returns a pointer that stays the same for the
//! handle's life and is freed with it. Its contents describe the handle's current decision and
//! are rewritten by the calls that change the decision (`sts_episode_act`,
//! `sts_episode_act_view`, `sts_episode_set_rng`); a caller does not read the view while such a
//! call runs. A copy (`sts_episode_copy`) never shares its original's view: it has none until
//! asked, and then its own, under a new `view_id`. Generations are comparable only within one
//! `view_id`: a cache keyed by `(view_id, generation[r])` never aliases another handle's state.

use std::sync::atomic::{AtomicU64, Ordering};

use sts_engine::canonical::dump::Ordinals;
use sts_engine::canonical::json::Value;
use sts_engine::episode::Episode;
use sts_engine::rooms::RoomClass;

use crate::block::*;
use crate::fill::FillError;
use crate::fill_game::{clear_written, fill_zeroed};
use crate::names::names;

/// The C ABI's version, as `sts_abi_version` reports it: 3 added the view, the name table and
/// `sts_abi_version` itself to ABI 2's functions; 4 keeps every function and carries block
/// `STS_ABI_VERSION` 3, whose piles and card list hold a whole run's cards.
pub const STS_CAPI_VERSION: u32 = 4;
/// "STSV", little-endian.
pub const STS_VIEW_MAGIC: u32 = 0x5654_5453;
/// Regions of the view, the indices of [`StsView::generation`] ([`StsRegion`]).
pub const STS_VIEW_REGIONS: usize = 10;

/// A region of the view: one part of the block (or the event's fields) with its own generation.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StsRegion {
    /// `block.header`: its `step` changes at every decision.
    Header = 0,
    Run = 1,
    Rng = 2,
    Player = 3,
    /// `block.n_monsters` and `block.monsters`.
    Monsters = 4,
    /// `block.n_cards` and `block.cards`.
    Cards = 5,
    Ui = 6,
    Room = 7,
    /// `block.n_legal` and `block.legal`.
    Legal = 8,
    /// `event`.
    Event = 9,
}

/// A private field's presence in the event's `f` (the JSON path `room.event.f.<field>`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StsFieldTag {
    /// `f` has no such field.
    Absent = 0,
    /// The field holds a value of the field's type; the value is beside the tag.
    Value = 1,
    /// The field is `null`.
    Null = 2,
    /// The field holds a value of another type (or an integer out of `i32` range).
    Other = 3,
}

/// The private fields (`room.event.f`) of the room's event that a reader of the block needed
/// JSON for; all zero while `block.room.event_present` is 0.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StsEventFields {
    /// 1 when the room has an event (`block.room.event_present`).
    pub present: u32,
    /// `f.screenNum` ([`StsFieldTag`]) and its value.
    pub screen_num_tag: u32,
    pub screen_num: i32,
    /// `f.screen`, an enum constant's name: its name id.
    pub screen_tag: u32,
    pub screen: u32,
    /// `f.chosenCard`: a card ordinal of the block.
    pub chosen_card_tag: u32,
    pub chosen_card: i32,
    /// 1 when `f` has a `cards` field.
    pub has_cards: u32,
}

/// The view `sts_episode_view` returns.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StsView {
    pub magic: u32,
    /// [`STS_CAPI_VERSION`].
    pub capi_version: u32,
    pub view_size: u32,
    pub n_regions: u32,
    /// `sts_view_layout_hash`.
    pub view_layout_hash: u64,
    /// Never 0 and never reused within the process: names this view among every handle's.
    pub view_id: u64,
    /// Per [`StsRegion`]: the view's refresh count when the region last changed (1 at the
    /// first fill). Equal generations within one `view_id` mean equal bytes.
    pub generation: [u64; STS_VIEW_REGIONS],
    pub event: StsEventFields,
    pub block: StsStateBlock,
}

/// A handle's view and the scratch block each refresh fills before comparing.
pub(crate) struct ViewStore {
    view: Box<StsView>,
    scratch: Box<StsStateBlock>,
    refreshes: u64,
}

fn next_view_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// A boxed all-zero `T` (a block record: integers and arrays of them).
fn zeroed_box<T>() -> Box<T> {
    let layout = std::alloc::Layout::new::<T>();
    // SAFETY: a non-zero-sized layout; all-zero bytes are a valid `T` for the block's records.
    unsafe {
        let p = std::alloc::alloc_zeroed(layout) as *mut T;
        if p.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Box::from_raw(p)
    }
}

fn bytes_of<T: ?Sized>(x: &T) -> &[u8] {
    // SAFETY: block records have no padding (layout.rs checks it), so every byte is initialised.
    unsafe { std::slice::from_raw_parts(x as *const T as *const u8, std::mem::size_of_val(x)) }
}

/// Copies `from` into `to` when their bytes differ; returns whether they did.
fn sync<T: Copy>(to: &mut T, from: &T) -> bool {
    if bytes_of(to) == bytes_of(from) {
        return false;
    }
    *to = *from;
    true
}

/// [`sync`] of a list's count and its entries: entries past both counts are zero in both.
fn sync_list<T: Copy>(to_n: &mut u32, to: &mut [T], from_n: u32, from: &[T]) -> bool {
    let k = (*to_n).max(from_n) as usize;
    let k = k.min(to.len());
    if *to_n == from_n && bytes_of(&to[..k]) == bytes_of(&from[..k]) {
        return false;
    }
    to[..k].copy_from_slice(&from[..k]);
    *to_n = from_n;
    true
}

/// [`sync`] of `to`'s bytes `r` from `from`'s.
fn sync_bytes<T: Copy>(to: &mut T, from: &T, r: std::ops::Range<usize>) -> bool {
    let src = &bytes_of(from)[r.clone()];
    // SAFETY: block records have no padding and every byte pattern is valid; `r` is in bounds
    // (the slice above checked it against the same type).
    let dst =
        unsafe { std::slice::from_raw_parts_mut((to as *mut T as *mut u8).add(r.start), r.len()) };
    if dst == src {
        return false;
    }
    dst.copy_from_slice(src);
    true
}

fn sync_pile(to: &mut StsPile, from: &StsPile) -> bool {
    sync_list(&mut to.n, &mut to.ord, from.n, &from.ord)
}

/// [`sync`] of the player, its piles compared up to their counts.
fn sync_player(to: &mut StsPlayer, from: &StsPlayer) -> bool {
    let head = std::mem::offset_of!(StsPlayer, master_deck);
    let mut changed = sync_bytes(to, from, 0..head);
    for (t, f) in to.piles_mut().into_iter().zip(from.piles()) {
        changed |= sync_pile(t, f);
    }
    changed
}

/// [`sync`] of the ui, its grid target compared up to its count.
fn sync_ui(to: &mut StsUi, from: &StsUi) -> bool {
    let (g, e) = StsUi::grid_target_bytes();
    let before = sync_bytes(to, from, 0..g);
    let grid = sync_pile(&mut to.grid_target, &from.grid_target);
    let after = sync_bytes(to, from, e..std::mem::size_of::<StsUi>());
    before | grid | after
}

fn tag_i32(v: Option<&Value>, null_is_absent: bool) -> (u32, i32) {
    match v {
        None => (StsFieldTag::Absent as u32, 0),
        Some(Value::Null) if null_is_absent => (StsFieldTag::Absent as u32, 0),
        Some(Value::Null) => (StsFieldTag::Null as u32, 0),
        Some(Value::Int(i)) => match i32::try_from(*i) {
            Ok(i) => (StsFieldTag::Value as u32, i),
            Err(_) => (StsFieldTag::Other as u32, 0),
        },
        Some(_) => (StsFieldTag::Other as u32, 0),
    }
}

/// The event's fields of the decision `ord` numbers, read from the `f` the canonical dump
/// writes (`sts_engine::events::dump_f`), so they are the JSON path's values.
fn event_fields(ep: &Episode, ord: &Ordinals) -> StsEventFields {
    let r = &ep.game.room;
    let Some(e) = r.event.as_deref() else {
        return StsEventFields::default();
    };
    if !matches!(r.class, RoomClass::EventRoom | RoomClass::NeowRoom) {
        return StsEventFields::default();
    }
    let f = sts_engine::events::dump_f(&e.data, &ord.dump_cx(&ep.game));
    let (screen_num_tag, screen_num) = tag_i32(f.get("screenNum"), false);
    let (screen_tag, screen) = match f.get("screen") {
        None => (StsFieldTag::Absent as u32, 0),
        Some(Value::Null) => (StsFieldTag::Null as u32, 0),
        Some(Value::Str(s)) => (StsFieldTag::Value as u32, names().intern(s)),
        Some(_) => (StsFieldTag::Other as u32, 0),
    };
    // A null `chosenCard` is read as no card, as an absent one is.
    let (chosen_card_tag, chosen_card) = tag_i32(f.get("chosenCard"), true);
    StsEventFields {
        present: 1,
        screen_num_tag,
        screen_num,
        screen_tag,
        screen,
        chosen_card_tag,
        chosen_card,
        has_cards: f.get("cards").is_some().into(),
    }
}

impl ViewStore {
    /// A view of the episode's current decision.
    pub(crate) fn new(ep: &Episode) -> Result<ViewStore, FillError> {
        let mut view: Box<StsView> = zeroed_box();
        view.magic = STS_VIEW_MAGIC;
        view.capi_version = STS_CAPI_VERSION;
        view.view_size = std::mem::size_of::<StsView>() as u32;
        view.n_regions = STS_VIEW_REGIONS as u32;
        view.view_layout_hash = crate::layout::view_layout_hash();
        view.view_id = next_view_id();
        let mut store = ViewStore {
            view,
            scratch: zeroed_box(),
            refreshes: 0,
        };
        store.refresh(ep)?;
        Ok(store)
    }

    pub(crate) fn view(&self) -> &StsView {
        &self.view
    }

    pub(crate) fn is_valid(&self) -> bool {
        self.view.magic == STS_VIEW_MAGIC
    }

    pub(crate) fn set_valid(&mut self, valid: bool) {
        self.view.magic = if valid { STS_VIEW_MAGIC } else { 0 };
    }

    /// Rewrites the view to the episode's current decision, bumping the generation of each
    /// region whose bytes changed. On a failure the view is left as it was.
    pub(crate) fn refresh(&mut self, ep: &Episode) -> Result<(), FillError> {
        let ord = ep.ordinals();
        clear_written(&mut self.scratch);
        if let Err(e) = fill_zeroed(ep, &ord, &mut self.scratch) {
            // A fill cut short may leave entries past a count it never wrote.
            // SAFETY: all-zero bytes are a valid block.
            unsafe { std::ptr::write_bytes(&mut *self.scratch as *mut StsStateBlock, 0, 1) };
            return Err(e);
        }
        let event = if self.scratch.room.event_present != 0 {
            event_fields(ep, &ord)
        } else {
            StsEventFields::default()
        };
        self.refreshes += 1;
        let now = self.refreshes;
        let (v, s) = (&mut *self.view, &*self.scratch);
        let b = &mut v.block;
        let changed = [
            sync(&mut b.header, &s.header),
            sync(&mut b.run, &s.run),
            sync(&mut b.rng, &s.rng),
            sync_player(&mut b.player, &s.player),
            sync_list(
                &mut b.n_monsters,
                &mut b.monsters,
                s.n_monsters,
                &s.monsters,
            ),
            sync_list(&mut b.n_cards, &mut b.cards, s.n_cards, &s.cards),
            sync_ui(&mut b.ui, &s.ui),
            sync(&mut b.room, &s.room),
            sync_list(&mut b.n_legal, &mut b.legal, s.n_legal, &s.legal),
            sync(&mut v.event, &event),
        ];
        for (r, c) in changed.into_iter().enumerate() {
            if c || now == 1 {
                v.generation[r] = now;
            }
        }
        Ok(())
    }
}
