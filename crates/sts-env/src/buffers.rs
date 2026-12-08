//! Safe views of the ring and the final pool (DESIGN §8 "Buffer contract").
//!
//! Python owns the buffers. `sts-py` turns the bound numpy arrays into the slices below (the
//! only `unsafe` step, done once per call); everything here is safe slicing. Blocks split
//! into disjoint per-env rows, so rayon workers never share a row.
//!
//! Layouts (C order, per table):
//! - ring: `[T, N, ...table shape]`;
//! - final pool: `[N, Kf, ...table shape]` plus `final_gen [N, Kf]`.

use crate::schema::{
    EP_STATS, EVENTS, OBS_TABLES, T_ACT_DECK, T_BAGS, T_CARDS, T_CARDS_B, T_CARDS_DRAW, T_COUNTS,
    T_HAND_DMG, T_HASHES, T_MAP, T_MASK, T_MONSTERS, T_NEXT_HAND, T_OPTIONS, T_ORBS, T_PATHS,
    T_POTIONS, T_POWERS, T_RELICS, T_SCALARS,
};

/// Splits `x` (made of equal `per` sized slots) into slot `s` (mutable) and slot `p`
/// (shared), which must differ.
fn slot_pair<T>(x: &mut [T], per: usize, s: usize, p: usize) -> (&mut [T], &[T]) {
    debug_assert_ne!(s, p);
    if p < s {
        let (a, b) = x.split_at_mut(s * per);
        (&mut b[..per], &a[p * per..(p + 1) * per])
    } else {
        let (a, b) = x.split_at_mut(p * per);
        (&mut a[s * per..(s + 1) * per], &b[..per])
    }
}

/// Zeroes the table `t`: every element ends 0, as with `fill(0)`. A table of 512 bytes or more is
/// zeroed by blocks of 64 bytes, each written only if it holds a nonzero element (its elements
/// OR-ed together first), so a block already zero is read but never written and its cache lines
/// stay clean. A pool row's encode leaves most of its ~10 KB at zero (its tables' unused tails, as
/// the row's last occupant left them), and a write makes each such line a read for ownership plus
/// a write-back to memory: on a many-threaded pool, bound by that traffic, the plain fill cost the
/// encode ~15% (spd4, a 9950X, 16 threads: the encode 578 -> 490 ns a row, the pool step 844 ->
/// 766; one thread level).
#[inline]
pub fn zero_dirty_blocks<T: DirtyZero>(t: &mut [T]) {
    // A small table (a few lines, mostly written by the encode anyway) is filled outright: the
    // tests' reads cost a one-thread pool more than its few write-backs.
    if std::mem::size_of_val(t) < 512 {
        t.fill(T::ZERO);
    } else {
        T::zero_dirty(t);
    }
}

/// An observation table's element type for [`zero_dirty_blocks`]: its 64-byte blocks as
/// fixed-size arrays, so a block's test is a few vector loads and ORs.
pub trait DirtyZero: Copy + PartialEq {
    const ZERO: Self;
    /// Zeroes `t`, writing only the 64-byte blocks (and the tail) that hold a nonzero element.
    fn zero_dirty(t: &mut [Self]);
}

macro_rules! dirty_zero {
    ($($t:ty => $n:literal),*) => {$(
        const _: () = assert!($n * std::mem::size_of::<$t>() == 64);
        impl DirtyZero for $t {
            const ZERO: $t = 0;
            #[inline]
            fn zero_dirty(t: &mut [$t]) {
                let (blocks, rest) = t.as_chunks_mut::<$n>();
                for b in blocks {
                    if b.iter().fold(0, |a, &x| a | x) != 0 {
                        *b = [0; $n];
                    }
                }
                if rest.iter().any(|&x| x != 0) {
                    rest.fill(0);
                }
            }
        }
    )*};
}
dirty_zero!(i32 => 16, i16 => 32, u8 => 64);

macro_rules! obs_views {
    ($($f:ident : $t:ty = $spec:ident),* $(,)?) => {
        /// One observation (all obs tables) of one env, mutable.
        pub struct ObsRow<'a> {
            $(pub $f: &'a mut [$t],)*
        }

        /// One observation of one env, shared.
        #[derive(Clone, Copy)]
        pub struct ObsRowRef<'a> {
            $(pub $f: &'a [$t],)*
        }

        /// Observations of `len` consecutive items (envs, or env × slot), mutable.
        pub struct ObsBlock<'a> {
            $(pub $f: &'a mut [$t],)*
        }

        /// Observations of consecutive items, shared.
        #[derive(Clone, Copy)]
        pub struct ObsBlockRef<'a> {
            $(pub $f: &'a [$t],)*
        }

        /// Elements per item of each obs table, in canonical order.
        pub const OBS_ELEMS: [usize; OBS_TABLES.len()] = [$($spec.elems()),*];

        impl ObsRow<'_> {
            /// Zeroes every table.
            pub fn zero(&mut self) {
                $(self.$f.fill(0);)*
            }
            /// Zeroes every table as [`Self::zero`] does, writing only the 64-byte blocks that
            /// hold a nonzero element ([`zero_dirty_blocks`]): the encoder's first step on a
            /// reused output row, most of whose blocks the row's last occupant left zero.
            pub fn zero_dirty(&mut self) {
                $(zero_dirty_blocks(&mut *self.$f);)*
            }
            pub fn copy_from(&mut self, src: &ObsRowRef<'_>) {
                $(self.$f.copy_from_slice(src.$f);)*
            }
            pub fn as_ref(&self) -> ObsRowRef<'_> {
                ObsRowRef { $($f: &*self.$f,)* }
            }
            /// Copies `src`'s tables into the tables this row holds (an empty table is one the
            /// caller left out: [`ObsBlock::row_held`]).
            pub fn copy_held_from(&mut self, src: &ObsRowRef<'_>) {
                $(if !self.$f.is_empty() {
                    self.$f.copy_from_slice(src.$f);
                })*
            }
        }

        impl<'a> ObsBlock<'a> {
            /// A block of no items.
            pub fn empty() -> Self {
                ObsBlock { $($f: &mut [],)* }
            }
            /// Number of items in the block.
            pub fn len(&self) -> usize {
                self.scalars.len() / T_SCALARS.elems()
            }
            pub fn is_empty(&self) -> bool {
                self.len() == 0
            }
            /// Checks that every table holds exactly `items` items.
            pub fn check_len(&self, items: usize) -> Result<(), String> {
                $(if self.$f.len() != items * $spec.elems() {
                    return Err(format!("table {} holds {} elements, expected {}",
                        stringify!($f), self.$f.len(), items * $spec.elems()));
                })*
                Ok(())
            }
            /// Splits after `items` items.
            pub fn split_at(self, items: usize) -> (ObsBlock<'a>, ObsBlock<'a>) {
                $(let $f = self.$f.split_at_mut(items * $spec.elems());)*
                (ObsBlock { $($f: $f.0,)* }, ObsBlock { $($f: $f.1,)* })
            }
            /// Checks that every table holds exactly `items` items or none (a block whose
            /// caller left tables out: `sts::replay`'s output).
            pub fn check_held_len(&self, items: usize) -> Result<(), String> {
                $(if !self.$f.is_empty() && self.$f.len() != items * $spec.elems() {
                    return Err(format!("table {} holds {} elements, expected {} or none",
                        stringify!($f), self.$f.len(), items * $spec.elems()));
                })*
                Ok(())
            }
            /// [`Self::split_at`] where tables may be empty: an empty table stays empty on
            /// both sides.
            pub fn split_held_at(self, items: usize) -> (ObsBlock<'a>, ObsBlock<'a>) {
                $(let $f = if self.$f.is_empty() {
                    (&mut [][..], &mut [][..])
                } else {
                    self.$f.split_at_mut(items * $spec.elems())
                };)*
                (ObsBlock { $($f: $f.0,)* }, ObsBlock { $($f: $f.1,)* })
            }
            /// [`Self::row`] where tables may be empty: an empty table gives an empty slice.
            pub fn row_held(&mut self, i: usize) -> ObsRow<'_> {
                ObsRow { $($f: if self.$f.is_empty() {
                    &mut []
                } else {
                    &mut self.$f[i * $spec.elems()..(i + 1) * $spec.elems()]
                },)* }
            }
            /// Item `i`.
            pub fn row(&mut self, i: usize) -> ObsRow<'_> {
                ObsRow { $($f: &mut self.$f[i * $spec.elems()..(i + 1) * $spec.elems()],)* }
            }
            /// Items `[i * k, (i + 1) * k)` as a block.
            pub fn items(&mut self, i: usize, k: usize) -> ObsBlock<'_> {
                ObsBlock { $($f: &mut self.$f[i * k * $spec.elems()..(i + 1) * k * $spec.elems()],)* }
            }
            /// Reborrows the block.
            pub fn reborrow(&mut self) -> ObsBlock<'_> {
                ObsBlock { $($f: &mut *self.$f,)* }
            }
            /// With the block made of slots of `n` items: slot `s` mutable, and slot `p`
            /// shared when `p` is another slot.
            pub fn slot_pair(&mut self, n: usize, s: usize, p: Option<usize>)
                -> (ObsBlock<'_>, Option<ObsBlockRef<'_>>)
            {
                match p {
                    Some(p) if p != s => {
                        $(let $f = slot_pair(&mut *self.$f, n * $spec.elems(), s, p);)*
                        (ObsBlock { $($f: $f.0,)* }, Some(ObsBlockRef { $($f: $f.1,)* }))
                    }
                    _ => (self.items(s, n), None),
                }
            }
        }

        impl<'a> ObsBlockRef<'a> {
            pub fn split_at(self, items: usize) -> (ObsBlockRef<'a>, ObsBlockRef<'a>) {
                $(let $f = self.$f.split_at(items * $spec.elems());)*
                (ObsBlockRef { $($f: $f.0,)* }, ObsBlockRef { $($f: $f.1,)* })
            }
            pub fn row(&self, i: usize) -> ObsRowRef<'a> {
                ObsRowRef { $($f: &self.$f[i * $spec.elems()..(i + 1) * $spec.elems()],)* }
            }
        }

        /// Owned observation storage for `items` items (Rust tests and benches; Python
        /// allocates its own).
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub struct ObsStore {
            $(pub $f: Vec<$t>,)*
        }

        impl ObsStore {
            pub fn new(items: usize) -> Self {
                Self { $($f: vec![0; items * $spec.elems()],)* }
            }
            pub fn block(&mut self) -> ObsBlock<'_> {
                ObsBlock { $($f: &mut self.$f,)* }
            }
            /// Feeds every table's bytes (little-endian) to `f`, in canonical order.
            pub fn for_each_bytes(&self, mut f: impl FnMut(&[u8])) {
                $(for v in &self.$f { f(&v.to_le_bytes()); })*
            }
            /// Writes table `name`'s values (little-endian) to the front of `out`; returns the
            /// bytes written, or `None` for a name no table has. Panics when `out` is short.
            pub fn write_le(&self, name: &str, out: &mut [u8]) -> Option<usize> {
                $(if $spec.name == name {
                    let mut at = 0;
                    for v in &self.$f {
                        let b = v.to_le_bytes();
                        out[at..at + b.len()].copy_from_slice(&b);
                        at += b.len();
                    }
                    return Some(at);
                })*
                None
            }
        }
    };
}

obs_views! {
    scalars: i32 = T_SCALARS,
    cards: i16 = T_CARDS,
    cards_b: u8 = T_CARDS_B,
    hand_dmg: i16 = T_HAND_DMG,
    monsters: i16 = T_MONSTERS,
    powers: i16 = T_POWERS,
    potions: i16 = T_POTIONS,
    options: i16 = T_OPTIONS,
    relics: i16 = T_RELICS,
    map: u8 = T_MAP,
    mask: u8 = T_MASK,
    paths: u8 = T_PATHS,
    bags: i16 = T_BAGS,
    cards_draw: i16 = T_CARDS_DRAW,
    next_hand: i16 = T_NEXT_HAND,
    act_deck: i16 = T_ACT_DECK,
    orbs: i16 = T_ORBS,
    counts: i16 = T_COUNTS,
    hashes: i32 = T_HASHES,
}

const _: () = {
    let mut i = 0;
    while i < OBS_TABLES.len() {
        assert!(OBS_TABLES[i].elems() == OBS_ELEMS[i]);
        i += 1;
    }
};

/// Everything an env writes for one step: its observation plus the ring-only buffers.
pub struct StepRow<'a> {
    pub obs: ObsRow<'a>,
    pub events: &'a mut [i32],
    pub ep_stats: &'a mut [i32],
    pub terminated: &'a mut u8,
    pub truncated: &'a mut u8,
    pub outcome: &'a mut u8,
    pub error_code: &'a mut u8,
    pub final_ref: &'a mut i16,
}

/// One ring slot for a block of envs.
pub struct StepBlock<'a> {
    pub obs: ObsBlock<'a>,
    pub events: &'a mut [i32],
    pub ep_stats: &'a mut [i32],
    pub terminated: &'a mut [u8],
    pub truncated: &'a mut [u8],
    pub outcome: &'a mut [u8],
    pub error_code: &'a mut [u8],
    pub final_ref: &'a mut [i16],
}

impl<'a> StepBlock<'a> {
    /// A block of no rows.
    pub fn empty() -> Self {
        StepBlock {
            obs: ObsBlock::empty(),
            events: &mut [],
            ep_stats: &mut [],
            terminated: &mut [],
            truncated: &mut [],
            outcome: &mut [],
            error_code: &mut [],
            final_ref: &mut [],
        }
    }

    pub fn split_at(self, n: usize) -> (StepBlock<'a>, StepBlock<'a>) {
        let (o0, o1) = self.obs.split_at(n);
        let (e0, e1) = self.events.split_at_mut(n * EVENTS);
        let (s0, s1) = self.ep_stats.split_at_mut(n * EP_STATS);
        let (t0, t1) = self.terminated.split_at_mut(n);
        let (u0, u1) = self.truncated.split_at_mut(n);
        let (c0, c1) = self.outcome.split_at_mut(n);
        let (r0, r1) = self.error_code.split_at_mut(n);
        let (f0, f1) = self.final_ref.split_at_mut(n);
        (
            StepBlock {
                obs: o0,
                events: e0,
                ep_stats: s0,
                terminated: t0,
                truncated: u0,
                outcome: c0,
                error_code: r0,
                final_ref: f0,
            },
            StepBlock {
                obs: o1,
                events: e1,
                ep_stats: s1,
                terminated: t1,
                truncated: u1,
                outcome: c1,
                error_code: r1,
                final_ref: f1,
            },
        )
    }

    pub fn row(&mut self, i: usize) -> StepRow<'_> {
        StepRow {
            obs: self.obs.row(i),
            events: &mut self.events[i * EVENTS..(i + 1) * EVENTS],
            ep_stats: &mut self.ep_stats[i * EP_STATS..(i + 1) * EP_STATS],
            terminated: &mut self.terminated[i],
            truncated: &mut self.truncated[i],
            outcome: &mut self.outcome[i],
            error_code: &mut self.error_code[i],
            final_ref: &mut self.final_ref[i],
        }
    }
}

/// The whole ring `[T, N, ...]`.
pub struct Ring<'a> {
    pub t: usize,
    pub n: usize,
    /// Obs tables over all `T * N` items.
    pub obs: ObsBlock<'a>,
    pub events: &'a mut [i32],
    pub ep_stats: &'a mut [i32],
    pub terminated: &'a mut [u8],
    pub truncated: &'a mut [u8],
    pub outcome: &'a mut [u8],
    pub error_code: &'a mut [u8],
    pub final_ref: &'a mut [i16],
}

impl Ring<'_> {
    /// Checks every buffer's length against `t * n`.
    pub fn check(&self) -> Result<(), String> {
        let items = self.t * self.n;
        self.obs.check_len(items)?;
        let ok = self.events.len() == items * EVENTS
            && self.ep_stats.len() == items * EP_STATS
            && self.terminated.len() == items
            && self.truncated.len() == items
            && self.outcome.len() == items
            && self.error_code.len() == items
            && self.final_ref.len() == items;
        if ok {
            Ok(())
        } else {
            Err("ring buffer lengths do not match [T, N]".into())
        }
    }

    /// Slot `s` for writing, and slot `p`'s observations for reading when `p` is another slot.
    pub fn slot(&mut self, s: usize, p: Option<usize>) -> (StepBlock<'_>, Option<ObsBlockRef<'_>>) {
        let n = self.n;
        let (obs, prev) = self.obs.slot_pair(n, s, p);
        let r = s * n..(s + 1) * n;
        (
            StepBlock {
                obs,
                events: &mut self.events[s * n * EVENTS..(s + 1) * n * EVENTS],
                ep_stats: &mut self.ep_stats[s * n * EP_STATS..(s + 1) * n * EP_STATS],
                terminated: &mut self.terminated[r.clone()],
                truncated: &mut self.truncated[r.clone()],
                outcome: &mut self.outcome[r.clone()],
                error_code: &mut self.error_code[r.clone()],
                final_ref: &mut self.final_ref[r],
            },
            prev,
        )
    }
}

/// The final pool `[N, Kf, ...]` plus `final_gen [N, Kf]`.
pub struct FinalPool<'a> {
    pub kf: usize,
    pub obs: ObsBlock<'a>,
    pub gen_: &'a mut [i32],
}

impl<'a> FinalPool<'a> {
    pub fn check(&self, n: usize) -> Result<(), String> {
        if self.kf == 0 || self.kf > i16::MAX as usize {
            return Err(format!("Kf = {} out of range", self.kf));
        }
        self.obs.check_len(n * self.kf)?;
        if self.gen_.len() != n * self.kf {
            return Err("final_gen length does not match [N, Kf]".into());
        }
        Ok(())
    }
    pub fn split_at(self, envs: usize) -> (FinalPool<'a>, FinalPool<'a>) {
        let (o0, o1) = self.obs.split_at(envs * self.kf);
        let (g0, g1) = self.gen_.split_at_mut(envs * self.kf);
        (
            FinalPool {
                kf: self.kf,
                obs: o0,
                gen_: g0,
            },
            FinalPool {
                kf: self.kf,
                obs: o1,
                gen_: g1,
            },
        )
    }
    /// Env `i`'s `Kf` slots.
    pub fn env(&mut self, i: usize) -> FinalPool<'_> {
        let kf = self.kf;
        FinalPool {
            kf,
            obs: self.obs.items(i, kf),
            gen_: &mut self.gen_[i * kf..(i + 1) * kf],
        }
    }
    pub fn reborrow(&mut self) -> FinalPool<'_> {
        FinalPool {
            kf: self.kf,
            obs: self.obs.reborrow(),
            gen_: &mut *self.gen_,
        }
    }
}

/// Owned ring (Rust tests, benches).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RingStore {
    pub t: usize,
    pub n: usize,
    pub obs: ObsStore,
    pub events: Vec<i32>,
    pub ep_stats: Vec<i32>,
    pub terminated: Vec<u8>,
    pub truncated: Vec<u8>,
    pub outcome: Vec<u8>,
    pub error_code: Vec<u8>,
    pub final_ref: Vec<i16>,
}

impl RingStore {
    pub fn new(t: usize, n: usize) -> Self {
        let items = t * n;
        Self {
            t,
            n,
            obs: ObsStore::new(items),
            events: vec![0; items * EVENTS],
            ep_stats: vec![0; items * EP_STATS],
            terminated: vec![0; items],
            truncated: vec![0; items],
            outcome: vec![0; items],
            error_code: vec![0; items],
            final_ref: vec![0; items],
        }
    }
    pub fn view(&mut self) -> Ring<'_> {
        Ring {
            t: self.t,
            n: self.n,
            obs: self.obs.block(),
            events: &mut self.events,
            ep_stats: &mut self.ep_stats,
            terminated: &mut self.terminated,
            truncated: &mut self.truncated,
            outcome: &mut self.outcome,
            error_code: &mut self.error_code,
            final_ref: &mut self.final_ref,
        }
    }
}

/// Owned final pool (Rust tests, benches).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FinalStore {
    pub kf: usize,
    pub obs: ObsStore,
    pub gen_: Vec<i32>,
}

impl FinalStore {
    pub fn new(n: usize, kf: usize) -> Self {
        Self {
            kf,
            obs: ObsStore::new(n * kf),
            gen_: vec![0; n * kf],
        }
    }
    pub fn view(&mut self) -> FinalPool<'_> {
        FinalPool {
            kf: self.kf,
            obs: self.obs.block(),
            gen_: &mut self.gen_,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `zero_dirty_blocks` leaves every element 0, for each element type, below and above the
    /// 512-byte threshold, with a partial last block, from zero, sparse and dense contents.
    #[test]
    fn zero_dirty_blocks_zeroes_every_element() {
        let mut s = 0x9e37_79b9_u64;
        let mut next = move || {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            s >> 33
        };
        for len in [0, 1, 31, 64, 100, 255, 256, 257, 511, 600, 1031, 2880] {
            for density in [0, 1, 7, 100] {
                let mut on = || next() % 100 < density;
                let mut a: Vec<i32> = (0..len).map(|_| on() as i32 * 7).collect();
                let mut b: Vec<i16> = (0..len).map(|_| on() as i16 * -3).collect();
                let mut c: Vec<u8> = (0..len).map(|_| on() as u8 * 200).collect();
                zero_dirty_blocks(&mut a);
                zero_dirty_blocks(&mut b);
                zero_dirty_blocks(&mut c);
                assert!(a.iter().all(|&x| x == 0), "i32 len {len} density {density}");
                assert!(b.iter().all(|&x| x == 0), "i16 len {len} density {density}");
                assert!(c.iter().all(|&x| x == 0), "u8 len {len} density {density}");
            }
        }
    }
}
