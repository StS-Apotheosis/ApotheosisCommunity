//! The search pool (docs/research/2026-10-03-search-pool-api.md §3; DESIGN §14; notes/design.md
//! "Learning approach"): waves of cloned env slots that a search expands and steps in batches,
//! for one-step lookahead and Gumbel-style search over determinized states. Python owns the
//! tree; this side only copies, steps and encodes.
//!
//! - **A slot is an [`EnvSlot`]**, not a bare game: a leaf's observation and the ends of a
//!   rollout read env state outside the game (the no-forward-progress rule's count, the caps'
//!   counters, the turn and HP lost this combat). A child is made by
//!   [`EnvSlot::copy_episode_from`] and stepped by [`EnvSlot::step_leaf`], the env's own step
//!   without the autoreset: mask validation, the auto chain, the stall rule, the caps, the
//!   `events` row, `ep_stats` at an end, and the next decision's observation and mask (a done
//!   child gets its final observation with an all-zero mask). Slots are built from
//!   [`EnvGame::pool_config`]: the env's own configuration, but for the real game's free-kill
//!   export, which a pool slot never computes (its `scalars` 53-56 stay 0; track FK-3); each
//!   slot's game is told it is a pool slot's ([`EnvGame::mark_pool_slot`]: the real game keeps
//!   its `paths` records per worker thread).
//! - **Waves.** Each call makes one contiguous wave of slots, so children are a contiguous
//!   `par_iter_mut` zipped with the output rows while parents are shared references into
//!   earlier waves: row `k` is child `k`, and no `unsafe` anywhere. Slot ids are flat `u32`s (a
//!   wave's offset plus its index), invalid after [`VecEnvCore::pool_clear`], which keeps every
//!   wave's allocations for reuse. [`VecEnvCore::pool_release`] gives back single slots while
//!   every other id stays valid, for a search whose lines outlive a call (the asynchronous
//!   macro search, docs/research/2026-10-24-async-macro-search-design.md §3.2 (a)): a released
//!   slot leaves a tombstone in its wave, its id is refused from then on, and its allocations
//!   join the spare list that later waves take from first. [`VecEnvCore::pool_shrink`] is
//!   `pool_clear` plus freeing the spare slots past a count, returned to the allocator for
//!   reuse in this process (an env kept after a large wave).
//! - **Determinization** happens once per root ([`VecEnvCore::pool_roots`]): the hidden state
//!   is resampled from a seed Python gives, so a search never reads the true draw order or RNG
//!   state, and a child's step is deterministic (the same parent and action give the same child).
//!   Several determinizations of one env are several roots. A game that cannot be determinized
//!   faithfully (a Runic Dome combat whose hidden rolls were not recorded) is refused. [`VecEnvCore::pool_fork`] is
//!   `pool_roots` with pool slots as the sources: copies of a searched state, each determinized
//!   again with a seed of its own (a line's rerolls) or left as plain clones.
//! - **Output blocks** have the layout of one ring slot, `[K, ...]` per table, so Python's
//!   featurizer and reward code read a wave as they read a rollout step.

use crate::buffers::StepBlock;
use crate::game::EnvGame;
use crate::schema::{EP_STATS, EVENTS};
use crate::slot::EnvSlot;
use crate::vec_env::{CoreError, VecEnvCore};
use rayon::iter::plumbing::{Consumer, Producer, ProducerCallback, UnindexedConsumer, bridge};
use rayon::prelude::*;
use std::ops::Range;

/// The id bit of a pool slot's `EnvSlot` id (the id it was built with; it only tells a pool
/// slot from an env in a debugger, since pool slots draw no seeds and write no repros).
const POOL_ID: u64 = 1 << 40;

/// Pool slot `id`: built from the pool's configuration, its game told it is a pool slot's.
fn pool_slot<G: EnvGame>(id: u32, master: u64, cfg: &G::Config) -> EnvSlot<G> {
    let mut s = EnvSlot::<G>::new(POOL_ID | id as u64, master, cfg);
    s.game.mark_pool_slot();
    s
}

/// The error for a released slot's id.
fn released(id: u32) -> CoreError {
    CoreError::Pool(format!("slot {id} was released"))
}

/// The pool slots of one [`VecEnvCore`] (module docs). Slots are boxed: a wave moves pointers,
/// not the 5 KB slots, and a released slot keeps its allocations in `spare`.
pub struct SearchPool<G: EnvGame> {
    /// The waves in creation order. A released slot is a tombstone (`None`), so every other
    /// slot keeps its id.
    waves: Vec<Vec<Option<Box<EnvSlot<G>>>>>,
    /// `offsets[w]` is wave `w`'s first slot id; the last entry is the next id.
    offsets: Vec<u32>,
    /// Slots released by `release` and `clear`, one flat list, so the slot count settles at the
    /// largest live total whatever the wave sizes (a wave takes from its end and gives back to
    /// it).
    spare: Vec<Box<EnvSlot<G>>>,
    /// The slots in `waves`: the ids handed out minus the tombstones.
    live: usize,
}

impl<G: EnvGame> Default for SearchPool<G> {
    fn default() -> Self {
        Self::new()
    }
}

impl<G: EnvGame> SearchPool<G> {
    pub fn new() -> Self {
        SearchPool {
            waves: Vec::new(),
            offsets: vec![0],
            spare: Vec::new(),
            live: 0,
        }
    }

    /// Slot ids handed out since the last `clear` (the next id): a released slot keeps its id,
    /// so it counts here and not in [`Self::live`].
    pub fn len(&self) -> usize {
        *self.offsets.last().expect("an offset") as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Live slots: made since the last `clear` and not released.
    pub fn live(&self) -> usize {
        self.live
    }

    /// Waves since the last `clear`.
    pub fn waves(&self) -> usize {
        self.waves.len()
    }

    fn locate(&self, id: u32) -> Result<(usize, usize), CoreError> {
        if id as usize >= self.len() {
            return Err(CoreError::Pool(format!(
                "slot {id} does not exist (the pool holds {} slots)",
                self.len()
            )));
        }
        let w = self.offsets.partition_point(|&o| o <= id) - 1;
        Ok((w, (id - self.offsets[w]) as usize))
    }

    /// Slot `id`, refused once released.
    pub fn slot(&self, id: u32) -> Result<&EnvSlot<G>, CoreError> {
        let (w, i) = self.locate(id)?;
        self.waves[w][i].as_deref().ok_or_else(|| released(id))
    }

    /// Slots that exist, live or spare: since a wave takes spare slots first, the most that were
    /// ever live at once.
    pub fn capacity(&self) -> usize {
        self.live + self.spare.len()
    }

    /// A wave of exactly `k` slots: spare slots first, the rest built by `make` (given the
    /// slot's id).
    fn take_wave(
        &mut self,
        k: usize,
        mut make: impl FnMut(u32) -> EnvSlot<G>,
    ) -> Vec<Box<EnvSlot<G>>> {
        let start = self.len() as u32;
        let from_spare = k.min(self.spare.len());
        let mut wave: Vec<Box<EnvSlot<G>>> = Vec::with_capacity(k);
        wave.extend(self.spare.drain(self.spare.len() - from_spare..));
        while wave.len() < k {
            wave.push(Box::new(make(start + wave.len() as u32)));
        }
        wave
    }

    /// Adds a wave from `take_wave`, every slot live.
    fn push_wave(&mut self, wave: Vec<Box<EnvSlot<G>>>) {
        let next = self.len() as u32 + wave.len() as u32;
        self.live += wave.len();
        // In place: an `Option<Box<_>>` is a `Box`'s size, so the collect keeps the allocation.
        self.waves.push(wave.into_iter().map(Some).collect());
        self.offsets.push(next);
    }

    /// The slots `ids` (distinct live slots of any waves) as mutable references in batch order:
    /// entry `n` is slot `ids[n]`. Each is carved out of its wave in pool order, so the work and
    /// memory are in proportion to the batch and the waves, not to the span of a wave it covers
    /// (a playout's late calls step a few lines spread over large waves). A slot named twice or
    /// released is an error.
    fn slots_mut(&mut self, ids: &[u32]) -> Result<Vec<&mut EnvSlot<G>>, CoreError> {
        let k = ids.len();
        // Each named slot's wave, index and batch position, in pool order.
        let mut order: Vec<(usize, usize, usize)> = Vec::with_capacity(k);
        for (n, &id) in ids.iter().enumerate() {
            let (w, i) = self.locate(id)?;
            if self.waves[w][i].is_none() {
                return Err(released(id));
            }
            order.push((w, i, n));
        }
        order.sort_unstable();
        if let Some(p) = order
            .windows(2)
            .find(|p| (p[0].0, p[0].1) == (p[1].0, p[1].1))
        {
            return Err(CoreError::Pool(format!(
                "slot {} is named twice",
                ids[p[0].2]
            )));
        }
        let mut named: Vec<Option<&mut EnvSlot<G>>> = (0..k).map(|_| None).collect();
        let mut next = order.iter().peekable();
        // From the first named wave on: a long run of single releases (a playout whose lines
        // are rooted and released one root at a time) leaves hundreds of thousands of waves of
        // tombstones before the live ones, and this walk ran over all of them at every call.
        let first = order.first().map_or(0, |o| o.0);
        for (w, wave) in self.waves.iter_mut().enumerate().skip(first) {
            let mut rest: &mut [Option<Box<EnvSlot<G>>>] = wave;
            let mut at = 0;
            while let Some(&&(ww, i, n)) = next.peek() {
                if ww != w {
                    break;
                }
                next.next();
                let (slot, tail) = std::mem::take(&mut rest)[i - at..]
                    .split_first_mut()
                    .expect("a slot of the wave");
                named[n] = Some(slot.as_deref_mut().expect("checked live"));
                rest = tail;
                at = i + 1;
            }
            if next.peek().is_none() {
                break;
            }
        }
        Ok(named
            .into_iter()
            .map(|s| s.expect("every batch position names a slot"))
            .collect())
    }

    /// Releases the slots `ids` (distinct live slots of any waves): each box goes to `spare` and
    /// leaves a tombstone, so its id is refused from then on and every other id keeps its slot.
    /// Every id is checked before anything moves: on an error (an id that does not exist, was
    /// released, or is named twice) nothing is released.
    pub fn release(&mut self, ids: &[u32]) -> Result<(), CoreError> {
        // Each named slot's wave and index, then in pool order (a slot named twice is then next
        // to itself).
        let mut at: Vec<(usize, usize)> = Vec::with_capacity(ids.len());
        for &id in ids {
            let (w, i) = self.locate(id)?;
            if self.waves[w][i].is_none() {
                return Err(released(id));
            }
            at.push((w, i));
        }
        at.sort_unstable();
        if let Some(p) = at.windows(2).find(|p| p[0] == p[1]) {
            let (w, i) = p[0];
            return Err(CoreError::Pool(format!(
                "slot {} is named twice",
                self.offsets[w] + i as u32
            )));
        }
        for &(w, i) in &at {
            self.spare
                .push(self.waves[w][i].take().expect("checked live"));
        }
        self.live -= at.len();
        Ok(())
    }

    /// Releases every wave (their slots are kept for the next ones); every id is invalid
    /// afterwards.
    pub fn clear(&mut self) {
        for wave in self.waves.drain(..) {
            self.spare.extend(wave.into_iter().flatten());
        }
        self.offsets.truncate(1);
        self.live = 0;
    }

    /// [`Self::clear`], then drops every spare slot past the first `keep` (their allocations
    /// returned to the allocator for reuse in this process): the pool down to at most `keep`
    /// slots.
    pub fn shrink(&mut self, keep: usize) {
        self.clear();
        self.spare.truncate(keep);
        self.spare.shrink_to_fit();
    }
}

/// The row count of a block whose tables agree on it.
fn block_rows(out: &StepBlock<'_>) -> Result<usize, String> {
    let k = out.terminated.len();
    out.obs.check_len(k)?;
    let ok = out.events.len() == k * EVENTS
        && out.ep_stats.len() == k * EP_STATS
        && out.truncated.len() == k
        && out.outcome.len() == k
        && out.error_code.len() == k
        && out.final_ref.len() == k;
    if ok {
        Ok(k)
    } else {
        Err("the output block's tables disagree on the row count".into())
    }
}

/// A block's rows as an indexed parallel iterator of one-row blocks, row `i` first. rayon splits
/// the block in place ([`StepBlock::split_at`]) and a task takes its rows off the front one by
/// one: nothing is allocated per call, where a list of the `k` row views (300 bytes each, about
/// 2.5 MB per 8,192-row call, mostly fresh pages) cost about 130 ns a row on the calling thread
/// before the parallel part started (`runs/pool-log.md` of `env/pool-speed`).
struct BlockRows<'a> {
    block: StepBlock<'a>,
    len: usize,
}

impl<'a> ParallelIterator for BlockRows<'a> {
    type Item = StepBlock<'a>;

    fn drive_unindexed<C: UnindexedConsumer<Self::Item>>(self, consumer: C) -> C::Result {
        bridge(self, consumer)
    }

    fn opt_len(&self) -> Option<usize> {
        Some(self.len)
    }
}

impl IndexedParallelIterator for BlockRows<'_> {
    fn drive<C: Consumer<Self::Item>>(self, consumer: C) -> C::Result {
        bridge(self, consumer)
    }

    fn len(&self) -> usize {
        self.len
    }

    fn with_producer<CB: ProducerCallback<Self::Item>>(self, callback: CB) -> CB::Output {
        callback.callback(self)
    }
}

impl<'a> Producer for BlockRows<'a> {
    type Item = StepBlock<'a>;
    type IntoIter = Self;

    fn into_iter(self) -> Self {
        self
    }

    fn split_at(self, index: usize) -> (Self, Self) {
        let (a, b) = self.block.split_at(index);
        (
            BlockRows {
                block: a,
                len: index,
            },
            BlockRows {
                block: b,
                len: self.len - index,
            },
        )
    }
}

impl<'a> Iterator for BlockRows<'a> {
    type Item = StepBlock<'a>;

    fn next(&mut self) -> Option<StepBlock<'a>> {
        if self.len == 0 {
            return None;
        }
        let rest = std::mem::replace(&mut self.block, StepBlock::empty());
        let (row, tail) = rest.split_at(1);
        self.block = tail;
        self.len -= 1;
        Some(row)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.len, Some(self.len))
    }
}

impl ExactSizeIterator for BlockRows<'_> {}

impl<'a> DoubleEndedIterator for BlockRows<'a> {
    fn next_back(&mut self) -> Option<StepBlock<'a>> {
        if self.len == 0 {
            return None;
        }
        let rest = std::mem::replace(&mut self.block, StepBlock::empty());
        let (head, row) = rest.split_at(self.len - 1);
        self.block = head;
        self.len -= 1;
        Some(row)
    }
}

impl<G: EnvGame + Sync> VecEnvCore<G> {
    /// Copies the episodes of the live envs `envs` into a new wave of pool slots, one per entry
    /// (an env may appear several times), determinizing each with its seed when `det_seeds` is
    /// given (`None` keeps the true hidden state: tests only). Returns the wave's slot ids and
    /// the batch indices of the roots that could not be determinized (a Runic Dome combat
    /// whose hidden rolls were not recorded): those slots are broken, so nothing expands from them, and their envs are
    /// the caller's to act on without a search. On an error nothing is added.
    pub fn pool_roots(
        &mut self,
        envs: &[usize],
        det_seeds: Option<&[u64]>,
    ) -> Result<(Range<u32>, Vec<usize>), CoreError> {
        let n = self.envs.len();
        for &e in envs {
            let slot = self
                .envs
                .get(e)
                .ok_or_else(|| CoreError::Buffer(format!("env {e} out of range (N = {n})")))?;
            if let Some(reason) = &slot.broken {
                return Err(CoreError::Broken {
                    env: e,
                    reason: reason.clone(),
                });
            }
            if !slot.is_started() {
                return Err(CoreError::NotReset);
            }
        }
        if let Some(s) = det_seeds
            && s.len() != envs.len()
        {
            return Err(CoreError::Buffer(format!(
                "{} determinization seeds for {} roots",
                s.len(),
                envs.len()
            )));
        }
        let start = self.search.len() as u32;
        let (master, game_cfg) = (self.master_seed, &*self.pool_cfg);
        let mut wave = self
            .search
            .take_wave(envs.len(), |id| pool_slot(id, master, game_cfg));
        let parents = &self.envs;
        let mut failed: Vec<usize> = self.threads.install(|| {
            wave.par_iter_mut()
                .enumerate()
                .filter_map(|(k, slot)| {
                    slot.copy_episode_from(&parents[envs[k]]);
                    let seed = det_seeds?[k];
                    slot.determinize(seed).err().map(|why| {
                        slot.broken = Some(format!("not determinized: {why}"));
                        k
                    })
                })
                .collect()
        });
        failed.sort_unstable();
        self.search.push_wave(wave);
        Ok((start..start + envs.len() as u32, failed))
    }

    /// [`Self::pool_roots`] with pool slots as the sources (a line's rerolls: a searched state
    /// with its hidden state drawn again). A new wave: slot `k` is a copy of the pool slot
    /// `parents[k]` (a live slot of any wave; a slot may appear several times), determinized
    /// with `det_seeds[k]` when seeds are given (`None`: plain clones, each in its parent's
    /// world). Nothing is stepped and no row is written: nothing public moves, so a parent's
    /// row and mask are its children's. Returns the wave's slot ids and the batch indices of
    /// the children that could not be determinized (a Runic Dome combat not recorded):
    /// those slots are broken, as a root's. A parent must exist, be live (not released) and not
    /// broken, its episode not ended ([`CoreError::Pool`]); on an error nothing is added.
    ///
    /// A parent is a determinized world already, stepped or not: its public history is the
    /// root's and whatever its line revealed since. The determinizer reads that history alone
    /// (`sts_engine::determinize`), so a child is the determinization of the parent's public
    /// state with its seed, whatever hidden state the parent carried; where the parent is a
    /// root just made, `pool_roots` of its env with the same seed. A first determinization
    /// leaves three things for the second to carry:
    /// - **A stream's position.** A stream its own regeneration drew past the root's counter
    ///   starts at the draws made, and that position is the child's history from then on:
    ///   `potionRng` at a shop's unseen stock, whose potion rolls are a rejection loop (about
    ///   one such root in fifty, early in Act 1), and `relicRng` in a scenario or combat-spec
    ///   episode that starts below the pools' five shuffles (five in every world: no difference
    ///   until the line draws the stream). The child is then `pool_roots`' world but for that
    ///   stream's position; never from a root in combat of a run from Neow.
    /// - **A rejected relic the line obtained.** The determinizer puts every key of the reject
    ///   record back into the pools (lost unseen, so still possible), and the record keeps a
    ///   key after the player obtains its relic. So a relic the parent's line obtained while
    ///   the record held it (a Bottled relic the first world offered once the deck had its card
    ///   type) goes back into its pool in the child, which can then be offered a relic it
    ///   owns. Never when the line obtained no relic since its root, as in combat.
    /// - **A stopped game.** A game its regeneration stopped ([`EnvSlot::stopped`]) stays
    ///   stopped under every seed.
    pub fn pool_fork(
        &mut self,
        parents: &[u32],
        det_seeds: Option<&[u64]>,
    ) -> Result<(Range<u32>, Vec<usize>), CoreError> {
        for &id in parents {
            let s = self.search.slot(id)?;
            if let Some(why) = &s.broken {
                return Err(CoreError::Pool(format!("slot {id} is broken: {why}")));
            }
            if !s.is_started() {
                return Err(CoreError::Pool(format!("slot {id}'s episode has ended")));
            }
        }
        if let Some(s) = det_seeds
            && s.len() != parents.len()
        {
            return Err(CoreError::Buffer(format!(
                "{} determinization seeds for {} parents",
                s.len(),
                parents.len()
            )));
        }
        let start = self.search.len() as u32;
        let (master, game_cfg) = (self.master_seed, &*self.pool_cfg);
        let mut wave = self
            .search
            .take_wave(parents.len(), |id| pool_slot(id, master, game_cfg));
        let search = &self.search;
        let mut failed: Vec<usize> = self.threads.install(|| {
            wave.par_iter_mut()
                .enumerate()
                .filter_map(|(k, slot)| {
                    slot.copy_episode_from(search.slot(parents[k]).expect("checked"));
                    let seed = det_seeds?[k];
                    slot.determinize(seed).err().map(|why| {
                        slot.broken = Some(format!("not determinized: {why}"));
                        k
                    })
                })
                .collect()
        });
        failed.sort_unstable();
        self.search.push_wave(wave);
        Ok((start..start + parents.len() as u32, failed))
    }

    /// Checks a batch of (slot, action) pairs against `out`'s `k` rows: the slots exist, are live
    /// (not released) and are not broken, and under `raise_on_illegal` every action is legal.
    fn check_batch(
        &self,
        slots: &[u32],
        actions: &[i32],
        out: &StepBlock<'_>,
    ) -> Result<(), CoreError> {
        let k = slots.len();
        if actions.len() != k {
            return Err(CoreError::Buffer(format!(
                "{} actions for {k} slots",
                actions.len()
            )));
        }
        let rows = block_rows(out).map_err(CoreError::Buffer)?;
        if rows != k {
            return Err(CoreError::Buffer(format!(
                "the output block has {rows} rows for {k} slots"
            )));
        }
        for (i, &id) in slots.iter().enumerate() {
            let s = self.search.slot(id)?;
            if let Some(why) = &s.broken {
                return Err(CoreError::Pool(format!("slot {id} is broken: {why}")));
            }
            if !s.is_started() {
                return Err(CoreError::Pool(format!("slot {id}'s episode has ended")));
            }
            if self.cfg.raise_on_illegal && !s.is_legal(actions[i]) {
                return Err(CoreError::IllegalAction {
                    env: i,
                    action: actions[i],
                });
            }
        }
        Ok(())
    }

    /// A new wave of `parents.len()` children: child `k` is parent `k`'s episode copied, then
    /// stepped with `actions[k]` through the env's own step without the autoreset; its row
    /// (observation, mask, `hand_dmg`, events, done flags, outcome, error code, `ep_stats`) is
    /// `out`'s row `k`. Parents are live slots of earlier waves. Returns the wave's slot ids.
    /// Under `raise_on_illegal` an illegal action fails the whole call before anything is
    /// stepped (`CoreError::IllegalAction`'s `env` is then the batch index); otherwise its row is
    /// flagged `ILLEGAL_ACTION` and the child equals its parent.
    pub fn pool_expand(
        &mut self,
        parents: &[u32],
        actions: &[i32],
        out: StepBlock<'_>,
    ) -> Result<Range<u32>, CoreError> {
        self.check_batch(parents, actions, &out)?;
        let k = parents.len();
        let start = self.search.len() as u32;
        let (master, game_cfg) = (self.master_seed, &*self.pool_cfg);
        let mut wave = self
            .search
            .take_wave(k, |id| pool_slot(id, master, game_cfg));
        let rows = BlockRows { block: out, len: k };
        let (search, cfg) = (&self.search, &self.cfg);
        self.threads.install(|| {
            wave.par_iter_mut()
                .zip(rows)
                .enumerate()
                .for_each(|(i, (child, mut row))| {
                    let parent = search.slot(parents[i]).expect("checked");
                    child.copy_episode_from(parent);
                    child.step_leaf(actions[i], &mut row.row(0), cfg);
                });
        });
        self.search.push_wave(wave);
        Ok(start..start + k as u32)
    }

    /// Steps the slots `slots` in place (a playout), row `k` for slot `slots[k]`. The slots must
    /// be distinct and live; they may be of any waves (a playout steps the children of one
    /// expansion, which a search may have made in several calls: the chunks of a large wave).
    pub fn pool_step(
        &mut self,
        slots: &[u32],
        actions: &[i32],
        out: StepBlock<'_>,
    ) -> Result<(), CoreError> {
        self.check_batch(slots, actions, &out)?;
        let k = slots.len();
        if k == 0 {
            return Ok(());
        }
        let named = self.search.slots_mut(slots)?;
        let cfg = &self.cfg;
        self.threads.install(|| {
            named
                .into_par_iter()
                .zip(BlockRows { block: out, len: k })
                .enumerate()
                .for_each(|(n, (slot, mut row))| {
                    slot.step_leaf(actions[n], &mut row.row(0), cfg);
                });
        });
        Ok(())
    }

    /// [`Self::pool_step`] for lines that play by rule where they have no choice
    /// ([`EnvSlot::step_leaf_chain`]; the deep labeller): slot `slots[k]` is stepped with
    /// `actions[k]` and then, while its episode goes on, its decision has exactly one legal
    /// action, is of no kind in `stop_kinds` (bit `d`: `DecisionKind` `d`) and fewer than
    /// `budget[k]` further steps were taken, with that one action. `extra[k]` gets the further
    /// steps taken; row `k` of `out` is the last step's. The slots and the rows end as the same
    /// actions through `pool_step`, one call a step, leave them (byte for byte); the calls, the
    /// rows' encodes and the caller's passes for the rows between are saved.
    pub fn pool_step_chain(
        &mut self,
        slots: &[u32],
        actions: &[i32],
        out: StepBlock<'_>,
        stop_kinds: u32,
        budget: &[u32],
        extra: &mut [u32],
    ) -> Result<(), CoreError> {
        self.check_batch(slots, actions, &out)?;
        let k = slots.len();
        if budget.len() != k || extra.len() != k {
            return Err(CoreError::Buffer(format!(
                "{} budgets and {} counts for {k} slots",
                budget.len(),
                extra.len()
            )));
        }
        if k == 0 {
            return Ok(());
        }
        let named = self.search.slots_mut(slots)?;
        let cfg = &self.cfg;
        self.threads.install(|| {
            named
                .into_par_iter()
                .zip(BlockRows { block: out, len: k })
                .zip(extra.par_iter_mut())
                .enumerate()
                .for_each(|(n, ((slot, mut row), extra))| {
                    *extra = slot.step_leaf_chain(
                        actions[n],
                        &mut row.row(0),
                        cfg,
                        stop_kinds,
                        budget[n],
                    );
                });
        });
        Ok(())
    }

    /// The search's free-kill probe (track FK-3b; [`EnvGame::free_kill_probe`]) at the decisions
    /// of the pool slots `slots` (distinct live slots of any waves), `actions[k]` the line's
    /// policy choice at slot `slots[k]`, `audit` the full detector whatever the prefilter says:
    /// row `k` of `out` (`[K, 4]` ints, flat) gets the slot's free-kill set as packed PLAY words
    /// and the probe's flags. Nothing in the slots moves.
    pub fn pool_free_kill(
        &mut self,
        slots: &[u32],
        actions: &[i32],
        audit: bool,
        out: &mut [i32],
    ) -> Result<(), CoreError> {
        const W: usize = 4;
        let k = slots.len();
        if actions.len() != k || out.len() != k * W {
            return Err(CoreError::Buffer(format!(
                "{} actions and {} output ints for {k} slots (need {k} and {})",
                actions.len(),
                out.len(),
                k * W
            )));
        }
        if k == 0 {
            return Ok(());
        }
        let named = self.search.slots_mut(slots)?;
        self.threads.install(|| {
            named
                .into_par_iter()
                .zip(out.par_chunks_mut(W))
                .enumerate()
                .for_each(|(n, (slot, row))| {
                    slot.free_kill_probe(actions[n], audit, row);
                });
        });
        Ok(())
    }

    /// The preview's counters of the pool slots `slots` (live slots of any waves, a slot named
    /// several times allowed; [`EnvGame::preview_tally`], [`crate::preview::tally`]): row `k` of
    /// `out` (`[K, TALLY_COLS]` ints, flat) is slot `slots[k]`'s, cumulative over its episode, so
    /// a child's row minus its root's is the step's counts. Nothing in the slots moves. A slot
    /// whose episode ended keeps its tally (the final counts of the step that ended it).
    pub fn pool_tally(&self, slots: &[u32], out: &mut [i32]) -> Result<(), CoreError> {
        const W: usize = crate::preview::TALLY_COLS;
        let k = slots.len();
        if out.len() != k * W {
            return Err(CoreError::Buffer(format!(
                "{} output ints for {k} slots (need {})",
                out.len(),
                k * W
            )));
        }
        for &id in slots {
            self.search.slot(id)?;
        }
        let search = &self.search;
        self.threads.install(|| {
            out.par_chunks_mut(W).enumerate().for_each(|(n, row)| {
                let slot = search.slot(slots[n]).expect("checked");
                slot.game.preview_tally(row);
            });
        });
        Ok(())
    }

    /// The world-dependence signatures of the pool slots `slots` (live slots of any waves, a slot
    /// named several times allowed; [`EnvSlot::world_sig`]: the game's, [`EnvGame::world_sig`],
    /// with the env's auto-policy stream): row `k` of `out` (`[K, W]` words, flat; `W` 2, or with
    /// `detail` [`VecEnvCore::world_detail_cols`]) is slot `slots[k]`'s. A line whose slot's two words equal its determinized root's read nothing a
    /// determinization resamples. Nothing in the slots moves; a slot whose episode ended keeps
    /// its signature. An error for a game with no such notion. Hidden state goes into the words:
    /// for the search alone, never an observation.
    pub fn pool_world_sig(
        &self,
        slots: &[u32],
        detail: bool,
        out: &mut [u64],
    ) -> Result<(), CoreError> {
        let w = if detail { self.world_detail_cols() } else { 2 };
        if w == 0 {
            return Err(CoreError::Pool(format!(
                "{} has no world signature",
                G::NAME
            )));
        }
        let k = slots.len();
        if out.len() != k * w {
            return Err(CoreError::Buffer(format!(
                "{} output words for {k} slots (need {})",
                out.len(),
                k * w
            )));
        }
        for &id in slots {
            self.search.slot(id)?;
        }
        let search = &self.search;
        let ok = self.threads.install(|| {
            out.par_chunks_mut(w)
                .enumerate()
                .map(|(n, row)| {
                    let slot = search.slot(slots[n]).expect("checked");
                    slot.world_sig(detail, row)
                })
                .reduce(|| true, |a, b| a && b)
        });
        if !ok {
            return Err(CoreError::Pool(format!(
                "{} has no world signature",
                G::NAME
            )));
        }
        Ok(())
    }

    /// Whether each of the pool slots `slots` (live slots of any waves, a slot named several
    /// times allowed) is stopped ([`EnvSlot::stopped`]: broken, or its game stopped by the
    /// engine, `Game::error` in the real game): `out[k]` is 1 for slot `slots[k]`, else 0. The
    /// companion of [`VecEnvCore::pool_world_sig`] for a search that plays one world's line for
    /// all the worlds of a root: a determinization's own regeneration can stop one world's game
    /// alone, which that world's root signature does not show (the marks are put back, the mask
    /// is the other worlds'), so the search reads this of all K root slots and plays every
    /// world of a root any of whose worlds is stopped. One field read a slot (no digest: far
    /// cheaper than the signature's detail), serial. Nothing in the slots moves.
    pub fn pool_stopped(&self, slots: &[u32], out: &mut [u8]) -> Result<(), CoreError> {
        if out.len() != slots.len() {
            return Err(CoreError::Buffer(format!(
                "{} output bytes for {} slots",
                out.len(),
                slots.len()
            )));
        }
        for (o, &id) in out.iter_mut().zip(slots) {
            *o = self.search.slot(id)?.stopped() as u8;
        }
        Ok(())
    }

    /// Releases the pool slots `ids` (distinct live slots of any waves) while every other id
    /// stays valid: their allocations join the spare list that later waves take from first, and
    /// their ids are refused from then on (`slot N was released`). On an error (an id that does
    /// not exist, was released, or is named twice) nothing is released.
    pub fn pool_release(&mut self, ids: &[u32]) -> Result<(), CoreError> {
        self.search.release(ids)
    }

    /// The count of [`VecEnvCore::pool_world_sig`]'s detail words (0: the game has none): the
    /// game's, then the slot's own ([`crate::slot::WORLD_DETAIL_ENV`]).
    pub fn world_detail_cols(&self) -> usize {
        match G::world_detail_names().len() {
            0 => 0,
            n => n + crate::slot::WORLD_DETAIL_ENV,
        }
    }

    /// The names of [`VecEnvCore::pool_world_sig`]'s detail words.
    pub fn world_detail_names(&self) -> Vec<&'static str> {
        let g = G::world_detail_names();
        if g.is_empty() {
            return Vec::new();
        }
        g.iter()
            .chain(&crate::slot::WORLD_DETAIL_ENV_NAMES)
            .copied()
            .collect()
    }

    /// Releases every pool slot (allocations kept); every slot id is invalid afterwards.
    pub fn pool_clear(&mut self) {
        self.search.clear();
    }

    /// Releases every pool slot and frees all but `keep` of them (their allocations returned to
    /// the allocator for reuse in this process, not to the OS): a long-lived env whose pool grew
    /// to a large wave stops holding it.
    pub fn pool_shrink(&mut self, keep: usize) {
        self.search.shrink(keep);
    }

    /// Slot ids handed out since the last `pool_clear` (the next id), released ones included.
    pub fn pool_len(&self) -> usize {
        self.search.len()
    }

    /// Live pool slots: made since the last `pool_clear` and not released.
    pub fn pool_live(&self) -> usize {
        self.search.live()
    }

    /// Pool slots that exist, live or spare (it settles at the largest live total).
    pub fn pool_capacity(&self) -> usize {
        self.search.capacity()
    }

    /// Pool slot `id`, refused once released (tests, diagnostics).
    pub fn pool_slot(&self, id: u32) -> Result<&EnvSlot<G>, CoreError> {
        self.search.slot(id)
    }
}
