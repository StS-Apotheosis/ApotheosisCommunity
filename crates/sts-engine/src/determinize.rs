//! Java: (none) — determinization for search (DESIGN §14's hook; notes/design.md "Learning
//! approach"; docs/research/2026-10-04-stage3-design.md §2): a game whose hidden state is
//! resampled from a seed, with everything public left as it is, so that a search over clones of
//! it never reads the true draw order, the true RNG state or the true future of the run.
//!
//! **What is hidden** (the design's §1): in combat the order of the draw pile's cards at
//! positions the public tracker does not know ([`crate::know`]; under Frozen Eye the whole order
//! is public and nothing is permuted); at every decision the state of every RNG stream and
//! [`Game::seed`], the unconsumed tails of the encounter lists, the order of the act's
//! `bossList` past its public bosses (A20 Act 3's second boss until its room), the relic pools'
//! order and the keys `canSpawn` rejected unseen, a closed chest's pre-roll, a shop's stock
//! before its screen showed it, the events' pre-rolled private fields (Dead Adventurer's search
//! order, the Wheel's result at the spin button, Match and Keep's unrevealed board, The Joust's
//! `ownerWins` on its JOUST screen, and each later event's own,
//! [`crate::events::EventClass::determinize`]), and Colosseum's hidden potion roll (the ±10 its
//! first fight moved `blizzardPotionMod` by, `g.know.potion_roll`). **What is kept** because the
//! player's history determines it, though the observation forgets it (D2): the pools' contents,
//! the event lists, the `?` chances, the two pity counters (less a hidden roll's part), the purge
//! cost, the map, the boss, every open screen's items, the current fight (a list's head while
//! its room lasts). The orb slots and their orbs, the stance and the action manager's channel,
//! stance and mantra counters (the other characters' state) are public too, on the screen or
//! the player's own history, and are left as they are. The colorless pool's shuffled order
//! (`returnColorlessCard`, kept by Java) goes back to the built order: its shuffles' seeds are
//! hidden.
//!
//! **The streams: `loadSeeds` with a fresh seed (D1).** A determinization seed `D` gives a run
//! seed `S_D` ([`run_seed`]); every run-level stream becomes `new Random(S_D, counter)`
//! (J:dungeons/AbstractDungeon.java:395-415, what a save reload builds), the per-floor streams
//! `new Random(S_D + floorNum, counter)` (:1864-1868), the courier stream the same from
//! `S_D + floor`, `mapRng` the act's `new Random(S_D + actNum)`, `+ actNum * 100`, `+ actNum *
//! 200` or `+ actNum * 300` (Exordium's, TheCity's, TheBeyond's, TheEnding's) at counter 0,
//! `NeowEvent.rng` `new Random(S_D, counter)` when it exists (J:neow/NeowEvent.java:379),
//! `Settings.seed` `S_D`. So the
//! determinized state is "the real game with seed `S_D` after the same number of public calls":
//! the two places where the game reconstructs a stream from `(seed, counter)` (the `?` roll's
//! duplicate that then becomes `eventRng`, the event pick's duplicate, :1884-1896,
//! J:rooms/EventRoom.java:17-22) stay exact. `mapRng` is drawn after the act's map only by the
//! burning elite's buff (under the final act: `mapRng.random(0, 3)` in its fight's
//! `preBattlePrep`, J:rooms/MonsterRoomElite.java:28-56), a roll hidden until that fight: the
//! fresh stream draws it again in every determinized world (inside the fight the buff is public,
//! as powers or max HP, and nothing reads `mapRng` again).
//!
//! **The regeneration: the constructor's own code, conditioned on the public facts** (§2.3),
//! run on the streams at `new Random(S_D)` in the constructors' order before the streams are
//! set to their counters, so that with an empty history the result *is* `Game::new_run(S_D)`
//! (the fresh-run identity test), or in Acts 2-4 the run of `S_D` built to that act: the
//! earlier acts' constructors' `monsterRng` draws (their lists and boss shuffle, discarded); in
//! Act 4 (TheEnding, behind the final act) its fixed lists and boss list, which its constructor
//! builds without a draw, less what the rooms popped; in Acts 1-3 the
//! act's encounter lists' hidden tails by its own `populateMonsterList` and
//! `populateFirstStrongEnemy` over its own pools and `generateExclusions` (TheCity's,
//! TheBeyond's: two weak entries, then the strong ones) from the first hidden position with the
//! seen entries as the rules' predecessors ([`crate::game::ListRecord`]); the act's
//! `initializeBoss` shuffle with the public facts put back ([`crate::game::BossRecord`]: a boss
//! start's head, the bosses whose rooms removed them); the five relic pools by
//! `initializeRelicList`'s shuffles over the full generated pools, then every key outside the
//! pools' contents, the rejects and an unseen shop stock removed; a closed chest's
//! `randomizeReward`; an unseen shop stock by `new Merchant()`; the events' fields by their
//! classes' generators ([`crate::events::EventClass::determinize`]); the hidden potion roll by
//! `addPotionToRewards`' own draw, `potionRng.random(0, 99)` against its recorded chance.
//!
//! **Determinization is a function of the seed and the public history alone.** The unknown
//! draw cards are first put in a canonical order (by handle, which creation order makes public),
//! then permuted uniformly by a generator seeded from the seed; the run state is rebuilt from
//! the records and `S_D`. So two games that differ only in hidden state determinize to the same
//! game, which is what lets a test permute the hidden state and require the same search output.
//! Allocation-free in steady state: the lists and pools are regenerated in place, the chest,
//! shop and event re-rolls reuse their objects, and the scratch buffers hold the temporaries.
//!
//! **Known gaps** (notes/design.md "Learning approach"): the fields a monster rolls at
//! construction and shows only when it uses them (a Louse's bite damage before its first bite)
//! stay as rolled, and so do the monsters an event builds in its constructor before their fight
//! (their HP on `monsterHpRng`: Masked Bandits' bandits, J:events/city/MaskedBandits.java:33,
//! Mysterious Sphere's Orb Walkers, J:events/beyond/MysteriousSphere.java:29, as Dead
//! Adventurer's elite) until the event's own `determinize` rebuilds them, and the rewards a
//! combat event adds to `room.rewards` before its fight, hidden until the reward screen: the gold
//! rolled on `miscRng` (Dead Adventurer, Mushrooms, Masked Bandits, Mysterious Sphere) and the
//! relics drawn from the pools (Dead Adventurer's `returnRandomRelicTier()` relic, Colosseum's rare
//! and uncommon, Mind Bloom's rare, Mysterious Sphere's screenless rare; J:events/exordium/
//! DeadAdventurer.java:134-136, city/Colosseum.java:60-62, beyond/MindBloom.java:70,
//! beyond/MysteriousSphere.java:64-69): a root inside such a fight keeps the true amounts and
//! relics (a line that wins it sees them). Under Runic Dome a hidden move is re-rolled
//! from its pre-roll snapshot on the determinized AiRng (see [`DomeRoll`]), reading the other
//! monsters and the player as they are now, not as they were at the roll. Act 1's
//! `bossList` past the public boss is rebuilt without its record (dead state there; a boss
//! start's inserted head is not put back). A boss chest's three relics are left (public once its
//! screen opened; the env opens it before any decision).

use crate::Game;
use crate::characters::abstract_player::has_relic;
use crate::content::{self, ActMonsterLists};
use crate::dungeons::{abstract_dungeon, the_ending};
use crate::events;
use crate::game::{ListRecord, Stop};
use crate::generated::enums::{Intent, RelicTier, RoomPhase};
use crate::monsters::{EnemyMoveInfo, MonRef, Monster, MonsterAi};
use crate::generated::ids::{EncounterId, RelicId};
use crate::generated::lists::Weighted;
use crate::generated::relics::RelicLibrary;
use crate::helpers::seed_helper;
use crate::rewards::chests::{self, ChestKind, RelicReward};
use crate::rewards::reward_item::{HiddenDraw, RelicDraw};
use crate::rng::{JavaUtilRandom, Stream, StsRandom, java_shuffle};
use crate::rooms::RoomClass;
use crate::shop::merchant;
use crate::{rng, site};

/// `splitmix64`'s increment and mixer: the generator of the permutation and the run seed. Not
/// the game's RNG (whose draws the lockstep trace records): a plain 64-bit generator that never
/// touches a game stream.
struct Gen(u64);

impl Gen {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `0..n` (`n >= 1`): the high half of a 64 × 64-bit product, whose bias is `n /
    /// 2^64`.
    fn below(&mut self, n: u64) -> u64 {
        ((self.next() as u128 * n as u128) >> 64) as u64
    }
}

const PERMUTATION_SALT: u64 = 0x6465_7465_726d_5f70; // "determ_p"
const RUN_SALT: u64 = 0x6465_7465_726d_5f73; // "determ_s"

/// The run seed `S_D` of determinization seed `seed` (module docs): never shown or exported
/// (a pool slot writes no export line). Not a trial-name seed (`helpers::seed_helper`, which
/// the real game's Embark replaces), so the determinized state is a run the real game could
/// have.
pub fn run_seed(seed: u64) -> i64 {
    let mut r = Gen(seed ^ RUN_SALT);
    loop {
        let s = r.next() as i64;
        if !seed_helper::is_trial_seed(s) {
            return s;
        }
    }
}

/// The act whose dungeon `g` holds (1 Exordium, 2 TheCity, 3 TheBeyond, 4 TheEnding): `actNum`,
/// except a combat scenario's (`stop = combat_end`), whose run is the seed's Exordium whatever
/// the spec's act (protocol.md §4.5: an Act-2, 3 or 4 combat scenario, the env's Act-2 exam,
/// keeps the run's Exordium; nothing in its fight reads the lists).
pub(crate) fn dungeon_act(g: &Game) -> i32 {
    if g.cfg.stop == Stop::CombatEnd {
        1
    } else {
        g.act_num
    }
}

/// Whether [`determinize`] regenerates `g`'s hidden state: a dungeon of Acts 1-4 (TheEnding's,
/// Act 4, behind the final act, since A4-E).
pub fn supports(g: &Game) -> bool {
    (1..=4).contains(&dungeon_act(g))
}

/// The five per-floor streams (`new Random(seed + floorNum)` at every room entry).
const PER_FLOOR: [Stream; 5] = [
    Stream::MonsterHpRng,
    Stream::AiRng,
    Stream::ShuffleRng,
    Stream::CardRandomRng,
    Stream::MiscRng,
];

/// Resamples the hidden state of `g` from `seed` (module docs): in combat the draw pile's cards
/// at the positions `g.know.draw` does not know get a uniformly random order over those
/// positions (none under Frozen Eye, which shows the whole pile); then [`determinize_run`].
/// Nothing public moves: the known draw positions keep their cards, and every other pile, the
/// player, the monsters, the queues, the screens and the tracker are untouched.
///
/// In combat under Runic Dome the monsters' hidden rolls are rolled again on the determinized
/// `aiRng` ([`DomeRolls`]). `Err`, with `g` untouched, when they cannot be: a combat whose rolls
/// were not recorded (a state loaded mid-combat), or a monster whose AI state moved since its
/// roll in a way the new roll would move differently.
pub fn determinize(g: &mut Game, seed: u64) -> Result<(), String> {
    debug_assert!(
        g.know.draw.check(&g.player.draw).is_ok(),
        "the tracker disagrees with the draw pile: {:?}",
        g.know.draw.check(&g.player.draw)
    );
    let dome = if g.room.phase == RoomPhase::Combat && has_relic(g, RelicId::RunicDome) {
        Some(reroll_dome(g, seed)?)
    } else {
        None
    };
    if !has_relic(g, RelicId::FrozenEye) {
        permute_unknown(g, seed);
    }
    determinize_run(g, seed);
    if let Some(d) = dome {
        apply_dome(g, seed, d);
    }
    Ok(())
}

/// One monster's roll under Runic Dome (`rollMove`, J:monsters/AbstractMonster.java:483-485),
/// hidden because the relic hides every intent: what the determinizer needs to roll it again.
#[derive(Debug, PartialEq)]
pub struct DomeRoll {
    pub m: MonRef,
    /// The combat (`MonsterGroup::combat_epoch`) the roll belongs to.
    pub epoch: u32,
    /// `aiRng`'s counter before the roll's draw and after its `getMove`.
    pub ai_start: i32,
    pub ai_end: i32,
    /// The monster object before the roll: `getMove` reads its HP, powers, history and fields.
    pub pre: Monster,
    /// What the roll left (any later `setMove` drops the record, so the move and history stay).
    pub post_move: Option<EnemyMoveInfo>,
    pub post_history: Vec<i8>,
    pub post_ai: MonsterAi,
    /// A `createIntent` ran after the roll (the turn start's `showIntent`).
    pub shown: bool,
}

crate::clone_fields!(DomeRoll {
    m,
    epoch,
    ai_start,
    ai_end,
    pre,
    post_move,
    post_history,
    post_ai,
    shown,
});

/// Not Java: the rolls Runic Dome hides, by monster (the latest roll of each, while no later
/// `setMove` made its move public), and the combat whose rolls are all recorded (from
/// `MonsterGroup.init`; `None` for a state loaded mid-combat, which the determinizer refuses).
#[derive(Debug, Default, PartialEq)]
pub struct DomeRolls {
    pub epoch: Option<u32>,
    pub rolls: Vec<DomeRoll>,
}

crate::clone_fields!(DomeRolls { epoch, rolls });

/// `MonsterGroup.init` under Runic Dome: this combat's rolls are recorded from here.
pub fn track_dome_combat(g: &mut Game) {
    if has_relic(g, RelicId::RunicDome) {
        let e = g.mons.combat_epoch;
        g.det.dome.epoch = Some(e);
        g.det.dome.rolls.retain(|r| r.epoch == e);
    }
}

/// Before a roll's draw: under Runic Dome, `aiRng`'s counter and the monster as it is.
pub fn dome_pre_roll(g: &Game, m: MonRef) -> Option<(i32, Monster)> {
    has_relic(g, RelicId::RunicDome)
        .then(|| (g.rng.get(Stream::AiRng).counter, g.mons.get(m).clone()))
}

/// After a roll's `getMove`: the roll's record replaces the monster's last one.
pub fn note_dome_roll(g: &mut Game, m: MonRef, (ai_start, pre): (i32, Monster)) {
    let epoch = g.mons.combat_epoch;
    let mo = g.mons.get(m);
    let roll = DomeRoll {
        m,
        epoch,
        ai_start,
        ai_end: g.rng.get(Stream::AiRng).counter,
        pre,
        post_move: mo.move_,
        post_history: mo.move_history.clone(),
        post_ai: mo.ai.clone(),
        shown: false,
    };
    g.det.dome.rolls.retain(|r| r.m != m && r.epoch == epoch);
    g.det.dome.rolls.push(roll);
}

/// One roll drawn again: the move, the history, the AI state (`None`: kept as it is) and the
/// intent fields when no `createIntent` showed the move yet.
struct Reroll {
    i: usize,
    move_: Option<EnemyMoveInfo>,
    history: Vec<i8>,
    ai: Option<MonsterAi>,
    intent: Option<(i8, Intent, i32, i32, i32, bool)>,
    draws: i32,
}

/// The re-rolls and the shift of `aiRng`'s counter they leave.
struct DomeDraw {
    rerolls: Vec<Reroll>,
    shift: i32,
}

fn monster_mut(g: &mut Game, m: MonRef) -> Option<&mut Monster> {
    let Game { mons, .. } = g;
    match mons.list.iter().position(|x| x.r == m) {
        Some(i) => Some(&mut mons.list[i]),
        None => mons.pending.iter_mut().find(|x| x.r == m),
    }
}

/// Every recorded roll of a living monster drawn again, in the true rolls' order, on `aiRng` as
/// `determinize_run` will rebuild it from `seed` (each roll at its own position, moved by the
/// earlier re-rolls' extra or fewer draws), with the monster as it was at its roll. Read-only on
/// `g`: everything a `getMove` writes is put back.
fn reroll_dome(g: &mut Game, seed: u64) -> Result<DomeDraw, String> {
    let epoch = g.mons.combat_epoch;
    if g.det.dome.epoch != Some(epoch) {
        return Err("Runic Dome hides the monsters' rolled moves and this combat's rolls were not \
                    recorded (a state loaded mid-combat): no search from this state"
            .into());
    }
    let base = crate::rng::fix::base(run_seed(seed), Stream::AiRng, g.floor_num);
    let true_ai = *g.rng.get(Stream::AiRng);
    let marks = g.world;
    let actions = g.am.actions.clone();
    let mut rolls = std::mem::take(&mut g.det.dome.rolls);
    rolls.sort_by_key(|r| r.ai_start);
    let mut out = DomeDraw {
        rerolls: Vec::with_capacity(rolls.len()),
        shift: 0,
    };
    let mut err = None;
    for (i, r) in rolls.iter().enumerate() {
        let Some(cur) = monster_mut(g, r.m) else {
            continue;
        };
        if r.epoch != epoch || cur.c.is_dead || cur.c.is_dying || cur.escaped {
            continue;
        }
        if cur.move_ != r.post_move || cur.move_history != r.post_history {
            err = Some(format!("Runic Dome: {:?}'s move changed since its recorded roll", cur.id));
            break;
        }
        let saved = std::mem::replace(cur, r.pre.clone());
        let start = r.ai_start + out.shift;
        *g.rng.get_mut(Stream::AiRng) = StsRandom::with_counter(base, start);
        let num = rng!(g, AiRng.random(99), site!("AbstractMonster#rollMove"));
        crate::monsters::get_move(g, r.m, num);
        let draws = g.rng.get(Stream::AiRng).counter - start;
        out.shift += draws - (r.ai_end - r.ai_start);
        let slot = monster_mut(g, r.m).expect("the re-rolled monster is still in the group");
        let new = std::mem::replace(slot, saved);
        let ai = if slot.ai == r.post_ai {
            Some(new.ai)
        } else if new.ai == r.post_ai {
            None
        } else {
            err = Some(format!(
                "Runic Dome: {:?}'s AI state moved since its hidden roll, which the re-roll \
                 moves differently: no search from this state",
                slot.id
            ));
            break;
        };
        out.rerolls.push(Reroll {
            i,
            move_: new.move_,
            history: new.move_history,
            ai,
            intent: (!r.shown).then_some((
                new.next_move,
                new.intent,
                new.intent_dmg,
                new.intent_base_dmg,
                new.intent_multi_amt,
                new.is_multi_dmg,
            )),
            draws,
        });
    }
    *g.rng.get_mut(Stream::AiRng) = true_ai;
    g.world = marks;
    g.am.actions = actions;
    g.det.dome.rolls = rolls;
    match err {
        Some(e) => Err(e),
        None => Ok(out),
    }
}

/// The re-rolls written over the determinized game, their records updated to this world's roll
/// (so a determinization of it re-rolls from the same records), and `aiRng` moved past the
/// re-rolls' extra draws.
fn apply_dome(g: &mut Game, seed: u64, d: DomeDraw) {
    let marks = g.world;
    for x in d.rerolls {
        let m = g.det.dome.rolls[x.i].m;
        let mo = monster_mut(g, m).expect("the re-rolled monster is still in the group");
        mo.move_ = x.move_;
        mo.move_history.clone_from(&x.history);
        if let Some(ai) = &x.ai {
            mo.ai.clone_from(ai);
        }
        match x.intent {
            Some((next_move, intent, dmg, base, multi, is_multi)) => {
                mo.next_move = next_move;
                mo.intent = intent;
                mo.intent_dmg = dmg;
                mo.intent_base_dmg = base;
                mo.intent_multi_amt = multi;
                mo.is_multi_dmg = is_multi;
            }
            None => crate::monsters::abstract_monster::create_intent(g, m),
        }
        let r = &mut g.det.dome.rolls[x.i];
        r.ai_end = r.ai_start + x.draws;
        r.post_move = x.move_;
        r.post_history = x.history;
        if let Some(ai) = x.ai {
            r.post_ai = ai;
        }
    }
    if d.shift > 0 {
        let base = crate::rng::fix::base(run_seed(seed), Stream::AiRng, g.floor_num);
        let c = g.rng.get(Stream::AiRng).counter;
        *g.rng.get_mut(Stream::AiRng) = StsRandom::with_counter(base, c + d.shift);
    }
    g.world = marks;
}

/// The run-level determinizer (module docs): `Game::seed` and every stream as `loadSeeds` with
/// the run seed [`run_seed`]`(seed)` would build them at the streams' counters, with the hidden
/// run state regenerated by the game's own code on the streams' early positions. Nothing public
/// moves.
pub fn determinize_run(g: &mut Game, seed: u64) {
    // Not Java state either (`crate::world`): the regeneration below runs the game's own
    // generators, whose draws and pops are not a line's reads; the marks are put back at the end.
    let marks = g.world;
    let s = run_seed(seed);
    let floor_seed = s.wrapping_add(g.floor_num as i64);
    let counters: [i32; 13] = Stream::ALL.map(|st| g.rng.get(st).counter);
    let unseeded_c = g.rng.logic_unseeded.counter;
    let neow = g.rng.neow.map(|r| r.counter);
    // generateSeeds (:379-393) and the per-floor reseed (:1864-1868) with S_D: every stream at
    // its first position.
    // (crate::rng::fix::base: the game's seeds, `s` and `floor_seed`, or the RNG Fix mod's when it is on.)
    for st in Stream::ALL {
        *g.rng.get_mut(st) = StsRandom::new(crate::rng::fix::base(s, st, g.floor_num));
    }
    g.rng.map = map_rng(g, s);
    g.rng.logic_unseeded = StsRandom::new(floor_seed ^ 0x5EED_C0DE);
    g.seed = s;
    // The regeneration, in the constructors' order: each earlier act's generateMonsters and
    // initializeBoss (their monsterRng draws only), then the act's own generateMonsters and
    // initializeBoss (both on monsterRng), Exordium's initializeRelicList (relicRng); then the
    // room's objects. The records are the public history's, but for the relic keys the
    // regeneration's draws pop and `canSpawn` rejects (an unseen stock's, a hidden reward
    // relic's): each joins `rejected` once, as the determinized world's own history, so a key
    // the draw dropped stays possible and a second determinization conditions on the same
    // pool set as the first (idempotence). Room for them is made here, so a warm call does not
    // allocate.
    g.det.recording = false;
    if g.det.rejected.capacity() - g.det.rejected.len() < 8 {
        g.det.rejected.reserve(16);
    }
    regenerate_lists(g);
    regenerate_boss_list(g);
    regenerate_relic_pools(g);
    redraw_hidden_reward_relics(g);
    chests::redetermine(g);
    if g.room.class == RoomClass::ShopRoom
        && g.room
            .shop
            .is_some_and(|sh| sh.merchant.is_some() && !sh.screen_opened)
    {
        merchant::regenerate_stock(g);
    }
    // The colorless pool's order (`returnColorlessCard`'s in-place shuffles: their seeds are
    // hidden) back to the built order, a function of public facts alone, before Match and Keep's
    // re-roll shuffles it again. Not the real game with seed S_D, which would hold the act's
    // earlier shuffles redone (track R's to refine; each shuffle with a fresh seed is uniform
    // whatever order it starts from).
    g.colorless_order = crate::dungeons::abstract_dungeon::ColorlessOrder::default();
    events::determinize(g);
    redraw_hidden_reward_gold(g);
    redetermine_hidden_potion_roll(g);
    g.det.recording = true;
    // loadSeeds (:395-415): every stream at its counter, or past the regeneration's draws.
    // `monsterRng` is drawn only by the lists' generation and the boss shuffle (every act's
    // constructor and the refills), so its counter is the hidden rejection history: the
    // regeneration's own end state is the real game's with seed S_D, and the fresh-run
    // identity holds. `mapRng` is the act's `new Random(S_D + …)` at counter 0 ([`map_rng`]):
    // after the map only the burning elite's hidden buff roll reads it (module docs), drawn
    // again here.
    for (i, st) in Stream::ALL.iter().enumerate() {
        if matches!(st, Stream::MapRng | Stream::MonsterRng) {
            continue;
        }
        let k = g.rng.get(*st).counter;
        let base = crate::rng::fix::base(s, *st, g.floor_num);
        *g.rng.get_mut(*st) = StsRandom::with_counter(base, counters[i].max(k));
    }
    g.rng.logic_unseeded = StsRandom::with_counter(floor_seed ^ 0x5EED_C0DE, unseeded_c);
    g.rng.neow = neow.map(|c| StsRandom::with_counter(crate::rng::fix::neow_base(s), c));
    g.world = marks;
}

/// `mapRng` as the act's constructor seeds it, from run seed `s`: Exordium's `new Random(seed +
/// actNum)` (J:dungeons/Exordium.java:50; also a combat scenario's of any act, SetupOp step 0's
/// rule, b133), TheCity's `seed + actNum * 100` (J:dungeons/TheCity.java:38), TheBeyond's
/// `seed + actNum * 200` (J:dungeons/TheBeyond.java:36), TheEnding's `seed + actNum * 300`
/// (J:dungeons/TheEnding.java:41, drawn by nothing): int products widened, wrapping long sums.
fn map_rng(g: &Game, s: i64) -> StsRandom {
    let a = g.act_num;
    StsRandom::new(match dungeon_act(g) {
        2 => s.wrapping_add(a.wrapping_mul(100) as i64),
        3 => s.wrapping_add(a.wrapping_mul(200) as i64),
        4 => s.wrapping_add(a.wrapping_mul(300) as i64),
        _ => s.wrapping_add(a as i64),
    })
}

/// Colosseum's hidden potion roll (`crate::know`): the mod's public part (the mod less the
/// roll's delta) kept, the roll drawn again as `addPotionToRewards` draws it (J:rooms/
/// AbstractRoom.java:693-699: `potionRng.random(0, 99) >= chance` is no drop, +10) on the
/// determinized `potionRng`, against the chance recorded at the roll (100 under White Beast
/// Statue: a drop, as before).
fn redetermine_hidden_potion_roll(g: &mut Game) {
    let Some(r) = g.know.potion_roll else {
        return;
    };
    let public = g.rng.blizzard_potion_mod.wrapping_sub(r.delta);
    let roll = rng!(
        g,
        PotionRng.random_range(0, 99),
        site!("AbstractRoom#addPotionToRewards")
    );
    let delta = if roll >= r.chance { 10 } else { -10 };
    g.rng.blizzard_potion_mod = public.wrapping_add(delta);
    g.know.potion_roll = Some(crate::know::HiddenPotionRoll {
        delta,
        chance: r.chance,
    });
}

/// The unknown cards in canonical order, permuted, and written back over the unknown positions.
fn permute_unknown(g: &mut Game, seed: u64) {
    let mut hidden = std::mem::take(&mut g.scratch.cards);
    hidden.clear();
    hidden.extend(
        g.player
            .draw
            .iter()
            .copied()
            .filter(|&c| !g.know.draw.is_known(c)),
    );
    hidden.sort_unstable();
    let mut r = Gen(seed ^ PERMUTATION_SALT);
    for i in (1..hidden.len()).rev() {
        let j = r.below(i as u64 + 1) as usize;
        hidden.swap(i, j);
    }
    let mut next = hidden.iter().copied();
    for slot in &mut g.player.draw {
        if !g.know.draw.is_known(*slot) {
            *slot = next.next().expect("one hidden card per unknown position");
        }
    }
    debug_assert!(next.next().is_none());
    hidden.clear();
    g.scratch.cards = hidden;
}

// ---------------------------------------------------------------------------------------------
// The encounter lists (design §2.3 item 1).

/// Which of `generateMonsters`' loops produces generation index `idx` of an act's `monsterList`
/// whose weak loop rolls `weak` entries (J:dungeons/Exordium.java:102-134, TheCity.java:84-117,
/// TheBeyond.java:81-114): the weak ones (3 in Exordium, 2 later), the first strong with the
/// exclusions keyed on the last weak entry, then twelve strong; `None` past the act start's list
/// (the refill `generateStrongEnemies(12)` on an empty list throws in Java,
/// `exordium::generate_exclusions`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HallwaySlot {
    Weak,
    FirstStrong,
    Strong,
}

pub(crate) fn hallway_slot(weak: u32, idx: u32) -> Option<HallwaySlot> {
    if idx < weak {
        Some(HallwaySlot::Weak)
    } else if idx == weak {
        Some(HallwaySlot::FirstStrong)
    } else if idx <= weak + 12 {
        Some(HallwaySlot::Strong)
    } else {
        None
    }
}

/// The two lists' hidden parts regenerated by the game's own loops from their records
/// ([`ListRecord`]): the list is rebuilt as the seen entries the rules read (`recent`), then one
/// `populateMonsterList` (or `populateFirstStrongEnemy`) call per hidden generation index, each
/// reading the list as it stands; then the seen entries leave again but the live head, the
/// entries popped unseen leave from the front of the hidden part, and a forced head goes back
/// in front as SetupOp step 5 put it (after the generation, outside the rules). The records
/// are restored (the loops count what they append). In Acts 2-4 the earlier acts'
/// constructors drew `monsterRng` first ([`replay_act`]), as a run with seed `S_D` would have;
/// in Act 4 TheEnding's lists follow ([`regenerate_ending_lists`]).
fn regenerate_lists(g: &mut Game) {
    let (mon, eli) = (g.det.monster, g.det.elite);
    let act = dungeon_act(g);
    let mut pool = std::mem::take(&mut g.scratch.weighted);
    for earlier in 1..act {
        replay_act(g, earlier, &mut pool);
        if g.error.is_some() {
            break;
        }
    }
    if g.error.is_none() {
        if act == 4 {
            regenerate_ending_lists(g, &mon, &eli);
        } else {
            let lists = ActMonsterLists::get(act);
            regenerate_hallway(g, &mon, act, &lists, &mut pool);
            if g.error.is_none() {
                regenerate_elites(g, &eli, &lists, &mut pool);
            }
        }
    }
    pool.clear();
    g.scratch.weighted = pool;
    g.det.monster = mon;
    g.det.elite = eli;
}

/// The `monsterRng` draws of act `act`'s constructor in a run with the current seed (an earlier
/// act of the root's: its lists are gone, the stream's position after them is not): its
/// `generateMonsters` (into the game's own lists, which the regeneration then clears) and
/// `initializeBoss`'s one `randomLong` (the shuffle itself is not needed). Under a mask the pools
/// are filtered as the constructor filtered them (`monster_pool_into`).
fn replay_act(g: &mut Game, act: i32, pool: &mut Vec<Weighted>) {
    let lists = ActMonsterLists::get(act);
    g.monster_list.clear();
    g.elite_monster_list.clear();
    abstract_dungeon::monster_pool_into(g, lists.weak, pool);
    abstract_dungeon::populate_monster_list(g, pool, lists.weak_count as i32, false);
    if g.error.is_some() {
        return;
    }
    abstract_dungeon::monster_pool_into(g, lists.strong, pool);
    let Some(exclusions) = act_exclusions(g, act) else {
        return;
    };
    abstract_dungeon::populate_first_strong_enemy(g, pool, exclusions);
    if g.error.is_some() {
        return;
    }
    abstract_dungeon::populate_monster_list(g, pool, 12, false);
    if g.error.is_some() {
        return;
    }
    abstract_dungeon::monster_pool_into(g, lists.elites, pool);
    abstract_dungeon::populate_monster_list(g, pool, 10, true);
    if g.error.is_some() {
        return;
    }
    rng!(g, MonsterRng.random_long(), boss_site(act));
}

/// TheEnding's lists (Act 4): its `generateMonsters` (J:dungeons/TheEnding.java:161-171, three
/// "Shield and Spear" in each list) draws nothing, so the lists are its fixed ones as the rooms
/// left them, a function of the public history alone: the entries handed out leave from the front
/// but a live head, then the entries popped unseen (the boss room's exit pops `monsterList`), as
/// [`finish`] removes them from a regenerated list (the fixed entries stand where the generated
/// ones would; nothing is regenerated, so no `prefix_of`). Rebuilt rather than kept, so a list
/// whose hidden part differs determinizes the same.
fn regenerate_ending_lists(g: &mut Game, mon: &ListRecord, eli: &ListRecord) {
    the_ending::generate_monsters(g);
    let taken = (mon.taken as usize).min(g.monster_list.len());
    finish(&mut g.monster_list, taken, mon);
    let taken = (eli.taken as usize).min(g.elite_monster_list.len());
    finish(&mut g.elite_monster_list, taken, eli);
}

/// `generateExclusions()` of act `act`'s dungeon on the list as it stands
/// ([`content::act_exclusions`]); Java's `monsterList.get(size - 1)` throws on an empty list
/// (`content_missing`, `None`).
fn act_exclusions(g: &mut Game, act: i32) -> Option<&'static [EncounterId]> {
    match g.monster_list.last() {
        Some(&last) => Some(content::act_exclusions(act, last)),
        None => {
            crate::content_missing(
                g,
                "determinize: generateExclusions on an empty monsterList (Java throws)",
            );
            None
        }
    }
}

/// The RNG-trace site of act `act`'s `initializeBoss` draw.
fn boss_site(act: i32) -> &'static str {
    match act {
        1 => site!("Exordium#initializeBoss"),
        2 => site!("TheCity#initializeBoss"),
        _ => site!("TheBeyond#initializeBoss"),
    }
}

/// `recent`'s entries into the cleared list, oldest first: the predecessors the rules read.
fn prefix_of(list: &mut Vec<EncounterId>, rec: &ListRecord) -> usize {
    list.clear();
    list.extend(rec.recent.iter().flatten());
    list.len()
}

/// The seen prefix removed but a generated live head, then the entries popped unseen; then
/// the forced head in front.
fn finish(list: &mut Vec<EncounterId>, prefix: usize, rec: &ListRecord) {
    let keep = rec.generated_head_live() as usize;
    let drop = prefix.saturating_sub(keep);
    list.drain(..drop);
    let unseen = (rec.unseen as usize).min(list.len().saturating_sub(keep));
    list.drain(keep..keep + unseen);
    if let Some(f) = rec.forced {
        list.insert(0, f);
    }
}

fn regenerate_hallway(
    g: &mut Game,
    rec: &ListRecord,
    act: i32,
    lists: &ActMonsterLists,
    pool: &mut Vec<Weighted>,
) {
    let prefix = prefix_of(&mut g.monster_list, rec);
    let mut strong_pool = false;
    for idx in rec.taken..rec.generated {
        let Some(slot) = hallway_slot(lists.weak_count as u32, idx) else {
            crate::content_missing(
                g,
                "determinize: a refilled monsterList (Java's generateExclusions throws on the empty list)",
            );
            return;
        };
        match slot {
            HallwaySlot::Weak => {
                if idx == rec.taken {
                    abstract_dungeon::monster_pool_into(g, lists.weak, pool);
                }
                abstract_dungeon::populate_monster_list(g, pool, 1, false);
            }
            HallwaySlot::FirstStrong => {
                abstract_dungeon::monster_pool_into(g, lists.strong, pool);
                strong_pool = true;
                let Some(exclusions) = act_exclusions(g, act) else {
                    return;
                };
                abstract_dungeon::populate_first_strong_enemy(g, pool, exclusions);
            }
            HallwaySlot::Strong => {
                if !strong_pool {
                    abstract_dungeon::monster_pool_into(g, lists.strong, pool);
                    strong_pool = true;
                }
                abstract_dungeon::populate_monster_list(g, pool, 1, false);
            }
        }
        if g.error.is_some() {
            return;
        }
    }
    finish(&mut g.monster_list, prefix, rec);
}

fn regenerate_elites(
    g: &mut Game,
    rec: &ListRecord,
    lists: &ActMonsterLists,
    pool: &mut Vec<Weighted>,
) {
    let prefix = prefix_of(&mut g.elite_monster_list, rec);
    abstract_dungeon::monster_pool_into(g, lists.elites, pool);
    for _ in rec.taken..rec.generated {
        abstract_dungeon::populate_monster_list(g, pool, 1, true);
        if g.error.is_some() {
            return;
        }
    }
    finish(&mut g.elite_monster_list, prefix, rec);
}

/// `initializeBoss` again (J:dungeons/Exordium.java:173-209, TheCity.java:147-177,
/// TheBeyond.java:141-171: the act's three bosses shuffled on `monsterRng.randomLong()`, then the
/// mask's filter, `blight_helper_initialize`), then the public facts put back
/// ([`regenerate_later_boss_list`] in Acts 2-3). In Act 1 the record as the game applied it: a
/// boss start's encounter inserted at the head (SetupOp step 5's Act 1 rule), else the public
/// boss (`bossKey`) brought to the front, then the boss room's removal of the head
/// (J:rooms/MonsterRoomBoss.java:22). The rest of the list is dead state there (the next act
/// builds its own), rebuilt from the record alone, so that nothing of the true seed or of the
/// hidden head after the boss room (a boss start's shuffled copy of its boss) stays. In Act 4
/// TheEnding's `initializeBoss` (J:dungeons/TheEnding.java:190-195: three "The Heart", no shuffle
/// and no draw, no mask filter) less the boss room's removal: public as a whole.
fn regenerate_boss_list(g: &mut Game) {
    let act = dungeon_act(g);
    g.boss_list.clear();
    if act == 4 {
        the_ending::initialize_boss(g);
        for _ in g.det.boss.removed.into_iter().flatten() {
            if !g.boss_list.is_empty() {
                g.boss_list.remove(0);
            }
        }
        return;
    }
    g.boss_list
        .extend_from_slice(ActMonsterLists::get(act).bosses);
    let seed = rng!(g, MonsterRng.random_long(), boss_site(act));
    java_shuffle(&mut g.boss_list, &mut JavaUtilRandom::new(seed));
    let mask = g.content_mask.as_ref();
    g.boss_list.retain(|&e| mask.is_none_or(|m| m.encounter(e)));
    if act >= 2 {
        regenerate_later_boss_list(g);
        return;
    }
    let rec = g.det.boss;
    if let Some(f) = rec.forced {
        g.boss_list.insert(0, f);
    } else if let Some(key) = g.boss_key
        && let Some(p) = g.boss_list.iter().position(|&e| e == key)
    {
        g.boss_list[..=p].rotate_right(1);
    }
    for _ in rec.removed.into_iter().flatten() {
        if !g.boss_list.is_empty() {
            g.boss_list.remove(0);
        }
    }
}

/// Acts 2-3's `bossList` after the act's shuffle: the public facts of the record
/// ([`crate::game::BossRecord`]) applied as the game applied them. A boss start's encounter is
/// moved to the head (SetupOp step 5 at Acts 2-3: removed first where the list holds it),
/// otherwise the act's boss (the map's, `bossKey`, or the first boss room's) is brought to the
/// front, keeping the others' shuffled order; then each boss room's removal, in order, the head
/// it removed brought to the front first (A20 Act 3's second boss, public from its room on). So
/// the list keeps the length the game's has (A20's double boss reads it,
/// J:ui/buttons/ProceedButton.java:104), and the boss after the current one, hidden until its
/// room, is a uniform draw from the act's remaining bosses.
fn regenerate_later_boss_list(g: &mut Game) {
    let rec = g.det.boss;
    let front = |list: &mut Vec<EncounterId>, e: EncounterId| {
        if let Some(p) = list.iter().position(|&b| b == e) {
            list[..=p].rotate_right(1);
        }
    };
    if let Some(f) = rec.forced {
        if let Some(i) = g.boss_list.iter().position(|&b| b == f) {
            g.boss_list.remove(i);
        }
        g.boss_list.insert(0, f);
    } else if let Some(first) = rec.removed[0].or(g.boss_key) {
        front(&mut g.boss_list, first);
    }
    for r in rec.removed.into_iter().flatten() {
        front(&mut g.boss_list, r);
        if g.boss_list.first() == Some(&r) {
            g.boss_list.remove(0);
        }
    }
    // `goToDoubleBoss` made the head `bossKey` (public from then on) before its room removes
    // it: the list's head stays the boss the game will enter.
    if let Some(k) = g.boss_key
        && !rec.removed.contains(&Some(k))
    {
        front(&mut g.boss_list, k);
    }
}

// ---------------------------------------------------------------------------------------------
// The relic pools (design §2.3 item 3).

/// A set of relic keys on the stack.
struct KeySet([u64; 4]);

const _: () = assert!(RelicId::ALL.len() <= 256, "KeySet holds 256 keys");

impl KeySet {
    fn new() -> KeySet {
        KeySet([0; 4])
    }

    fn insert(&mut self, r: RelicId) {
        let i = r.index();
        self.0[i / 64] |= 1 << (i % 64);
    }

    fn contains(&self, r: RelicId) -> bool {
        let i = r.index();
        self.0[i / 64] & (1 << (i % 64)) != 0
    }
}

/// `initializeRelicList` again (J:dungeons/AbstractDungeon.java:1294-1424): the full generated
/// pools, the five `Collections.shuffle(pool, new java.util.Random(relicRng.randomLong()))` in
/// order common, uncommon, rare, shop, boss, then every key outside `current ∪ rejected ∪
/// unseen stock` removed, so each pool holds exactly the keys the history leaves possible, in an
/// order the game's own mechanism produces. The unseen stock (a shop whose screen never
/// opened) is then drawn again by `merchant::regenerate_stock`.
fn regenerate_relic_pools(g: &mut Game) {
    let mut keep = KeySet::new();
    let p = &g.relic_pools;
    for pool in [&p.common, &p.uncommon, &p.rare, &p.shop, &p.boss] {
        for &r in pool {
            keep.insert(r);
        }
    }
    for &r in &g.det.rejected {
        keep.insert(r);
    }
    // A reward relic drawn before its screen (a combat event's pre-added reward,
    // `RewardItem::hidden`): from the player's point of view still in its pool, as an unseen shop
    // stock's; [`redraw_hidden_reward_relics`] draws it again from the regenerated pool.
    for it in &g.room.rewards {
        if let (Some(HiddenDraw::Relic { .. }), Some(r)) = (it.hidden, &it.relic)
            && r.id.def().library != RelicLibrary::None
        {
            keep.insert(r.id);
        }
    }
    if g.room.class == RoomClass::ShopRoom
        && g.room
            .shop
            .is_some_and(|sh| sh.merchant.is_some() && !sh.screen_opened)
    {
        for sr in &g.ui.shop_screen.relics {
            if sr.relic.id.def().library != RelicLibrary::None {
                keep.insert(sr.relic.id);
            }
        }
    }
    let site = site!("AbstractDungeon#initializeRelicList");
    // The class's tier lists, as `abstract_dungeon::initialize_relic_list` reads them
    // (`populateRelicPool(pool, tier, player.chosenClass)`).
    let class = g.player.class.pools();
    for (tier, unshuffled) in [
        (RelicTier::Common, class.common_relic_pool_unshuffled),
        (RelicTier::Uncommon, class.uncommon_relic_pool_unshuffled),
        (RelicTier::Rare, class.rare_relic_pool_unshuffled),
        (RelicTier::Shop, class.shop_relic_pool_unshuffled),
        (RelicTier::Boss, class.boss_relic_pool_unshuffled),
    ] {
        let seed = rng!(g, RelicRng.random_long(), site);
        let pool = g.relic_pools.pool_mut(tier);
        pool.clear();
        pool.extend_from_slice(unshuffled);
        java_shuffle(pool, &mut JavaUtilRandom::new(seed));
        pool.retain(|&r| keep.contains(r));
    }
}

/// The reward relics a combat event drew before its fight (`RewardItem::hidden`: Dead
/// Adventurer's, Colosseum's, Mind Bloom's, Mysterious Sphere's), hidden until the reward screen,
/// drawn again in the rewards' order as the game drew them: the tier by `returnRandomRelicTier()`
/// when it was rolled, then the relic by the same `returnRandom*Relic` from the regenerated
/// pools (which [`regenerate_relic_pools`] gave the old key back), so a determinized fight's
/// reward relic is a draw of the possible ones, never the true one.
fn redraw_hidden_reward_relics(g: &mut Game) {
    for i in 0..g.room.rewards.len() {
        let Some(HiddenDraw::Relic {
            tier,
            tier_rolled,
            kind,
        }) = g.room.rewards[i].hidden
        else {
            continue;
        };
        let tier = if tier_rolled {
            abstract_dungeon::return_random_relic_tier(g)
        } else {
            tier
        };
        let r = match kind {
            RelicDraw::Plain => abstract_dungeon::return_random_relic(g, tier),
            RelicDraw::Screenless => abstract_dungeon::return_random_screenless_relic(g, tier),
            RelicDraw::NonCampfire => abstract_dungeon::return_random_non_campfire_relic(g, tier),
        };
        let it = &mut g.room.rewards[i];
        it.relic = Some(r);
        it.hidden = Some(HiddenDraw::Relic {
            tier,
            tier_rolled,
            kind,
        });
    }
}

/// The gold a combat event rolled before its fight (`RewardItem::hidden`: `miscRng.random(lo,
/// hi)`, Dead Adventurer's, Mushrooms', Masked Bandits', Mysterious Sphere's), hidden until the
/// reward screen, rolled again on the determinized `miscRng`; the item's fixed part kept, Golden
/// Idol's bonus recomputed (`incrementGold`).
fn redraw_hidden_reward_gold(g: &mut Game) {
    let idol = crate::rewards::reward_item::gold_bonus_applies(g);
    for i in 0..g.room.rewards.len() {
        let Some(HiddenDraw::Gold { rolled, lo, hi }) = g.room.rewards[i].hidden else {
            continue;
        };
        let new = rng!(
            g,
            MiscRng.random_range(lo, hi),
            site!("AbstractRoom#addGoldToRewards")
        );
        let it = &mut g.room.rewards[i];
        it.increment_gold(idol, new.wrapping_sub(rolled));
        it.hidden = Some(HiddenDraw::Gold {
            rolled: new,
            lo,
            hi,
        });
    }
}

// ---------------------------------------------------------------------------------------------
// The validator (design §2.5 T4a).

/// The generation invariants a determinized (or any) run state must satisfy, as a list of
/// violations (empty when valid): the encounter lists' lengths against their records and the
/// act's rules ([`dungeon_act`]: the right pool per generation index, no repeat of the previous
/// entry, none of the one before it for `monsterList`, the first strong entry outside the last
/// weak one's exclusions and under no other rule (`populateFirstStrongEnemy`: TheBeyond's 3
/// Darklings, weak and strong, may sit two after itself), elites from the elite pool with no
/// repeat), each list's live head equal to the last entry handed out; in Acts 2-3 `bossList`
/// against its record (the act's bosses, a boss start's, each once, the public head, the length
/// the removals leave); in Act 4 TheEnding's fixed lists and boss list less what the rooms
/// popped and removed ([`validate_ending_lists`]); the five relic pools made of their tier's
/// keys without duplicates, none of `relicsToRemoveOnStart`, every key allowed by the mask; O9's
/// pool rules under a mask
/// (`ContentMask::pool_problems`); a closed chest's pre-roll inside its size's table; a combat
/// event's pre-drawn reward relic out of every pool and allowed, its gold roll in range; every
/// stream equal to `new Random(seed[+floor], counter)` (`loadSeeds`' reconstruction: the `?`
/// roll's and the event pick's duplicates are exact).
pub fn validate(g: &Game) -> Vec<String> {
    let mut v = Vec::new();
    let act = dungeon_act(g);
    if !(1..=4).contains(&act) {
        v.push(format!("act {act}: no dungeon to validate"));
        return v;
    }
    if act == 4 {
        validate_ending_lists(g, &mut v);
    } else {
        validate_rolled_lists(g, act, &mut v);
    }
    validate_run(g, &mut v);
    v
}

/// TheEnding's lists against their records (Act 4; [`regenerate_ending_lists`]): `monsterList`
/// and `eliteMonsterList` its three "Shield and Spear" less the entries handed out (but a live
/// head) and popped unseen, nothing generated; `bossList` its three "The Heart" less the boss
/// room's removal, `bossKey` the Heart.
fn validate_ending_lists(g: &Game, v: &mut Vec<String>) {
    use EncounterId::{ShieldAndSpear, TheHeart};
    for (name, l, rec) in [
        ("monsterList", &g.monster_list, &g.det.monster),
        ("eliteMonsterList", &g.elite_monster_list, &g.det.elite),
    ] {
        if rec.generated != 0 {
            v.push(format!(
                "{name}: {} entries generated in TheEnding, whose lists are fixed",
                rec.generated
            ));
        }
        let popped =
            ((rec.taken + rec.unseen) as usize).saturating_sub(rec.generated_head_live() as usize);
        let want = ENDING_LIST_LEN.saturating_sub(popped) + rec.forced.is_some() as usize;
        if popped > ENDING_LIST_LEN || l.len() != want {
            v.push(format!(
                "{name} has {} entries, TheEnding's {want} after {popped} popped",
                l.len()
            ));
        }
        for (i, &e) in l.iter().enumerate() {
            let ok = if i == 0 && rec.forced.is_some() {
                rec.forced == Some(e)
            } else {
                e == ShieldAndSpear
            };
            if !ok {
                v.push(format!("{name}[{i}] = {e:?} is not TheEnding's"));
            }
        }
    }
    let rec = &g.det.boss;
    let removed = rec.removed.iter().flatten().count();
    if let Some(e) = rec.removed.iter().flatten().find(|&&e| e != TheHeart) {
        v.push(format!("a boss room in TheEnding removed {e:?}"));
    }
    if g.boss_list.len() + removed != ENDING_LIST_LEN || g.boss_list.iter().any(|&e| e != TheHeart)
    {
        v.push(format!(
            "bossList {:?} is not TheEnding's three Hearts less {removed} removed",
            g.boss_list
        ));
    }
    if g.boss_key != Some(TheHeart) {
        v.push(format!("bossKey {:?} is not the Heart", g.boss_key));
    }
}

/// The length of each of TheEnding's three lists (J:dungeons/TheEnding.java:161-171, 190-195;
/// `the_ending::generate_monsters`, `the_ending::initialize_boss`).
const ENDING_LIST_LEN: usize = 3;

/// The rolled lists of Acts 1-3 against their records and the act's rules ([`validate`]).
fn validate_rolled_lists(g: &Game, act: i32, v: &mut Vec<String>) {
    let lists = ActMonsterLists::get(act);
    let mask = g.content_mask.as_ref();
    let in_pool = |p: &[Weighted], e: EncounterId| p.iter().any(|w| w.encounter == e);
    // monsterList
    {
        let rec = &g.det.monster;
        let l = &g.monster_list;
        if l.len() != rec.expected_len() {
            v.push(format!(
                "monsterList has {} entries, the record implies {}",
                l.len(),
                rec.expected_len()
            ));
        }
        let head_want = if rec.forced.is_some() {
            rec.forced
        } else if rec.head_live {
            rec.recent[1]
        } else {
            None
        };
        if rec.head_public() && l.first() != head_want.as_ref() {
            v.push(format!(
                "monsterList's head {:?} is not the public head {:?}",
                l.first(),
                head_want
            ));
        }
        // The generated entries in the list (a forced head is not one), their generation
        // indices, and the entries before them as the rules saw them: the seen generated
        // entries (`recent`; a generated live head is both the last of them and the list's
        // first generated entry), then the entries popped unseen (unknown: a rule whose
        // predecessor is one is not checked), then the list.
        let made: &[EncounterId] = if rec.forced.is_some() && !l.is_empty() {
            &l[1..]
        } else {
            l
        };
        let live = rec.generated_head_live() as u32;
        let base = rec.taken + rec.unseen - live;
        let seen: &[Option<EncounterId>] = if live == 1 {
            &rec.recent[..1]
        } else {
            &rec.recent
        };
        let chain: Vec<Option<EncounterId>> = seen
            .iter()
            .copied()
            .chain(std::iter::repeat_n(None, rec.unseen as usize))
            .chain(made.iter().map(|&e| Some(e)))
            .collect();
        let off = chain.len() - made.len();
        let before = |j: usize, back: usize| -> Option<EncounterId> {
            (off + j).checked_sub(back).and_then(|k| chain[k])
        };
        for (j, &e) in made.iter().enumerate() {
            let i = j + rec.forced.is_some() as usize;
            let idx = base + j as u32;
            let slot = hallway_slot(lists.weak_count as u32, idx);
            let ok = match slot {
                Some(HallwaySlot::Weak) => in_pool(lists.weak, e),
                Some(HallwaySlot::FirstStrong | HallwaySlot::Strong) => in_pool(lists.strong, e),
                None => false,
            };
            if !ok {
                v.push(format!(
                    "monsterList[{i}] = {e:?} is not of its slot's pool (index {idx})"
                ));
            }
            if slot == Some(HallwaySlot::FirstStrong)
                && let Some(prev) = before(j, 1)
                && content::act_exclusions(act, prev).contains(&e)
            {
                v.push(format!(
                    "monsterList[{i}] = {e:?} is excluded after {prev:?}"
                ));
            }
            if mask.is_some_and(|m| !m.encounter(e)) {
                v.push(format!("monsterList[{i}] = {e:?} is masked off"));
            }
            // `populateFirstStrongEnemy` applies only the exclusions.
            if slot != Some(HallwaySlot::FirstStrong) {
                if before(j, 1) == Some(e) {
                    v.push(format!(
                        "monsterList[{i}] = {e:?} repeats the entry before it"
                    ));
                }
                if before(j, 2) == Some(e) {
                    v.push(format!(
                        "monsterList[{i}] = {e:?} repeats the entry two back"
                    ));
                }
            }
        }
        if let Some(f) = rec.forced
            && mask.is_some_and(|m| !m.encounter(f))
        {
            v.push(format!("monsterList's forced head {f:?} is masked off"));
        }
    }
    // eliteMonsterList
    {
        let rec = &g.det.elite;
        let l = &g.elite_monster_list;
        if l.len() != rec.expected_len() {
            v.push(format!(
                "eliteMonsterList has {} entries, the record implies {}",
                l.len(),
                rec.expected_len()
            ));
        }
        let head_want = if rec.forced.is_some() {
            rec.forced
        } else if rec.head_live {
            rec.recent[1]
        } else {
            None
        };
        if rec.head_public() && l.first() != head_want.as_ref() {
            v.push(format!(
                "eliteMonsterList's head {:?} is not the public head {:?}",
                l.first(),
                head_want
            ));
        }
        let made: &[EncounterId] = if rec.forced.is_some() && !l.is_empty() {
            &l[1..]
        } else {
            l
        };
        for (j, &e) in made.iter().enumerate() {
            let i = j + rec.forced.is_some() as usize;
            if !in_pool(lists.elites, e) {
                v.push(format!("eliteMonsterList[{i}] = {e:?} is not an elite"));
            }
            if mask.is_some_and(|m| !m.encounter(e)) {
                v.push(format!("eliteMonsterList[{i}] = {e:?} is masked off"));
            }
            let prev = if j > 0 {
                Some(made[j - 1])
            } else if rec.unseen > 0 {
                None // an entry popped unseen sits before the first one: unknown
            } else if rec.generated_head_live() {
                rec.recent[0]
            } else {
                rec.recent[1]
            };
            if prev == Some(e) {
                v.push(format!(
                    "eliteMonsterList[{i}] = {e:?} repeats the entry before it"
                ));
            }
        }
    }
    // bossList (Acts 2-3; Act 1's tail is dead state, rebuilt without its record).
    if act >= 2 {
        let rec = &g.det.boss;
        let l = &g.boss_list;
        let own = |e: EncounterId| lists.bosses.contains(&e) || rec.forced == Some(e);
        for (i, &e) in l.iter().enumerate() {
            if !own(e) {
                v.push(format!(
                    "bossList[{i}] = {e:?} is not one of the act's bosses"
                ));
            }
            if l[..i].contains(&e) {
                v.push(format!("bossList holds {e:?} twice"));
            }
            if rec.removed.contains(&Some(e)) {
                v.push(format!("bossList still holds {e:?}, whose room removed it"));
            }
            if mask.is_some_and(|m| !m.encounter(e)) && rec.forced != Some(e) {
                v.push(format!("bossList[{i}] = {e:?} is masked off"));
            }
        }
        let allowed = lists
            .bosses
            .iter()
            .filter(|&&b| mask.is_none_or(|m| m.encounter(b)))
            .count();
        let forced_extra = rec
            .forced
            .is_some_and(|f| !lists.bosses.contains(&f) || mask.is_some_and(|m| !m.encounter(f)));
        let want = allowed + forced_extra as usize - rec.removed.iter().flatten().count();
        if l.len() != want {
            v.push(format!(
                "bossList has {} entries, the record implies {want}",
                l.len()
            ));
        }
        if rec.removed[0].is_none() {
            let head = rec.forced.or(g.boss_key);
            if l.first() != head.as_ref() {
                v.push(format!(
                    "bossList's head {:?} is not the act's boss {head:?}",
                    l.first()
                ));
            }
        }
    }
}

/// The run's invariants of every act ([`validate`]): the relic pools, a closed chest's pre-roll,
/// a combat event's pre-drawn rewards, every stream's `(seed, counter)` reconstruction.
fn validate_run(g: &Game, v: &mut Vec<String>) {
    let mask = g.content_mask.as_ref();
    // The relic pools.
    {
        let p = &g.relic_pools;
        for (name, tier, pool) in [
            ("common", RelicTier::Common, &p.common),
            ("uncommon", RelicTier::Uncommon, &p.uncommon),
            ("rare", RelicTier::Rare, &p.rare),
            ("shop", RelicTier::Shop, &p.shop),
            ("boss", RelicTier::Boss, &p.boss),
        ] {
            for (i, &r) in pool.iter().enumerate() {
                if r.def().tier != tier {
                    v.push(format!(
                        "{name} pool holds {r:?} of tier {:?}",
                        r.def().tier
                    ));
                }
                if pool[..i].contains(&r) {
                    v.push(format!("{name} pool holds {r:?} twice"));
                }
                if g.relics_to_remove_on_start.contains(&r) {
                    v.push(format!("{name} pool holds {r:?}, removed at the start"));
                }
                if mask.is_some_and(|m| !m.relic(r)) {
                    v.push(format!("{name} pool holds {r:?}, masked off"));
                }
            }
        }
        if let Some(m) = mask {
            for p in m.pool_problems_for(g.player.class) {
                v.push(format!("mask: {p}"));
            }
        }
    }
    // A closed chest's pre-roll: the one `random(0, 99)` roll sets gold and tier together
    // (J:rewards/chests/AbstractChest.java:43-55): small 75/25/0 with gold below 50 (gold ⇒
    // COMMON), medium 35/50/15 with gold below 35 (gold ⇔ COMMON, J:rewards/chests/
    // MediumChest.java:13-18), large 0/75/25 with gold below 50 (gold ⇒ UNCOMMON).
    if let Some(c) = &g.room.chest
        && !c.is_open
        && c.kind != ChestKind::Boss
    {
        let ok = matches!(
            (c.kind, c.gold_reward, c.relic_reward),
            (ChestKind::Small, true, Some(RelicReward::CommonRelic))
                | (
                    ChestKind::Small,
                    false,
                    Some(RelicReward::CommonRelic | RelicReward::UncommonRelic)
                )
                | (ChestKind::Medium, true, Some(RelicReward::CommonRelic))
                | (
                    ChestKind::Medium,
                    false,
                    Some(RelicReward::UncommonRelic | RelicReward::RareRelic)
                )
                | (ChestKind::Large, true, Some(RelicReward::UncommonRelic))
                | (
                    ChestKind::Large,
                    false,
                    Some(RelicReward::UncommonRelic | RelicReward::RareRelic)
                )
        );
        if !ok {
            v.push(format!(
                "a closed {:?} chest with gold {} and tier {:?}: outside its table",
                c.kind, c.gold_reward, c.relic_reward
            ));
        }
    }
    // A combat event's pre-drawn rewards (`RewardItem::hidden`): a relic popped from its pool
    // (in none of them now) and allowed by the mask, a gold roll inside its range.
    for it in &g.room.rewards {
        match (it.hidden, &it.relic) {
            (Some(HiddenDraw::Relic { .. }), Some(r))
                if r.id.def().library != RelicLibrary::None =>
            {
                let p = &g.relic_pools;
                if [&p.common, &p.uncommon, &p.rare, &p.shop, &p.boss]
                    .iter()
                    .any(|pool| pool.contains(&r.id))
                {
                    v.push(format!(
                        "the hidden reward relic {:?} is still in a pool",
                        r.id
                    ));
                }
                if mask.is_some_and(|m| !m.relic(r.id)) {
                    v.push(format!("the hidden reward relic {:?} is masked off", r.id));
                }
            }
            (Some(HiddenDraw::Gold { rolled, lo, hi }), _) if !(lo..=hi).contains(&rolled) => {
                v.push(format!(
                    "the hidden gold roll {rolled} is outside {lo}..={hi}"
                ));
            }
            _ => {}
        }
    }
    // Every stream is `new Random(seed[+floor], counter)`.
    let floor_seed = g.seed.wrapping_add(g.floor_num as i64);
    for st in Stream::ALL {
        if st == Stream::MapRng {
            continue;
        }
        let r = g.rng.get(st);
        let base = crate::rng::fix::base(g.seed, st, g.floor_num);
        if *r != StsRandom::with_counter(base, r.counter) {
            v.push(format!(
                "{} is not new Random(seed, {}): the (seed, counter) reconstruction fails",
                st.java_name(),
                r.counter
            ));
        }
    }
    let c = g.rng.logic_unseeded;
    if c != StsRandom::with_counter(floor_seed ^ 0x5EED_C0DE, c.counter) {
        v.push("the courier stream is not (seed + floor) ^ 0x5EED_C0DE at its counter".into());
    }
    if let Some(n) = g.rng.neow
        && n != StsRandom::with_counter(crate::rng::fix::neow_base(g.seed), n.counter)
    {
        v.push("neowRng is not new Random(seed) at its counter".into());
    }
}

#[cfg(test)]
mod dome_tests {
    //! Runic Dome re-rolls (J:monsters/AbstractMonster.java:483-485 `rollMove`, J:relics/
    //! RunicDome.java: the relic hides intents, not moves).

    use super::*;
    use crate::input::{Input, apply_input};
    use crate::settle::run_until_decision;
    use crate::spec::{CombatSpec, RelicEntry, SpecRoom, start_combat};
    use crate::trace::TraceOpts;
    use std::collections::BTreeSet;

    const ENCOUNTERS: [(EncounterId, i32, i32); 12] = [
        (EncounterId::JawWorm, 1, 2),
        (EncounterId::Cultist, 1, 2),
        (EncounterId::Looter, 1, 4),
        (EncounterId::Sentries3, 1, 8),
        (EncounterId::GremlinNob, 1, 8),
        (EncounterId::Hexaghost, 1, 16),
        (EncounterId::SlimeBoss, 1, 16),
        (EncounterId::TheGuardian, 1, 16),
        (EncounterId::GremlinLeader, 2, 25),
        (EncounterId::Champ, 2, 33),
        (EncounterId::Reptomancer, 3, 42),
        (EncounterId::TimeEater, 3, 50),
    ];

    /// A started fight with `turns` turns ended (the player never plays a card).
    fn game(seed: i64, enc: EncounterId, act: i32, floor: i32, dome: bool, turns: u32) -> Game {
        let mut s = CombatSpec::ironclad_starter(seed, enc);
        s.act = act;
        s.floor = floor;
        s.room = SpecRoom::of_encounter(enc);
        s.hp = 999;
        s.max_hp = 999;
        if dome {
            s.relics.push(RelicEntry {
                id: RelicId::RunicDome,
                counter: None,
                used_up: None,
                grayscale: None,
                card: None,
            });
        }
        let mut g = start_combat(&s, TraceOpts::NONE).unwrap();
        run_until_decision(&mut g);
        for _ in 0..turns {
            apply_input(&mut g, Input::End).unwrap();
            run_until_decision(&mut g);
        }
        assert_eq!(g.room.phase, RoomPhase::Combat, "{enc:?} still in combat");
        g
    }

    fn living(g: &Game) -> Vec<MonRef> {
        g.mons
            .list
            .iter()
            .filter(|m| !m.c.is_dead && !m.c.is_dying && !m.escaped)
            .map(|m| m.r)
            .collect()
    }

    /// Every move `getMove` can roll from the monster's pre-roll state: each roll number on
    /// many `aiRng` positions.
    fn legal_moves(g: &Game, r: &DomeRoll) -> BTreeSet<i8> {
        let mut out = BTreeSet::new();
        for k in 0..8 {
            for num in 0..100 {
                let mut h = g.clone();
                *monster_mut(&mut h, r.m).unwrap() = r.pre.clone();
                *h.rng.get_mut(Stream::AiRng) = StsRandom::new(k * 7919 + 1);
                crate::monsters::get_move(&mut h, r.m, num);
                out.insert(h.mons.get(r.m).move_.map_or(-1, |x| x.next_move));
            }
        }
        out
    }

    fn rolled(g: &Game, m: MonRef) -> i8 {
        g.mons.get(m).move_.map_or(-1, |x| x.next_move)
    }

    #[test]
    fn rerolled_moves_are_legal_for_each_monster_history() {
        let mut checked = 0;
        for (enc, act, floor) in ENCOUNTERS {
            for turns in 0..3 {
                let g = game(11, enc, act, floor, true, turns);
                let legal: Vec<(MonRef, BTreeSet<i8>, Vec<i8>)> = g
                    .det
                    .dome
                    .rolls
                    .iter()
                    .filter(|r| living(&g).contains(&r.m))
                    .map(|r| (r.m, legal_moves(&g, r), r.pre.move_history.clone()))
                    .collect();
                for w in 0..40u64 {
                    let mut d = g.clone();
                    determinize(&mut d, w).unwrap();
                    assert!(validate(&d).is_empty(), "{enc:?}: {:?}", validate(&d));
                    for (m, set, hist) in &legal {
                        let mo = d.mons.get(*m);
                        assert!(
                            set.contains(&rolled(&d, *m)),
                            "{enc:?} turn {turns} world {w}: {:?} rolled {} outside {set:?}",
                            mo.id,
                            rolled(&d, *m)
                        );
                        assert_eq!(&mo.move_history[..hist.len()], &hist[..], "{enc:?}");
                        assert_eq!(mo.move_history.last(), Some(&rolled(&d, *m)), "{enc:?}");
                        assert_eq!(mo.next_move, rolled(&d, *m), "{enc:?}: intent shows the roll");
                        checked += 1;
                    }
                    // The determinized world plays on.
                    apply_input(&mut d, Input::End).unwrap();
                    run_until_decision(&mut d);
                }
            }
        }
        assert!(checked > 1000, "{checked} re-rolls checked");
    }

    #[test]
    fn rerolled_moves_are_not_the_true_hidden_move() {
        for (enc, act, floor) in ENCOUNTERS {
            let g = game(23, enc, act, floor, true, 1);
            let ms = living(&g);
            let truth: Vec<i8> = ms.iter().map(|m| rolled(&g, *m)).collect();
            let mut differs = false;
            let mut seen = BTreeSet::new();
            for w in 0..200u64 {
                let mut d = g.clone();
                determinize(&mut d, w).unwrap();
                let got: Vec<i8> = ms.iter().map(|m| rolled(&d, *m)).collect();
                differs |= got != truth;
                seen.insert(got);
            }
            // A fight whose every hidden roll has one legal move keeps it; any other must leave
            // the truth in some world.
            let any_choice = g
                .det
                .dome
                .rolls
                .iter()
                .filter(|r| ms.contains(&r.m))
                .any(|r| legal_moves(&g, r).len() > 1);
            assert_eq!(differs, any_choice, "{enc:?}: worlds {seen:?}, truth {truth:?}");
        }
    }

    #[test]
    fn determinization_is_a_function_of_the_seed() {
        let g = game(5, EncounterId::JawWorm, 1, 2, true, 2);
        let (mut a, mut b) = (g.clone(), g.clone());
        determinize(&mut a, 77).unwrap();
        determinize(&mut b, 77).unwrap();
        let m = living(&g)[0];
        assert_eq!(rolled(&a, m), rolled(&b, m));
        assert_eq!(a.rng.get(Stream::AiRng), b.rng.get(Stream::AiRng));
        // A second determinization re-rolls from the same snapshot.
        determinize(&mut a, 77).unwrap();
        assert_eq!(a.mons.get(m).move_history, b.mons.get(m).move_history);
    }

    #[test]
    fn unrecorded_dome_combat_refuses_and_leaves_the_game() {
        let mut g = game(5, EncounterId::JawWorm, 1, 2, true, 1);
        g.det.dome.epoch = None;
        let before = format!("{g:?}");
        assert!(determinize(&mut g, 3).is_err());
        assert_eq!(format!("{g:?}"), before);
    }

    #[test]
    fn without_dome_nothing_is_recorded() {
        let g = game(5, EncounterId::JawWorm, 1, 2, false, 2);
        assert_eq!(g.det.dome, DomeRolls::default());
    }
}
