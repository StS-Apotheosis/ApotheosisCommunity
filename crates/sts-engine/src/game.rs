//! Java: com/megacrit/cardcrawl/dungeons/AbstractDungeon.java — its statics become the fields of
//! one [`Game`] value per env (DESIGN §2.1): no `Rc`/`RefCell`, globals or thread-locals, and
//! behaviour as free functions over `&mut Game`.

use crate::actions::game_action_manager::ActionManager;
use crate::cards::CardRef;
use crate::cards::{CardArena, IdGen};
use crate::characters::abstract_player::Player;
use crate::content::ContentMask;
#[cfg(feature = "coverage")]
use crate::coverage::Coverage;
use crate::damage_arrays::DamageArrays;
use crate::generated::ids::{EncounterId, EventId, PotionId, RelicId};
use crate::generated::lists::Weighted;
use crate::map::DungeonMap;
use crate::monsters::MonsterGroup;
use crate::powers::PowerArena;
use crate::relics::RelicStatics;
use crate::rng::RngBundle;
use crate::rooms::{Room, RoomClass};
use crate::trace::Trace;
use crate::ui::Ui;
use crate::vfx::{Effect, EffectLists};

/// How an episode ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// `player.isDead`.
    Death,
    /// `stop = combat_end` and the battle is over with the player alive (protocol.md §6.3).
    CombatWon,
    /// `stop = act_end` and the act is over with the player alive: the point where the act
    /// transition would start, after the boss relic screen closes and Proceed is pressed in the
    /// `TreasureRoomBoss` (`ProceedButton.goToNextDungeon`, J:ui/buttons/ProceedButton.java:
    /// 250-275: `isDungeonBeaten = true`), before the next dungeon is built (protocol.md §6.3;
    /// M3 plan, notes/archive/m3.review.md item 3). The env scores it as the win.
    ActEnd,
    /// The run's end (M5): the first decision boundary inside the `VictoryRoom` that the Act-3
    /// boss room's Proceed leads to (`goToVictoryRoomOrTheDoor`, J:ui/buttons/ProceedButton.java:
    /// 101-110, 218-227; at A20 after the second boss, :229-239), `rooms::victory_room`, unless
    /// the run has the final act and the three keys: then the first boundary inside the
    /// `TrueVictoryRoom` after the Heart (`goToTrueVictoryRoom`, :208-216),
    /// `rooms::true_victory_room` (the Heart killed: `g.room.class == TrueVictoryRoom`). Any
    /// `stop` but `combat_end` reaches it from an Act-3 room; only `Stop::Never` from an earlier
    /// act (protocol.md §6.3).
    Victory,
}

impl Outcome {
    pub const fn protocol_name(self) -> &'static str {
        match self {
            Outcome::Death => "DEATH",
            Outcome::CombatWon => "COMBAT_WON",
            Outcome::ActEnd => "ACT_END",
            Outcome::Victory => "VICTORY",
        }
    }

    /// The outcome of a protocol name (`"DEATH"`, `"COMBAT_WON"`, `"ACT_END"`, `"VICTORY"`).
    pub fn from_protocol_name(s: &str) -> Option<Outcome> {
        match s {
            "DEATH" => Some(Outcome::Death),
            "COMBAT_WON" => Some(Outcome::CombatWon),
            "ACT_END" => Some(Outcome::ActEnd),
            "VICTORY" => Some(Outcome::Victory),
            _ => None,
        }
    }
}

/// Where an episode stops (protocol.md §4.3-§4.5 `stop`; DESIGN §7.8 `StopAt`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Stop {
    /// `"combat_end"`: the episode ends `COMBAT_WON` where R-BATTLE-END would run the end-battle
    /// block (protocol.md §6.3). The default of a CombatSpec.
    #[default]
    CombatEnd,
    /// `"act_end"`: the episode plays on through rewards, map, rooms and screens and ends
    /// `ACT_END` where the act transition would start ([`Outcome::ActEnd`]), or `DEATH`.
    ActEnd,
    /// `"none"`: play on through the act transitions (`dungeons::next_dungeon`, M5) to the
    /// run's end ([`Outcome::Victory`]) or `DEATH`.
    Never,
}

impl Stop {
    pub const fn protocol_name(self) -> &'static str {
        match self {
            Stop::CombatEnd => "combat_end",
            Stop::ActEnd => "act_end",
            Stop::Never => "none",
        }
    }

    pub fn from_protocol_name(s: &str) -> Option<Stop> {
        match s {
            "combat_end" => Some(Stop::CombatEnd),
            "act_end" => Some(Stop::ActEnd),
            "none" => Some(Stop::Never),
            _ => None,
        }
    }
}

/// An engine-side failure that ends the episode (never a game outcome).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineError {
    /// A code path reached content or a branch that is not ported yet.
    Unimplemented(&'static str),
    /// The combat inner loop exceeded its call cap in one pass.
    InnerLoopCap,
    /// `run_until_decision` exceeded its pass cap.
    PassCap,
}

/// Engine configuration. There is no clock and no FAST_MODE setting (DESIGN §4.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineConfig {
    /// Where the episode stops ([`Stop`]): `CombatEnd` ends it where R-BATTLE-END would run the
    /// end-battle block, `ActEnd` where the act transition would start, `Never` plays through
    /// the transitions ([`Stop::Never`]).
    pub stop: Stop,
    /// Test knob: one `am.update()` per pass instead of the inner loop (the §4.4 property test).
    pub one_am_update_per_pass: bool,
    /// Pass cap per `run_until_decision` call (progress guard).
    pub pass_cap: u64,
    /// A `survival` episode (protocol.md §4.4, §4.5; notes/design.md "M5 verification route"):
    /// test-only, never a training setting. The player starts with [`SURVIVAL_HP`] max HP and HP
    /// (`Episode::run_start`, SetupOp step 4), and the test-only input `auto_win` is legal at
    /// every COMBAT_TURN decision (`input::Input::AutoWin`). The env never sets it.
    pub survival: bool,
}

/// The max HP and HP of a `survival` episode's player (protocol.md §4.4): about 9999, so random
/// play survives Acts 2-3; an explicit exception to the generated loadouts' 300 (notes/design.md
/// "Generated loadouts stay near real runs"), which only `survival` waives.
pub const SURVIVAL_HP: i32 = 9999;

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            stop: Stop::CombatEnd,
            one_am_update_per_pass: false,
            pass_cap: 100_000,
            survival: false,
        }
    }
}

/// Release-point bookkeeping computed at each pass boundary (DESIGN §4.8).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Release {
    /// Whether this pass's boundary is a release point.
    pub point: bool,
    /// Whether a player escape was pending at the boundary.
    pub player_escape_pending: bool,
    /// Monsters with a pending death or escape at the boundary (debug builds; 0 otherwise): the
    /// finalisation asserts that none started in between (DESIGN §4.8).
    pub pending_monsters: u32,
    /// Set while release-point finalisation runs: `end_battle` asserts it (DESIGN §4.8).
    pub finalising: bool,
}

/// Not Java: the golden test's cut of a fight's post-kill tail (`Game::tail_cut`;
/// docs/DEVIATIONS.md §1 class 2, notes/communication-mod-notes.md "A fight end's tail cut").
/// Once every monster is dying or escaping, the real game's death and escape timers run against
/// the action queue: when one expires while the queue is still busy, `endBattle`'s
/// `actionManager.clear()` drops what is left
/// (J:monsters/AbstractMonster.java:1031-1035, J:rooms/AbstractRoom.java:489), e.g. Reaper's
/// `HealAction` behind two Thorns hits and Charon's Ashes (bridge_1794871073). The engine keeps no
/// timer (R-DEATH: the deaths wait for an idle queue), so the bridge (python/sts_bridge) replays
/// the input that ended the fight with the cut the game made: armed with `left = Some(n)`, the
/// next fight end gives the tail `n` more calls of the action manager's `update()` and then
/// finalises the pending deaths and escapes whatever is still queued
/// ([`crate::settle::tail_cut_due`]).
///
/// **Bridge-only.** `left` is `None` everywhere else (the env's training, the oracle, lockstep,
/// the determinism set): then nothing reads the struct and R-DEATH is unchanged. Never dumped,
/// observed or compared.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TailCut {
    /// Armed: the calls of the action manager's `update()` the next fight end's tail still gets,
    /// counted from the call that left every monster dying or escaping (0: none after it).
    /// `end_battle` disarms it (one fight end per arming).
    pub left: Option<u32>,
    /// Whether the last armed fight end was cut with the action manager still busy (even when
    /// only its return to idle was left, so a late cut can leave the unarmed fight's state);
    /// false when its tail drained first (the fight ended as it does unarmed) and from every
    /// arming until the fight end it waits for.
    pub cut: bool,
}

impl TailCut {
    /// Arms (`Some(n)`: the next fight end's tail gets `n` more calls) or disarms (`None`) the
    /// cut; either way the last fight end's `cut` is forgotten.
    pub fn arm(&mut self, updates: Option<u32>) {
        self.left = updates;
        self.cut = false;
    }
}

/// Running totals of game events for the RL env's per-step `events` deltas (DESIGN §7.7): they
/// never reset within an episode, where Java's own counters (`damageReceivedThisCombat`,
/// `cardsPlayedThisCombat`) are cleared by `am.clear()` in the middle of the step that ends a
/// combat. **Not Java state:** game logic never reads them, and they are never dumped or
/// compared.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    /// Block the player gained (`addBlock`, after the 999 cap: what was actually added).
    pub player_block_gained: i64,
    /// What `damage(info)` adds to `damageReceivedThisCombat`: damage taken through block.
    pub player_damage_received: i64,
    /// Cards added to `cardsPlayedThisCombat`.
    pub cards_played: i64,
    /// Potions used: every `potion.use(target)` call (the pop-up's use and throw, and Fairy in a
    /// Bottle's at death; `potions::use_`).
    pub potions_used: i64,
    /// Gold the player gained while the room was in COMBAT (`gainGold`'s `gold += amount`, so
    /// nothing under Ectoplasm; `abstract_player::gain_gold`): Hand of Greed's on a fatal hit,
    /// Ceramic Fish's 9 when a fight adds a card to the master deck (Writhing Mass's Implant).
    /// The reward screen's GOLD and STOLEN_GOLD claims come after the room left COMBAT, so they
    /// never count (the env's `events.combat_gold_gained`, schema 1.24).
    pub gold_gained_combat: i64,
    // ---- The preview's counters (`sts_env::preview`, the S tokens: what happened in a step
    // whose specifics are hidden or random, as counts; docs/research/2026-10-31-s-build-brief.md
    // B.1). Not Java either; the env reads them as the difference between two slots' tallies.
    /// Cards drawn (`AbstractPlayer.draw`) from a position the public tracker (`crate::know`) did
    /// not know, and from a public one (a card put on top; every draw under Frozen Eye, whose
    /// whole order is public and which the determinizer keeps).
    pub draws_hidden: i64,
    pub draws_known: i64,
    /// Random cards of one type moved from the draw pile into the hand (or the discard pile when
    /// the hand is full) by a card's own search: attacks (Violence, Secret Weapon), skills
    /// (Secret Technique), powers; the position was hidden, the type is the card's.
    pub deck_to_hand: [i64; 3],
    /// The discard pile shuffled into the draw pile (`EmptyDeckShuffleAction`), and the draw
    /// pile reshuffled whole (`ShuffleAction` on it: Deep Breath).
    pub shuffles_refill: i64,
    pub shuffles_full: i64,
    /// Random card identities drawn from a pool (`returnTrulyRandomCard*`, `getCurse`): the count,
    /// and a ring of the last [`RANDOM_CARD_RING`] ids (`CardId` index) with their pool's class
    /// ([`RandomPool`] as `u8`), slot `random_cards % RANDOM_CARD_RING` the next written.
    pub random_cards: i64,
    pub random_card_ids: [u16; RANDOM_CARD_RING],
    pub random_card_class: [u8; RANDOM_CARD_RING],
    /// Hand cards discarded or exhausted at random (`DiscardAction`, `ExhaustAction` with
    /// `isRandom`).
    pub random_discards: i64,
    pub random_exhausts: i64,
    /// Hits aimed at a random monster (`DamageRandomEnemyAction`,
    /// `AttackDamageRandomEnemyAction`): the count, and the last hit's damage (a reader that
    /// differences two tallies gets the last hit of the step that lies between them).
    pub random_hits: i64,
    pub random_hit_dmg: i32,
    /// Cards played from the top of the draw pile (`PlayTopCardAction`: Havoc, Mayhem, Distilled
    /// Chaos), and queued plays that fizzled on a dead target (`GameActionManager`).
    pub autoplays: i64,
    pub fizzles: i64,
    /// Card costs set at random (Madness, Mummified Hand, Snecko Oil, Confusion): the count, a
    /// histogram of the costs set (0, 1, 2, 3, 4 or more: a reader that differences two tallies
    /// gets the step's lowest and highest), and the scope of the last (0 this turn, 1 the combat).
    pub random_costs: i64,
    pub random_cost_hist: [i64; RANDOM_COST_BUCKETS],
    pub random_cost_scope: i32,
    /// Deaths prevented: Fairy in a Bottle's, Lizard Tail's.
    pub saved_fairy: i64,
    pub saved_lizard: i64,
    /// The player's hits taken that cost HP, by damage type ([`DamageKind`] order: normal, thorns,
    /// HP loss).
    pub player_hits: [i64; 3],
}

/// Slots of [`Tally::random_card_ids`].
pub const RANDOM_CARD_RING: usize = 8;
/// Buckets of [`Tally::random_cost_hist`]: the costs 0-3 and 4 or more.
pub const RANDOM_COST_BUCKETS: usize = 5;

/// The pool a random card identity came from ([`Tally::random_card_class`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RandomPool {
    Any = 0,
    Attack = 1,
    Skill = 2,
    Power = 3,
    Colorless = 4,
    Curse = 5,
}

/// A hit's damage type for the hit counters ([`Tally::player_hits`],
/// `monsters::MonsterKnow::hits`): the index of `DamageType::Normal`, `Thorns`, `HpLoss`.
pub fn damage_kind(ty: crate::generated::enums::DamageType) -> usize {
    use crate::generated::enums::DamageType;
    match ty {
        DamageType::Normal => 0,
        DamageType::Thorns => 1,
        DamageType::HpLoss => 2,
    }
}

impl Tally {
    /// Records a random card identity drawn from `pool` (module docs of the fields).
    pub fn note_random_card(&mut self, id: crate::generated::ids::CardId, pool: RandomPool) {
        let slot = (self.random_cards as usize) % RANDOM_CARD_RING;
        self.random_card_ids[slot] = id.index() as u16;
        self.random_card_class[slot] = pool as u8;
        self.random_cards += 1;
    }

    /// Records a card cost set at random to `cost`, `scope` 0 for the turn, 1 for the combat.
    pub fn note_random_cost(&mut self, cost: i32, scope: i32) {
        let bucket = cost.clamp(0, RANDOM_COST_BUCKETS as i32 - 1) as usize;
        self.random_cost_hist[bucket] += 1;
        self.random_cost_scope = scope;
        self.random_costs += 1;
    }
}

/// Reusable buffers for Java's temporary lists on the decision path (a pile snapshot such as
/// `hand.group.clone()`, the effects taken out at a decision boundary), so that the engine does
/// not allocate per call (DESIGN §11). A user takes a buffer with `std::mem::take`, and puts it
/// back empty; they are empty between uses, never dumped and never compared.
#[derive(Debug, Default)]
pub struct Scratch {
    pub cards: Vec<CardRef>,
    pub effects: Vec<Effect>,
    /// `float[] tmp = new float[m.size()]` of the cards' multi-damage branch (`abstract_card`).
    pub floats: Vec<f32>,
    /// A normalised monster pool (`abstract_dungeon::monster_pool_into`) for the determinizer's
    /// list regeneration.
    pub weighted: Vec<Weighted>,
    /// The legal list `coverage::observe_decision` computes (feature `coverage`).
    #[cfg(feature = "coverage")]
    pub inputs: Vec<crate::input::Input>,
}

crate::clone_fields!(Scratch {
    cards,
    effects,
    floats,
    weighted,
    #[cfg(feature = "coverage")]
    inputs,
});

impl Scratch {
    pub fn new() -> Scratch {
        Scratch {
            // A pile's worth of cards (a spec deck holds at most 64, plus the combat's generated
            // ones): the actions' `tmp` groups over the draw pile (Secret Technique, Secret
            // Weapon, Violence) never grow it.
            cards: Vec::with_capacity(128),
            effects: Vec::with_capacity(crate::vfx::EFFECTS_RESERVE),
            floats: Vec::with_capacity(8),
            // The largest act list: Exordium's ten strong encounters (TheCity's and TheBeyond's
            // longest are their eight strong ones, `generated::lists::ACTS`), so no act's
            // regeneration grows it (the allocation gates).
            weighted: Vec::with_capacity(16),
            // A hand of 10 against 5 monsters has 51 legal inputs.
            #[cfg(feature = "coverage")]
            inputs: Vec::with_capacity(128),
        }
    }
}

/// Not Java: what the run-level determinizer conditions on for one of the two encounter lists
/// (`crate::determinize`; docs/research/2026-10-04-stage3-design.md §2.3 item 1 and §4 item
/// 2): the generation index of every entry still in the list, and the entries the player has
/// seen leave it. Game logic never reads it; it is never dumped or compared, and `fields_digest`
/// does not see it. Written where the game generates, forces, hands out and pops entries
/// (`abstract_dungeon::populate_monster_list`, `spec` step 5, `get*ForRoomCreation`,
/// `next_room_transition`), reset with the list at `dungeonTransitionSetup`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ListRecord {
    /// Entries the act's own loops appended (the act start's and any refill's).
    pub generated: u32,
    /// Generated entries handed to a room's creation (`getMonsterForRoomCreation`,
    /// `getEliteMonsterForRoomCreation`): the fights had, the current one included while its room
    /// lasts. A forced head (a scenario row's encounter) is not counted: it was not generated.
    pub taken: u32,
    /// Generated entries popped on a room's exit without having been handed out (the boss room
    /// pops a `monsterList` head it never fought, J:dungeons/AbstractDungeon.java:1806-1812): never
    /// seen, so hidden; they sit at the front of the hidden part (in Act 1 only the boss room's
    /// exit does this, after which nothing is handed out).
    pub unseen: u32,
    /// The last two generated entries handed out, oldest first: what the next entries'
    /// no-repeat rules read (`populateMonsterList`'s last-one and last-two rules, :1113-1143;
    /// `generateExclusions`' last entry, J:dungeons/Exordium.java:147-170). A forced head is
    /// never among them: the list behind it was generated before it was inserted, with no
    /// entry in view.
    pub recent: [Option<EncounterId>; 2],
    /// The entry last handed out is still the list's head (its room has not been left): the
    /// current fight, public; the hidden part starts after it.
    pub head_live: bool,
    /// A scenario row's encounter sits at the head (DESIGN §7.8 SetupOp step 5, inserted after
    /// the act's lists were generated) until its room is left: public, not generated.
    pub forced: Option<EncounterId>,
}

impl ListRecord {
    /// A generation loop appended one entry.
    pub fn note_generated(&mut self) {
        self.generated += 1;
    }

    /// SetupOp step 5 inserted a row's encounter at the head.
    pub fn note_forced(&mut self, head: EncounterId) {
        self.forced = Some(head);
    }

    /// The head was handed to a room's creation: the current fight.
    pub fn note_taken(&mut self, head: EncounterId) {
        if self.forced.is_none() {
            self.taken += 1;
            self.recent = [self.recent[1], Some(head)];
        }
        self.head_live = true;
    }

    /// The head was removed on the room's exit.
    pub fn note_popped(&mut self) {
        if self.forced.is_some() {
            self.forced = None;
            self.head_live = false;
        } else if self.head_live {
            self.head_live = false;
        } else {
            self.unseen += 1;
        }
    }

    /// Whether the list's head is public (the current fight, or a forced head not entered yet).
    pub fn head_public(&self) -> bool {
        self.head_live || self.forced.is_some()
    }

    /// Whether the list's head is a generated entry the rules read (`recent[1]`): public and
    /// not forced.
    pub fn generated_head_live(&self) -> bool {
        self.head_live && self.forced.is_none()
    }

    /// The list's length the record implies: the public head, then the generated entries
    /// neither handed out nor popped unseen.
    pub fn expected_len(&self) -> usize {
        self.head_public() as usize + (self.generated - self.taken - self.unseen) as usize
    }
}

/// The public facts about the act's `bossList` the determinizer conditions on (not Java;
/// [`DetRecords::boss`]): a boss start's encounter, which SetupOp step 5 moved to the head
/// (DESIGN §7.8; the act's constructor had generated the list before), and the bosses whose rooms
/// removed the head, in order (`MonsterRoomBoss.onPlayerEntry`, J:rooms/MonsterRoomBoss.java:
/// 17-30: the act's boss, then at A20 Act 3's second boss, J:ui/buttons/ProceedButton.java:
/// 229-239). Public: each was the boss on the map or the fight on screen. Reset with the lists at
/// `dungeonTransitionSetup`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BossRecord {
    /// A boss start's encounter, moved (Acts 2-3) or inserted (Act 1) at the head.
    pub forced: Option<EncounterId>,
    /// The bosses a boss room's entry removed from the head, in order (at most two per act).
    pub removed: [Option<EncounterId>; 2],
}

impl BossRecord {
    /// A boss room's entry removed `head` from the list.
    pub fn note_removed(&mut self, head: EncounterId) {
        match self.removed {
            [None, _] => self.removed[0] = Some(head),
            [Some(_), None] => self.removed[1] = Some(head),
            // An act enters at most two boss rooms (A20 Act 3); a third would need a longer
            // record.
            _ => debug_assert!(false, "a third boss room in one act"),
        }
    }
}

/// Not Java: the run-level determinizer's conditioning records (`crate::determinize`;
/// docs/research/2026-10-04-stage3-design.md §4 item 2), like [`Tally`] and [`crate::know`]:
/// game logic never reads them, they are never dumped or compared, and `clone_from` copies them
/// with the episode.
#[derive(Debug, PartialEq)]
pub struct DetRecords {
    /// `monsterList`'s record.
    pub monster: ListRecord,
    /// `eliteMonsterList`'s record.
    pub elite: ListRecord,
    /// `bossList`'s record.
    pub boss: BossRecord,
    /// The relic keys a pool draw popped and `canSpawn()` (or the redraw loops of
    /// `returnRandomScreenlessRelic` and `returnRandomNonCampfireRelic`) rejected, lost unseen
    /// (J:dungeons/AbstractDungeon.java:703-728, 735-822): still possible from the player's
    /// point of view, so the determinizer puts them back into the pool set. A key's pool is its
    /// tier. Cleared with the pools at `initializeRelicList`.
    pub rejected: Vec<RelicId>,
    /// Off while the determinizer's own regeneration draws: its rejects are recorded only when
    /// the record does not hold them yet (a key its draws popped and dropped stays possible in
    /// the determinized world, so a second determinization keeps it in the pool set as the
    /// first did; the determinizer makes room for them first, so a warm call does not allocate).
    pub recording: bool,
    /// The monsters' hidden rolls under Runic Dome, re-rolled by the determinizer
    /// ([`crate::determinize::DomeRolls`]); empty without the relic.
    pub dome: crate::determinize::DomeRolls,
}

crate::clone_fields!(DetRecords {
    monster,
    elite,
    boss,
    rejected,
    recording,
    dome,
});

impl Default for DetRecords {
    fn default() -> Self {
        DetRecords {
            monster: ListRecord::default(),
            elite: ListRecord::default(),
            boss: BossRecord::default(),
            rejected: Vec::new(),
            recording: true,
            dome: crate::determinize::DomeRolls::default(),
        }
    }
}

/// The five relic pools of `AbstractDungeon` (`commonRelicPool` … `bossRelicPool`,
/// J:dungeons/AbstractDungeon.java:49-53) as `initializeRelicList` leaves them: the generated
/// unshuffled orders shuffled on `relicRng`, minus `relicsToRemoveOnStart`. The head of a pool
/// is the next relic of its tier (`returnRandomRelicKey`, M3 track C).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct RelicPools {
    pub common: Vec<RelicId>,
    pub uncommon: Vec<RelicId>,
    pub rare: Vec<RelicId>,
    pub shop: Vec<RelicId>,
    pub boss: Vec<RelicId>,
}

crate::clone_fields!(RelicPools {
    common,
    uncommon,
    rare,
    shop,
    boss,
});

/// The act's statics of `initializeLevelSpecificChances` (J:dungeons/AbstractDungeon.java:68-79,
/// 373; Exordium.java:85-99) and the colorless/upgrade chances, in Java's declaration order.
/// `shrineChance` is a constant ([`SHRINE_CHANCE`]). Zero before an act is built.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LevelChances {
    pub shop_room: f32,
    pub rest_room: f32,
    pub treasure_room: f32,
    pub event_room: f32,
    pub elite_room: f32,
    pub small_chest: i32,
    pub medium_chest: i32,
    pub large_chest: i32,
    pub common_relic: i32,
    pub uncommon_relic: i32,
    pub rare_relic: i32,
    pub colorless_rare: f32,
    pub card_upgraded: f32,
}

/// `AbstractDungeon.shrineChance` (J:dungeons/AbstractDungeon.java:119): `protected static float
/// shrineChance = 0.25F`, which no act changes.
pub const SHRINE_CHANCE: f32 = 0.25;

/// `EventHelper`'s room-roll chances (J:helpers/EventHelper.java:79-82, statics): the class
/// initialisers, then `resetProbabilities()` at each act's start (`dungeonTransitionSetup`,
/// :2697; the first act's values are the initialisers), then updated by every `roll`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EventChances {
    pub elite: f32,
    pub monster: f32,
    pub shop: f32,
    pub treasure: f32,
}

impl Default for EventChances {
    /// The class initialisers (:79-82): `ELITE_CHANCE = 0.1F`, `MONSTER_CHANCE = 0.1F`,
    /// `SHOP_CHANCE = 0.03F`, `TREASURE_CHANCE = 0.02F`.
    fn default() -> Self {
        EventChances {
            elite: 0.1,
            monster: 0.1,
            shop: 0.03,
            treasure: 0.02,
        }
    }
}

impl EventChances {
    /// `EventHelper.resetProbabilities()` (:198-204).
    pub fn reset_probabilities(&mut self) {
        self.elite = 0.0;
        self.monster = 0.1;
        self.shop = 0.03;
        self.treasure = 0.02;
    }
}

/// `Settings.isFinalActAvailable` and the three keys of the final act (J:core/Settings.java:47-50:
/// `hasRubyKey`, `hasEmeraldKey`, `hasSapphireKey`), statics of the run: the start-over reset
/// clears all four (J:core/CardCrawlGame.java:453-456), the `CHAR_SELECT` branch sets the flag
/// (`Settings.setFinalActAvailability()`, :650: the pinned profile gives false, a run under the
/// engine's `final_act` setting true; `dungeons::new_run_opts`) and `ObtainKeyEffect`'s completion
/// sets a key (J:vfx/ObtainKeyEffect.java:48-60). Dumped as `run.final_act` only while the flag is
/// on (canonical_state.md §6), so a run with the final act off dumps what it always did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FinalAct {
    /// `Settings.isFinalActAvailable`.
    pub available: bool,
    /// `Settings.hasRubyKey`: the campfire's Recall (`CampfireRecallEffect`).
    pub ruby: bool,
    /// `Settings.hasEmeraldKey`: the burning elite's EMERALD_KEY reward.
    pub emerald: bool,
    /// `Settings.hasSapphireKey`: a chest's SAPPHIRE_KEY reward, taken instead of its relic.
    pub sapphire: bool,
}

impl FinalAct {
    /// `isFinalActAvailable && hasRubyKey && hasEmeraldKey && hasSapphireKey`: SpireHeart's test
    /// for the door to Act 4 (J:events/beyond/SpireHeart.java:158).
    pub const fn door_opens(self) -> bool {
        self.available && self.ruby && self.emerald && self.sapphire
    }
}

/// One game: the dungeon statics, the player, the current room and combat.
#[derive(Debug)]
pub struct Game {
    pub cfg: EngineConfig,
    /// `Settings.seed`.
    pub seed: i64,
    pub rng: RngBundle,
    pub ids: IdGen,
    /// Logical passes this episode: a progress guard and diagnostic, never compared.
    pub passes: u64,
    pub act_num: i32,
    pub floor_num: i32,
    /// `AbstractDungeon.ascensionLevel`: the spec's `ascension` (set at SetupOp step 1). Read by
    /// the monsters (HP, damage and move branches) and dumped as `run.ascension`.
    pub ascension_level: i32,
    /// `Settings.isFinalActAvailable` and the keys ([`FinalAct`]).
    pub final_act: FinalAct,
    pub player: Player,
    /// Every card object of the current combat.
    pub cards: CardArena,
    /// Every power object of the current combat.
    pub powers: PowerArena,
    /// The per-monster `int[]` damage arrays (`multiDamage` and the actions' `damage`), by
    /// handle ([`crate::damage_arrays`]).
    pub damage_arrays: DamageArrays,
    /// `room.monsters` (with the combat epoch, `MonsterGroup::combat_epoch`).
    pub mons: MonsterGroup,
    pub am: ActionManager,
    /// The relic classes' Java statics ([`RelicStatics`]; not dumped).
    pub relic_statics: RelicStatics,
    pub fx: EffectLists,
    pub room: Room,
    pub ui: Ui,
    /// `AbstractDungeon.monsterList` (the head is the next normal combat).
    pub monster_list: Vec<EncounterId>,
    /// `AbstractDungeon.eliteMonsterList` (the head is the next elite combat).
    pub elite_monster_list: Vec<EncounterId>,
    /// `AbstractDungeon.bossList` (a boss room's `onPlayerEntry` removes the head).
    pub boss_list: Vec<EncounterId>,
    /// `AbstractDungeon.bossKey` (the encounter `getBoss` builds).
    pub boss_key: Option<EncounterId>,
    /// `AbstractDungeon.map` (J:dungeons/AbstractDungeon.java:82): the act's map, empty until an
    /// act's constructor generates it (a combat scenario has none).
    pub map: DungeonMap,
    /// `currMapNode.x`, `currMapNode.y` (:81): `(0, -1)` at Neow; a combat scenario's node is
    /// the oracle's inert one (protocol.md §4.5 step 6).
    pub curr_map_node: (i32, i32),
    /// `nextRoom` (:233): the node clicked on the map, until `nextRoomTransition` enters it.
    pub next_room: Option<(i32, i32)>,
    /// `firstRoomChosen` (:86).
    pub first_room_chosen: bool,
    /// `pathX`, `pathY` (:92-93): the nodes taken, in order.
    pub path_x: Vec<i32>,
    pub path_y: Vec<i32>,
    /// The five relic pools ([`RelicPools`]).
    pub relic_pools: RelicPools,
    /// `colorlessCardPool.group`'s order once `returnColorlessCard` shuffled it in place
    /// ([`crate::dungeons::abstract_dungeon::ColorlessOrder`]; the built order until then).
    pub colorless_order: crate::dungeons::abstract_dungeon::ColorlessOrder,
    /// `relicsToRemoveOnStart` (:136): under a mask, the relics it turns off (DESIGN §7.8), then
    /// the starter relics (`initializeStarterRelics`); `initializeRelicList` drops them from the
    /// pools after the shuffles. Prismatic Shard is not in it (it stays in the shop pool, as in
    /// the game; its purchase is never legal, DESIGN §6 item 8).
    pub relics_to_remove_on_start: Vec<RelicId>,
    /// `eventList`, `shrineList`, `specialOneTimeEventList` (:59-61).
    pub event_list: Vec<EventId>,
    pub shrine_list: Vec<EventId>,
    pub special_one_time_event_list: Vec<EventId>,
    /// `PotionHelper.potions` (J:helpers/PotionHelper.java:57) as `initializePotions` leaves it:
    /// the generated pool, minus the potions a mask turns off (DESIGN §7.8). A combat scenario
    /// holds the full pool (the oracle's `scenario` filters only the card pools).
    pub potion_pool: Vec<PotionId>,
    /// The act's chances ([`LevelChances`]).
    pub chances: LevelChances,
    /// `AbstractDungeon.bossCount` (:137).
    pub boss_count: i32,
    /// `ShopScreen.purgeCost` (J:shop/ShopScreen.java:78): a static, 75 at run start, +25 per
    /// purge. Owner: track S.
    pub purge_cost: i32,
    /// `nextRoom.room`'s class: the room object Java built at map generation (or at the click
    /// for the boss nodes), which `nextRoomTransition` enters (the `?` roll replaces it,
    /// J:dungeons/AbstractDungeon.java:1884-1896). The engine builds the `Room` value from it at
    /// the transition: no room constructor in scope has logic beyond its field initialisers.
    pub next_room_class: Option<RoomClass>,
    /// `AbstractDungeon.isFadingOut` (:2437-2449; set by `fadeOut()`): the room-transition gate
    /// (R-GATE, DESIGN §4.8): the next pass's fading stage runs `nextRoomTransition()` (or ends
    /// the act when `isDungeonBeaten`).
    pub is_fading_out: bool,
    /// `AbstractDungeon.isDungeonBeaten` (:222): set by Proceed in the boss treasure room
    /// (J:ui/buttons/ProceedButton.java:296-312).
    pub is_dungeon_beaten: bool,
    /// `EventHelper`'s room-roll chances ([`EventChances`]).
    pub event_chances: EventChances,
    /// O9 (Masked content, DESIGN §7.8): the episode's content mask, `None` for exact content.
    /// The dungeon's card pools are the generated orders (`generated::pools`) minus the cards
    /// this mask turns off, in order (the filter Java runs on the pools where the dungeon is
    /// built; the oracle's `O9.filterCardPools`). Every reader of a pool applies it; in M2 the
    /// only one is `abstract_dungeon::return_truly_random_card_in_combat`.
    pub content_mask: Option<ContentMask>,
    pub last_combat_metric_key: Option<EncounterId>,
    /// Not Java (an unsupported path's detection, [`crate::settle::track_grid_pick`]): the room
    /// in which the grid select's current selection (`gridSelectScreen.selectedCards`,
    /// `ui.grid.selected` / `deck_selected`) was made, as `(act, map x, map y)`, kept from the
    /// first pass that ends with it non-empty until it is empty again.
    pub grid_pick_room: Option<(i32, i32, i32)>,
    pub release: Release,
    pub outcome: Option<Outcome>,
    pub error: Option<EngineError>,
    pub trace: Trace,
    pub scratch: Scratch,
    /// Not Java: event totals for the RL env ([`Tally`]).
    pub tally: Tally,
    /// Not Java: the public draw-pile knowledge for the RL env ([`crate::know`]).
    pub know: crate::know::Know,
    /// Not Java: the run-level determinizer's conditioning records ([`DetRecords`]).
    pub det: DetRecords,
    /// Not Java: the free-kill detector's hidden-read guard ([`crate::free_kill::Guard`]), off in
    /// every game but the detector's own clones. Game logic never reads it; never dumped or
    /// compared.
    pub fk: crate::free_kill::Guard,
    /// Not Java: R-COURIER's `logic_unseeded` draw count and the golden test's overrides
    /// ([`crate::draw::UnseededDraws`]; empty, so inert, everywhere but the bridge). Game logic
    /// reads it only in `draw::logic_unseeded_random`; never dumped or compared.
    pub unseeded: crate::draw::UnseededDraws,
    /// Not Java: the golden test's cut of a fight's post-kill tail ([`TailCut`]; unarmed, so
    /// inert, everywhere but the bridge). Game logic reads it only in `settle::tail_cut_due`, the
    /// combat inner loop's count and `end_battle`'s disarming; never dumped or compared.
    pub tail_cut: TailCut,
    /// Not Java: the marks of the world-dependence signature ([`crate::world`]): how many reads
    /// of the state the determinizer resamples this game has made. Game logic never reads them;
    /// never dumped, compared or observed.
    pub world: crate::world::WorldMarks,
    /// Not Java: lockstep coverage counters (feature `coverage`, `crate::coverage`). Game logic
    /// never reads them; they are never dumped or compared.
    #[cfg(feature = "coverage")]
    pub coverage: Coverage,
}

crate::clone_fields!(Game {
    cfg,
    seed,
    rng,
    ids,
    passes,
    act_num,
    floor_num,
    ascension_level,
    final_act,
    player,
    cards,
    powers,
    damage_arrays,
    mons,
    am,
    relic_statics,
    fx,
    room,
    ui,
    monster_list,
    elite_monster_list,
    boss_list,
    boss_key,
    map,
    curr_map_node,
    next_room,
    first_room_chosen,
    path_x,
    path_y,
    relic_pools,
    colorless_order,
    relics_to_remove_on_start,
    event_list,
    shrine_list,
    special_one_time_event_list,
    potion_pool,
    chances,
    boss_count,
    purge_cost,
    next_room_class,
    is_fading_out,
    is_dungeon_beaten,
    event_chances,
    content_mask,
    last_combat_metric_key,
    grid_pick_room,
    release,
    outcome,
    error,
    trace,
    scratch,
    tally,
    know,
    det,
    fk,
    unseeded,
    tail_cut,
    world,
    #[cfg(feature = "coverage")]
    coverage,
});

impl Game {
    /// A new run from the character select: the Embark handler, the `CHAR_SELECT` branch and
    /// `getDungeon("Exordium")` (DESIGN §6 item 1), literally ([`crate::dungeons::new_run`]).
    /// The game stands at Neow's room, `currMapNode (0, -1)`, before its first pass. `content`
    /// is the episode's O9 mask (`None`: exact content); a mask that closes Act 1 (DESIGN §7.8
    /// "When a list cannot be filled") leaves the game with `error` set instead of building the
    /// lists. A trial-name seed is the caller's to refuse (`helpers::seed_helper::trial_name`,
    /// as the oracle's `refused_seed`).
    pub fn new_run(seed: i64, ascension: i32, content: Option<&ContentMask>) -> Game {
        crate::dungeons::new_run(seed, ascension, content)
    }

    /// A game with every run-level stream at `new Random(seed)` and a fresh player; the
    /// CombatSpec's SetupOp script (crate::spec) fills in the rest.
    pub fn new(seed: i64) -> Game {
        Game {
            cfg: EngineConfig::default(),
            seed,
            rng: RngBundle::new(seed),
            ids: IdGen::default(),
            passes: 0,
            act_num: 1,
            floor_num: 0,
            ascension_level: 0,
            final_act: FinalAct::default(),
            player: Player::new(),
            cards: CardArena::default(),
            powers: PowerArena::default(),
            damage_arrays: DamageArrays::new(),
            mons: MonsterGroup::default(),
            am: ActionManager::default(),
            relic_statics: RelicStatics::default(),
            fx: EffectLists::default(),
            room: Room::none(),
            ui: Ui::default(),
            monster_list: Vec::new(),
            elite_monster_list: Vec::new(),
            boss_list: Vec::new(),
            boss_key: None,
            map: DungeonMap::empty(),
            curr_map_node: (0, -1),
            next_room: None,
            first_room_chosen: false,
            path_x: Vec::new(),
            path_y: Vec::new(),
            relic_pools: RelicPools::default(),
            colorless_order: crate::dungeons::abstract_dungeon::ColorlessOrder::default(),
            relics_to_remove_on_start: Vec::new(),
            event_list: Vec::new(),
            shrine_list: Vec::new(),
            special_one_time_event_list: Vec::new(),
            // The fresh player is an Ironclad (`Player::new`); a run's dungeon constructor
            // rebuilds the pool for its class (`potion_helper::initialize`).
            potion_pool: crate::generated::pools::POTION_POOL.to_vec(),
            chances: LevelChances::default(),
            boss_count: 0,
            purge_cost: 75,
            next_room_class: None,
            is_fading_out: false,
            is_dungeon_beaten: false,
            event_chances: EventChances::default(),
            content_mask: None,
            last_combat_metric_key: None,
            grid_pick_room: None,
            release: Release::default(),
            outcome: None,
            error: None,
            trace: Trace::new(),
            scratch: Scratch::new(),
            tally: Tally::default(),
            know: crate::know::Know::default(),
            det: DetRecords::default(),
            fk: crate::free_kill::Guard::default(),
            unseeded: crate::draw::UnseededDraws::default(),
            tail_cut: TailCut::default(),
            world: crate::world::WorldMarks::default(),
            #[cfg(feature = "coverage")]
            coverage: Coverage::new(),
        }
    }
}
