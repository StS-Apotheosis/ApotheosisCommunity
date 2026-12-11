//! The state block: a fixed-layout copy of the canonical state's main fields (canonical_state.md)
//! that a C/C++ consumer reads in place, with no JSON written or parsed.
//!
//! Every field is a 4- or 8-byte integer, so no struct has padding and the layout is the same on
//! every platform the engine builds for. A list is a count beside a fixed-capacity array; only its
//! first `n` entries are meaningful (the rest are zero). A list longer than its capacity is never
//! cut: the fill fails with `StsStatus::Capacity`, naming the field. Strings (card, relic, potion,
//! power and monster ids, screen and room names, ...) are name ids: `sts_name` gives the text,
//! 0 is "none" (a JSON `null`). Card references are ordinals into `cards` (canonical_state.md
//! §5): they name cards within this block only, and a later step may number the same card
//! differently, so a consumer keeps a card's identity (id, upgrades), never its ordinal.

/// Card objects of one state (`cards`). Java's `CardGroup`s have no capacity, so a loop that
/// makes and exhausts a card every few inputs grows a pile until the env's run decision cap
/// (`sts_env::sts::RUN_DECISION_CAP`, 3000 inputs) ends the run: Greedy5M-001 p16 game
/// 15708406830410485833 (Corruption, Dead Branch) ends at that cap holding 771 cards, 725 of them
/// exhausted. 4096 holds a card made at every input of a run plus a full deck.
pub const STS_MAX_CARDS: usize = 4096;
/// Ordinals of one pile or card list (`master_deck`, `hand`, ..., `ui.grid.target`): a pile
/// can hold every card of the state. A fill writes and compares a pile's first `n` entries only,
/// so the capacity costs memory, not time.
pub const STS_MAX_PILE: usize = STS_MAX_CARDS;
pub const STS_MAX_RELICS: usize = 64;
pub const STS_MAX_POTIONS: usize = 8;
/// Powers of the player, or of one monster.
pub const STS_MAX_POWERS: usize = 48;
/// Monsters of one room, the dead and escaped ones included (a summoner's fight keeps them).
/// Java never removes a monster from the room's `MonsterGroup`, so a respawner's list grows
/// without bound over a long fight: Reptomancer adds up to two daggers per SPAWN_DAGGER (never
/// three in a row), Gremlin Leader two gremlins per Rally and The Collector two Torch Heads per
/// Revive (neither twice in a row). Under a 30-turn combat cap the longest is Reptomancer's,
/// 3 + 2 * 20 = 43; recorded Greedy5M-001 runs reached 27 (67,566 games measured).
pub const STS_MAX_MONSTERS: usize = 64;
/// Legal inputs of one decision: a grid select offers a whole pile (Exhume over the exhaust
/// pile), any other decision fewer than 256 (a turn: 10 cards and 5 potions, each on 5 targets).
pub const STS_MAX_LEGAL: usize = STS_MAX_PILE + 256;
/// Items of a short screen list (reward items, a card reward's group, shop slots, campfire
/// buttons, event dialog options).
pub const STS_MAX_ITEMS: usize = 16;
/// The canonical state's `rng` entries: the 13 `AbstractDungeon` streams and `neowRng`.
pub const STS_RNG_STREAMS: usize = 14;
/// "STSB", little-endian.
pub const STS_BLOCK_MAGIC: u32 = 0x4253_5453;
/// Bumped whenever the block's layout changes; `sts_layout_hash` changes with it.
pub const STS_ABI_VERSION: u32 = 3;

/// The block's first bytes: a consumer checks `magic`, `abi_version`, `block_size` and
/// `layout_hash` against what it was built for and refuses a mismatch.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StsHeader {
    pub magic: u32,
    pub abi_version: u32,
    pub block_size: u32,
    pub reserved: u32,
    pub layout_hash: u64,
    /// Inputs applied in the episode so far.
    pub step: u64,
    /// The decision kind's protocol name (`COMBAT_TURN`, `MAP`, ..., `TERMINAL`).
    pub kind: u32,
    /// The terminal outcome's protocol name (`DEATH`, `ACT_END`, `VICTORY`), 0 before the end.
    pub outcome: u32,
}

/// `run`: where the run is.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StsRun {
    pub act: i32,
    pub ascension: i32,
    pub floor: i32,
    /// `curr_map_node` (x, y); both -1 when the state has none.
    pub map_x: i32,
    pub map_y: i32,
    pub reserved: i32,
}

/// One `rng` stream: its Java field name and generator state.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StsRng {
    pub name: u32,
    /// 1 when the stream exists in this state (`neowRng` is null until Neow's blessing builds it).
    pub present: u32,
    pub s0: i64,
    pub s1: i64,
    pub counter: i64,
}

/// A power record (canonical_state.md §9.2) without its class's private fields `f`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StsPower {
    pub id: u32,
    /// The power's type (`BUFF`, `DEBUFF`).
    pub kind: u32,
    pub amount: i32,
    pub priority: i32,
    pub can_go_negative: u32,
    pub is_post_action_power: u32,
    pub is_turn_based: u32,
    pub reserved: u32,
}

/// A relic record (canonical_state.md §9.3) without its private fields `f`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StsRelic {
    pub id: u32,
    pub counter: i32,
    pub grayscale: u32,
    pub used_up: u32,
}

/// A card record (canonical_state.md §5.3): its identity and the values play reads.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StsCard {
    pub id: u32,
    /// The card's uuid class (§5.2): equal for cards that share a Java UUID.
    pub uuid: i32,
    pub upgraded: u32,
    pub times_upgraded: i32,
    pub misc: i32,
    pub cost: i32,
    pub cost_for_turn: i32,
    pub base_damage: i32,
    pub damage: i32,
    pub base_block: i32,
    pub block: i32,
    pub base_magic: i32,
    pub magic: i32,
    pub exhaust: u32,
    pub is_ethereal: u32,
    pub retain: u32,
}

/// A list of card ordinals (-1 for a `null` entry).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StsPile {
    pub n: u32,
    pub reserved: u32,
    pub ord: [i32; STS_MAX_PILE],
}

/// A monster record (canonical_state.md §9.1): the fields of the fight, its powers.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StsMonster {
    pub id: u32,
    pub hp: i32,
    pub max_hp: i32,
    pub block: i32,
    /// Java's `nextMove` byte.
    pub next_move: i32,
    /// The intent's name; 0 while the monster is dying or dead (the state masks it).
    pub intent: u32,
    pub intent_dmg: i32,
    pub intent_multi_amt: i32,
    pub is_dying: u32,
    pub is_dead: u32,
    pub half_dead: u32,
    pub is_escaping: u32,
    pub escaped: u32,
    pub n_powers: u32,
    pub powers: [StsPower; STS_MAX_POWERS],
}

/// `player`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StsPlayer {
    pub hp: i32,
    pub max_hp: i32,
    pub block: i32,
    pub gold: i32,
    pub energy: i32,
    pub potion_slots: i32,
    pub is_dead: u32,
    pub flip_horizontal: u32,
    pub n_powers: u32,
    pub n_relics: u32,
    pub n_potions: u32,
    pub reserved: u32,
    pub powers: [StsPower; STS_MAX_POWERS],
    pub relics: [StsRelic; STS_MAX_RELICS],
    /// Potion ids by slot; 0 for an empty slot.
    pub potions: [u32; STS_MAX_POTIONS],
    pub master_deck: StsPile,
    pub hand: StsPile,
    pub draw: StsPile,
    pub discard: StsPile,
    pub exhaust: StsPile,
    pub limbo: StsPile,
}

// The piles end the player record, so a clear or compare takes its head as one byte range.
const _: () = assert!(
    std::mem::offset_of!(StsPlayer, master_deck) + 6 * std::mem::size_of::<StsPile>()
        == std::mem::size_of::<StsPlayer>()
);

impl StsPlayer {
    /// The piles, in field order; they end the struct, from `master_deck` on.
    pub(crate) fn piles(&self) -> [&StsPile; 6] {
        [
            &self.master_deck,
            &self.hand,
            &self.draw,
            &self.discard,
            &self.exhaust,
            &self.limbo,
        ]
    }

    pub(crate) fn piles_mut(&mut self) -> [&mut StsPile; 6] {
        [
            &mut self.master_deck,
            &mut self.hand,
            &mut self.draw,
            &mut self.discard,
            &mut self.exhaust,
            &mut self.limbo,
        ]
    }
}

/// One reward item of `ui.combat_reward.rewards`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StsReward {
    /// `GOLD`, `STOLEN_GOLD`, `RELIC`, `POTION`, `CARD`, `EMERALD_KEY`, `SAPPHIRE_KEY`, ...
    pub kind: u32,
    pub relic: u32,
    pub potion: u32,
    pub gold: i32,
    pub bonus_gold: i32,
    pub is_done: u32,
}

/// One relic or potion slot of the shop screen.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StsShopItem {
    pub id: u32,
    pub price: i32,
    pub is_purchased: u32,
    pub reserved: u32,
}

/// One campfire button.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StsButton {
    /// The option's Java class (`RestOption`, `SmithOption`, ...).
    pub class: u32,
    pub usable: u32,
}

/// `ui`: the screen and the records of the screen that is up.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StsUi {
    /// `ui.screen`'s name (`NONE`, `SHOP`, `COMBAT_REWARD`, `GRID`, ...).
    pub screen: u32,
    pub is_screen_up: u32,
    /// `ui.card_reward`, present on the card reward screen.
    pub card_reward_present: u32,
    pub card_reward_discovery: u32,
    pub card_reward_r_item: u32,
    pub n_card_reward_group: u32,
    pub card_reward_group: [i32; STS_MAX_ITEMS],
    /// `ui.grid`, present on the grid select screen. `grid_target_pile` names the pile the grid
    /// shows (`hand`, `draw`, `discard`, `exhaust`, `limbo`), else it is 0 and `grid_target` lists
    /// the cards (-1 for a master-deck card no longer in the deck).
    pub grid_present: u32,
    pub grid_target_pile: u32,
    pub grid_num_cards: i32,
    pub grid_n_selected: u32,
    pub grid_target: StsPile,
    /// `ui.combat_reward`, present on the combat reward screen.
    pub combat_reward_present: u32,
    pub combat_reward_smoke: u32,
    pub combat_reward_label_override: u32,
    pub n_rewards: u32,
    pub rewards: [StsReward; STS_MAX_ITEMS],
    /// `ui.shop`, present on the shop screen.
    pub shop_present: u32,
    pub shop_purge_available: u32,
    pub shop_purge_cost: i32,
    pub n_shop_colored: u32,
    pub n_shop_colorless: u32,
    pub n_shop_relics: u32,
    pub n_shop_potions: u32,
    pub reserved: u32,
    pub shop_colored: [i32; STS_MAX_ITEMS],
    pub shop_colored_price: [i32; STS_MAX_ITEMS],
    pub shop_colorless: [i32; STS_MAX_ITEMS],
    pub shop_colorless_price: [i32; STS_MAX_ITEMS],
    pub shop_relics: [StsShopItem; STS_MAX_ITEMS],
    pub shop_potions: [StsShopItem; STS_MAX_ITEMS],
}

impl StsUi {
    /// `grid_target`'s byte range in the struct.
    pub(crate) fn grid_target_bytes() -> (usize, usize) {
        let g = std::mem::offset_of!(StsUi, grid_target);
        (g, g + std::mem::size_of::<StsPile>())
    }
}

/// `room`: the room's class and the records of the room kinds that have one.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StsRoom {
    /// The room's Java class (`MonsterRoom`, `ShopRoom`, `EventRoom`, ...).
    pub class: u32,
    pub phase: u32,
    pub reward_time: u32,
    pub smoked: u32,
    /// `room.campfire`, present in a rest room once its buttons exist.
    pub campfire_present: u32,
    pub n_buttons: u32,
    pub buttons: [StsButton; STS_MAX_ITEMS],
    /// `room.event`, present in an event room once its event exists. The class's private fields
    /// (`room.event.f`) are not in the block: `sts_episode_state_json` with the path
    /// `room.event.f` writes them.
    pub event_present: u32,
    pub event_class: u32,
    pub event_screen_num: i32,
    pub n_dialog_options: u32,
    /// `isDisabled` per dialog button; no buttons while the dialog is not shown.
    pub dialog_disabled: [u32; STS_MAX_ITEMS],
}

/// One legal input, parsed: `verb` and up to two arguments (-1: none).
/// `PLAY a tb` (`b` -1 for `tn`), `POTION a tb`, `DISCARD_POTION a`, `PICK_HAND a`,
/// `PICK_GRID a`, `PICK_CHOICE a`, `OPT a`, and `END`, `CONFIRM`, `SKIP`, `AUTO_WIN`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StsLegal {
    pub verb: u32,
    pub a: i32,
    pub b: i32,
}

/// The block `sts_episode_fill` and `sts_episode_act` write.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StsStateBlock {
    pub header: StsHeader,
    pub run: StsRun,
    pub rng: [StsRng; STS_RNG_STREAMS],
    pub player: StsPlayer,
    pub n_monsters: u32,
    pub n_cards: u32,
    pub n_legal: u32,
    pub reserved: u32,
    pub monsters: [StsMonster; STS_MAX_MONSTERS],
    pub cards: [StsCard; STS_MAX_CARDS],
    pub ui: StsUi,
    pub room: StsRoom,
    pub legal: [StsLegal; STS_MAX_LEGAL],
}

/// A legal input's verb (`StsLegal::verb`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StsVerb {
    Play = 1,
    End = 2,
    PickHand = 3,
    PickGrid = 4,
    PickChoice = 5,
    Confirm = 6,
    Skip = 7,
    Potion = 8,
    DiscardPotion = 9,
    Opt = 10,
    AutoWin = 11,
}
