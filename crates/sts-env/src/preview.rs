//! The preview's diff: the S tokens of the entity/action network
//! (docs/research/2026-10-30-s-language/s-language.pdf §3-5; the contract
//! docs/research/2026-10-31-s-build-brief.md §A), computed from the search pool's first ply.
//!
//! **What S is.** For a combat decision and each legal action, the pool clones the root into
//! `K_S` determinized worlds, steps the action in each (through a selection screen with the
//! network's own pick, through the monsters' turn for END TURN) and lands at the next decision.
//! The diff reads each child's public row against the root's and writes what the action did as
//! tokens: an entity's attribute after (HP, block, a power, an intent, energy), a card's move,
//! a created card, a cost, a displayed value, and for what happened whose specifics are hidden
//! or random (a draw, a shuffle, a random card, a random hit) the engine's counts
//! ([`tally`]: the difference of the child's and the root's `game::Tally`). Across the `K_S`
//! children the **agreement rule** decides what is stated: an entry (keyed by kind, subject
//! and `aux`; a VALUE by its target too) present in every child with the same fields (an event
//! kind: the same count) is stated (`share` 100); one that differs between children, or exists
//! only in some, is `varies`
//! ([`flag::VARIES`]) with the minimum and maximum of its value (an event kind's count), the
//! share of children that hold it (a rounded percent), and the fields of the child with the
//! median value. An
//! action's tokens are then sorted by [`priority`] (the outcomes first, the displayed values
//! last) and cut at [`S_MAX`], the overflow flagged on the action's first token.
//!
//! **The row** (`preview [B, P_MAX, PCOLS] i16`; [`col`]): per sample up to [`P_MAX`] token rows,
//! compacted to the front, one action's rows contiguous in action order, padding rows `action`
//! −1. The columns, the kinds ([`S_KINDS`], [`kind`]), the subject types ([`subj`]), the flags
//! ([`flag`]) and the sub-enums of the slots are the contract's (§A with its amendments §A':
//! engine ids are 0-based vocab ids, the obs tables' id + 1 less one; every pile is the
//! schema's `loc` code; `share` a percent); [`spec_value`] exports them to Python
//! (`sts_env.PREVIEW`), which reads them and never copies them.
//!
//! **Where the diff reads.** The public tables of a row and nothing else: `scalars`, `cards`
//! with `cards_b`, `hand_dmg`, `monsters`, `powers`, `relics`, `potions`, `mask`; a child's
//! `events`, done flags and outcome; the child's and the root's [`tally`] columns; and the
//! selection facts the orchestrator saw on the way ([`sel`]: the screen's purpose, pile,
//! counts, whether it could be skipped, the assumed pick). No game state: a child is a
//! determinized copy whose hidden state was re-dealt from a public seed, so every number here
//! is a function of the public row and the seed (the hidden-state permutation test,
//! `tests/it/sts_preview.rs`).
//!
//! **Cards.** A card is tracked by its key (id, upgrades) and pile; the step's per-key count
//! changes per pile are paired into moves in a fixed order after the known parts are taken out:
//! the played card's own exit (its exhaust is `MOVED(self; EXHAUST)`, its discard is implicit),
//! a refill shuffle's discard-to-draw flows (`SHUFFLE`), the draws from a public position
//! (`MOVED(row; HAND)`), the upgrades (`UPGRADED`) and the hidden draws (every remaining
//! draw-pile-to-hand flow: never a `MOVED`, their count is `DRAW(n)`). What is left pairs deficit piles
//! with surplus piles (`MOVED(row; to)`, `to` the destination's `loc` code and, for the draw
//! pile, the spot in `sub`, `n` the cards; a card leaving the draw pile from a hidden position
//! is never named: it counts as a draw whose destination is unstated); a leftover deficit is
//! `MOVED(row; 0)` (gone) and a leftover surplus `ADDED(id; pile)`, of which the identities the
//! engine drew at random ([`tally::RANDOM_CARD_ID`], a ring of 8; identities older than the ring
//! fold unmatched units, never named) become one `RANDOM_ADDED(pile; class, n)` per class, `n`
//! the cards actually created. An END TURN child's hand is the next turn's: no hand pairing, the
//! discard implied, the next hand `DRAW(n)`. A child whose first screen was a card choice
//! (Discovery, the Attack/Skill/Power potions, Nilry's Codex) states its pick as `ADDED`: the
//! offer's identities are not folded. Under Frozen Eye every draw is from a public position
//! (`MOVED(row; HAND)`, as the observation shows the whole pile). Hand rows are
//! matched root to child by key in order (a two-pointer merge), so a hand card's `COST`, `VALUE`
//! and `PLAYABLE` after the action name the root's hand row. Monsters are matched by `spawn`
//! (the dense rank of the spawn handle, stable across a step); a monster absent from the root (a
//! spawn, a split's children) gets no token of its own in this stage.
//!
//! **Refused or absent, and why.** A root that is not a COMBAT_TURN decision gets no tokens
//! (S is designed for combat decisions; a macro S is not designed). A child that left combat
//! (the fight won, lost or escaped) contributes its outcome, HP, max HP, gold and potion tokens
//! and no card, power, block or intent token (its card table holds the master deck, its
//! monster table is empty). A child still at a selection screen (the orchestrator's ply cap)
//! contributes as a combat child without card tokens (its card table holds the screen's rows).
//! INTENT and INCOMING_NET are absent under Runic Dome (the intents are hidden). The
//! hits that produced an HP change come from the engine's hit counters, so a hit fully absorbed
//! by block is not a hit. A monster's POWER token reads the first instance of a power with
//! several (The Bomb); a flag power's amount is the table's (−1), not 1.
//!
//! **Allocation.** The differ keeps its scratch (the entries, the card units, the tokens) and
//! reuses it; its sorts are unstable sorts over total keys (no buffer). [`diff_batch`] allocates
//! two small vectors per call (per batch, not per child).

use crate::layout::{Action, MAX_HAND, MAX_MONSTERS, MAX_POTIONS};
use crate::schema::{
    CARD_B_COLS, CARD_COLS, DecisionKind, INTENT_HIDDEN, Loc, MONSTER_COLS, Outcome, POTION_COLS,
    POWER_COLS, RELIC_COLS, cb, cc, ev, mc, pc, po, rc, sc,
};
use serde_json::{Value, json};
use sts_engine::generated::ids::{CardId, RelicId};

/// Token rows per sample: 40 actions times [`S_MAX`].
pub const P_MAX: usize = 640;
/// Columns of a token row ([`col`]).
pub const PCOLS: usize = 14;
/// Tokens per action (the budget; the overflow flag says when it cut).
pub const S_MAX: usize = 16;

/// The kinds, in the enum's order (the contract's 33 names).
pub const S_KINDS: [&str; 33] = [
    "WIN",
    "LOSE",
    "ESCAPED",
    "SAVED",
    "MONSTER_GONE",
    "HP",
    "BLOCK",
    "POWER",
    "INTENT",
    "INCOMING_NET",
    "ENERGY",
    "MAX_HP",
    "GOLD",
    "POTION",
    "RELIC",
    "PLAYS_LEFT",
    "MOVED",
    "ADDED",
    "UPGRADED",
    "COST",
    "VALUE",
    "PLAYABLE",
    "DRAW",
    "SHUFFLE",
    "RANDOM_ADDED",
    "RANDOM_DISCARD",
    "RANDOM_EXHAUST",
    "RANDOM_HITS",
    "PLAYED",
    "RANDOM_COST",
    "SELECT",
    "TURN_ENDS",
    "END_TURN",
];

/// The kind codes (`S_KINDS`' indices).
pub mod kind {
    pub const WIN: i16 = 0;
    pub const LOSE: i16 = 1;
    pub const ESCAPED: i16 = 2;
    pub const SAVED: i16 = 3;
    pub const MONSTER_GONE: i16 = 4;
    pub const HP: i16 = 5;
    pub const BLOCK: i16 = 6;
    pub const POWER: i16 = 7;
    pub const INTENT: i16 = 8;
    pub const INCOMING_NET: i16 = 9;
    pub const ENERGY: i16 = 10;
    pub const MAX_HP: i16 = 11;
    pub const GOLD: i16 = 12;
    pub const POTION: i16 = 13;
    pub const RELIC: i16 = 14;
    pub const PLAYS_LEFT: i16 = 15;
    pub const MOVED: i16 = 16;
    pub const ADDED: i16 = 17;
    pub const UPGRADED: i16 = 18;
    pub const COST: i16 = 19;
    pub const VALUE: i16 = 20;
    pub const PLAYABLE: i16 = 21;
    pub const DRAW: i16 = 22;
    pub const SHUFFLE: i16 = 23;
    pub const RANDOM_ADDED: i16 = 24;
    pub const RANDOM_DISCARD: i16 = 25;
    pub const RANDOM_EXHAUST: i16 = 26;
    pub const RANDOM_HITS: i16 = 27;
    pub const PLAYED: i16 = 28;
    pub const RANDOM_COST: i16 = 29;
    pub const SELECT: i16 = 30;
    pub const TURN_ENDS: i16 = 31;
    pub const END_TURN: i16 = 32;
    pub const COUNT: usize = 33;
}

/// The row's columns.
pub mod col {
    pub const ACTION: usize = 0;
    pub const KIND: usize = 1;
    pub const SUBJ_TYPE: usize = 2;
    pub const SUBJ: usize = 3;
    pub const AUX: usize = 4;
    pub const NEW: usize = 5;
    pub const DELTA: usize = 6;
    pub const N: usize = 7;
    pub const SUB: usize = 8;
    pub const EXT: usize = 9;
    pub const MIN: usize = 10;
    pub const MAX: usize = 11;
    pub const SHARE: usize = 12;
    pub const FLAGS: usize = 13;
}
pub const COL_NAMES: [&str; PCOLS] = [
    "action",
    "kind",
    "subj_type",
    "subj",
    "aux",
    "new",
    "delta",
    "n",
    "sub",
    "ext",
    "min",
    "max",
    "share",
    "flags",
];

/// `subj_type` codes: what `subj` is.
pub mod subj {
    pub const NONE: i16 = 0;
    /// The featurizer's creature ids: the player 1, monster row `r` is `MONSTER_CREATURE_BASE + r`.
    pub const CREATURE: i16 = 1;
    /// A `cards` row index of the root.
    pub const CARD_ROW: i16 = 2;
    /// A card id (the engine's vocabulary: the `ids.lock` index, the obs tables' code less one).
    pub const CARD_ID: i16 = 3;
    /// A pile (`E_LOC`).
    pub const PILE: i16 = 4;
    /// A `relics` row index.
    pub const RELIC_ROW: i16 = 5;
    /// A potion slot.
    pub const POTION_SLOT: i16 = 6;
    /// A class of cards ([`SUBJ_CLASS`]).
    pub const CLASS: i16 = 7;
}
pub const SUBJ_TYPES: [&str; 8] = [
    "NONE",
    "CREATURE",
    "CARD_ROW",
    "CARD_ID",
    "PILE",
    "RELIC_ROW",
    "POTION_SLOT",
    "CLASS",
];
/// The player's creature id and the first monster row's (`featurizer.py`'s `PLAYER_CREATURE`,
/// `MONSTER_CREATURE_BASE`).
pub const PLAYER_CREATURE: i16 = 1;
pub const MONSTER_CREATURE_BASE: i16 = 2;

/// `flags` bits.
pub mod flag {
    /// The entry's value or presence differs between the children: `min`, `max` and `share`
    /// carry the range.
    pub const VARIES: i16 = 1;
    /// On an action's first token: tokens past the budget were dropped.
    pub const OVERFLOW: i16 = 2;
    /// The action is END TURN: the tokens are read at the next turn's first decision.
    pub const END_TURN: i16 = 4;
    /// The action ended the turn (Time Eater's Time Warp): the preview continued as END TURN's.
    pub const TURN_ENDS: i16 = 8;
    /// On a SELECT token: the screen could be skipped.
    pub const SKIPPABLE: i16 = 16;
}
pub const FLAG_NAMES: [&str; 5] = ["VARIES", "OVERFLOW", "END_TURN", "TURN_ENDS", "SKIPPABLE"];

// The sub-enums (the slots' codes), exported by name in `spec_value`.
/// HP's `sub`.
pub const HP_TYPE: [&str; 4] = ["NORMAL", "THORNS", "HP_LOSS", "HEAL"];
/// VALUE's `aux`.
pub const VALUE_FIELD: [&str; 3] = ["DMG", "BLOCK", "MAGIC"];
/// SELECT's `aux`.
pub const SELECT_PURPOSE: [&str; 9] = [
    "UPGRADE",
    "EXHAUST",
    "TO_DRAW_TOP",
    "TO_DRAW_BOTTOM",
    "TO_HAND",
    "DUPLICATE",
    "DISCOVER",
    "DISCARD_REDRAW",
    "OTHER",
];
/// The contract's purpose code of a schema `select_purpose` code (`E_SELECT_PURPOSE`'s order:
/// NONE, DISCARD, EXHAUST, UPGRADE, REMOVE, TRANSFORM, TO_HAND, TO_DRAW_TOP, RETAIN, DUPLICATE,
/// BOTTLE, CHOOSE, TO_DRAW_BOTTOM, PLAY, SCRY); a code past the enum is OTHER. CHOOSE (a card
/// choice's, a grid over new cards) is DISCOVER; DISCARD is DISCARD_REDRAW (the discards the
/// survey found are Gambling Chip's, Gambler's Brew's and Survivor's). Schema 2.0's PLAY
/// (Omniscience) and SCRY are OTHER, written out: the map has one entry per schema code, so a
/// reader that clips a code into the map (`python/sts_train/preview.py`) reads OTHER for them
/// and not the last entry's code.
pub const SELECT_PURPOSE_MAP: [i32; 15] = [8, 7, 1, 0, 8, 8, 4, 2, 8, 5, 8, 6, 3, 8, 8];
const _: () = assert!(SELECT_PURPOSE_MAP.len() == crate::schema::E_SELECT_PURPOSE.values.len());
pub fn select_purpose_code(schema_code: i32) -> i32 {
    SELECT_PURPOSE_MAP
        .get(schema_code.max(0) as usize)
        .copied()
        .unwrap_or(8)
}
/// PLAYED's `aux`.
pub const PLAYED_SOURCE: [&str; 2] = ["COPY", "UNKNOWN"];
/// MONSTER_GONE's `aux`.
pub const GONE_HOW: [&str; 4] = ["DIES", "HALF_DEAD", "ESCAPES", "MINION"];
/// MOVED's `aux` is the destination pile's `loc` code (`E_LOC`: HAND, DRAW, DISCARD, EXHAUST;
/// NONE for a card that is gone: a played power consumed), its `sub` the spot in the draw pile
/// ([`ADD_SPOT`]: top, bottom, random; NA for the other piles).
pub const MOVED_GONE: i16 = 0;
/// DRAW's and RANDOM_ADDED's `aux`: the class (the pool a random card came from, the type a
/// filtered draw took): the engine's `RandomPool` order.
pub const CARD_CLASS: [&str; 6] = ["ANY", "ATTACK", "SKILL", "POWER", "COLORLESS", "CURSE"];
/// SAVED's `aux`.
pub const SAVED_BY: [&str; 2] = ["LIZARD_TAIL", "FAIRY"];
/// SHUFFLE's `aux`.
pub const SHUFFLE_KIND: [&str; 2] = ["REFILL", "FULL"];
/// COST's and RANDOM_COST's `sub`.
pub const COST_SCOPE: [&str; 3] = ["TURN", "COMBAT", "NEXT_PLAY"];
/// ADDED's, RANDOM_ADDED's and MOVED's `sub`: where in the draw pile.
pub const ADD_SPOT: [&str; 4] = ["TOP", "BOTTOM", "RANDOM", "NA"];
pub mod add_spot {
    pub const TOP: i16 = 0;
    pub const BOTTOM: i16 = 1;
    pub const RANDOM: i16 = 2;
    pub const NA: i16 = 3;
}
/// `subj` under `subj_type` CLASS.
pub const SUBJ_CLASS: [&str; 4] = [
    "EVERY_SKILL",
    "EVERY_ATTACK",
    "EVERY_HAND_CARD",
    "EVERY_CARD",
];

/// The priority groups of the budget (the contract's order), by kind: the END TURN marker,
/// the outcomes, HP and BLOCK, POWER, INTENT and INCOMING_NET, ENERGY, the event kinds, SELECT
/// and TURN_ENDS, MOVED, ADDED, UPGRADED, then RELIC, POTION, PLAYS_LEFT, MAX_HP and GOLD, then
/// COST, then VALUE and PLAYABLE.
pub fn priority(k: i16) -> u8 {
    use kind::*;
    match k {
        END_TURN => 0,
        WIN | LOSE | ESCAPED | SAVED | MONSTER_GONE => 1,
        HP | BLOCK => 2,
        POWER => 3,
        INTENT | INCOMING_NET => 4,
        ENERGY => 5,
        DRAW | SHUFFLE | RANDOM_ADDED | RANDOM_DISCARD | RANDOM_EXHAUST | RANDOM_HITS | PLAYED
        | RANDOM_COST => 6,
        SELECT | TURN_ENDS => 7,
        MOVED => 8,
        ADDED => 9,
        UPGRADED => 10,
        RELIC | POTION | PLAYS_LEFT | MAX_HP | GOLD => 11,
        COST => 12,
        _ => 13,
    }
}

/// The share of `present` children out of `k` as a rounded percent (half up).
pub fn share_percent(present: usize, k: usize) -> i16 {
    ((present * 200 + k) / (2 * k)) as i16
}

/// An event kind: `varies` ranges over `n`, not `new`.
pub fn is_event(k: i16) -> bool {
    (kind::DRAW..=kind::RANDOM_COST).contains(&k)
}

/// The per-slot counters the pool exports (`VecEnvCore::pool_tally`: `[K, TALLY_COLS] i32`,
/// cumulative over the slot's episode, so a step's counts are the difference between the
/// child's and the root's). `game::Tally` and `MonsterKnow::hits` are behind them.
pub mod tally {
    pub const DRAWS_HIDDEN: usize = 0;
    pub const DRAWS_KNOWN: usize = 1;
    /// Hidden-position cards of a type moved to the hand by a card's search: attacks, skills,
    /// powers.
    pub const DECK_TO_HAND: usize = 2;
    pub const SHUFFLES_REFILL: usize = 5;
    pub const SHUFFLES_FULL: usize = 6;
    pub const RANDOM_CARDS: usize = 7;
    /// The ring of the last random card ids (`ids.lock` index + 1), then their classes.
    pub const RANDOM_CARD_ID: usize = 8;
    pub const RANDOM_CARD_CLASS: usize = 16;
    pub const RING: usize = 8;
    pub const RANDOM_DISCARDS: usize = 24;
    pub const RANDOM_EXHAUSTS: usize = 25;
    pub const RANDOM_HITS: usize = 26;
    pub const RANDOM_HIT_DMG: usize = 27;
    pub const AUTOPLAYS: usize = 28;
    pub const FIZZLES: usize = 29;
    pub const CARDS_PLAYED: usize = 30;
    pub const RANDOM_COSTS: usize = 31;
    /// The histogram of the costs set at random (0, 1, 2, 3, 4 or more): a step's lowest and
    /// highest from the differences.
    pub const RANDOM_COST_HIST: usize = 32;
    pub const RANDOM_COST_BUCKETS: usize = 5;
    pub const RANDOM_COST_SCOPE: usize = 37;
    pub const SAVED_FAIRY: usize = 38;
    pub const SAVED_LIZARD: usize = 39;
    /// The player's hits by damage type (normal, thorns, HP loss).
    pub const PLAYER_HITS: usize = 40;
    /// Per member of the fight's monster list in list order, the dead and escaped included
    /// (`MON_SLOTS` of them): its `spawn` (the `monsters` table's rank; −1 for no member), then
    /// its hits by type. A monster killed in the step is still here, with its hits.
    pub const MON_SLOTS: usize = 8;
    pub const MON_SPAWN: usize = 43;
    pub const MON_HITS_NORMAL: usize = 51;
    pub const MON_HITS_THORNS: usize = 59;
    pub const MON_HITS_HPLOSS: usize = 67;
    pub const COLS: usize = 75;
}
pub const TALLY_COLS: usize = tally::COLS;

/// The tally columns' names, for the exported spec.
pub fn tally_names() -> Vec<String> {
    let mut v = vec![String::new(); TALLY_COLS];
    v[tally::DRAWS_HIDDEN] = "draws_hidden".into();
    v[tally::DRAWS_KNOWN] = "draws_known".into();
    for (i, c) in ["attack", "skill", "power"].iter().enumerate() {
        v[tally::DECK_TO_HAND + i] = format!("deck_to_hand_{c}");
    }
    v[tally::SHUFFLES_REFILL] = "shuffles_refill".into();
    v[tally::SHUFFLES_FULL] = "shuffles_full".into();
    v[tally::RANDOM_CARDS] = "random_cards".into();
    for i in 0..tally::RING {
        v[tally::RANDOM_CARD_ID + i] = format!("random_card_id_{i}");
        v[tally::RANDOM_CARD_CLASS + i] = format!("random_card_class_{i}");
    }
    v[tally::RANDOM_DISCARDS] = "random_discards".into();
    v[tally::RANDOM_EXHAUSTS] = "random_exhausts".into();
    v[tally::RANDOM_HITS] = "random_hits".into();
    v[tally::RANDOM_HIT_DMG] = "random_hit_dmg".into();
    v[tally::AUTOPLAYS] = "autoplays".into();
    v[tally::FIZZLES] = "fizzles".into();
    v[tally::CARDS_PLAYED] = "cards_played".into();
    v[tally::RANDOM_COSTS] = "random_costs".into();
    for i in 0..tally::RANDOM_COST_BUCKETS {
        v[tally::RANDOM_COST_HIST + i] = format!("random_cost_hist_{i}");
    }
    v[tally::RANDOM_COST_SCOPE] = "random_cost_scope".into();
    v[tally::SAVED_FAIRY] = "saved_fairy".into();
    v[tally::SAVED_LIZARD] = "saved_lizard".into();
    for (i, c) in ["normal", "thorns", "hploss"].iter().enumerate() {
        v[tally::PLAYER_HITS + i] = format!("player_hits_{c}");
    }
    for r in 0..tally::MON_SLOTS {
        v[tally::MON_SPAWN + r] = format!("mon{r}_spawn");
        v[tally::MON_HITS_NORMAL + r] = format!("mon{r}_hits_normal");
        v[tally::MON_HITS_THORNS + r] = format!("mon{r}_hits_thorns");
        v[tally::MON_HITS_HPLOSS + r] = format!("mon{r}_hits_hploss");
    }
    debug_assert!(v.iter().all(|s| !s.is_empty()));
    v
}

/// The selection facts the orchestrator records per child (`[SELECT_META] i32`): the first
/// selection screen the child's resolution opened, or `purpose` −1 for none.
pub mod sel {
    /// The contract's purpose code ([`super::SELECT_PURPOSE`]); −1: no screen.
    pub const PURPOSE: usize = 0;
    /// The pile the screen showed (`E_LOC`: HAND, DISCARD, EXHAUST, DRAW; OFFER_CHOICE for a
    /// card choice).
    pub const PILE: usize = 1;
    pub const N_MIN: usize = 2;
    pub const N_MAX: usize = 3;
    pub const SKIPPABLE: usize = 4;
    /// The assumed pick's card id (a 0-based vocab id: the obs code less one); −1 skip; −2 none.
    pub const PICK: usize = 5;
    pub const COLS: usize = 6;
}
pub const SELECT_META: usize = sel::COLS;
pub const SELECT_META_NAMES: [&str; SELECT_META] =
    ["purpose", "pile", "n_min", "n_max", "skippable", "pick"];

/// The exported spec (`sts_env.PREVIEW`): the names Python reads.
pub fn spec_value() -> Value {
    json!({
        "p_max": P_MAX,
        "pcols": PCOLS,
        "s_max": S_MAX,
        "columns": COL_NAMES.to_vec(),
        "kinds": S_KINDS.to_vec(),
        "priority": (0..kind::COUNT as i16).map(priority).collect::<Vec<_>>(),
        "subj_types": SUBJ_TYPES.to_vec(),
        "player_creature": PLAYER_CREATURE,
        "monster_creature_base": MONSTER_CREATURE_BASE,
        "flags": FLAG_NAMES.to_vec(),
        "enums": {
            "hp_type": HP_TYPE.to_vec(),
            "value_field": VALUE_FIELD.to_vec(),
            "select_purpose": SELECT_PURPOSE.to_vec(),
            "played_source": PLAYED_SOURCE.to_vec(),
            "gone_how": GONE_HOW.to_vec(),
            "card_class": CARD_CLASS.to_vec(),
            "saved_by": SAVED_BY.to_vec(),
            "shuffle_kind": SHUFFLE_KIND.to_vec(),
            "cost_scope": COST_SCOPE.to_vec(),
            "add_spot": ADD_SPOT.to_vec(),
            "subj_class": SUBJ_CLASS.to_vec(),
        },
        "tally": tally_names(),
        "tally_cols": TALLY_COLS,
        "select_meta": SELECT_META_NAMES.to_vec(),
        "select_purpose_map": SELECT_PURPOSE_MAP.to_vec(),
        "notes": {
            "ids": "card, power and potion ids and SELECT's pick are 0-based vocab ids (the obs code less one); -1 skip / empty, -2 none.",
            "piles": "every pile (subj_type PILE's subj, MOVED's and ADDED's aux, RANDOM_ADDED's subj) is the schema's loc code; MOVED's aux 0 is gone.",
            "moved_sub": "MOVED: `sub` is the spot in the draw pile (add_spot), NA for the other piles; `n` the cards moved.",
            "relic": "RELIC: `new` the counter, `delta` its change, `sub` used_up + 2 grayscale, `ext` aux0.",
            "random_cost": "RANDOM_COST: `aux` the scope, `sub` lo, `ext` hi, `n` the count.",
            "value_key": "VALUE entries are keyed with `ext` (the target) too.",
            "power_flag": "POWER: `new` is the amount as the table shows it (a flag power's -1 included).",
            "plays_left": "PLAYS_LEFT: `new` the plays left under Velvet Choker or Normality, `delta` its change.",
            "share": "share is the rounded percent of the children holding the entry (100 when stated).",
            "events": "an event kind (DRAW..RANDOM_COST) is stated when its count n agrees across the children; its other fields are the median child's.",
            "select_range": "a varies SELECT has min = max = new (the picks differ in ext).",
            "playable": "PLAYABLE: `delta` is the flip's direction (+1 became playable, -1 became unplayable)."
        }
    })
}

/// One row's public tables (the root's, or a child's).
#[derive(Clone, Copy)]
pub struct RowRef<'a> {
    pub scalars: &'a [i32],
    pub cards: &'a [i16],
    pub cards_b: &'a [u8],
    pub hand_dmg: &'a [i16],
    pub monsters: &'a [i16],
    pub powers: &'a [i16],
    pub relics: &'a [i16],
    pub potions: &'a [i16],
    pub mask: &'a [u8],
}

impl RowRef<'_> {
    #[inline]
    fn card(&self, row: usize, c: usize) -> i32 {
        self.cards[row * CARD_COLS + c] as i32
    }
    #[inline]
    fn card_b(&self, row: usize, c: usize) -> i32 {
        self.cards_b[row * CARD_B_COLS + c] as i32
    }
    #[inline]
    fn mon(&self, row: usize, c: usize) -> i32 {
        self.monsters[row * MONSTER_COLS + c] as i32
    }
    #[inline]
    fn hd(&self, hand: usize, target: usize) -> i32 {
        self.hand_dmg[hand * MAX_MONSTERS + target] as i32
    }
    fn hand_size(&self) -> usize {
        (0..MAX_HAND)
            .take_while(|&h| self.card(h, cc::CARD_ID) != 0)
            .count()
    }
    fn card_rows(&self) -> usize {
        self.cards.len() / CARD_COLS
    }
    fn mon_present(&self, row: usize) -> bool {
        row < MAX_MONSTERS && self.mon(row, mc::MONSTER_ID) != 0
    }
    /// The monster row with `spawn`, if any.
    fn mon_by_spawn(&self, spawn: i32) -> Option<usize> {
        (0..MAX_MONSTERS).find(|&r| self.mon_present(r) && self.mon(r, mc::SPAWN) == spawn)
    }
    fn kind(&self) -> i32 {
        self.scalars[sc::DECISION_KIND]
    }
    fn in_combat(&self) -> bool {
        self.kind() == DecisionKind::CombatTurn as i32
    }
    /// At one of the fight's decisions (a combat turn or a selection screen).
    fn in_fight(&self) -> bool {
        matches!(
            self.kind(),
            k if k == DecisionKind::CombatTurn as i32
                || k == DecisionKind::HandSelect as i32
                || k == DecisionKind::GridSelect as i32
                || k == DecisionKind::CardChoice as i32
        )
    }
    /// The player's incoming damage after block (the PLAYER token's `incoming_net`).
    fn incoming_net(&self) -> i32 {
        let mut inc = 0;
        for r in 0..MAX_MONSTERS {
            if self.mon_present(r) && self.mon(r, mc::INTENT) != INTENT_HIDDEN as i32 {
                inc += self.mon(r, mc::INTENT_DMG) * self.mon(r, mc::INTENT_HITS);
            }
        }
        (inc - self.scalars[sc::BLOCK]).max(0)
    }
    /// The relic row holding `id` (`ids.lock` index + 1), if any.
    fn relic_row(&self, id: i16) -> Option<usize> {
        (0..self.relics.len() / RELIC_COLS)
            .find(|&i| self.relics[i * RELIC_COLS + rc::RELIC_ID] == id)
    }
    /// A known-position draw-pile row of the key, with its `pos`.
    fn known_draw_pos(&self, id: i16, up: i16) -> Option<i32> {
        (MAX_HAND..self.card_rows()).find_map(|r| {
            (self.card(r, cc::LOC) == DRAW as i32
                && self.card_b(r, cb::POS_KNOWN) != 0
                && self.card(r, cc::CARD_ID) == id as i32
                && self.card(r, cc::UPGRADES) == up as i32)
                .then(|| self.card(r, cc::POS))
        })
    }
}

/// A child of the action: its row, its step's ring fields and the orchestrator's facts.
#[derive(Clone, Copy)]
pub struct ChildRef<'a> {
    pub row: RowRef<'a>,
    pub events: &'a [i32],
    pub terminated: u8,
    pub outcome: u8,
    /// The slot's `TALLY_COLS` counters (cumulative).
    pub tally: &'a [i32],
    /// `SELECT_META` ints.
    pub select: &'a [i32],
}

/// A token candidate of one child, and (after the agreement) a token with its range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Entry {
    child: u8,
    kind: i16,
    st: i16,
    subj: i16,
    aux: i16,
    new: i16,
    delta: i16,
    n: i16,
    sub: i16,
    ext: i16,
    flags: i16,
    min: i16,
    max: i16,
    share: i16,
}

impl Entry {
    fn key(&self) -> (i16, i16, i16, i16, i16) {
        // VALUE's target is part of its identity (a damage per target).
        let ext = if self.kind == kind::VALUE {
            self.ext
        } else {
            0
        };
        (self.kind, self.st, self.subj, self.aux, ext)
    }
    fn fields(&self) -> (i16, i16, i16, i16, i16) {
        (self.new, self.delta, self.n, self.sub, self.ext)
    }
    /// The value `varies` ranges over.
    fn ranged(&self) -> i16 {
        if is_event(self.kind) {
            self.n
        } else {
            self.new
        }
    }
    fn sort_key(&self) -> (u8, i16, i16, i16, i16, i16) {
        (
            priority(self.kind),
            self.kind,
            self.st,
            self.subj,
            self.aux,
            self.ext,
        )
    }
}

/// A (card key, pile) count change between the root and a child.
#[derive(Clone, Copy, Debug, Default)]
struct Unit {
    id: i16,
    up: i16,
    pile: i16,
    /// The child's count minus the root's.
    delta: i32,
    /// The first root row of the key in the pile (−1 none) and the first child row.
    root_row: i16,
    child_row: i16,
}

fn sat(x: i32) -> i16 {
    x.clamp(i16::MIN as i32, i16::MAX as i32) as i16
}

const HAND: i16 = Loc::Hand as i16;
const DRAW: i16 = Loc::Draw as i16;
const DISCARD: i16 = Loc::Discard as i16;
const EXHAUST: i16 = Loc::Exhaust as i16;
/// The piles the card flows run over, in the order deficits are paired; the order their
/// surpluses are tried.
const DEFICIT_ORDER: [i16; 4] = [HAND, DISCARD, EXHAUST, DRAW];
const SURPLUS_ORDER: [i16; 4] = [DRAW, DISCARD, EXHAUST, HAND];

/// The HP token's type from the step's hits by type and the HP change.
fn hp_type(delta: i32, hits: [i32; 3]) -> i16 {
    let total = hits[0] + hits[1] + hits[2];
    if total == 0 && delta > 0 {
        3
    } else if total > 0 && hits[2] == total {
        2
    } else if total > 0 && hits[1] == total {
        1
    } else {
        0
    }
}

/// The diff of the children of one action against their root (module docs). One per thread
/// of use; its scratch is reused.
pub struct Differ {
    /// `E_CARD_TYPE` code by card id (`card_meta`'s `type` column); empty: unknown.
    card_type: Vec<i16>,
    entries: Vec<Entry>,
    tokens: Vec<Entry>,
    units: Vec<Unit>,
    hand_map: [i16; MAX_HAND],
    hand_taken: [bool; MAX_HAND],
    child_used: [bool; MAX_HAND],
    /// The first entry of the current child's card tokens (the merges look back to it).
    child_start: usize,
    /// The entries the last call collected before the agreement (a diagnostic).
    pub last_entries: usize,
}

impl Default for Differ {
    fn default() -> Self {
        Self::new(&[])
    }
}

impl Differ {
    /// `card_type`: `E_CARD_TYPE` per card id (the static `card_meta` table's `type` column);
    /// empty for none (the type is then not read).
    pub fn new(card_type: &[i16]) -> Differ {
        Differ {
            card_type: card_type.to_vec(),
            entries: Vec::with_capacity(512),
            tokens: Vec::with_capacity(64),
            units: Vec::with_capacity(128),
            hand_map: [-1; MAX_HAND],
            hand_taken: [false; MAX_HAND],
            child_used: [false; MAX_HAND],
            child_start: 0,
            last_entries: 0,
        }
    }

    /// From the static tables: the `card_meta` table's type column.
    pub fn from_static(tables: &crate::game::StaticTables) -> Differ {
        let (spec, data) = tables
            .tables
            .iter()
            .find(|(t, _)| t.name == "card_meta")
            .expect("the card_meta static table");
        let width = *spec.shape.last().expect("a 2-D table");
        let types: Vec<i16> = data.chunks(width).map(|r| r[0]).collect();
        Differ::new(&types)
    }

    fn is_attack(&self, id: i32) -> bool {
        // E_CARD_TYPE: ATTACK is 1.
        self.card_type.get(id as usize).is_some_and(|&t| t == 1)
    }

    /// The tokens of `action` from its `children` (`k` of them, the worlds) against `root`:
    /// written into `out` (at least `S_MAX * PCOLS` i16; the `action` column filled, the rows
    /// past the written ones left alone). Returns the rows written.
    pub fn diff_action(
        &mut self,
        root: &RowRef<'_>,
        root_tally: &[i32],
        action: i32,
        children: &[ChildRef<'_>],
        out: &mut [i16],
    ) -> usize {
        assert!(out.len() >= S_MAX * PCOLS, "the output holds S_MAX rows");
        assert!(
            !children.is_empty() && children.len() <= 255,
            "1..=255 children"
        );
        self.entries.clear();
        self.tokens.clear();
        if !root.in_combat() {
            self.last_entries = 0;
            return 0;
        }
        for (i, c) in children.iter().enumerate() {
            self.extract(root, root_tally, action, i as u8, c);
        }
        self.last_entries = self.entries.len();
        self.agree(children.len());
        self.tokens
            .sort_unstable_by_key(|t| (t.sort_key(), t.fields(), t.flags));
        let overflow = self.tokens.len() > S_MAX;
        let n = self.tokens.len().min(S_MAX);
        for (i, t) in self.tokens[..n].iter().enumerate() {
            let r = &mut out[i * PCOLS..(i + 1) * PCOLS];
            r[col::ACTION] = action as i16;
            r[col::KIND] = t.kind;
            r[col::SUBJ_TYPE] = t.st;
            r[col::SUBJ] = t.subj;
            r[col::AUX] = t.aux;
            r[col::NEW] = t.new;
            r[col::DELTA] = t.delta;
            r[col::N] = t.n;
            r[col::SUB] = t.sub;
            r[col::EXT] = t.ext;
            r[col::MIN] = t.min;
            r[col::MAX] = t.max;
            r[col::SHARE] = t.share;
            r[col::FLAGS] = t.flags
                | if i == 0 && overflow {
                    flag::OVERFLOW
                } else {
                    0
                };
        }
        n
    }

    /// The agreement rule over `self.entries` (module docs): one token per key into
    /// `self.tokens`, with its range.
    fn agree(&mut self, k: usize) {
        self.entries
            .sort_unstable_by_key(|e| (e.key(), e.ranged(), e.child, e.fields(), e.flags));
        let mut i = 0;
        while i < self.entries.len() {
            let key = self.entries[i].key();
            let mut j = i;
            while j < self.entries.len() && self.entries[j].key() == key {
                j += 1;
            }
            let group = &self.entries[i..j];
            // Children holding the entry: distinct children (one child holds a key once).
            let mut present = 0usize;
            let mut seen = 0u64;
            for e in group {
                let bit = 1u64 << (e.child as u64 % 64);
                if seen & bit == 0 || e.child >= 64 {
                    present += 1;
                    seen |= bit;
                }
            }
            // An event kind is stated when its count agrees (the contract); a state kind when
            // every field does.
            let first = group[0];
            let same = present == k
                && if is_event(first.kind) {
                    group.iter().all(|e| e.n == first.n)
                } else {
                    group.iter().all(|e| e.fields() == first.fields())
                };
            // The representative: the child with the median ranged value (the group is sorted by
            // it); the flags are OR-ed over the group.
            let mut rep = group[(group.len() - 1) / 2];
            rep.flags = group.iter().fold(0, |a, e| a | e.flags);
            rep.child = 0;
            if same {
                let v = rep.ranged();
                rep.min = v;
                rep.max = v;
                rep.share = 100;
            } else {
                rep.flags |= flag::VARIES;
                rep.min = group[0].ranged();
                rep.max = group[group.len() - 1].ranged();
                rep.share = share_percent(present, k);
                if rep.kind == kind::SELECT {
                    // The pick differs (`ext`): the range of `new` says nothing.
                    rep.min = rep.new;
                    rep.max = rep.new;
                }
            }
            self.tokens.push(rep);
            i = j;
        }
    }

    fn push(&mut self, child: u8, flags: i16, mut e: Entry) {
        e.child = child;
        e.flags |= flags;
        self.entries.push(e);
    }

    /// One child's entries (module docs).
    fn extract(&mut self, root: &RowRef<'_>, rt: &[i32], action: i32, ci: u8, c: &ChildRef<'_>) {
        let cr = &c.row;
        let d = |col: usize| c.tally[col] - rt[col];
        let act = Action::decode(action as u16).expect("a legal action index");
        let end_turn = act == Action::EndTurn;
        let turn_ended = !end_turn && c.events[ev::TURNS_ENDED] > 0;
        let mut base = 0i16;
        if end_turn {
            base |= flag::END_TURN;
        }
        if turn_ended {
            base |= flag::TURN_ENDS;
        }
        let e = |kind: i16,
                 st: i16,
                 subj: i32,
                 aux: i32,
                 new: i32,
                 delta: i32,
                 n: i32,
                 sub: i32,
                 ext: i32| Entry {
            kind,
            st,
            subj: sat(subj),
            aux: sat(aux),
            new: sat(new),
            delta: sat(delta),
            n: sat(n),
            sub: sat(sub),
            ext: sat(ext),
            ..Entry::default()
        };

        // -- control -------------------------------------------------------------------------
        if end_turn {
            self.push(ci, base, e(kind::END_TURN, subj::NONE, 0, 0, 0, 0, 0, 0, 0));
        }
        if turn_ended {
            self.push(
                ci,
                base,
                e(kind::TURN_ENDS, subj::NONE, 0, 0, 0, 0, 0, 0, 0),
            );
        }
        if c.select[sel::PURPOSE] >= 0 {
            let mut s = e(
                kind::SELECT,
                subj::PILE,
                c.select[sel::PILE],
                c.select[sel::PURPOSE],
                0,
                0,
                c.select[sel::N_MIN],
                c.select[sel::N_MAX],
                c.select[sel::PICK],
            );
            if c.select[sel::SKIPPABLE] != 0 {
                s.flags |= flag::SKIPPABLE;
            }
            self.push(ci, base, s);
        }

        // -- outcomes ------------------------------------------------------------------------
        let out = c.outcome;
        let won = c.events[ev::COMBAT_WON] > 0
            || out == Outcome::CombatWon as u8
            || out == Outcome::Victory as u8
            || out == Outcome::ActEnd as u8;
        let escaped = c.events[ev::ESCAPED] > 0 || out == Outcome::Escaped as u8;
        let dead = c.events[ev::DEATH] > 0
            || out == Outcome::Death as u8
            || (c.terminated != 0 && !won && !escaped);
        let hp1 = cr.scalars[sc::HP];
        if won {
            self.push(
                ci,
                base,
                e(
                    kind::WIN,
                    subj::NONE,
                    0,
                    0,
                    hp1,
                    0,
                    cr.scalars[sc::MAX_HP],
                    cr.scalars[sc::GOLD],
                    0,
                ),
            );
        }
        if dead {
            self.push(ci, base, e(kind::LOSE, subj::NONE, 0, 0, 0, 0, 0, 0, 0));
        }
        if escaped {
            self.push(ci, base, e(kind::ESCAPED, subj::NONE, 0, 0, 0, 0, 0, 0, 0));
        }
        if d(tally::SAVED_LIZARD) > 0 {
            self.push(ci, base, e(kind::SAVED, subj::NONE, 0, 0, 0, 0, 0, 0, 0));
        }
        if d(tally::SAVED_FAIRY) > 0 {
            self.push(ci, base, e(kind::SAVED, subj::NONE, 0, 1, 0, 0, 0, 0, 0));
        }

        // -- the player ----------------------------------------------------------------------
        let hp0 = root.scalars[sc::HP];
        let player_hits = [
            d(tally::PLAYER_HITS),
            d(tally::PLAYER_HITS + 1),
            d(tally::PLAYER_HITS + 2),
        ];
        let ph = player_hits[0] + player_hits[1] + player_hits[2];
        if hp1 != hp0 || ph > 0 {
            self.push(
                ci,
                base,
                e(
                    kind::HP,
                    subj::CREATURE,
                    PLAYER_CREATURE as i32,
                    0,
                    hp1,
                    hp1 - hp0,
                    ph,
                    hp_type(hp1 - hp0, player_hits) as i32,
                    0,
                ),
            );
        }
        let (m0, m1) = (root.scalars[sc::MAX_HP], cr.scalars[sc::MAX_HP]);
        if m1 != m0 {
            self.push(
                ci,
                base,
                e(kind::MAX_HP, subj::NONE, 0, 0, m1, m1 - m0, 0, 0, 0),
            );
        }
        let (g0, g1) = (root.scalars[sc::GOLD], cr.scalars[sc::GOLD]);
        if g1 != g0 {
            self.push(
                ci,
                base,
                e(kind::GOLD, subj::NONE, 0, 0, g1, g1 - g0, 0, 0, 0),
            );
        }
        for s in 0..MAX_POTIONS {
            let p0 = root.potions[s * POTION_COLS + po::POTION_ID] as i32;
            let p1 = cr.potions[s * POTION_COLS + po::POTION_ID] as i32;
            if p1 != p0 {
                self.push(
                    ci,
                    base,
                    e(
                        kind::POTION,
                        subj::POTION_SLOT,
                        s as i32,
                        0,
                        p1 - 1,
                        0,
                        0,
                        0,
                        0,
                    ),
                );
            }
        }
        if !cr.in_fight() {
            // The fight is over: a win is every monster gone (the monster table is empty out of
            // combat); a death or an escape leaves them standing.
            if won {
                for r in 0..MAX_MONSTERS {
                    if root.mon_present(r) {
                        let how = if root.mon(r, mc::MINION) != 0 { 3 } else { 0 };
                        let creature = MONSTER_CREATURE_BASE as i32 + r as i32;
                        self.push(
                            ci,
                            base,
                            e(
                                kind::MONSTER_GONE,
                                subj::CREATURE,
                                creature,
                                how,
                                0,
                                0,
                                0,
                                0,
                                0,
                            ),
                        );
                    }
                }
            }
            return;
        }

        // -- block, incoming, energy ---------------------------------------------------------
        let (b0, b1) = (root.scalars[sc::BLOCK], cr.scalars[sc::BLOCK]);
        if b1 != b0 {
            self.push(
                ci,
                base,
                e(
                    kind::BLOCK,
                    subj::CREATURE,
                    PLAYER_CREATURE as i32,
                    0,
                    b1,
                    b1 - b0,
                    0,
                    0,
                    0,
                ),
            );
        }
        let dome = root.scalars[sc::RUNIC_DOME] != 0;
        if !dome {
            let (i0, i1) = (root.incoming_net(), cr.incoming_net());
            if i1 != i0 {
                self.push(
                    ci,
                    base,
                    e(kind::INCOMING_NET, subj::NONE, 0, 0, i1, i1 - i0, 0, 0, 0),
                );
            }
        }
        let (e0, e1) = (root.scalars[sc::ENERGY], cr.scalars[sc::ENERGY]);
        if e1 != e0 {
            self.push(
                ci,
                base,
                e(kind::ENERGY, subj::NONE, 0, 0, e1, e1 - e0, 0, 0, 0),
            );
        }

        // -- monsters ------------------------------------------------------------------------
        // Child monster row -> root row, by spawn (-1: not in the root).
        let mut child_to_root = [-1i32; MAX_MONSTERS];
        for r in 0..MAX_MONSTERS {
            if !root.mon_present(r) {
                continue;
            }
            let creature = MONSTER_CREATURE_BASE as i32 + r as i32;
            let spawn = root.mon(r, mc::SPAWN);
            let hp0 = root.mon(r, mc::HP);
            match cr.mon_by_spawn(spawn) {
                None => {
                    let how = if root.mon(r, mc::ESCAPING) != 0 {
                        2
                    } else if root.mon(r, mc::MINION) != 0 {
                        3
                    } else {
                        0
                    };
                    self.push(
                        ci,
                        base,
                        e(
                            kind::MONSTER_GONE,
                            subj::CREATURE,
                            creature,
                            how,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ),
                    );
                    if hp0 != 0 {
                        let (h0, h1) = (hits_of(rt, spawn), hits_of(c.tally, spawn));
                        let hits = [h1[0] - h0[0], h1[1] - h0[1], h1[2] - h0[2]];
                        let nh = hits[0] + hits[1] + hits[2];
                        self.push(
                            ci,
                            base,
                            e(
                                kind::HP,
                                subj::CREATURE,
                                creature,
                                0,
                                0,
                                -hp0,
                                nh,
                                hp_type(-hp0, hits) as i32,
                                0,
                            ),
                        );
                    }
                }
                Some(cm) => {
                    child_to_root[cm] = r as i32;
                    let hp1 = cr.mon(cm, mc::HP);
                    let gone = cr.mon(cm, mc::DYING) != 0
                        || cr.mon(cm, mc::HALF_DEAD) != 0
                        || cr.mon(cm, mc::ESCAPING) != 0
                        || hp1 <= 0;
                    if gone {
                        let how = if cr.mon(cm, mc::ESCAPING) != 0 {
                            2
                        } else if cr.mon(cm, mc::HALF_DEAD) != 0 {
                            1
                        } else if cr.mon(cm, mc::MINION) != 0 {
                            3
                        } else {
                            0
                        };
                        self.push(
                            ci,
                            base,
                            e(
                                kind::MONSTER_GONE,
                                subj::CREATURE,
                                creature,
                                how,
                                0,
                                0,
                                0,
                                0,
                                0,
                            ),
                        );
                    }
                    let (h0, h1) = (hits_of(rt, spawn), hits_of(c.tally, spawn));
                    let hits = [h1[0] - h0[0], h1[1] - h0[1], h1[2] - h0[2]];
                    let nh = hits[0] + hits[1] + hits[2];
                    if hp1 != hp0 || nh > 0 {
                        self.push(
                            ci,
                            base,
                            e(
                                kind::HP,
                                subj::CREATURE,
                                creature,
                                0,
                                hp1,
                                hp1 - hp0,
                                nh,
                                hp_type(hp1 - hp0, hits) as i32,
                                0,
                            ),
                        );
                    }
                    let (bk0, bk1) = (root.mon(r, mc::BLOCK), cr.mon(cm, mc::BLOCK));
                    if bk1 != bk0 {
                        self.push(
                            ci,
                            base,
                            e(
                                kind::BLOCK,
                                subj::CREATURE,
                                creature,
                                0,
                                bk1,
                                bk1 - bk0,
                                0,
                                0,
                                0,
                            ),
                        );
                    }
                    let it1 = cr.mon(cm, mc::INTENT);
                    let changed = it1 != root.mon(r, mc::INTENT)
                        || cr.mon(cm, mc::INTENT_DMG) != root.mon(r, mc::INTENT_DMG)
                        || cr.mon(cm, mc::INTENT_HITS) != root.mon(r, mc::INTENT_HITS);
                    if !dome && changed && it1 != INTENT_HIDDEN as i32 && it1 != 0 {
                        self.push(
                            ci,
                            base,
                            e(
                                kind::INTENT,
                                subj::CREATURE,
                                creature,
                                0,
                                cr.mon(cm, mc::INTENT_DMG),
                                0,
                                cr.mon(cm, mc::INTENT_HITS),
                                it1,
                                0,
                            ),
                        );
                    }
                }
            }
        }

        // -- powers --------------------------------------------------------------------------
        // (creature, power id, amount) per side; the first instance of a power per creature.
        let mut p0: [(i32, i32, i32); 64] = [(0, 0, 0); 64];
        let mut p1: [(i32, i32, i32); 64] = [(0, 0, 0); 64];
        let (mut n0, mut n1) = (0usize, 0usize);
        let powers_of = |row: &RowRef<'_>,
                         map: Option<&[i32; MAX_MONSTERS]>,
                         out: &mut [(i32, i32, i32); 64],
                         n: &mut usize| {
            let rows = row.powers.len() / POWER_COLS;
            for i in 0..rows {
                let owner = row.powers[i * POWER_COLS + pc::OWNER] as i32;
                let pid = row.powers[i * POWER_COLS + pc::POWER_ID] as i32;
                if pid == 0 {
                    continue;
                }
                // The `powers.owner` column is 0 for the player and `1 + r` for monster row `r`
                // (`encode.rs`'s `put_power`; the featurizer reads it the same way).
                let creature = if owner == 0 {
                    PLAYER_CREATURE as i32
                } else {
                    let m = owner - 1;
                    if !(0..MAX_MONSTERS as i32).contains(&m) {
                        continue;
                    }
                    match map {
                        None => MONSTER_CREATURE_BASE as i32 + m,
                        Some(map) => {
                            let r = map[m as usize];
                            if r < 0 {
                                continue;
                            }
                            MONSTER_CREATURE_BASE as i32 + r
                        }
                    }
                };
                if out[..*n]
                    .iter()
                    .any(|&(cr_, p, _)| cr_ == creature && p == pid)
                {
                    continue;
                }
                out[*n] = (
                    creature,
                    pid,
                    row.powers[i * POWER_COLS + pc::AMOUNT] as i32,
                );
                *n += 1;
            }
        };
        powers_of(root, None, &mut p0, &mut n0);
        powers_of(cr, Some(&child_to_root), &mut p1, &mut n1);
        for &(creature, pid, a0) in &p0[..n0] {
            let a1 = p1[..n1]
                .iter()
                .find(|&&(c_, p, _)| c_ == creature && p == pid)
                .map(|t| t.2);
            match a1 {
                Some(a1) if a1 == a0 => {}
                Some(a1) => self.push(
                    ci,
                    base,
                    e(
                        kind::POWER,
                        subj::CREATURE,
                        creature,
                        pid - 1,
                        a1,
                        a1 - a0,
                        0,
                        0,
                        0,
                    ),
                ),
                None => self.push(
                    ci,
                    base,
                    e(
                        kind::POWER,
                        subj::CREATURE,
                        creature,
                        pid - 1,
                        0,
                        -a0,
                        0,
                        0,
                        0,
                    ),
                ),
            }
        }
        for &(creature, pid, a1) in &p1[..n1] {
            if !p0[..n0]
                .iter()
                .any(|&(c_, p, _)| c_ == creature && p == pid)
            {
                self.push(
                    ci,
                    base,
                    e(
                        kind::POWER,
                        subj::CREATURE,
                        creature,
                        pid - 1,
                        a1,
                        a1,
                        0,
                        0,
                        0,
                    ),
                );
            }
        }

        // -- relics, plays left --------------------------------------------------------------
        let relic_rows = root.relics.len() / RELIC_COLS;
        for i in 0..relic_rows {
            let r0 = &root.relics[i * RELIC_COLS..(i + 1) * RELIC_COLS];
            let r1 = &cr.relics[i * RELIC_COLS..(i + 1) * RELIC_COLS];
            if r0[rc::RELIC_ID] == 0 || r1[rc::RELIC_ID] != r0[rc::RELIC_ID] {
                continue;
            }
            if r0[rc::COUNTER] != r1[rc::COUNTER]
                || r0[rc::USED_UP] != r1[rc::USED_UP]
                || r0[rc::GRAYSCALE] != r1[rc::GRAYSCALE]
                || r0[rc::AUX0] != r1[rc::AUX0]
                || r0[rc::AUX1] != r1[rc::AUX1]
            {
                let sub = r1[rc::USED_UP] as i32 + 2 * r1[rc::GRAYSCALE] as i32;
                self.push(
                    ci,
                    base,
                    e(
                        kind::RELIC,
                        subj::RELIC_ROW,
                        i as i32,
                        0,
                        r1[rc::COUNTER] as i32,
                        (r1[rc::COUNTER] - r0[rc::COUNTER]) as i32,
                        0,
                        sub,
                        r1[rc::AUX0] as i32,
                    ),
                );
            }
        }
        {
            let choker = RelicId::VelvetChoker.index() as i16 + 1;
            let normality = CardId::Normality.index() as i16 + 1;
            let plays_left = |row: &RowRef<'_>| -> Option<i32> {
                let mut left: Option<i32> = None;
                if let Some(i) = row.relic_row(choker) {
                    left = Some(6 - row.relics[i * RELIC_COLS + rc::COUNTER] as i32);
                }
                let hs = row.hand_size();
                if (0..hs).any(|h| row.card(h, cc::CARD_ID) == normality as i32) {
                    let n = 3 - row.scalars[sc::CARDS_PLAYED];
                    left = Some(left.map_or(n, |l| l.min(n)));
                }
                left
            };
            if let Some(l0) = plays_left(root) {
                let l1 = plays_left(cr).unwrap_or(99);
                if l1 != l0 {
                    self.push(
                        ci,
                        base,
                        e(kind::PLAYS_LEFT, subj::NONE, 0, 0, l1, l1 - l0, 0, 0, 0),
                    );
                }
            }
        }

        // -- events (the tally's deltas) -----------------------------------------------------
        let dh = d(tally::DRAWS_HIDDEN);
        if dh > 0 {
            self.push(ci, base, e(kind::DRAW, subj::NONE, 0, 0, 0, 0, dh, 0, 0));
        }
        for cls in 0..3 {
            let n = d(tally::DECK_TO_HAND + cls);
            if n > 0 {
                self.push(
                    ci,
                    base,
                    e(kind::DRAW, subj::NONE, 0, 1 + cls as i32, 0, 0, n, 0, 0),
                );
            }
        }
        let sr = d(tally::SHUFFLES_REFILL);
        if sr > 0 {
            self.push(ci, base, e(kind::SHUFFLE, subj::NONE, 0, 0, 0, 0, sr, 0, 0));
        }
        let sf = d(tally::SHUFFLES_FULL);
        if sf > 0 {
            self.push(ci, base, e(kind::SHUFFLE, subj::NONE, 0, 1, 0, 0, sf, 0, 0));
        }
        let rd = d(tally::RANDOM_DISCARDS);
        if rd > 0 {
            self.push(
                ci,
                base,
                e(kind::RANDOM_DISCARD, subj::NONE, 0, 0, 0, 0, rd, 0, 0),
            );
        }
        let rx = d(tally::RANDOM_EXHAUSTS);
        if rx > 0 {
            self.push(
                ci,
                base,
                e(kind::RANDOM_EXHAUST, subj::NONE, 0, 0, 0, 0, rx, 0, 0),
            );
        }
        let rh = d(tally::RANDOM_HITS);
        if rh > 0 {
            self.push(
                ci,
                base,
                e(
                    kind::RANDOM_HITS,
                    subj::NONE,
                    0,
                    0,
                    0,
                    0,
                    rh,
                    c.tally[tally::RANDOM_HIT_DMG],
                    0,
                ),
            );
        }
        let own = matches!(act, Action::Play { .. }) as i32;
        let extra = d(tally::CARDS_PLAYED) - own;
        let autop = d(tally::AUTOPLAYS);
        let fizz = d(tally::FIZZLES);
        if autop > 0 {
            self.push(
                ci,
                base,
                e(
                    kind::PLAYED,
                    subj::NONE,
                    0,
                    1,
                    0,
                    0,
                    autop,
                    0,
                    fizz.min(autop),
                ),
            );
        }
        let copies = extra - autop;
        if copies > 0 {
            let (st, id) = match act {
                Action::Play { hand, .. } => {
                    (subj::CARD_ID, root.card(hand as usize, cc::CARD_ID) - 1)
                }
                _ => (subj::NONE, 0),
            };
            self.push(
                ci,
                base,
                e(
                    kind::PLAYED,
                    st,
                    id,
                    0,
                    0,
                    0,
                    copies,
                    0,
                    (fizz - autop).max(0),
                ),
            );
        }
        let rcs = d(tally::RANDOM_COSTS);
        if rcs > 0 {
            self.push(
                ci,
                base,
                e(
                    kind::RANDOM_COST,
                    subj::NONE,
                    0,
                    c.tally[tally::RANDOM_COST_SCOPE],
                    0,
                    0,
                    rcs,
                    (0..tally::RANDOM_COST_BUCKETS)
                        .find(|&i| d(tally::RANDOM_COST_HIST + i) > 0)
                        .unwrap_or(0) as i32,
                    (0..tally::RANDOM_COST_BUCKETS)
                        .rev()
                        .find(|&i| d(tally::RANDOM_COST_HIST + i) > 0)
                        .unwrap_or(0) as i32,
                ),
            );
        }

        // -- cards (a child at a combat turn alone: a screen's table holds its own rows) ------
        if !cr.in_combat() {
            return;
        }
        self.cards(root, rt, act, ci, base, c, end_turn || turn_ended);
    }

    /// The card tokens (module docs "Cards"). `end_like`: an END TURN or a turn-ending child
    /// (the hand's discard is implied and the next hand is `DRAW(n)`: no hand pairing, no
    /// hand-to-discard moves). `offer`: the child's first screen was a card choice (Discovery,
    /// the Attack/Skill/Power potions, Nilry's Codex): the picked card is stated as `ADDED`, the
    /// offer's random identities are not folded.
    #[allow(clippy::too_many_arguments)]
    fn cards(
        &mut self,
        root: &RowRef<'_>,
        rt: &[i32],
        act: Action,
        ci: u8,
        base: i16,
        c: &ChildRef<'_>,
        end_like: bool,
    ) {
        let cr = &c.row;
        let d = |col: usize| c.tally[col] - rt[col];
        let e = |kind: i16,
                 st: i16,
                 subj: i32,
                 aux: i32,
                 new: i32,
                 delta: i32,
                 n: i32,
                 sub: i32,
                 ext: i32| Entry {
            kind,
            st,
            subj: sat(subj),
            aux: sat(aux),
            new: sat(new),
            delta: sat(delta),
            n: sat(n),
            sub: sat(sub),
            ext: sat(ext),
            ..Entry::default()
        };
        let played: Option<usize> = match act {
            Action::Play { hand, .. } => Some(hand as usize),
            _ => None,
        };
        let offer = c.select[sel::PURPOSE] >= 0 && c.select[sel::PILE] == Loc::OfferChoice as i32;
        let (hs0, hs1) = (root.hand_size(), cr.hand_size());
        let key = |row: &RowRef<'_>, r: usize| {
            (
                row.card(r, cc::CARD_ID) as i16,
                row.card(r, cc::UPGRADES) as i16,
            )
        };
        self.child_start = self.entries.len();

        // Hand rows matched root to child in order (the played row left out); not for an END TURN
        // child, whose hand is the next turn's.
        self.hand_map = [-1; MAX_HAND];
        self.hand_taken = [false; MAX_HAND];
        self.child_used = [false; MAX_HAND];
        if !end_like {
            let mut cursor = 0usize;
            for r in 0..hs0 {
                if Some(r) == played {
                    continue;
                }
                let k = key(root, r);
                let mut found = None;
                for cc_ in cursor..hs1 {
                    if !self.child_used[cc_] && key(cr, cc_) == k {
                        found = Some(cc_);
                        break;
                    }
                }
                if let Some(cc_) = found {
                    self.hand_map[r] = cc_ as i16;
                    self.child_used[cc_] = true;
                    cursor = cc_ + 1;
                }
            }
        }

        // The units: per (key, pile) the count change.
        self.units.clear();
        let add = |units: &mut Vec<Unit>,
                   id: i16,
                   up: i16,
                   pile: i16,
                   n: i32,
                   root_row: i16,
                   child_row: i16| {
            if let Some(u) = units
                .iter_mut()
                .find(|u| u.id == id && u.up == up && u.pile == pile)
            {
                u.delta += n;
                if u.root_row < 0 {
                    u.root_row = root_row;
                }
                if u.child_row < 0 {
                    u.child_row = child_row;
                }
            } else {
                units.push(Unit {
                    id,
                    up,
                    pile,
                    delta: n,
                    root_row,
                    child_row,
                });
            }
        };
        let piles = |row: &RowRef<'_>, units: &mut Vec<Unit>, sign: i32, is_root: bool| {
            let hs = row.hand_size();
            for r in 0..hs {
                let (id, up) = key(row, r);
                let (rr, cr_) = if is_root {
                    (r as i16, -1)
                } else {
                    (-1, r as i16)
                };
                add(units, id, up, HAND, sign, rr, cr_);
            }
            for r in MAX_HAND..row.card_rows() {
                let loc = row.card(r, cc::LOC) as i16;
                if loc != DRAW && loc != DISCARD && loc != EXHAUST {
                    continue;
                }
                let (id, up) = key(row, r);
                let n = row.card(r, cc::COUNT).max(1);
                let (rr, cr_) = if is_root {
                    (r as i16, -1)
                } else {
                    (-1, r as i16)
                };
                add(units, id, up, loc, sign * n, rr, cr_);
            }
        };
        piles(root, &mut self.units, -1, true);
        piles(cr, &mut self.units, 1, false);
        let find = |units: &[Unit], id: i16, up: i16, pile: i16| {
            units
                .iter()
                .position(|u| u.id == id && u.up == up && u.pile == pile)
        };

        // B. The played card's own exit.
        if let Some(h) = played {
            let (id, up) = key(root, h);
            if let Some(i) = find(&self.units, id, up, HAND) {
                self.units[i].delta += 1;
            }
            if let Some(i) = find(&self.units, id, up, EXHAUST).filter(|&i| self.units[i].delta > 0)
            {
                self.units[i].delta -= 1;
                self.push_moved(ci, base, h as i32, EXHAUST, add_spot::NA, 1);
            } else if let Some(i) =
                find(&self.units, id, up, DISCARD).filter(|&i| self.units[i].delta > 0)
            {
                self.units[i].delta -= 1;
            } else if let Some(i) =
                find(&self.units, id, up, HAND).filter(|&i| self.units[i].delta > 0)
            {
                self.units[i].delta -= 1;
            } else {
                self.push_moved(ci, base, h as i32, MOVED_GONE, add_spot::NA, 1);
            }
            self.hand_taken[h] = true;
        }
        // B'. An END TURN child: the hand's discard is implied (a retained card stays, an
        // ethereal one's exhaust is still a move).
        if end_like {
            for i in 0..self.units.len() {
                let u = self.units[i];
                if u.pile == HAND
                    && u.delta < 0
                    && let Some(j) =
                        find(&self.units, u.id, u.up, DISCARD).filter(|&j| self.units[j].delta > 0)
                {
                    let m = (-u.delta).min(self.units[j].delta);
                    self.units[i].delta += m;
                    self.units[j].delta -= m;
                }
            }
        }

        // B''. A refill shuffle's discard-to-draw flows, before the known draws are read (a
        // refill in the step brings copies of a known card's key into the draw pile).
        if d(tally::SHUFFLES_REFILL) > 0 {
            for i in 0..self.units.len() {
                let u = self.units[i];
                if u.pile == DISCARD
                    && u.delta < 0
                    && let Some(j) =
                        find(&self.units, u.id, u.up, DRAW).filter(|&j| self.units[j].delta > 0)
                {
                    let m = (-u.delta).min(self.units[j].delta);
                    self.units[i].delta += m;
                    self.units[j].delta -= m;
                }
            }
        }

        // C. Draws from a public position: the root's known rows, top first.
        let mut dk = d(tally::DRAWS_KNOWN);
        if dk > 0 {
            let mut best_pos = -1;
            loop {
                // The next known row by pos.
                let mut next: Option<(i32, usize)> = None;
                for r in MAX_HAND..root.card_rows() {
                    if root.card(r, cc::LOC) == DRAW as i32 && root.card_b(r, cb::POS_KNOWN) != 0 {
                        let p = root.card(r, cc::POS);
                        if p > best_pos && next.is_none_or(|(q, _)| p < q) {
                            next = Some((p, r));
                        }
                    }
                }
                let Some((p, r)) = next else { break };
                best_pos = p;
                let (id, up) = key(root, r);
                let dr = find(&self.units, id, up, DRAW);
                let hd_ = find(&self.units, id, up, HAND);
                if let (Some(a), Some(b)) = (dr, hd_)
                    && self.units[a].delta < 0
                    && self.units[b].delta > 0
                {
                    self.units[a].delta += 1;
                    self.units[b].delta -= 1;
                    self.push_moved(ci, base, r as i32, HAND, add_spot::NA, 1);
                }
                dk -= 1;
                if dk == 0 {
                    break;
                }
            }
        }

        // D. Upgrades: a key's deficit against a higher upgrade's surplus in the same pile.
        for i in 0..self.units.len() {
            if self.units[i].delta >= 0 {
                continue;
            }
            let u = self.units[i];
            for j in 0..self.units.len() {
                let v = self.units[j];
                if v.id == u.id
                    && v.pile == u.pile
                    && v.up > u.up
                    && v.delta > 0
                    && self.units[i].delta < 0
                {
                    let m = (-self.units[i].delta).min(v.delta);
                    self.units[i].delta += m;
                    self.units[j].delta -= m;
                    let row = if u.pile == HAND {
                        self.take_hand(root, u.id, u.up, played)
                    } else {
                        u.root_row as i32
                    };
                    self.push(
                        ci,
                        base,
                        e(
                            kind::UPGRADED,
                            subj::CARD_ROW,
                            row,
                            0,
                            0,
                            0,
                            v.up as i32,
                            0,
                            0,
                        ),
                    );
                }
            }
        }

        // E. Hidden draws: every draw-pile-to-hand flow left.
        for i in 0..self.units.len() {
            let u = self.units[i];
            if u.pile == DRAW
                && u.delta < 0
                && let Some(j) =
                    find(&self.units, u.id, u.up, HAND).filter(|&j| self.units[j].delta > 0)
            {
                let m = (-u.delta).min(self.units[j].delta);
                self.units[i].delta += m;
                self.units[j].delta -= m;
            }
        }

        // F. The remaining flows: deficits paired with surpluses, then the leftovers. A card that
        // left the draw pile from a hidden position (a group row) is never named: its move counts
        // as a hidden draw whose destination is unstated.
        let draw_size1 = cr.scalars[sc::DRAW_SIZE];
        let draw_spot = |cr: &RowRef<'_>, id: i16, up: i16| match cr.known_draw_pos(id, up) {
            Some(0) => add_spot::TOP,
            Some(p) if p == draw_size1 - 1 => add_spot::BOTTOM,
            _ => add_spot::RANDOM,
        };
        let hidden_row = |root: &RowRef<'_>, u: &Unit| {
            u.pile == DRAW
                && (u.root_row < 0 || root.card_b(u.root_row as usize, cb::POS_KNOWN) == 0)
        };
        let mut hidden_extra = 0i32;
        for i in 0..self.units.len() {
            let u = self.units[i];
            if u.delta >= 0 {
                continue;
            }
            for &dp in &DEFICIT_ORDER {
                if u.pile != dp {
                    continue;
                }
                for &sp in &SURPLUS_ORDER {
                    if sp == dp || self.units[i].delta >= 0 {
                        continue;
                    }
                    let Some(j) =
                        find(&self.units, u.id, u.up, sp).filter(|&j| self.units[j].delta > 0)
                    else {
                        continue;
                    };
                    let m = (-self.units[i].delta).min(self.units[j].delta);
                    self.units[i].delta += m;
                    self.units[j].delta -= m;
                    if hidden_row(root, &u) {
                        hidden_extra += m;
                        continue;
                    }
                    let spot = if sp == DRAW {
                        draw_spot(cr, u.id, u.up)
                    } else {
                        add_spot::NA
                    };
                    if dp == HAND {
                        for _ in 0..m {
                            let row = self.take_hand(root, u.id, u.up, played);
                            self.push_moved(ci, base, row, sp, spot, 1);
                        }
                    } else {
                        self.push_moved(ci, base, u.root_row as i32, sp, spot, m);
                    }
                }
            }
        }
        // The leftovers: a deficit vanished, a surplus was created.
        for i in 0..self.units.len() {
            let u = self.units[i];
            if u.delta < 0 {
                if hidden_row(root, &u) {
                    hidden_extra += -u.delta;
                } else if u.pile == HAND {
                    for _ in 0..(-u.delta) {
                        let row = self.take_hand(root, u.id, u.up, played);
                        self.push_moved(ci, base, row, MOVED_GONE, add_spot::NA, 1);
                    }
                } else {
                    self.push_moved(
                        ci,
                        base,
                        u.root_row as i32,
                        MOVED_GONE,
                        add_spot::NA,
                        -u.delta,
                    );
                }
            } else if u.delta > 0 {
                let spot = if u.pile == DRAW {
                    draw_spot(cr, u.id, u.up)
                } else {
                    add_spot::NA
                };
                let mut attrs = 0;
                if u.child_row >= 0 {
                    let r = u.child_row as usize;
                    if cr.card(r, cc::COST_FOR_TURN) == 0 && cr.card(r, cc::COST) > 0 {
                        attrs |= 1;
                    }
                }
                if u.up > 0 {
                    attrs |= 2;
                }
                self.push(
                    ci,
                    base,
                    e(
                        kind::ADDED,
                        subj::CARD_ID,
                        u.id as i32 - 1,
                        u.pile as i32,
                        0,
                        0,
                        u.delta,
                        spot as i32,
                        attrs,
                    ),
                );
            }
        }
        // The identities drawn at random become RANDOM_ADDED per class: the ring's identities
        // fold the ADDED units they match, the identities older than the ring fold unmatched
        // units (never named); `n` counts the cards actually created, never the ring's length.
        // Not for an offer screen's child: its pick is the agent's, stated as ADDED, and the
        // offer's other identities were never created.
        let rc_ = d(tally::RANDOM_CARDS);
        if rc_ > 0 && !offer {
            let total = c.tally[tally::RANDOM_CARDS];
            let from = total - rc_.min(tally::RING as i32);
            let mut ra: [(i32, i32, i32, i32); 6] = [(0, 0, 3, 0); 6]; // per class: n, pile, spot, attrs
            let mut folded = 0;
            let start = self.child_start;
            for t in from..total {
                let slot = (t as usize) % tally::RING;
                // The ring holds the obs code (id + 1); the ADDED entries the vocab id.
                let id = c.tally[tally::RANDOM_CARD_ID + slot] - 1;
                let cls = c.tally[tally::RANDOM_CARD_CLASS + slot].clamp(0, 5) as usize;
                if let Some(p) = self.take_added(start, Some(id)) {
                    self.fold_added(p, cls, &mut ra);
                    folded += 1;
                }
            }
            while folded < rc_ {
                let Some(p) = self.take_added(start, None) else {
                    break;
                };
                self.fold_added(p, 0, &mut ra);
                folded += 1;
            }
            for (cls, &(n, pile, spot, attrs)) in ra.iter().enumerate() {
                if n > 0 {
                    self.push(
                        ci,
                        base,
                        e(
                            kind::RANDOM_ADDED,
                            subj::PILE,
                            pile,
                            cls as i32,
                            0,
                            0,
                            n,
                            spot,
                            attrs,
                        ),
                    );
                }
            }
        }
        // The hidden-position cards that left the draw pile for somewhere else: the engine's
        // hidden-draw count covers the drawn ones; where it counted none, they are the draw.
        if hidden_extra > 0 {
            let counted = d(tally::DRAWS_HIDDEN)
                + d(tally::DECK_TO_HAND)
                + d(tally::DECK_TO_HAND + 1)
                + d(tally::DECK_TO_HAND + 2);
            if counted == 0 {
                self.push(
                    ci,
                    base,
                    e(kind::DRAW, subj::NONE, 0, 0, 0, 0, hidden_extra, 0, 0),
                );
            }
        }

        // G. The matched hand rows: cost, displayed values, playability.
        for r in 0..hs0 {
            let m = self.hand_map[r];
            if m < 0 {
                continue;
            }
            let cm = m as usize;
            let (c0, c1) = (
                root.card(r, cc::COST_FOR_TURN),
                cr.card(cm, cc::COST_FOR_TURN),
            );
            if c1 != c0 {
                let scope = if cr.card_b(cm, cb::COST_MODIFIED_FOR_TURN) != 0
                    && cr.card(cm, cc::COST) == root.card(r, cc::COST)
                {
                    0
                } else {
                    1
                };
                self.push(
                    ci,
                    base,
                    e(
                        kind::COST,
                        subj::CARD_ROW,
                        r as i32,
                        0,
                        c1,
                        c1 - c0,
                        0,
                        scope,
                        0,
                    ),
                );
            }
            let id = root.card(r, cc::CARD_ID);
            if self.is_attack(id) || root.card(r, cc::DAMAGE) > 0 {
                let (d0, d1) = (root.card(r, cc::DAMAGE), cr.card(cm, cc::DAMAGE));
                if d1 != d0 {
                    self.push(
                        ci,
                        base,
                        e(
                            kind::VALUE,
                            subj::CARD_ROW,
                            r as i32,
                            0,
                            d1,
                            d1 - d0,
                            0,
                            0,
                            -1,
                        ),
                    );
                }
                for t in 0..MAX_MONSTERS {
                    if !root.mon_present(t) {
                        continue;
                    }
                    let Some(ct) = cr.mon_by_spawn(root.mon(t, mc::SPAWN)) else {
                        continue;
                    };
                    let (h0, h1) = (root.hd(r, t), cr.hd(cm, ct));
                    if h0 >= 0 && h1 >= 0 && h1 - h0 != d1 - d0 {
                        self.push(
                            ci,
                            base,
                            e(
                                kind::VALUE,
                                subj::CARD_ROW,
                                r as i32,
                                0,
                                h1,
                                h1 - h0,
                                0,
                                0,
                                t as i32,
                            ),
                        );
                    }
                }
            }
            let (b0, b1) = (root.card(r, cc::BLOCK), cr.card(cm, cc::BLOCK));
            if b1 != b0 {
                self.push(
                    ci,
                    base,
                    e(
                        kind::VALUE,
                        subj::CARD_ROW,
                        r as i32,
                        1,
                        b1,
                        b1 - b0,
                        0,
                        0,
                        -1,
                    ),
                );
            }
            let (g0, g1) = (root.card(r, cc::MAGIC), cr.card(cm, cc::MAGIC));
            if g1 != g0 {
                self.push(
                    ci,
                    base,
                    e(
                        kind::VALUE,
                        subj::CARD_ROW,
                        r as i32,
                        2,
                        g1,
                        g1 - g0,
                        0,
                        0,
                        -1,
                    ),
                );
            }
            let (p0, p1) = (
                root.card_b(r, cb::PLAYABLE_NOW),
                cr.card_b(cm, cb::PLAYABLE_NOW),
            );
            if p1 != p0 {
                self.push(
                    ci,
                    base,
                    e(
                        kind::PLAYABLE,
                        subj::CARD_ROW,
                        r as i32,
                        0,
                        p1,
                        p1 - p0,
                        0,
                        0,
                        0,
                    ),
                );
            }
        }
    }

    /// A MOVED entry of the current child: `n` cards of root row `row` to the pile `to` (a
    /// `loc` code; [`MOVED_GONE`]) at `spot`; merged into an identical entry of this child when
    /// there is one (the count adds up).
    fn push_moved(&mut self, ci: u8, base: i16, row: i32, to: i16, spot: i16, n: i32) {
        let start = self.child_start;
        if let Some(x) = self.entries[start..].iter_mut().find(|x| {
            x.kind == kind::MOVED
                && x.st == subj::CARD_ROW
                && x.subj == sat(row)
                && x.aux == to
                && x.sub == spot
        }) {
            x.n = sat(x.n as i32 + n);
            return;
        }
        let e = Entry {
            kind: kind::MOVED,
            st: subj::CARD_ROW,
            subj: sat(row),
            aux: to,
            n: sat(n),
            sub: spot,
            ..Entry::default()
        };
        self.push(ci, base, e);
    }

    /// The current child's ADDED entry with a unit left, of card `id` (a vocab id) or of any
    /// card (`None`): its index.
    fn take_added(&self, start: usize, id: Option<i32>) -> Option<usize> {
        self.entries[start..]
            .iter()
            .position(|x| {
                x.kind == kind::ADDED && x.n > 0 && id.is_none_or(|id| x.subj as i32 == id)
            })
            .map(|p| p + start)
    }

    /// Takes one unit of the ADDED entry at `p` into the class accumulator `ra[cls]` (the first
    /// unit names the pile, spot and attrs); the entry goes when its last unit does.
    fn fold_added(&mut self, p: usize, cls: usize, ra: &mut [(i32, i32, i32, i32); 6]) {
        let a = self.entries[p];
        if ra[cls].0 == 0 {
            ra[cls] = (0, a.aux as i32, a.sub as i32, a.ext as i32);
        }
        ra[cls].0 += 1;
        self.entries[p].n -= 1;
        if self.entries[p].n == 0 {
            self.entries.remove(p);
        }
    }

    /// The next departed root hand row of the key (not matched to a child row, not the played
    /// row, not taken yet), in hand order; the first hand row of the key if none is left.
    fn take_hand(&mut self, root: &RowRef<'_>, id: i16, up: i16, played: Option<usize>) -> i32 {
        let hs = root.hand_size();
        for r in 0..hs {
            if Some(r) == played || self.hand_taken[r] || self.hand_map[r] >= 0 {
                continue;
            }
            if root.card(r, cc::CARD_ID) == id as i32 && root.card(r, cc::UPGRADES) == up as i32 {
                self.hand_taken[r] = true;
                return r as i32;
            }
        }
        (0..hs)
            .find(|&r| {
                root.card(r, cc::CARD_ID) == id as i32 && root.card(r, cc::UPGRADES) == up as i32
            })
            .map_or(-1, |r| r as i32)
    }
}

/// The hits a creature took by damage type, from a slot's tally ([`tally::MON_SPAWN`]: the
/// member with `spawn`; zeros for none).
fn hits_of(t: &[i32], spawn: i32) -> [i32; 3] {
    for i in 0..tally::MON_SLOTS {
        if t[tally::MON_SPAWN + i] == spawn {
            return [
                t[tally::MON_HITS_NORMAL + i],
                t[tally::MON_HITS_THORNS + i],
                t[tally::MON_HITS_HPLOSS + i],
            ];
        }
    }
    [0; 3]
}

/// The public tables of `b` rows, flat (`[b, ...]` each, a ring slot's layout: what
/// `VecEnv.alloc_pool_block` holds), for the batch diff.
#[derive(Clone, Copy)]
pub struct Tables<'a> {
    pub n: usize,
    pub scalars: &'a [i32],
    pub cards: &'a [i16],
    pub cards_b: &'a [u8],
    pub hand_dmg: &'a [i16],
    pub monsters: &'a [i16],
    pub powers: &'a [i16],
    pub relics: &'a [i16],
    pub potions: &'a [i16],
    pub mask: &'a [u8],
}

impl<'a> Tables<'a> {
    /// Checks every table holds `n` rows of its schema shape.
    pub fn check(&self) -> Result<(), String> {
        use crate::schema::*;
        let n = self.n;
        let want = [
            ("scalars", self.scalars.len(), T_SCALARS.elems()),
            ("cards", self.cards.len(), T_CARDS.elems()),
            ("cards_b", self.cards_b.len(), T_CARDS_B.elems()),
            ("hand_dmg", self.hand_dmg.len(), T_HAND_DMG.elems()),
            ("monsters", self.monsters.len(), T_MONSTERS.elems()),
            ("powers", self.powers.len(), T_POWERS.elems()),
            ("relics", self.relics.len(), T_RELICS.elems()),
            ("potions", self.potions.len(), T_POTIONS.elems()),
            ("mask", self.mask.len(), T_MASK.elems()),
        ];
        for (name, have, per) in want {
            if have != n * per {
                return Err(format!(
                    "preview: table {name} holds {have} elements, expected {n} rows of {per}"
                ));
            }
        }
        Ok(())
    }

    /// Row `i`.
    pub fn row(&self, i: usize) -> RowRef<'a> {
        use crate::schema::*;
        fn part<T>(x: &[T], i: usize, per: usize) -> &[T] {
            &x[i * per..(i + 1) * per]
        }
        RowRef {
            scalars: part(self.scalars, i, T_SCALARS.elems()),
            cards: part(self.cards, i, T_CARDS.elems()),
            cards_b: part(self.cards_b, i, T_CARDS_B.elems()),
            hand_dmg: part(self.hand_dmg, i, T_HAND_DMG.elems()),
            monsters: part(self.monsters, i, T_MONSTERS.elems()),
            powers: part(self.powers, i, T_POWERS.elems()),
            relics: part(self.relics, i, T_RELICS.elems()),
            potions: part(self.potions, i, T_POTIONS.elems()),
            mask: part(self.mask, i, T_MASK.elems()),
        }
    }
}

/// The children's tables and ring fields, flat (`[m, ...]`), with their tallies, selection
/// facts and the root and action each belongs to.
#[derive(Clone, Copy)]
pub struct ChildTables<'a> {
    pub rows: Tables<'a>,
    pub events: &'a [i32],
    pub terminated: &'a [u8],
    pub outcome: &'a [u8],
    pub tally: &'a [i32],
    pub select: &'a [i32],
    /// Per child: the root's index in the batch and the action index; children come in runs of
    /// `k` per (root, action), roots in order ([`diff_batch`]).
    pub root: &'a [i32],
    pub action: &'a [i32],
}

impl<'a> ChildTables<'a> {
    pub fn check(&self) -> Result<(), String> {
        self.rows.check()?;
        let m = self.rows.n;
        let want = [
            ("events", self.events.len(), crate::schema::EVENTS),
            ("terminated", self.terminated.len(), 1),
            ("outcome", self.outcome.len(), 1),
            ("tally", self.tally.len(), TALLY_COLS),
            ("select", self.select.len(), SELECT_META),
            ("root", self.root.len(), 1),
            ("action", self.action.len(), 1),
        ];
        for (name, have, per) in want {
            if have != m * per {
                return Err(format!(
                    "preview: {name} holds {have} elements, expected {m} rows of {per}"
                ));
            }
        }
        Ok(())
    }

    pub fn child(&self, i: usize) -> ChildRef<'a> {
        ChildRef {
            row: self.rows.row(i),
            events: &self.events[i * crate::schema::EVENTS..(i + 1) * crate::schema::EVENTS],
            terminated: self.terminated[i],
            outcome: self.outcome[i],
            tally: &self.tally[i * TALLY_COLS..(i + 1) * TALLY_COLS],
            select: &self.select[i * SELECT_META..(i + 1) * SELECT_META],
        }
    }
}

/// The `preview` array of a batch of roots (`out`: `[B, P_MAX, PCOLS]` i16, filled whole: the
/// padding rows get `action` −1): the children (their `root` and `action` name each, in runs of
/// `k` rows per (root, action) in root order: a run's rows are the action's worlds) diffed
/// against `roots` row by row ([`Differ::diff_action`]); a root's actions fill its rows in the
/// runs' order until [`P_MAX`] is reached: a run cut short has OVERFLOW on its first token, and
/// a run with no room at all sets OVERFLOW on the first token of the last run that fit (the
/// runs come in action order, so the highest-indexed actions are the ones cut). `root_tally`:
/// `[B, TALLY_COLS]`. Refuses mismatched shapes, a run that is not `k` rows of one (root,
/// action), or roots out of order.
pub fn diff_batch(
    differ: &mut Differ,
    roots: &Tables<'_>,
    root_tally: &[i32],
    children: &ChildTables<'_>,
    k: usize,
    out: &mut [i16],
) -> Result<(), String> {
    roots.check()?;
    children.check()?;
    let (b, m) = (roots.n, children.rows.n);
    let (child_root, child_action) = (children.root, children.action);
    if k == 0 || m % k != 0 {
        return Err(format!("preview: {m} children are not runs of k = {k}"));
    }
    if root_tally.len() != b * TALLY_COLS {
        return Err(format!(
            "preview: root_tally holds {} ints, expected {b} rows of {TALLY_COLS}",
            root_tally.len()
        ));
    }
    if out.len() != b * P_MAX * PCOLS {
        return Err(format!(
            "preview: out holds {} elements, expected [{b}, {P_MAX}, {PCOLS}]",
            out.len()
        ));
    }
    for row in out.chunks_mut(PCOLS) {
        row.fill(0);
        row[col::ACTION] = -1;
    }
    // Per root: the rows filled and the row of the last written run's first token (the token
    // that flags a later run's cut). Two allocations per call, not per child.
    let mut filled = vec![(0usize, usize::MAX); b];
    let mut last_root = -1i32;
    let mut scratch_children: Vec<ChildRef<'_>> = Vec::with_capacity(k);
    let mut run = [0i16; S_MAX * PCOLS];
    for g in 0..m / k {
        let lo = g * k;
        let (r, a) = (child_root[lo], child_action[lo]);
        if !(0..b as i32).contains(&r) {
            return Err(format!("preview: child {lo} names root {r} of {b}"));
        }
        if r < last_root {
            return Err(format!(
                "preview: child {lo}'s root {r} comes after root {last_root}"
            ));
        }
        last_root = r;
        for i in lo..lo + k {
            if child_root[i] != r || child_action[i] != a {
                return Err(format!(
                    "preview: run {g} (children {lo}..{}) mixes roots or actions",
                    lo + k
                ));
            }
        }
        if !(0..crate::layout::ACTION_COUNT as i32).contains(&a) {
            return Err(format!("preview: child {lo} names action {a}"));
        }
        scratch_children.clear();
        scratch_children.extend((lo..lo + k).map(|i| children.child(i)));
        let root = roots.row(r as usize);
        let rt = &root_tally[r as usize * TALLY_COLS..(r as usize + 1) * TALLY_COLS];
        let n = differ.diff_action(&root, rt, a, &scratch_children, &mut run);
        let (at, last) = &mut filled[r as usize];
        let room = P_MAX - *at;
        let take = n.min(room);
        if take > 0 {
            let first = r as usize * P_MAX + *at;
            let dst = &mut out[first * PCOLS..(first + take) * PCOLS];
            dst.copy_from_slice(&run[..take * PCOLS]);
            if take < n {
                dst[col::FLAGS] |= flag::OVERFLOW;
            }
            *last = first;
            *at += take;
        } else if n > 0 && *last != usize::MAX {
            // No room for this run at all: the last action that fit says so (the actions are in
            // index order, so the highest-indexed actions are the ones cut).
            out[*last * PCOLS + col::FLAGS] |= flag::OVERFLOW;
        }
    }
    Ok(())
}
