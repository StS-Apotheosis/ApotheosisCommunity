//! Java: (none; mirrors the oracle's dump code) — the canonical state of
//! docs/contracts/canonical_state.md: the card table with first-seen ordinals, the orphan
//! registry, masked and excluded values as `null`, and the dequeue-trace records of
//! docs/contracts/traces.md §2. Format 2 (M3: the run block, the room's out-of-combat objects,
//! the M3 screens, `neowRng`) is written since [`FORMAT`] became 2, in one commit with the
//! oracle's `Canon.FORMAT` and a re-record of every fixture (canonical_state.md "The flip"); the
//! format-1 branches stay behind the constant.

use std::collections::BTreeMap;

use crate::actions::Action;
use crate::canonical::json::Value;
use crate::cards::card_group::Pile;
use crate::cards::card_queue_item::CardQueueItem;
use crate::cards::damage_info::DamageInfo;
use crate::cards::{Card, CardRef, abstract_card};
use crate::creature::Creature;
use crate::game::Game;
use crate::generated::enums::CurrentScreen;
use crate::generated::ids::{EncounterId, EventId, OrbId, PowerId, RelicId, StanceId};
use crate::monsters::{self, MonRef, Monster};
use crate::orbs::{self, Orb, OrbCounts};
use crate::powers::{self, PowerRef};
use crate::relics::{self, EquipState, Relic};
use crate::rewards::chests::ChestKind;
use crate::rewards::reward_item::{RewardItem, RewardType};
use crate::rng::Stream;
use crate::rooms::RoomClass;
use crate::stances;
use crate::vfx::Effect;

/// The format version of the canonical state: 2 since the format-2 flip (M3, canonical_state.md
/// "The flip"; 1 before). Must equal the oracle's `Canon.FORMAT`.
pub const FORMAT: i64 = 2;

/// Whether the format-2 blocks are written (canonical_state.md "The flip").
const FORMAT2: bool = FORMAT >= 2;

/// Where a card object lives: a master-deck value or an arena object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CardKey {
    Master(usize),
    Arena(CardRef),
}

fn card_of(g: &Game, k: CardKey) -> &Card {
    match k {
        CardKey::Master(i) => &g.player.master_deck[i],
        CardKey::Arena(c) => &g.cards[c],
    }
}

/// The per-combat orphan registry (canonical_state.md §5.4): card objects that were in a pile
/// at an earlier dump point of this combat. It lives outside `Game` (the dump takes `&Game`).
///
/// One registry follows one game forward: within a combat epoch the card arena's handles must
/// not start over under it (a game restored to an earlier snapshot needs the registry of that
/// snapshot, or a fresh one), or `is_member` would miss members of the earlier arena.
#[derive(Clone, Debug, Default)]
pub struct OrphanRegistry {
    epoch: Option<u32>,
    members: Vec<CardRef>,
    /// Which arena slots are members (a pile of thousands of cards joins at every dump point, so
    /// membership is not a scan of `members`): `is_member[i]` is the card `arena_base + i`.
    is_member: Vec<bool>,
    arena_base: u32,
}

/// The registry is its epoch and its members; `is_member` is derived from them.
impl PartialEq for OrphanRegistry {
    fn eq(&self, o: &Self) -> bool {
        self.epoch == o.epoch && self.members == o.members
    }
}

impl Eq for OrphanRegistry {}

/// The arena slot of a card handle, if it is one of the current arena's.
fn arena_slot(g: &Game, c: CardRef) -> Option<usize> {
    let i = c.0.checked_sub(g.cards.base)? as usize;
    (i < g.cards.len()).then_some(i)
}

impl OrphanRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// The registry of a game loaded from a state ([`crate::canonical::load`]): the state's
    /// orphans, in its order, are the members the loaded game's next dump finds orphaned again
    /// (the cards in its piles join at that dump, as at any). The order of the members that were
    /// in a pile when the state was written is not in the state: a card orphaned later in the
    /// same combat can take another place among the orphans than in the game that wrote it.
    pub fn seeded(g: &Game, orphans: &[CardRef]) -> Self {
        let mut r = OrphanRegistry {
            epoch: Some(g.mons.combat_epoch),
            members: orphans.to_vec(),
            is_member: vec![false; g.cards.len()],
            arena_base: g.cards.base,
        };
        for &c in orphans {
            if let Some(i) = arena_slot(g, c) {
                r.is_member[i] = true;
            }
        }
        r
    }

    /// A dump point without the dump: updates the registry exactly as [`dump`] does. A caller
    /// that dumps only some decisions and calls this at the others (the determinism set) gets
    /// the states at the dumped ones that a caller dumping every decision gets.
    pub fn observe(&mut self, g: &Game) {
        self.enter_epoch(g);
        self.join_piles(g);
    }

    /// A new monster group starts an empty registry: a combat's (`getEncounter`), or none (the
    /// room swap of `setCurrMapNode`, where the oracle sees the new room's null group as another
    /// object; `MonsterGroup::leave_room`).
    fn enter_epoch(&mut self, g: &Game) {
        if self.epoch != Some(g.mons.combat_epoch) {
            self.epoch = Some(g.mons.combat_epoch);
            self.members.clear();
            self.is_member.clear();
        }
    }

    /// Step (3) of a dump point: every card now in a pile joins the registry, in traversal
    /// order.
    fn join_piles(&mut self, g: &Game) {
        if self.arena_base != g.cards.base {
            // Another arena: the slots are renumbered.
            self.arena_base = g.cards.base;
            self.is_member.clear();
            for &m in &self.members {
                if let Some(i) = arena_slot(g, m) {
                    if self.is_member.len() <= i {
                        self.is_member.resize(g.cards.len(), false);
                    }
                    self.is_member[i] = true;
                }
            }
        }
        for pile in [
            &g.player.hand,
            &g.player.draw,
            &g.player.discard,
            &g.player.exhaust,
            &g.player.limbo,
        ] {
            for &c in pile {
                let member = match arena_slot(g, c) {
                    Some(i) => {
                        if self.is_member.len() <= i {
                            self.is_member.resize(g.cards.len(), false);
                        }
                        std::mem::replace(&mut self.is_member[i], true)
                    }
                    None => self.members.contains(&c),
                };
                if !member {
                    self.members.push(c);
                }
            }
        }
    }
}

/// Serialisation context: the game and the card ordinals of this dump.
pub struct DumpCx<'a> {
    pub g: &'a Game,
    ord: BTreeMap<u32, usize>,
    /// The uuid classes (canonical_state.md §5.2): each distinct `Card::uuid` of the card table,
    /// numbered in ordinal order.
    uuids: BTreeMap<u32, i64>,
}

impl DumpCx<'_> {
    /// A `uuid` field (canonical_state.md §13): the uuid class of the cards that hold `uuid`
    /// (§5.2), or -1 when no card of the table holds it.
    pub fn uuid(&self, uuid: u32) -> Value {
        Value::Int(self.uuids.get(&uuid).copied().unwrap_or(-1))
    }

    /// A card object's ordinal. Every card an action or holder references was visited by the
    /// traversal, so a miss is an engine bug.
    pub fn card(&self, c: CardRef) -> Value {
        let uid = self.g.cards[c].uid;
        Value::Int(
            *self
                .ord
                .get(&uid)
                .expect("card not reached by the canonical traversal") as i64,
        )
    }

    pub fn card_opt(&self, c: Option<CardRef>) -> Value {
        Value::opt(c, |c| self.card(c))
    }

    pub fn cards(&self, cs: &[CardRef]) -> Value {
        Value::Arr(cs.iter().map(|&c| self.card(c)).collect())
    }

    /// A master-deck card held by reference (its `uid`): its ordinal, or `null` for none or a
    /// uid no longer in the master deck (the card was removed while the holder kept it).
    pub fn master_card_opt(&self, uid: Option<u32>) -> Value {
        match uid.and_then(|u| self.ord.get(&u)) {
            Some(&o) => Value::Int(o as i64),
            None => Value::Null,
        }
    }

    /// The relic record (§9.3) of a relic object no list holds (a relic an event keeps after the
    /// player lost it: N'loth's `choice1`/`choice2`; a new relic it has not handed out yet:
    /// N'loth's `gift`), as `player.relics` records one.
    pub fn relic(&self, r: &Relic) -> Value {
        relic_record(self, r)
    }

    /// The relic record (§9.3) of the live object an event's relic field names by id: the held
    /// relic (`player.relics`), else the relic of a reward item in the room's or the reward
    /// screen's list, else a fresh copy of the class (a duplicate Circlet the obtain dropped).
    pub fn relic_by_id(&self, id: RelicId) -> Value {
        let g = self.g;
        let held = g.player.relics.iter().find(|r| r.id == id);
        let rewarded = g
            .room
            .rewards
            .iter()
            .chain(g.ui.combat_reward.rewards.iter())
            .filter_map(|it| it.relic.as_ref())
            .find(|r| r.id == id);
        match held.or(rewarded) {
            Some(r) => relic_record(self, r),
            None => relic_record(self, &Relic::make_copy(id)),
        }
    }

    /// `"p"`, `"m<k>"` (list position) or `null` (protocol.md §8).
    pub fn creature(&self, c: Option<Creature>) -> Value {
        creature_ref(self.g, c)
    }

    pub fn damage_info(&self, i: &DamageInfo) -> Value {
        Value::obj([
            ("base", Value::Int(i.base as i64)),
            ("is_modified", Value::Bool(i.is_modified)),
            ("output", Value::Int(i.output as i64)),
            ("owner", self.creature(i.owner)),
            ("type", Value::str(i.ty.java_name())),
        ])
    }

    /// A power record (§9.2).
    pub fn power(&self, p: PowerRef) -> Value {
        let pw = &self.g.powers[p];
        debug_assert!(
            powers::data_matches(pw.id, &pw.data),
            "power f does not match its declaration: {:?} holds {:?}",
            pw.id,
            pw.data
        );
        let f = powers::dump_f(&pw.data, self);
        // TheBomb ids are compared without their instance number (§9.2).
        let id = if pw.id == PowerId::TheBomb {
            "TheBomb"
        } else {
            pw.id.java_id()
        };
        Value::obj([
            ("amount", Value::Int(pw.amount as i64)),
            ("can_go_negative", Value::Bool(pw.can_go_negative)),
            ("f", f),
            ("id", Value::str(id)),
            ("is_post_action_power", Value::Bool(pw.is_post_action_power)),
            ("is_turn_based", Value::Bool(pw.is_turn_based)),
            ("priority", Value::Int(pw.priority as i64)),
            ("type", Value::str(pw.ty.java_name())),
        ])
    }

    pub fn powers(&self, ps: &[PowerRef]) -> Value {
        Value::Arr(ps.iter().map(|&p| self.power(p)).collect())
    }

    /// An orb record (canonical_state.md §9.4): the class's id, the four amounts and the
    /// class's private fields; an `EmptyOrbSlot` is a record like any other (`"Empty"`, zeros).
    /// `f` is `null` for a class the export does not list (§13), as a card's and a relic's.
    pub fn orb(&self, o: &Orb) -> Value {
        Value::obj([
            ("base_evoke_amount", Value::Int(o.base_evoke_amount as i64)),
            (
                "base_passive_amount",
                Value::Int(o.base_passive_amount as i64),
            ),
            ("evoke_amount", Value::Int(o.evoke_amount as i64)),
            (
                "f",
                if orbs::is_listed(o.id) {
                    Value::obj::<&str>([])
                } else {
                    Value::Null
                },
            ),
            ("id", Value::str(o.id.java_id())),
            ("passive_amount", Value::Int(o.passive_amount as i64)),
        ])
    }

    pub fn orbs(&self, os: &[Orb]) -> Value {
        Value::Arr(os.iter().map(|o| self.orb(o)).collect())
    }

    /// A stance record (canonical_state.md §9.5): the class's id and its private fields (no
    /// stance class has one). `f` is `null` for a class the export does not list (§13).
    pub fn stance(&self, id: StanceId) -> Value {
        Value::obj([
            (
                "f",
                if stances::is_listed(id) {
                    Value::obj::<&str>([])
                } else {
                    Value::Null
                },
            ),
            ("id", Value::str(id.java_id())),
        ])
    }

    /// An action record (§10); cosmetic placeholders are `{"class"}` only.
    pub fn action(&self, a: &Action) -> Value {
        let Some(b) = a.base() else {
            return Value::obj([("class", Value::str(a.class()))]);
        };
        let f = a.f(self).expect("non-cosmetic actions have f");
        Value::obj([
            (
                "action_type",
                Value::opt(b.action_type, |t| Value::str(t.java_name())),
            ),
            ("amount", Value::Int(b.amount as i64)),
            ("class", Value::str(a.class())),
            (
                "damage_type",
                Value::opt(b.damage_type, |t| Value::str(t.java_name())),
            ),
            ("duration", Value::f32(b.duration)),
            ("f", Value::obj(f)),
            ("is_done", Value::Bool(b.is_done)),
            ("source", self.creature(b.source)),
            ("start_duration", Value::f32(b.start_duration)),
            ("target", self.creature(b.target)),
        ])
    }

    pub fn action_opt(&self, a: Option<&Action>) -> Value {
        Value::opt(a, |a| self.action(a))
    }
}

/// `orbsChanneledThisCombat` / `orbsChanneledThisTurn` (canonical_state.md §10): the list as an
/// object from an orb class's id to the list's orbs of that class, a class with none left out.
fn orb_counts(c: &OrbCounts) -> Value {
    Value::obj(
        OrbId::ALL
            .iter()
            .filter(|&&id| c.of(id) != 0)
            .map(|&id| (id.java_id(), Value::Int(c.of(id) as i64))),
    )
}

/// A creature reference at the current list positions (protocol.md §8); a pending monster (one a
/// queued `SpawnMonsterAction` or `SummonGremlinAction` holds before adding it to the list) is
/// `s<k>`, `k` its action's index among the queued actions of those two classes
/// (canonical_state.md §13).
pub fn creature_ref(g: &Game, c: Option<Creature>) -> Value {
    match c {
        None => Value::Null,
        Some(Creature::Player) => Value::str("p"),
        Some(Creature::Monster(m)) => match g.mons.position(m) {
            Some(k) => Value::Str(format!("m{k}")),
            None => Value::Str(format!(
                "s{}",
                pending_spawn(g, m)
                    .expect("a creature reference to a monster not in the room's list")
            )),
        },
    }
}

/// The index of the queued spawning action (`SpawnMonsterAction`, `SummonGremlinAction`) holding
/// `m` among the queued actions of those two classes (the current action, then `actions` in
/// order), if one holds it.
fn pending_spawn(g: &Game, m: MonRef) -> Option<usize> {
    let mut k = 0;
    for a in g.am.current.iter().chain(g.am.actions.iter()) {
        let held = match a {
            Action::SpawnMonster(s) => Some(s.m),
            Action::SummonGremlin(s) => s.m,
            _ => continue,
        };
        if held == Some(m) {
            return Some(k);
        }
        k += 1;
    }
    None
}

fn record_card(cx: &DumpCx<'_>, c: &Card, uuid: i64) -> Value {
    let multi = crate::actions::common::damage_all_enemies_action::int_list(cx, c.multi_damage);
    Value::obj([
        ("id", Value::str(c.id.java_id())),
        ("uuid", Value::Int(uuid)),
        ("upgraded", Value::Bool(c.upgraded)),
        ("times_upgraded", Value::Int(c.times_upgraded as i64)),
        ("misc", Value::Int(c.misc as i64)),
        ("cost", Value::Int(c.cost as i64)),
        ("cost_for_turn", Value::Int(c.cost_for_turn as i64)),
        ("is_cost_modified", Value::Bool(c.is_cost_modified)),
        (
            "is_cost_modified_for_turn",
            Value::Bool(c.is_cost_modified_for_turn),
        ),
        ("free_to_play_once", Value::Bool(c.free_to_play_once)),
        ("energy_on_use", Value::Int(c.energy_on_use as i64)),
        ("ignore_energy_on_use", Value::Bool(c.ignore_energy_on_use)),
        ("base_damage", Value::Int(c.base_damage as i64)),
        ("damage", Value::Int(c.damage as i64)),
        ("is_damage_modified", Value::Bool(c.is_damage_modified)),
        ("base_block", Value::Int(c.base_block as i64)),
        ("block", Value::Int(c.block as i64)),
        ("is_block_modified", Value::Bool(c.is_block_modified)),
        ("base_magic", Value::Int(c.base_magic as i64)),
        ("magic", Value::Int(c.magic as i64)),
        ("is_magic_modified", Value::Bool(c.is_magic_modified)),
        ("base_heal", Value::Int(c.base_heal as i64)),
        ("heal", Value::Int(c.heal as i64)),
        ("base_draw", Value::Int(c.base_draw as i64)),
        ("draw", Value::Int(c.draw as i64)),
        ("base_discard", Value::Int(c.base_discard as i64)),
        ("discard", Value::Int(c.discard as i64)),
        ("multi_damage", multi),
        ("is_multi_damage", Value::Bool(c.is_multi_damage)),
        ("damage_type", Value::str(c.damage_type.java_name())),
        (
            "damage_type_for_turn",
            Value::str(c.damage_type_for_turn.java_name()),
        ),
        ("target", Value::str(c.target.java_name())),
        ("exhaust", Value::Bool(c.exhaust)),
        ("exhaust_on_use_once", Value::Bool(c.exhaust_on_use_once)),
        ("exhaust_on_fire", Value::Bool(c.exhaust_on_fire)),
        ("is_ethereal", Value::Bool(c.is_ethereal)),
        ("retain", Value::Bool(c.retain)),
        ("self_retain", Value::Bool(c.self_retain)),
        ("is_innate", Value::Bool(c.is_innate)),
        ("purge_on_use", Value::Bool(c.purge_on_use)),
        ("dont_trigger_on_use", Value::Bool(c.dont_trigger_on_use)),
        ("is_in_autoplay", Value::Bool(c.is_in_autoplay)),
        ("return_to_hand", Value::Bool(c.return_to_hand)),
        ("shuffle_back", Value::Bool(c.shuffle_back)),
        ("in_bottle_flame", Value::Bool(c.in_bottle_flame)),
        ("in_bottle_lightning", Value::Bool(c.in_bottle_lightning)),
        ("in_bottle_tornado", Value::Bool(c.in_bottle_tornado)),
        // No card class has a private field: `{}` for a class `canonical_fields` declares, and
        // `null` for an id without a class in the list (§13: a class the export does not list,
        // for which the oracle writes `null` and warns `unported:<class>`).
        (
            "f",
            if abstract_card::is_listed(c.id) {
                Value::obj::<&str>([])
            } else {
                Value::Null
            },
        ),
    ])
}

fn relic_record(cx: &DumpCx<'_>, r: &Relic) -> Value {
    debug_assert!(
        relics::data_matches(r.id, &r.data),
        "relic f does not match its declaration: {:?} holds {:?}",
        r.id,
        r.data
    );
    let mut rec = vec![
        ("counter", Value::Int(r.counter as i64)),
        (
            "equip",
            // R-RELIC's state, derived from isDone (Relic::equip).
            Value::str(match r.equip() {
                EquipState::Done => "done",
                EquipState::Pending => "pending",
            }),
        ),
        // `null` for an id without a class in the list (§13, as a card's `f`).
        (
            "f",
            if relics::is_listed(r.id) {
                relics::dump_f(&r.data, cx)
            } else {
                Value::Null
            },
        ),
        ("grayscale", Value::Bool(r.grayscale)),
        ("id", Value::str(r.id.java_id())),
        ("used_up", Value::Bool(r.used_up)),
    ];
    // The sparse key (canonical_state.md §9.3): `pulse` is logic for Emotion Chip, "HP was lost
    // since the last turn start" (J:relics/EmotionChip.java:22-26, 30-36, 42), and is written
    // for that class alone, when true. Every other record has the bytes it always had (Slaver's
    // Collar's flag, the other logic reader, stays outside the dump: §9.3).
    if relic_pulse_is_dumped(r.id) && r.pulse {
        rec.push(("pulse", Value::Bool(true)));
    }
    Value::obj(rec)
}

/// Whether the relic record writes `pulse` for a relic of class `id` (canonical_state.md §9.3):
/// Emotion Chip alone, compared by id as the oracle's writer compares `relicId`.
pub const fn relic_pulse_is_dumped(id: RelicId) -> bool {
    matches!(id, RelicId::EmotionChip)
}

/// The five encounters whose monsters are placed with unseeded `MathUtils` (DESIGN V28).
fn mathutils_positioned(e: Option<EncounterId>) -> bool {
    matches!(
        e,
        Some(
            EncounterId::ExordiumThugs
                | EncounterId::ExordiumWildlife
                | EncounterId::Byrds3
                | EncounterId::Byrds4
                | EncounterId::ChosenAndByrds
        )
    )
}

fn monster_record(cx: &DumpCx<'_>, m: &Monster) -> Value {
    let masked = m.c.is_dying || m.c.is_dead;
    let mask = |v: Value| if masked { Value::Null } else { v };
    let draw_x =
        if m.c.is_escaping || m.escaped || mathutils_positioned(cx.g.last_combat_metric_key) {
            Value::Null
        } else {
            Value::f32(m.c.draw_x)
        };
    Value::obj([
        ("id", Value::str(m.id.java_id())),
        ("type", Value::str(m.ty.java_name())),
        ("hp", Value::Int(m.c.hp as i64)),
        ("max_hp", Value::Int(m.c.max_hp as i64)),
        ("block", Value::Int(m.c.block as i64)),
        ("is_dying", Value::Bool(m.c.is_dying)),
        ("is_dead", Value::Bool(m.c.is_dead)),
        ("half_dead", Value::Bool(m.c.half_dead)),
        ("is_escaping", Value::Bool(m.c.is_escaping)),
        ("escaped", Value::Bool(m.escaped)),
        ("escape_next", Value::Bool(m.escape_next)),
        ("cannot_escape", Value::Bool(m.cannot_escape)),
        ("pending_death", Value::Bool(m.pending_death())),
        ("pending_escape", Value::Bool(m.pending_escape())),
        (
            "last_damage_taken",
            Value::Int(m.c.last_damage_taken as i64),
        ),
        ("next_move", Value::Int(m.next_move as i64)),
        (
            "move",
            Value::opt(m.move_, |mv| {
                Value::obj([
                    ("base_damage", Value::Int(mv.base_damage as i64)),
                    ("intent", Value::str(mv.intent.java_name())),
                    ("is_multi_damage", Value::Bool(mv.is_multi_damage)),
                    ("multiplier", Value::Int(mv.multiplier as i64)),
                    ("next_move", Value::Int(mv.next_move as i64)),
                ])
            }),
        ),
        (
            "move_history",
            Value::Arr(
                m.move_history
                    .iter()
                    .map(|&b| Value::Int(b as i64))
                    .collect(),
            ),
        ),
        ("intent", mask(Value::str(m.intent.java_name()))),
        ("intent_dmg", mask(Value::Int(m.intent_dmg as i64))),
        (
            "intent_base_dmg",
            mask(Value::Int(m.intent_base_dmg as i64)),
        ),
        (
            "intent_multi_amt",
            mask(Value::Int(m.intent_multi_amt as i64)),
        ),
        ("is_multi_dmg", mask(Value::Bool(m.is_multi_dmg))),
        (
            "damage",
            Value::Arr(m.damage.iter().map(|d| cx.damage_info(d)).collect()),
        ),
        ("powers", cx.powers(&m.c.powers)),
        ("draw_x", draw_x),
        ("f", {
            debug_assert!(
                monsters::ai_matches(m.id, &m.ai),
                "monster f does not match its class: {:?} holds {:?}",
                m.id,
                m.ai
            );
            monsters::dump_f(&m.ai, cx)
        }),
    ])
}

fn card_queue_item(cx: &DumpCx<'_>, q: &CardQueueItem) -> Value {
    Value::obj([
        ("autoplay", Value::Bool(q.autoplay_card)),
        ("card", cx.card_opt(q.card)),
        ("energy_on_use", Value::Int(q.energy_on_use as i64)),
        ("ignore_energy_total", Value::Bool(q.ignore_energy_total)),
        ("is_end_turn_autoplay", Value::Bool(q.is_end_turn_auto_play)),
        ("monster", cx.creature(q.monster.map(Creature::Monster))),
        ("random_target", Value::Bool(q.random_target)),
    ])
}

fn effect_record(cx: &DumpCx<'_>, e: Effect) -> Value {
    let f = match e {
        Effect::BattleStart => Value::obj::<&str>([]),
        Effect::ExhaustCard { c } => Value::obj([("c", cx.card(c))]),
        Effect::ShowCardAndAddToDiscard { card } => Value::obj([("card", cx.card(card))]),
        Effect::ShowCardAndAddToDrawPile {
            card,
            random_spot,
            card_offset,
        } => Value::obj([
            ("card", cx.card(card)),
            ("randomSpot", Value::Bool(random_spot)),
            ("cardOffset", Value::Bool(card_offset)),
        ]),
        // A done effect is never recorded (`effects` below; canonical_state.md §11), so `done`
        // has no field: `converge` is written on the negated path only (always false here).
        Effect::FastCardObtain { card, .. } => Value::obj([("card", cx.card(card))]),
        Effect::ShowCardAndObtain { card, converge, .. } => {
            Value::obj([("card", cx.card(card)), ("converge", Value::Bool(converge))])
        }
        // A `potion` field (canonical_state.md §13): `{id}`. IMMEDIATE, so never pending at a
        // decision.
        Effect::ObtainPotion { potion } => {
            Value::obj([("potion", Value::obj([("id", Value::str(potion.java_id()))]))])
        }
        // The rest site's PROCESS effects (format 2, track F, decides their record; the fields
        // here are the declared ones, `duration` a countdown).
        Effect::CampfireSleep {
            duration,
            has_healed,
            heal_amount,
        } => Value::obj([
            ("duration", Value::f32(f32::from_bits(duration))),
            ("hasHealed", Value::Bool(has_healed)),
            ("healAmount", Value::Int(heal_amount as i64)),
        ]),
        Effect::CampfireSmith {
            duration,
            opened_screen,
        }
        | Effect::CampfireToke {
            duration,
            opened_screen,
        } => Value::obj([
            ("duration", Value::f32(f32::from_bits(duration))),
            ("openedScreen", Value::Bool(opened_screen)),
        ]),
        Effect::CampfireLift {
            duration,
            has_trained,
        } => Value::obj([
            ("duration", Value::f32(f32::from_bits(duration))),
            ("hasTrained", Value::Bool(has_trained)),
        ]),
        Effect::CampfireDig { duration, has_dug } => Value::obj([
            ("duration", Value::f32(f32::from_bits(duration))),
            ("hasDug", Value::Bool(has_dug)),
        ]),
        // The final act's PROCESS effects: Q waits for both, so no decision records them.
        Effect::CampfireRecall {
            duration,
            has_recalled,
        } => Value::obj([
            ("duration", Value::f32(f32::from_bits(duration))),
            ("hasRecalled", Value::Bool(has_recalled)),
        ]),
        Effect::ObtainKey { duration, key } => Value::obj([
            ("duration", Value::f32(f32::from_bits(duration))),
            ("keyColor", Value::str(key.java_name())),
        ]),
    };
    Value::obj([("class", Value::str(e.java_class())), ("f", f)])
}

/// Traversal steps 2–10 (canonical_state.md §5.1): every located or held card, in order.
fn visit_located_and_held(g: &Game, v: &mut dyn FnMut(CardRef)) {
    for pile in [
        &g.player.hand,
        &g.player.draw,
        &g.player.discard,
        &g.player.exhaust,
        &g.player.limbo,
    ] {
        for &c in pile {
            v(c);
        }
    }
    if let Some(c) = g.player.card_in_use {
        v(c);
    }
    if let Some(a) = &g.am.current {
        a.visit_cards(g, v);
    }
    for a in &g.am.actions {
        a.visit_cards(g, v);
    }
    for a in &g.am.pre_turn_actions {
        a.visit_cards(g, v);
    }
    for q in &g.am.card_queue {
        if let Some(c) = q.card {
            v(c);
        }
    }
    for &c in &g.am.cards_played_this_turn {
        v(c);
    }
    for &c in &g.am.cards_played_this_combat {
        v(c);
    }
    if let Some(c) = g.am.last_card {
        v(c);
    }
    // 7. the player's powers in list order, then each monster in list order: its `f`, then
    // its powers (their card-valued `f` fields, in declaration order: StasisPower's `card`).
    for &p in &g.player.c.powers {
        powers::visit_f_cards(&g.powers[p].data, v);
    }
    for m in &g.mons.list {
        monsters::visit_f_cards(&m.ai, v);
        for &p in &m.c.powers {
            powers::visit_f_cards(&g.powers[p].data, v);
        }
    }
    // 8. the relics' card-valued fields, in relic order: a Bottled relic's `card` once the card
    // has left the master deck (`DeckCard::Held`; in the deck, step 1 reached it). The reward
    // cards (the room's and the combat reward screen's card items) and the event's cards are
    // format-2 holders: steps 9 and 9b below.
    for i in 0..g.player.relics.len() {
        if let Some(c) = relics::deck_card(g, i).held() {
            v(c);
        }
    }
    // 9. screen holders, while their screen is current (canonical_state.md §6 `ui`): the
    // selected cards of the hand select and of the grid, the card reward screen's reward group
    // and discovery card.
    match g.ui.screen {
        CurrentScreen::HandSelect => {
            for &c in &g.ui.hand_select.selected {
                v(c);
            }
        }
        CurrentScreen::Grid => {
            for &c in &g.ui.grid.selected {
                v(c);
            }
            // Then a `targetGroup` that is no pile (canonical_state.md §5.1 step 9): a group of
            // combat cards (Secret Technique/Weapon), or the confirmation grid's new cards (a
            // master-deck group's cards were reached at step 1). At most one is set.
            if g.ui.grid.group_target {
                for &c in &g.ui.grid.group {
                    v(c);
                }
            }
            if let Some(a) = &g.ui.grid.arena_target {
                for &c in a {
                    v(c);
                }
            }
        }
        CurrentScreen::CardReward => {
            for &c in &g.ui.card_reward.reward_group {
                v(c);
            }
            if let Some(c) = g.ui.card_reward.discovery_card {
                v(c);
            }
        }
        // Format 2: `combatRewardScreen.rewards[*].cards` in list order (canonical_state.md
        // §5.1 step 9).
        CurrentScreen::CombatReward if FORMAT2 => {
            for it in &g.ui.combat_reward.rewards {
                for &c in &it.cards {
                    v(c);
                }
            }
        }
        // Format 2: `shopScreen.coloredCards` then `colorlessCards` (canonical_state.md §5.1
        // step 9).
        CurrentScreen::Shop if FORMAT2 => {
            let s = &g.ui.shop_screen;
            for c in s.colored_cards.iter().chain(&s.colorless_cards) {
                v(c.card);
            }
        }
        _ => {}
    }
    // 9b. format 2, the room's holders: `room.rewards[*].cards` in list order (every item), then
    // `room.event`'s card-valued fields (a curse made in the constructor, Match and Keep's board,
    // Bonfire's `offeredCard`) in declaration order (canonical_state.md §5.1 step 9b;
    // `Canon.roomHolders`).
    if FORMAT2 {
        for it in &g.room.rewards {
            for &c in &it.cards {
                v(c);
            }
        }
        crate::events::held_cards(g, v);
    }
    // 10. the effects' cards, done effects skipped as their records are (canonical_state.md
    // §11): a card only a done effect holds (an Omamori-negated curse) is not reached.
    for l in [
        &g.fx.top_level,
        &g.fx.top_level_queue,
        &g.fx.list,
        &g.fx.queue,
    ] {
        for e in l.iter().filter(|e| !e.is_done()) {
            if let Some(c) = e.card() {
                v(c);
            }
        }
    }
}

/// The canonical state at a dump point, updating `registry` as the contract's dump points do
/// (canonical_state.md §5.4): (1) orphans are the registry members neither located nor held,
/// (2) the state has them appended to the traversal, (3) every card now in a pile joins the
/// registry.
pub fn dump(g: &Game, registry: &mut OrphanRegistry) -> Value {
    registry.enter_epoch(g);
    let (o, orphans) = Ordinals::with_orphans(g, registry);
    let mut cards = Vec::with_capacity(o.keys.len());
    let cx = DumpCx {
        g,
        ord: o.ord,
        uuids: o.uuids,
    };
    for &k in &o.keys {
        let c = card_of(g, k);
        cards.push(record_card(&cx, c, cx.uuids[&c.uuid]));
    }
    let state = build(&cx, cards, &orphans);
    registry.join_piles(g);
    state
}

/// The card table's numbering at a dump point (canonical_state.md §5): the ordinal of each card
/// object, by the traversal's first-seen order (master deck, located and held cards, orphans),
/// and each card's uuid class. It is the numbering [`dump`] writes at the same point, so a
/// reader of the live game can name cards by the state's ordinals without building the state.
pub struct Ordinals {
    keys: Vec<CardKey>,
    ord: BTreeMap<u32, usize>,
    uuids: BTreeMap<u32, i64>,
}

impl Ordinals {
    /// The numbering of the dump point `g` is at, `registry` being the episode's: as it was
    /// before this point's dump, or after it (or after [`OrphanRegistry::observe`]); the cards
    /// a dump point adds to the registry are in a pile, so never orphans of the same point.
    pub fn of(g: &Game, registry: &OrphanRegistry) -> Ordinals {
        Self::with_orphans(g, registry).0
    }

    fn with_orphans(g: &Game, registry: &OrphanRegistry) -> (Ordinals, Vec<CardRef>) {
        // Step 1 (master deck), then 2–10, then 11 (orphans).
        let mut keys: Vec<CardKey> = Vec::new();
        let mut ord: BTreeMap<u32, usize> = BTreeMap::new();
        let add =
            |g: &Game, k: CardKey, keys: &mut Vec<CardKey>, ord: &mut BTreeMap<u32, usize>| {
                let uid = card_of(g, k).uid;
                if let std::collections::btree_map::Entry::Vacant(e) = ord.entry(uid) {
                    e.insert(keys.len());
                    keys.push(k);
                }
            };
        for i in 0..g.player.master_deck.len() {
            add(g, CardKey::Master(i), &mut keys, &mut ord);
        }
        let mut reached: Vec<CardRef> = Vec::new();
        visit_located_and_held(g, &mut |c| reached.push(c));
        for &c in &reached {
            add(g, CardKey::Arena(c), &mut keys, &mut ord);
        }
        let mut is_reached = vec![false; g.cards.len()];
        for &c in &reached {
            if let Some(i) = arena_slot(g, c) {
                is_reached[i] = true;
            }
        }
        // A registry of another combat epoch is the empty one the dump point starts.
        let members: &[CardRef] = if registry.epoch == Some(g.mons.combat_epoch) {
            &registry.members
        } else {
            &[]
        };
        let orphans: Vec<CardRef> = members
            .iter()
            .copied()
            .filter(|&c| !arena_slot(g, c).is_some_and(|i| is_reached[i]))
            .collect();
        for &c in &orphans {
            add(g, CardKey::Arena(c), &mut keys, &mut ord);
        }
        // uuid classes: renumbered in ordinal order (§5.2), before any record is built (a `uuid`
        // field reads them, §13).
        let mut uuids: BTreeMap<u32, i64> = BTreeMap::new();
        for &k in &keys {
            let n = uuids.len() as i64;
            uuids.entry(card_of(g, k).uuid).or_insert(n);
        }
        (Ordinals { keys, ord, uuids }, orphans)
    }

    /// How many cards the table holds.
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// The card object of ordinal `i`.
    pub fn card<'g>(&self, g: &'g Game, i: usize) -> &'g Card {
        card_of(g, self.keys[i])
    }

    /// The ordinal of the card object with `uid`, if the table holds it.
    pub fn of_uid(&self, uid: u32) -> Option<usize> {
        self.ord.get(&uid).copied()
    }

    /// The ordinal of an arena card, if the table holds it.
    pub fn of_card(&self, g: &Game, c: CardRef) -> Option<usize> {
        self.of_uid(g.cards[c].uid)
    }

    /// The uuid class of the cards holding `uuid` (§5.2), or -1 when no card of the table does.
    pub fn uuid_class(&self, uuid: u32) -> i64 {
        self.uuids.get(&uuid).copied().unwrap_or(-1)
    }

    /// The serialisation context of this numbering: a reader writes one part of the state (an
    /// event's `f`) as [`dump`] at the same point writes it, without the whole dump.
    pub fn dump_cx<'g>(&self, g: &'g Game) -> DumpCx<'g> {
        DumpCx {
            g,
            ord: self.ord.clone(),
            uuids: self.uuids.clone(),
        }
    }
}

/// The canonical state with a fresh (empty) orphan registry: deterministic, for uses outside
/// the protocol's dump points (DESIGN §9.3; canonical_state.md §5.4 last bullet).
pub fn dump_fresh(g: &Game) -> Value {
    dump(g, &mut OrphanRegistry::new())
}

fn build(cx: &DumpCx<'_>, cards: Vec<Value>, orphans: &[CardRef]) -> Value {
    let g = cx.g;
    let p = &g.player;
    let mut player = vec![
        ("hp", Value::Int(p.c.hp as i64)),
        ("max_hp", Value::Int(p.c.max_hp as i64)),
        ("block", Value::Int(p.c.block as i64)),
        ("gold", Value::Int(p.c.gold as i64)),
        ("energy", Value::Int(p.energy as i64)),
        ("energy_recharge", Value::Int(p.energy_recharge as i64)),
        ("energy_master", Value::Int(p.energy_master as i64)),
        ("master_hand_size", Value::Int(p.master_hand_size as i64)),
        ("game_hand_size", Value::Int(p.game_hand_size as i64)),
        ("potion_slots", Value::Int(p.potion_slots as i64)),
        ("is_dead", Value::Bool(p.c.is_dead)),
        ("pending_escape", Value::Bool(p.c.is_escaping)),
        ("end_turn_queued", Value::Bool(p.end_turn_queued)),
        ("is_ending_turn", Value::Bool(p.is_ending_turn)),
        ("is_bloodied", Value::Bool(p.c.is_bloodied)),
        (
            "last_damage_taken",
            Value::Int(p.c.last_damage_taken as i64),
        ),
        (
            "damaged_this_combat",
            Value::Int(p.damaged_this_combat as i64),
        ),
        (
            "cards_played_this_turn",
            Value::Int(p.cards_played_this_turn as i64),
        ),
        (
            "draw_x",
            if g.room.smoked {
                Value::Null
            } else {
                Value::f32(p.c.draw_x)
            },
        ),
        ("flip_horizontal", Value::Bool(p.c.flip_horizontal)),
        ("powers", cx.powers(&p.c.powers)),
        (
            "relics",
            Value::Arr(p.relics.iter().map(|r| relic_record(cx, r)).collect()),
        ),
        (
            "potions",
            Value::Arr(
                p.potions
                    .iter()
                    .map(|s| {
                        Value::opt(s.as_ref(), |p| {
                            Value::obj([("id", Value::str(p.id.java_id()))])
                        })
                    })
                    .collect(),
            ),
        ),
        (
            "master_deck",
            Value::Arr(
                p.master_deck
                    .iter()
                    .map(|c| Value::Int(*cx.ord.get(&c.uid).expect("master card visited") as i64))
                    .collect(),
            ),
        ),
        ("hand", cx.cards(&p.hand)),
        ("draw", cx.cards(&p.draw)),
        ("discard", cx.cards(&p.discard)),
        ("exhaust", cx.cards(&p.exhaust)),
        ("limbo", cx.cards(&p.limbo)),
        ("card_in_use", cx.card_opt(p.card_in_use)),
    ];
    // The sparse keys (canonical_state.md §8): the state the Ironclad never has. Each is written
    // only when its value is not the default (no slot, 0, 0, Neutral), so a state without it
    // has the bytes it always had.
    if !p.orbs.is_empty() {
        player.push(("orbs", cx.orbs(p.orbs.as_slice())));
    }
    if p.max_orbs != 0 {
        player.push(("max_orbs", Value::Int(p.max_orbs as i64)));
    }
    if p.master_max_orbs != 0 {
        player.push(("master_max_orbs", Value::Int(p.master_max_orbs as i64)));
    }
    if !p.stance.is_neutral() {
        player.push(("stance", cx.stance(p.stance.id())));
    }
    let player = Value::obj(player);
    let monsters = Value::Arr(g.mons.list.iter().map(|m| monster_record(cx, m)).collect());
    let am = &g.am;
    let mut am_v = vec![
        ("phase", Value::str(am.phase.java_name())),
        ("has_control", Value::Bool(am.has_control)),
        ("turn_has_ended", Value::Bool(am.turn_has_ended)),
        ("using_card", Value::Bool(am.using_card)),
        (
            "monster_attacks_queued",
            Value::Bool(am.monster_attacks_queued),
        ),
        ("turn", Value::Int(am.turn as i64)),
        (
            "total_discarded_this_turn",
            Value::Int(am.total_discarded_this_turn as i64),
        ),
        (
            "damage_received_this_turn",
            Value::Int(am.damage_received_this_turn as i64),
        ),
        (
            "damage_received_this_combat",
            Value::Int(am.damage_received_this_combat as i64),
        ),
        (
            "hp_loss_this_combat",
            Value::Int(am.hp_loss_this_combat as i64),
        ),
        (
            "player_hp_last_turn",
            Value::Int(am.player_hp_last_turn as i64),
        ),
        (
            "energy_gained_this_combat",
            Value::Int(am.energy_gained_this_combat as i64),
        ),
        ("current", cx.action_opt(am.current.as_ref())),
        ("previous", Value::opt(am.previous, Value::str)),
        (
            "actions",
            Value::Arr(am.actions.iter().map(|a| cx.action(a)).collect()),
        ),
        (
            "pre_turn_actions",
            Value::Arr(am.pre_turn_actions.iter().map(|a| cx.action(a)).collect()),
        ),
        (
            "card_queue",
            Value::Arr(
                am.card_queue
                    .iter()
                    .map(|q| card_queue_item(cx, q))
                    .collect(),
            ),
        ),
        (
            "monster_queue",
            Value::Arr(
                am.monster_queue
                    .iter()
                    .map(|&m| cx.creature(Some(Creature::Monster(m))))
                    .collect(),
            ),
        ),
        (
            "cards_played_this_turn",
            cx.cards(&am.cards_played_this_turn),
        ),
        (
            "cards_played_this_combat",
            cx.cards(&am.cards_played_this_combat),
        ),
        ("last_card", cx.card_opt(am.last_card)),
    ];
    // The sparse keys (canonical_state.md §10), as the player's: written only when not empty or 0.
    if !am.orbs_channeled_this_combat.is_empty() {
        am_v.push((
            "orbs_channeled_this_combat",
            orb_counts(&am.orbs_channeled_this_combat),
        ));
    }
    if !am.orbs_channeled_this_turn.is_empty() {
        am_v.push((
            "orbs_channeled_this_turn",
            orb_counts(&am.orbs_channeled_this_turn),
        ));
    }
    if am.unique_stances_this_combat.iter().any(|&n| n != 0) {
        am_v.push((
            "unique_stances_this_combat",
            Value::obj(
                StanceId::ALL
                    .iter()
                    .filter(|&&id| am.unique_stances_this_combat[id.index()] != 0)
                    .map(|&id| {
                        (
                            id.java_id(),
                            Value::Int(am.unique_stances_this_combat[id.index()] as i64),
                        )
                    }),
            ),
        ));
    }
    if am.mantra_gained != 0 {
        am_v.push(("mantra_gained", Value::Int(am.mantra_gained as i64)));
    }
    let am_v = Value::obj(am_v);
    // Done effects are not state (canonical_state.md §11): an effect created done (an
    // Omamori-negated obtain, `Effect::is_done`) has no logic left and leaves at its list's next
    // effects-stage visit, which Java's frames can reach before a decision Rust exposes one pass
    // earlier (the boss chest's Proceed pop-out after Astrolabe's transform), so neither side
    // records it.
    let fx = &g.fx;
    let list = |l: &[Effect]| {
        Value::Arr(
            l.iter()
                .filter(|e| !e.is_done())
                .map(|&e| effect_record(cx, e))
                .collect(),
        )
    };
    let effects = Value::obj([
        ("list", list(&fx.list)),
        ("queue", list(&fx.queue)),
        ("top_level", list(&fx.top_level)),
        ("top_level_queue", list(&fx.top_level_queue)),
    ]);
    let stream = |r: &crate::rng::StsRandom| {
        let (s0, s1) = r.state();
        Value::Arr(vec![
            Value::Int(s0),
            Value::Int(s1),
            Value::Int(r.counter as i64),
        ])
    };
    let mut rng: Vec<(&str, Value)> = Stream::ALL
        .iter()
        .map(|&s| (s.java_name(), stream(g.rng.get(s))))
        .collect();
    if FORMAT2 {
        // canonical_state.md §7 (format 2): the pity counters moved to `run`; `NeowEvent.rng` is
        // null until Neow's `blessing()` builds it.
        rng.push(("neowRng", Value::opt(g.rng.neow.as_ref(), stream)));
    } else {
        rng.push((
            "card_blizz_randomizer",
            Value::Int(g.rng.card_blizz_randomizer as i64),
        ));
        rng.push((
            "blizzard_potion_mod",
            Value::Int(g.rng.blizzard_potion_mod as i64),
        ));
    }
    let mut room = vec![
        ("class", Value::str(g.room.class.java_class())),
        ("phase", Value::str(g.room.phase.java_name())),
        ("is_battle_over", Value::Bool(g.room.is_battle_over)),
        ("cannot_lose", Value::Bool(g.room.cannot_lose)),
        ("skip_monster_turn", Value::Bool(g.room.skip_monster_turn)),
        ("smoked", Value::Bool(g.room.smoked)),
        ("mugged", Value::Bool(g.room.mugged)),
        (
            "combat_start_pending",
            Value::Bool(g.room.combat_start_pending),
        ),
    ];
    if FORMAT2 {
        // canonical_state.md §6 `room` (format 2): the four flags every room has, the rewards
        // (traversal step 9b) and, by the room's class, its event, chest, shop or campfire.
        room.push(("elite_trigger", Value::Bool(g.room.elite_trigger)));
        room.push(("combat_event", Value::Bool(g.room.combat_event)));
        room.push(("reward_allowed", Value::Bool(room_reward_allowed(g))));
        room.push(("reward_time", Value::Bool(g.room.reward_time)));
        room.push(("rewards", rewards_record(cx)));
        if let Some(e) = room_event_record(cx) {
            room.push(("event", e));
        }
        if let Some(c) = room_chest_record(cx) {
            room.push(("chest", c));
            if let Some(chose) = room_chose_relic(g) {
                room.push(("chose_relic", Value::Bool(chose)));
            }
        }
        if let Some(sh) = room_shop_record(cx) {
            room.push(("shop", sh));
        }
        if let Some(c) = room_campfire_record(cx) {
            room.push(("campfire", c));
        }
    }
    let room = Value::obj(room);
    let mut ui = vec![
        ("end_turn_enabled", Value::Bool(g.ui.end_turn_enabled)),
        ("is_screen_up", Value::Bool(g.ui.is_screen_up)),
        (
            "previous_screen",
            Value::opt(g.ui.previous_screen, |s| Value::str(s.java_name())),
        ),
        ("screen", Value::str(g.ui.screen.java_name())),
    ];
    if FORMAT2 {
        // canonical_state.md §6 `ui` (format 2): `overlayMenu.proceedButton.callingBellCheck`,
        // the once-per-act "skip these relics?" tip's flag (J:ui/buttons/ProceedButton.java:55,
        // set at :65, read and cleared at :153-159 and :263-269): logic state a later Proceed
        // click reads.
        ui.push((
            "calling_bell_check",
            Value::Bool(g.ui.proceed.calling_bell_check),
        ));
    }
    match g.ui.screen {
        CurrentScreen::HandSelect => ui.push(("hand_select", hand_select_record(cx))),
        CurrentScreen::Grid => ui.push(("grid", grid_record(cx))),
        CurrentScreen::CardReward => ui.push(("card_reward", card_reward_record(cx))),
        // The M3 screens (canonical_state.md §6 `ui`, format 2).
        CurrentScreen::CombatReward if FORMAT2 => {
            ui.push(("combat_reward", combat_reward_record(cx)))
        }
        CurrentScreen::BossReward if FORMAT2 => ui.push(("boss_relic", boss_relic_record(cx))),
        CurrentScreen::Map if FORMAT2 => ui.push(("map", map_record(cx))),
        CurrentScreen::Shop if FORMAT2 => ui.push(("shop", shop_record(cx))),
        _ => {}
    }
    let ui = Value::obj(ui);
    let mut run = vec![
        ("act", Value::Int(g.act_num as i64)),
        ("ascension", Value::Int(g.ascension_level as i64)),
        ("floor", Value::Int(g.floor_num as i64)),
    ];
    if FORMAT2 {
        // canonical_state.md §6 `run` (format 2): the map position and path, the lists and
        // pools, the pity counters, the purge cost, the `?` room's chances.
        let pair =
            |(x, y): (i32, i32)| Value::Arr(vec![Value::Int(x as i64), Value::Int(y as i64)]);
        let keys =
            |l: &[EncounterId]| Value::Arr(l.iter().map(|e| Value::str(e.java_id())).collect());
        let events =
            |l: &[EventId]| Value::Arr(l.iter().map(|e| Value::str(e.java_id())).collect());
        let relics =
            |l: &[RelicId]| Value::Arr(l.iter().map(|r| Value::str(r.java_id())).collect());
        run.push(("first_room_chosen", Value::Bool(g.first_room_chosen)));
        run.push(("curr_map_node", pair(g.curr_map_node)));
        run.push((
            "path",
            Value::Arr(
                g.path_x
                    .iter()
                    .zip(&g.path_y)
                    .map(|(&x, &y)| pair((x, y)))
                    .collect(),
            ),
        ));
        run.push(("monster_list", keys(&g.monster_list)));
        run.push(("elite_monster_list", keys(&g.elite_monster_list)));
        run.push(("boss_list", keys(&g.boss_list)));
        run.push((
            "boss_key",
            Value::opt(g.boss_key, |e| Value::str(e.java_id())),
        ));
        run.push(("event_list", events(&g.event_list)));
        run.push(("shrine_list", events(&g.shrine_list)));
        run.push((
            "special_one_time_event_list",
            events(&g.special_one_time_event_list),
        ));
        run.push((
            "relic_pools",
            Value::obj([
                ("common", relics(&g.relic_pools.common)),
                ("uncommon", relics(&g.relic_pools.uncommon)),
                ("rare", relics(&g.relic_pools.rare)),
                ("shop", relics(&g.relic_pools.shop)),
                ("boss", relics(&g.relic_pools.boss)),
            ]),
        ));
        run.push((
            "relics_to_remove_on_start",
            relics(&g.relics_to_remove_on_start),
        ));
        run.push((
            "card_blizz_randomizer",
            Value::Int(g.rng.card_blizz_randomizer as i64),
        ));
        run.push((
            "blizzard_potion_mod",
            Value::Int(g.rng.blizzard_potion_mod as i64),
        ));
        run.push(("purge_cost", Value::Int(g.purge_cost as i64)));
        // `EventHelper`'s running `?`-room chances (J:helpers/EventHelper.java:79-82): state that
        // carries from one roll to the next within an act (`roll`, :90-196; reset per act,
        // :198-204), f32 bits (the Fable review's B1).
        let ch = g.event_chances;
        run.push((
            "event_chances",
            Value::obj([
                ("elite", Value::f32(ch.elite)),
                ("monster", Value::f32(ch.monster)),
                ("shop", Value::f32(ch.shop)),
                ("treasure", Value::f32(ch.treasure)),
            ]),
        ));
        // The final act (canonical_state.md §6 `run.final_act`): only while
        // `Settings.isFinalActAvailable`, so a run with it off dumps what it always did.
        if g.final_act.available {
            run.push(("final_act", final_act_record(g)));
        }
    }
    let run = Value::obj(run);
    Value::obj([
        ("am", am_v),
        ("cards", Value::Arr(cards)),
        ("effects", effects),
        ("format", Value::Int(FORMAT)),
        ("monsters", monsters),
        ("orphans", cx.cards(orphans)),
        ("player", player),
        ("rng", Value::obj(rng)),
        ("room", room),
        ("run", run),
        ("ui", ui),
    ])
}

/// `run.final_act` (format 2, canonical_state.md §6; the oracle's `Canon.finalAct`): the three
/// keys (`Settings.hasEmeraldKey`, `hasRubyKey`, `hasSapphireKey`) and the current map's nodes
/// whose `hasEmeraldKey` is set (`setEmeraldElite`'s burning elite, J:dungeons/
/// AbstractDungeon.java:544-561: public, the map shows it), as `[x, y]` in row then column order.
fn final_act_record(g: &Game) -> Value {
    let k = g.final_act;
    let nodes = g
        .map
        .rows()
        .iter()
        .flatten()
        .filter(|n| n.has_emerald_key)
        .map(|n| Value::Arr(vec![Value::Int(n.x as i64), Value::Int(n.y as i64)]))
        .collect();
    Value::obj([
        ("emerald_nodes", Value::Arr(nodes)),
        ("has_emerald_key", Value::Bool(k.emerald)),
        ("has_ruby_key", Value::Bool(k.ruby)),
        ("has_sapphire_key", Value::Bool(k.sapphire)),
    ])
}

// ---------------------------------------------------------------------------------------------
// Format 2: the room's objects and the M3 screens (canonical_state.md §6). Each hook is written
// by the track that owns the Rust struct (the M3 plan "Shared interfaces"), following the contract
// text; until it lands the hook writes the value an untouched room or screen has.

/// `room.reward_allowed` (`AbstractRoom.rewardAllowed`, true until `endBattle`'s escape or an
/// event clears it).
fn room_reward_allowed(g: &Game) -> bool {
    g.room.reward_allowed
}

/// `room.rewards` (format 2): every `RewardItem` of the room, traversal step 9b.
fn rewards_record(cx: &DumpCx<'_>) -> Value {
    reward_items(cx, &cx.g.room.rewards, true)
}

/// The reward item records of a list (canonical_state.md §6 "Reward item record"; the oracle's
/// `Canon.rewards`): `cards` is null for a non-card item (Java's list is null), `relic_link` the
/// index in the same list of the item's key-pair partner (`RewardItem::relic_link`, the
/// partner's `room.rewards` index: its position in the room's list, `room`, or the position of
/// the screen's item that copies it), null without a partner or when the list does not hold it.
fn reward_items(cx: &DumpCx<'_>, items: &[RewardItem], room: bool) -> Value {
    let link = |it: &RewardItem| -> Value {
        let Some(l) = it.relic_link else {
            return Value::Null;
        };
        let k = if room {
            ((l as usize) < items.len()).then_some(l as usize)
        } else {
            items.iter().rposition(|o| o.room_slot == Some(l))
        };
        Value::opt(k, |k| Value::Int(k as i64))
    };
    Value::Arr(
        items
            .iter()
            .map(|it| {
                Value::obj([
                    ("bonus_gold", Value::Int(it.bonus_gold as i64)),
                    (
                        "cards",
                        if it.ty == RewardType::Card {
                            cx.cards(&it.cards)
                        } else {
                            Value::Null
                        },
                    ),
                    ("gold", Value::Int(it.gold_amt as i64)),
                    ("ignore_reward", Value::Bool(it.ignore_reward)),
                    ("is_done", Value::Bool(it.is_done)),
                    (
                        "potion",
                        Value::opt(it.potion.as_ref(), |p| Value::str(p.id.java_id())),
                    ),
                    (
                        "relic",
                        Value::opt(it.relic.as_ref(), |r| Value::str(r.id.java_id())),
                    ),
                    ("relic_link", link(it)),
                    ("type", Value::str(it.ty.java_name())),
                ])
            })
            .collect(),
    )
}

/// `room.event` (format 2): present while the room is an `EventRoom` or `NeowRoom`.
fn room_event_record(cx: &DumpCx<'_>) -> Option<Value> {
    let g = cx.g;
    if !matches!(g.room.class, RoomClass::EventRoom | RoomClass::NeowRoom) {
        return None;
    }
    // Java writes `"event": null` for an event room whose event is not built yet (never at a
    // decision: `onPlayerEntry` builds it in the transition) or that the content gate refused.
    Some(match g.room.event.as_deref() {
        Some(e) => crate::events::dump(e, cx),
        None => Value::Null,
    })
}

/// `room.chest` (format 2): present while the room is a `TreasureRoom` or `TreasureRoomBoss`.
fn room_chest_record(cx: &DumpCx<'_>) -> Option<Value> {
    let g = cx.g;
    if !matches!(
        g.room.class,
        RoomClass::TreasureRoom | RoomClass::TreasureRoomBoss
    ) {
        return None;
    }
    // Java writes `"chest": null` while the room has no chest yet (before `onPlayerEntry`).
    let Some(c) = &g.room.chest else {
        return Some(Value::Null);
    };
    let mut rec = vec![
        ("class", Value::str(c.kind.java_class())),
        ("common_chance", Value::Int(c.common_chance as i64)),
        ("cursed", Value::Bool(c.cursed)),
        ("gold_amt", Value::Int(c.gold_amt as i64)),
        ("gold_chance", Value::Int(c.gold_chance as i64)),
        ("gold_reward", Value::Bool(c.gold_reward)),
        ("is_open", Value::Bool(c.is_open)),
        ("rare_chance", Value::Int(c.rare_chance as i64)),
        (
            "relic_reward",
            Value::opt(c.relic_reward, |r| Value::str(r.java_name())),
        ),
        ("uncommon_chance", Value::Int(c.uncommon_chance as i64)),
    ];
    if c.kind == ChestKind::Boss {
        rec.push((
            "relics",
            Value::Arr(
                c.relics
                    .iter()
                    .map(|r| Value::str(r.id.java_id()))
                    .collect(),
            ),
        ));
    }
    Some(Value::obj(rec))
}

/// `room.chose_relic` (format 2): `TreasureRoomBoss.choseRelic`, beside its chest.
fn room_chose_relic(g: &Game) -> Option<bool> {
    (g.room.class == RoomClass::TreasureRoomBoss).then_some(g.room.chose_relic)
}

/// `room.shop` (format 2): present while the room is a `ShopRoom` (`Room::shop`):
/// `merchant` is `merchant != null`, `rarity_bonus` is `shopRarityBonus` (`Canon.java`'s
/// `ShopRoom` record).
fn room_shop_record(cx: &DumpCx<'_>) -> Option<Value> {
    let g = cx.g;
    if g.room.class != RoomClass::ShopRoom {
        return None;
    }
    let s = g
        .room
        .shop
        .as_ref()
        .expect("a ShopRoom holds its shop state");
    Some(Value::obj([
        ("merchant", Value::Bool(s.merchant.is_some())),
        ("rarity_bonus", Value::Int(s.shop_rarity_bonus as i64)),
    ]))
}

/// `room.campfire` (format 2): present while the room is a `RestRoom`.
fn room_campfire_record(cx: &DumpCx<'_>) -> Option<Value> {
    let g = cx.g;
    if g.room.class != RoomClass::RestRoom {
        return None;
    }
    // Java writes `"campfire": null` while the room has no `campfireUI` yet.
    let Some(c) = &g.room.campfire else {
        return Some(Value::Null);
    };
    Some(Value::obj([
        (
            "buttons",
            Value::Arr(
                c.buttons
                    .iter()
                    .map(|b| {
                        Value::obj([
                            ("class", Value::str(b.kind.java_class())),
                            ("usable", Value::Bool(b.usable)),
                        ])
                    })
                    .collect(),
            ),
        ),
        ("hidden", Value::Bool(c.hidden)),
        // Not `hideStuffTimer`: it only decides when `hidden` turns true, and runs on below zero
        // every frame Java spends in the room, frames the time-free engine does not all model
        // (canonical_state.md §6 `campfire`).
        ("something_selected", Value::Bool(c.something_selected)),
    ]))
}

/// `ui.combat_reward` (format 2): the reward screen's items and flags, present while
/// `screen == COMBAT_REWARD`.
fn combat_reward_record(cx: &DumpCx<'_>) -> Value {
    let s = &cx.g.ui.combat_reward;
    Value::obj([
        ("has_taken_all", Value::Bool(s.has_taken_all)),
        // `labelOverride != null`: Java's string is display text (the banner); logic reads only
        // whether it is set (`reopen`, J:screens/CombatRewardScreen.java:252), which is all the
        // engine keeps (canonical_state.md §6 `combat_reward`).
        ("label_override", Value::Bool(s.label_override)),
        ("mug", Value::Bool(s.mug)),
        ("rewards", reward_items(cx, &s.rewards, false)),
        ("smoke", Value::Bool(s.smoke)),
    ])
}

/// `ui.boss_relic` (format 2): present while `screen == BOSS_REWARD`.
fn boss_relic_record(cx: &DumpCx<'_>) -> Value {
    let s = &cx.g.ui.boss_relic;
    Value::obj([
        ("cancel_hidden", Value::Bool(s.cancel_hidden)),
        ("is_done", Value::Bool(s.is_done)),
        (
            "relics",
            Value::Arr(
                s.relics
                    .iter()
                    .map(|r| Value::str(r.id.java_id()))
                    .collect(),
            ),
        ),
    ])
}

/// `ui.map` (format 2): present while `screen == MAP`.
fn map_record(cx: &DumpCx<'_>) -> Value {
    let g = cx.g;
    Value::obj([
        ("at_boss", Value::Bool(g.map.at_boss)),
        ("dismissable", Value::Bool(g.ui.map_screen.dismissable)),
    ])
}

/// `ui.shop` (format 2): the shop screen's stock and prices, present while `screen == SHOP`
/// (`Canon.java`'s `shop()`): the two card lists as ordinals (traversal step 9) with their
/// prices beside them, the relic and potion slots (`{id, price, is_purchased}`; a slot is never
/// null here: `StoreRelic.relic`/`StorePotion.potion` are always set), `purgeAvailable` and the
/// static `actualPurgeCost`.
fn shop_record(cx: &DumpCx<'_>) -> Value {
    let s = &cx.g.ui.shop_screen;
    let refs = |l: &[crate::shop::shop_screen::ShopCard]| {
        cx.cards(&l.iter().map(|c| c.card).collect::<Vec<_>>())
    };
    let prices = |l: &[crate::shop::shop_screen::ShopCard]| {
        Value::Arr(l.iter().map(|c| Value::Int(c.price as i64)).collect())
    };
    Value::obj([
        ("actual_purge_cost", Value::Int(s.actual_purge_cost as i64)),
        ("colored_cards", refs(&s.colored_cards)),
        ("colorless_cards", refs(&s.colorless_cards)),
        (
            "potions",
            Value::Arr(
                s.potions
                    .iter()
                    .map(|p| {
                        Value::obj([
                            ("id", Value::str(p.potion.id.java_id())),
                            ("is_purchased", Value::Bool(p.is_purchased)),
                            ("price", Value::Int(p.price as i64)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "prices",
            Value::obj([
                ("colored", prices(&s.colored_cards)),
                ("colorless", prices(&s.colorless_cards)),
            ]),
        ),
        ("purge_available", Value::Bool(s.purge_available)),
        (
            "relics",
            Value::Arr(
                s.relics
                    .iter()
                    .map(|r| {
                        Value::obj([
                            ("id", Value::str(r.relic.id.java_id())),
                            ("is_purchased", Value::Bool(r.is_purchased)),
                            ("price", Value::Int(r.price as i64)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

/// `ui.hand_select` (canonical_state.md §6): the hand select's logic fields, present while
/// `screen == HAND_SELECT`.
fn hand_select_record(cx: &DumpCx<'_>) -> Value {
    let s = &cx.g.ui.hand_select;
    Value::obj([
        ("any_number", Value::Bool(s.any_number)),
        ("can_pick_zero", Value::Bool(s.can_pick_zero)),
        ("confirm_disabled", Value::Bool(s.button_disabled)),
        ("for_transform", Value::Bool(s.for_transform)),
        ("for_upgrade", Value::Bool(s.for_upgrade)),
        (
            "num_cards_to_select",
            Value::Int(s.num_cards_to_select as i64),
        ),
        ("selected", cx.cards(&s.selected)),
        ("up_to", Value::Bool(s.up_to)),
        ("were_cards_retrieved", Value::Bool(s.were_cards_retrieved)),
    ])
}

/// `ui.grid` (canonical_state.md §6): the grid select's logic fields, present while
/// `screen == GRID`.
fn grid_record(cx: &DumpCx<'_>) -> Value {
    let g = cx.g;
    let s = &g.ui.grid;
    let master = |idx: &[usize]| {
        Value::Arr(
            idx.iter()
                .map(|&i| cx.master_card_opt(Some(g.player.master_deck[i].uid)))
                .collect(),
        )
    };
    let target = match (s.target, &s.deck_target) {
        // A group of combat cards that is no pile: its cards (canonical_state.md §6 `grid`).
        (None, _) if s.group_target => cx.cards(&s.group),
        // A master-deck grid: the group's cards (canonical_state.md §6 `ui.grid.target`).
        (None, Some(d)) => master(d),
        // The confirmation grid's group of new cards.
        (None, None) => match &s.arena_target {
            Some(a) => cx.cards(a),
            None => Value::Null,
        },
        (Some(Pile::Hand), _) => Value::str("hand"),
        (Some(Pile::Draw), _) => Value::str("draw"),
        (Some(Pile::Discard), _) => Value::str("discard"),
        (Some(Pile::Exhaust), _) => Value::str("exhaust"),
        (Some(Pile::Limbo), _) => Value::str("limbo"),
    };
    let mut rec = vec![
        ("any_number", Value::Bool(s.any_number)),
        ("can_cancel", Value::Bool(s.can_cancel)),
        (
            "card_select_amount",
            Value::Int(s.card_select_amount as i64),
        ),
        ("confirm_disabled", Value::Bool(s.confirm_disabled)),
        ("confirm_hidden", Value::Bool(s.confirm_hidden)),
        ("confirm_screen_up", Value::Bool(s.confirm_screen_up)),
        ("for_clarity", Value::Bool(s.for_clarity)),
        ("for_purge", Value::Bool(s.for_purge)),
        ("for_transform", Value::Bool(s.for_transform)),
        ("for_upgrade", Value::Bool(s.for_upgrade)),
        (
            "is_just_for_confirming",
            Value::Bool(s.is_just_for_confirming),
        ),
        ("num_cards", Value::Int(s.num_cards as i64)),
        // `selectedCards`: card handles for every group but a master-deck one (a pile, a group
        // of combat cards, new cards: The Library's), master-deck cards for a deck grid.
        (
            "selected",
            if s.deck_target.is_none() {
                cx.cards(&s.selected)
            } else {
                master(&s.deck_selected)
            },
        ),
        ("target", target),
    ];
    if FORMAT2 {
        // Format 2: `ritualAnimTimer`, the transform preview's literal countdown (a CURSE
        // preview's redraw draws cardRng; canonical_state.md §6 `grid`, §12 countdowns).
        rec.push((
            "ritual_anim_timer",
            Value::f32(f32::from_bits(s.ritual_anim_timer)),
        ));
    }
    Value::obj(rec)
}

/// `ui.card_reward` (canonical_state.md §6): the card reward screen's logic fields, present while
/// `screen == CARD_REWARD`.
fn card_reward_record(cx: &DumpCx<'_>) -> Value {
    let s = &cx.g.ui.card_reward;
    Value::obj([
        ("choose_one", Value::Bool(s.choose_one)),
        ("codex", Value::Bool(s.codex)),
        ("discovery", Value::Bool(s.discovery_mode)),
        ("discovery_card", cx.card_opt(s.discovery_card)),
        ("draft", Value::Bool(s.draft)),
        ("r_item", Value::Bool(s.r_item.is_some())),
        ("reward_group", cx.cards(&s.reward_group)),
        ("skip_hidden", Value::Bool(s.skip_hidden)),
        ("skippable", Value::Bool(s.skippable)),
    ])
}

// ---------------------------------------------------------------------------------------------
// Dequeue-trace records (traces.md §2.2).

/// The light tuple at a record site (traces.md §2.3).
pub fn light(g: &Game) -> Value {
    let p = &g.player;
    Value::obj([
        (
            "p",
            Value::Arr(
                [
                    p.c.hp,
                    p.c.block,
                    p.energy,
                    p.hand.len() as i32,
                    p.draw.len() as i32,
                    p.discard.len() as i32,
                    p.exhaust.len() as i32,
                    p.limbo.len() as i32,
                ]
                .iter()
                .map(|&x| Value::Int(x as i64))
                .collect(),
            ),
        ),
        (
            "m",
            Value::Arr(
                g.mons
                    .list
                    .iter()
                    .map(|m| {
                        Value::Arr(vec![
                            Value::Int(m.c.hp as i64),
                            Value::Int(m.c.block as i64),
                            Value::Int(m.c.powers.len() as i64),
                        ])
                    })
                    .collect(),
            ),
        ),
        ("rng", Value::Int(g.rng.counter_sum())),
    ])
}

/// The record of an `actions`/`preTurnActions` removal (:178, :182).
pub fn dequeue_action_record(g: &Game, queue: &str, a: &Action) -> BTreeMap<String, Value> {
    let mut m = BTreeMap::new();
    m.insert("queue".into(), Value::str(queue));
    m.insert("class".into(), Value::str(a.class()));
    if let Some(b) = a.base() {
        m.insert("amount".into(), Value::Int(b.amount as i64));
        m.insert("target".into(), creature_ref(g, b.target));
        m.insert("source".into(), creature_ref(g, b.source));
        m.insert(
            "action_type".into(),
            Value::opt(b.action_type, |t| Value::str(t.java_name())),
        );
        m.insert(
            "damage_type".into(),
            Value::opt(b.damage_type, |t| Value::str(t.java_name())),
        );
    }
    m.insert("light".into(), light(g));
    m
}

/// The record of a `cardQueue` removal (:326), after the item was processed.
pub fn dequeue_card_record(g: &Game, q: &CardQueueItem) -> BTreeMap<String, Value> {
    let mut m = BTreeMap::new();
    m.insert("queue".into(), Value::str("cardQueue"));
    m.insert(
        "card".into(),
        Value::opt(q.card, |c| Value::str(g.cards[c].id.java_id())),
    );
    m.insert(
        "monster".into(),
        creature_ref(g, q.monster.map(Creature::Monster)),
    );
    m.insert("energy_on_use".into(), Value::Int(q.energy_on_use as i64));
    m.insert("autoplay".into(), Value::Bool(q.autoplay_card));
    m.insert(
        "ignore_energy_total".into(),
        Value::Bool(q.ignore_energy_total),
    );
    m.insert("random_target".into(), Value::Bool(q.random_target));
    m.insert(
        "is_end_turn_autoplay".into(),
        Value::Bool(q.is_end_turn_auto_play),
    );
    m.insert("light".into(), light(g));
    m
}

/// The record of a `monsterQueue` removal (:363), after `takeTurn` and `applyTurnPowers`.
pub fn dequeue_monster_record(g: &Game, mr: MonRef) -> BTreeMap<String, Value> {
    let mut m = BTreeMap::new();
    m.insert("queue".into(), Value::str("monsterQueue"));
    m.insert(
        "monster".into(),
        creature_ref(g, Some(Creature::Monster(mr))),
    );
    m.insert("id".into(), Value::str(g.mons.get(mr).id.java_id()));
    m.insert("light".into(), light(g));
    m
}
