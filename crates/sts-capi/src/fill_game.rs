//! Fills a [`StsStateBlock`] straight from an episode's live game, with no canonical state in
//! between: each field is read where the canonical dump reads it (canonical/dump.rs), and card
//! ordinals come from [`Episode::ordinals`], the numbering the dump writes. The block is the one
//! [`crate::fill::fill`] makes from the state, byte for byte (tests/block.rs checks it along
//! played and recorded runs); names are interned in the same order, field by field.

use sts_engine::canonical::dump::Ordinals;
use sts_engine::cards::{Card, CardRef};
use sts_engine::episode::Episode;
use sts_engine::game::Game;
use sts_engine::generated::enums::CurrentScreen;
use sts_engine::generated::ids::PowerId;
use sts_engine::powers::PowerRef;
use sts_engine::rng::{Stream, StsRandom};
use sts_engine::rooms::RoomClass;

use crate::block::*;
use crate::fill::{FillError, legal};
use crate::layout::layout_hash;
use crate::names::{Names, names};

type R<T> = Result<T, FillError>;

fn shape(path: &str, what: &str) -> FillError {
    FillError::Shape(format!("{path}: {what}"))
}

/// A field's value as the block's `i32`, refused out of range as the canonical fill refuses it.
fn n<T: TryInto<i32>>(x: T, path: &str) -> R<i32> {
    x.try_into().map_err(|_| shape(path, "out of i32 range"))
}

fn cap_check(field: impl FnOnce() -> String, len: usize, cap: usize) -> R<()> {
    if len > cap {
        return Err(FillError::Capacity {
            field: field(),
            len,
            cap,
        });
    }
    Ok(())
}

/// The context of one fill: the game, its card ordinals and the name table.
struct Cx<'a> {
    g: &'a Game,
    ord: &'a Ordinals,
    names: &'a Names,
}

impl Cx<'_> {
    fn card(&self, c: CardRef, path: &str) -> R<i32> {
        let o = self
            .ord
            .of_card(self.g, c)
            .ok_or_else(|| shape(path, "a card the traversal did not reach"))?;
        n(o, path)
    }

    /// Card ordinals into `out`; returns their count.
    fn cards(&self, cs: &[CardRef], path: &str, out: &mut [i32]) -> R<u32> {
        cap_check(|| path.to_string(), cs.len(), out.len())?;
        for (i, &c) in cs.iter().enumerate() {
            out[i] = self.card(c, path)?;
        }
        Ok(cs.len() as u32)
    }

    fn pile(&self, cs: &[CardRef], path: &str, out: &mut StsPile) -> R<()> {
        out.n = self.cards(cs, path, &mut out.ord)?;
        Ok(())
    }

    fn powers(&self, ps: &[PowerRef], path: &str, out: &mut [StsPower]) -> R<u32> {
        cap_check(|| format!("{path}.powers"), ps.len(), out.len())?;
        for (i, &p) in ps.iter().enumerate() {
            let pw = &self.g.powers[p];
            // TheBomb ids are compared without their instance number (canonical_state.md §9.2).
            let id = if pw.id == PowerId::TheBomb {
                "TheBomb"
            } else {
                pw.id.java_id()
            };
            out[i] = StsPower {
                id: self.names.intern(id),
                kind: self.names.intern(pw.ty.java_name()),
                amount: pw.amount,
                priority: pw.priority,
                can_go_negative: pw.can_go_negative.into(),
                is_post_action_power: pw.is_post_action_power.into(),
                is_turn_based: pw.is_turn_based.into(),
                reserved: 0,
            };
        }
        Ok(ps.len() as u32)
    }
}

/// Writes the block of the episode's current decision into `out` (zeroed first), from its game.
pub fn fill_game(ep: &Episode, out: &mut StsStateBlock) -> R<()> {
    // SAFETY: every field of the block is an integer or an array of them, for which all-zero
    // bytes are a valid value.
    unsafe { std::ptr::write_bytes(out as *mut StsStateBlock, 0, 1) };
    fill_zeroed(ep, &ep.ordinals(), out)
}

/// Zeroes what a fill may have written into `out`: the fixed records whole, and of the long
/// lists (`monsters`, `cards`, `legal`, the piles) the first `n` entries. Bytes past a list's `n` are zero
/// in any block this module wrote, so `out` is then all zero, as [`fill_game`] starts from.
pub(crate) fn clear_written(out: &mut StsStateBlock) {
    let (nm, nc, nl) = (
        out.n_monsters as usize,
        out.n_cards as usize,
        out.n_legal as usize,
    );
    out.header = StsHeader::default();
    out.run = StsRun::default();
    out.rng = [StsRng::default(); STS_RNG_STREAMS];
    clear_player(&mut out.player);
    out.n_monsters = 0;
    out.n_cards = 0;
    out.n_legal = 0;
    out.reserved = 0;
    for m in &mut out.monsters[..nm.min(STS_MAX_MONSTERS)] {
        zero(m);
    }
    out.cards[..nc.min(STS_MAX_CARDS)].fill(StsCard::default());
    clear_ui(&mut out.ui);
    zero(&mut out.room);
    out.legal[..nl.min(STS_MAX_LEGAL)].fill(StsLegal::default());
}

fn clear_pile(p: &mut StsPile) {
    let n = (p.n as usize).min(STS_MAX_PILE);
    p.ord[..n].fill(0);
    p.n = 0;
    p.reserved = 0;
}

/// Zeroes `x`'s bytes `from..to`.
fn zero_bytes<T: Copy>(x: &mut T, from: usize, to: usize) {
    assert!(from <= to && to <= std::mem::size_of::<T>());
    // SAFETY: in bounds (checked); only block records (integers and arrays of them) are passed.
    unsafe { std::ptr::write_bytes((x as *mut T as *mut u8).add(from), 0, to - from) };
}

/// The player's piles are its last fields ([`StsPlayer::piles`]).
fn clear_player(p: &mut StsPlayer) {
    zero_bytes(p, 0, std::mem::offset_of!(StsPlayer, master_deck));
    for pile in p.piles_mut() {
        clear_pile(pile);
    }
}

fn clear_ui(u: &mut StsUi) {
    let (g, e) = StsUi::grid_target_bytes();
    zero_bytes(u, 0, g);
    clear_pile(&mut u.grid_target);
    zero_bytes(u, e, std::mem::size_of::<StsUi>());
}

fn zero<T: Copy>(x: &mut T) {
    // SAFETY: only block records (integers and arrays of them) are passed: all-zero is valid.
    unsafe { std::ptr::write_bytes(x as *mut T, 0, 1) };
}

/// [`fill_game`] into an all-zero `out`, numbering cards by `ord` (the episode's ordinals).
pub(crate) fn fill_zeroed(ep: &Episode, ord: &Ordinals, out: &mut StsStateBlock) -> R<()> {
    let names = names();
    let r = ep.last();
    let cx = Cx {
        g: &ep.game,
        ord,
        names,
    };
    out.header = StsHeader {
        magic: STS_BLOCK_MAGIC,
        abi_version: STS_ABI_VERSION,
        block_size: std::mem::size_of::<StsStateBlock>() as u32,
        reserved: 0,
        layout_hash: layout_hash(),
        step: r.step,
        kind: names.intern(r.kind.protocol_name()),
        outcome: r.outcome.map_or(0, |o| names.intern(o.protocol_name())),
    };
    run(&cx, &mut out.run)?;
    rng(&cx, &mut out.rng);
    player(&cx, &mut out.player)?;
    out.n_monsters = monsters(&cx, &mut out.monsters)?;
    out.n_cards = cards(&cx, &mut out.cards)?;
    ui(&cx, &mut out.ui)?;
    room(&cx, &mut out.room)?;
    out.n_legal = legal(&r.legal, &mut out.legal)?;
    Ok(())
}

fn run(cx: &Cx<'_>, out: &mut StsRun) -> R<()> {
    let g = cx.g;
    out.act = g.act_num;
    out.ascension = g.ascension_level;
    out.floor = g.floor_num;
    (out.map_x, out.map_y) = g.curr_map_node;
    Ok(())
}

/// The streams in the state's `rng` key order (an object's keys are sorted): the 13 streams by
/// Java name, and `neowRng`.
fn rng_order() -> &'static [(&'static str, Option<Stream>)] {
    static ORDER: std::sync::OnceLock<Vec<(&'static str, Option<Stream>)>> =
        std::sync::OnceLock::new();
    ORDER.get_or_init(|| {
        let mut v: Vec<(&'static str, Option<Stream>)> = Stream::ALL
            .iter()
            .map(|&s| (s.java_name(), Some(s)))
            .collect();
        v.push(("neowRng", None));
        v.sort_by(|a, b| a.0.cmp(b.0));
        v
    })
}

fn rng(cx: &Cx<'_>, out: &mut [StsRng; STS_RNG_STREAMS]) {
    for (i, &(name, s)) in rng_order().iter().enumerate() {
        out[i].name = cx.names.intern(name);
        let r: Option<&StsRandom> = match s {
            Some(s) => Some(cx.g.rng.get(s)),
            None => cx.g.rng.neow.as_ref(),
        };
        if let Some(r) = r {
            let (s0, s1) = r.state();
            out[i].present = 1;
            out[i].s0 = s0;
            out[i].s1 = s1;
            out[i].counter = r.counter as i64;
        }
    }
}

fn player(cx: &Cx<'_>, out: &mut StsPlayer) -> R<()> {
    let p = &cx.g.player;
    out.hp = p.c.hp;
    out.max_hp = p.c.max_hp;
    out.block = p.c.block;
    out.gold = p.c.gold;
    out.energy = n(p.energy, "player.energy")?;
    out.potion_slots = n(p.potion_slots, "player.potion_slots")?;
    out.is_dead = p.c.is_dead.into();
    out.flip_horizontal = p.c.flip_horizontal.into();
    out.n_powers = cx.powers(&p.c.powers, "player", &mut out.powers)?;
    cap_check(|| "player.relics".into(), p.relics.len(), STS_MAX_RELICS)?;
    for (i, r) in p.relics.iter().enumerate() {
        out.relics[i] = StsRelic {
            id: cx.names.intern(r.id.java_id()),
            counter: r.counter,
            grayscale: r.grayscale.into(),
            used_up: r.used_up.into(),
        };
    }
    out.n_relics = p.relics.len() as u32;
    cap_check(|| "player.potions".into(), p.potions.len(), STS_MAX_POTIONS)?;
    for (i, s) in p.potions.iter().enumerate() {
        out.potions[i] = s.as_ref().map_or(0, |p| cx.names.intern(p.id.java_id()));
    }
    out.n_potions = p.potions.len() as u32;
    let deck = &p.master_deck;
    cap_check(|| "player.master_deck".into(), deck.len(), STS_MAX_PILE)?;
    for (i, c) in deck.iter().enumerate() {
        let o = cx
            .ord
            .of_uid(c.uid)
            .ok_or_else(|| shape("player.master_deck", "a card the traversal did not reach"))?;
        out.master_deck.ord[i] = n(o, "player.master_deck")?;
    }
    out.master_deck.n = deck.len() as u32;
    cx.pile(&p.hand, "player.hand", &mut out.hand)?;
    cx.pile(&p.draw, "player.draw", &mut out.draw)?;
    cx.pile(&p.discard, "player.discard", &mut out.discard)?;
    cx.pile(&p.exhaust, "player.exhaust", &mut out.exhaust)?;
    cx.pile(&p.limbo, "player.limbo", &mut out.limbo)?;
    Ok(())
}

fn monsters(cx: &Cx<'_>, out: &mut [StsMonster]) -> R<u32> {
    let list = &cx.g.mons.list;
    cap_check(|| "monsters".into(), list.len(), out.len())?;
    for (i, m) in list.iter().enumerate() {
        let o = &mut out[i];
        // The intent fields are `null` (0 here) once the monster is dying or dead.
        let masked = m.c.is_dying || m.c.is_dead;
        o.id = cx.names.intern(m.id.java_id());
        o.hp = m.c.hp;
        o.max_hp = m.c.max_hp;
        o.block = m.c.block;
        o.next_move = m.next_move.into();
        o.intent = if masked {
            0
        } else {
            cx.names.intern(m.intent.java_name())
        };
        o.intent_dmg = if masked { 0 } else { m.intent_dmg };
        o.intent_multi_amt = if masked { 0 } else { m.intent_multi_amt };
        o.is_dying = m.c.is_dying.into();
        o.is_dead = m.c.is_dead.into();
        o.half_dead = m.c.half_dead.into();
        o.is_escaping = m.c.is_escaping.into();
        o.escaped = m.escaped.into();
        o.n_powers = cx.powers(&m.c.powers, &format!("monsters[{i}]"), &mut o.powers)?;
    }
    Ok(list.len() as u32)
}

fn card_record(cx: &Cx<'_>, c: &Card) -> R<StsCard> {
    Ok(StsCard {
        id: cx.names.intern(c.id.java_id()),
        uuid: n(cx.ord.uuid_class(c.uuid), "cards.uuid")?,
        upgraded: c.upgraded.into(),
        times_upgraded: n(c.times_upgraded, "cards.times_upgraded")?,
        misc: n(c.misc, "cards.misc")?,
        cost: n(c.cost, "cards.cost")?,
        cost_for_turn: n(c.cost_for_turn, "cards.cost_for_turn")?,
        base_damage: n(c.base_damage, "cards.base_damage")?,
        damage: n(c.damage, "cards.damage")?,
        base_block: n(c.base_block, "cards.base_block")?,
        block: n(c.block, "cards.block")?,
        base_magic: n(c.base_magic, "cards.base_magic")?,
        magic: n(c.magic, "cards.magic")?,
        exhaust: c.exhaust.into(),
        is_ethereal: c.is_ethereal.into(),
        retain: c.retain.into(),
    })
}

fn cards(cx: &Cx<'_>, out: &mut [StsCard]) -> R<u32> {
    let len = cx.ord.len();
    cap_check(|| "cards".into(), len, out.len())?;
    for (i, slot) in out.iter_mut().enumerate().take(len) {
        *slot = card_record(cx, cx.ord.card(cx.g, i))?;
    }
    Ok(len as u32)
}

fn ui(cx: &Cx<'_>, out: &mut StsUi) -> R<()> {
    let g = cx.g;
    out.screen = cx.names.intern(g.ui.screen.java_name());
    out.is_screen_up = g.ui.is_screen_up.into();
    match g.ui.screen {
        CurrentScreen::CardReward => {
            let s = &g.ui.card_reward;
            out.card_reward_present = 1;
            out.card_reward_discovery = s.discovery_mode.into();
            out.card_reward_r_item = s.r_item.is_some().into();
            out.n_card_reward_group = cx.cards(
                &s.reward_group,
                "ui.card_reward.reward_group",
                &mut out.card_reward_group,
            )?;
        }
        CurrentScreen::Grid => grid(cx, out)?,
        CurrentScreen::CombatReward => {
            let s = &g.ui.combat_reward;
            out.combat_reward_present = 1;
            out.combat_reward_smoke = s.smoke.into();
            out.combat_reward_label_override = s.label_override.into();
            let p = "ui.combat_reward.rewards";
            cap_check(|| p.into(), s.rewards.len(), STS_MAX_ITEMS)?;
            for (i, it) in s.rewards.iter().enumerate() {
                out.rewards[i] = StsReward {
                    kind: cx.names.intern(it.ty.java_name()),
                    relic: it
                        .relic
                        .as_ref()
                        .map_or(0, |r| cx.names.intern(r.id.java_id())),
                    potion: it
                        .potion
                        .as_ref()
                        .map_or(0, |p| cx.names.intern(p.id.java_id())),
                    gold: n(it.gold_amt, p)?,
                    bonus_gold: n(it.bonus_gold, p)?,
                    is_done: it.is_done.into(),
                };
            }
            out.n_rewards = s.rewards.len() as u32;
        }
        CurrentScreen::Shop => shop(cx, out)?,
        _ => {}
    }
    Ok(())
}

fn grid(cx: &Cx<'_>, out: &mut StsUi) -> R<()> {
    use sts_engine::cards::card_group::Pile;
    let g = cx.g;
    let s = &g.ui.grid;
    let p = "ui.grid.target";
    out.grid_present = 1;
    out.grid_num_cards = n(s.num_cards, "ui.grid.num_cards")?;
    out.grid_n_selected = if s.deck_target.is_none() {
        s.selected.len()
    } else {
        s.deck_selected.len()
    } as u32;
    let pile_name = |name: &str| cx.names.intern(name);
    match (s.target, &s.deck_target) {
        (None, _) if s.group_target => cx.pile(&s.group, p, &mut out.grid_target)?,
        (None, Some(d)) => {
            cap_check(|| p.into(), d.len(), STS_MAX_PILE)?;
            for (i, &k) in d.iter().enumerate() {
                let uid = g.player.master_deck[k].uid;
                out.grid_target.ord[i] = match cx.ord.of_uid(uid) {
                    Some(o) => n(o, p)?,
                    None => -1,
                };
            }
            out.grid_target.n = d.len() as u32;
        }
        (None, None) => {
            if let Some(a) = &s.arena_target {
                cx.pile(a, p, &mut out.grid_target)?;
            }
        }
        (Some(Pile::Hand), _) => out.grid_target_pile = pile_name("hand"),
        (Some(Pile::Draw), _) => out.grid_target_pile = pile_name("draw"),
        (Some(Pile::Discard), _) => out.grid_target_pile = pile_name("discard"),
        (Some(Pile::Exhaust), _) => out.grid_target_pile = pile_name("exhaust"),
        (Some(Pile::Limbo), _) => out.grid_target_pile = pile_name("limbo"),
    }
    Ok(())
}

fn shop(cx: &Cx<'_>, out: &mut StsUi) -> R<()> {
    let s = &cx.g.ui.shop_screen;
    out.shop_present = 1;
    out.shop_purge_available = s.purge_available.into();
    out.shop_purge_cost = n(s.actual_purge_cost, "ui.shop.actual_purge_cost")?;
    for (list, key, ords, prices, count) in [
        (
            &s.colored_cards,
            "ui.shop.colored_cards",
            &mut out.shop_colored,
            &mut out.shop_colored_price,
            &mut out.n_shop_colored,
        ),
        (
            &s.colorless_cards,
            "ui.shop.colorless_cards",
            &mut out.shop_colorless,
            &mut out.shop_colorless_price,
            &mut out.n_shop_colorless,
        ),
    ] {
        cap_check(|| key.into(), list.len(), ords.len())?;
        for (i, c) in list.iter().enumerate() {
            ords[i] = cx.card(c.card, key)?;
            prices[i] = n(c.price, key)?;
        }
        *count = list.len() as u32;
    }
    let p = "ui.shop.relics";
    cap_check(|| p.into(), s.relics.len(), STS_MAX_ITEMS)?;
    for (i, r) in s.relics.iter().enumerate() {
        out.shop_relics[i] = StsShopItem {
            id: cx.names.intern(r.relic.id.java_id()),
            price: n(r.price, p)?,
            is_purchased: r.is_purchased.into(),
            reserved: 0,
        };
    }
    out.n_shop_relics = s.relics.len() as u32;
    let p = "ui.shop.potions";
    cap_check(|| p.into(), s.potions.len(), STS_MAX_ITEMS)?;
    for (i, q) in s.potions.iter().enumerate() {
        out.shop_potions[i] = StsShopItem {
            id: cx.names.intern(q.potion.id.java_id()),
            price: n(q.price, p)?,
            is_purchased: q.is_purchased.into(),
            reserved: 0,
        };
    }
    out.n_shop_potions = s.potions.len() as u32;
    Ok(())
}

fn room(cx: &Cx<'_>, out: &mut StsRoom) -> R<()> {
    let r = &cx.g.room;
    out.class = cx.names.intern(r.class.java_class());
    out.phase = cx.names.intern(r.phase.java_name());
    out.smoked = r.smoked.into();
    out.reward_time = r.reward_time.into();
    if r.class == RoomClass::RestRoom
        && let Some(c) = &r.campfire
    {
        out.campfire_present = 1;
        let p = "room.campfire.buttons";
        cap_check(|| p.into(), c.buttons.len(), STS_MAX_ITEMS)?;
        for (i, b) in c.buttons.iter().enumerate() {
            out.buttons[i] = StsButton {
                class: cx.names.intern(b.kind.java_class()),
                usable: b.usable.into(),
            };
        }
        out.n_buttons = c.buttons.len() as u32;
    }
    if matches!(r.class, RoomClass::EventRoom | RoomClass::NeowRoom)
        && let Some(e) = r.event.as_deref()
    {
        out.event_present = 1;
        out.event_class = cx.names.intern(e.java_class());
        out.event_screen_num = n(e.screen_num, "room.event.screen_num")?;
        // `dialog_options` is empty while the dialog is not shown.
        if e.dialog.show {
            let p = "room.event.dialog_options";
            cap_check(|| p.into(), e.dialog.options.len(), STS_MAX_ITEMS)?;
            for (i, o) in e.dialog.options.iter().enumerate() {
                out.dialog_disabled[i] = o.disabled.into();
            }
            out.n_dialog_options = e.dialog.options.len() as u32;
        }
    }
    Ok(())
}
