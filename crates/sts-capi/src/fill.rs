//! Fills a [`StsStateBlock`] from an episode's step result: its canonical state (the value the
//! JSON dump writes, so every field means what canonical_state.md says) and its legal inputs.
//! The C ABI fills from the game instead ([`crate::fill_game`]); this fill is the reference the
//! tests hold that one to, byte for byte.

use sts_engine::canonical::json::Value;
use sts_engine::episode::StepResult;
use sts_engine::input::Input;

use crate::block::*;
use crate::layout::layout_hash;
use crate::names::{Names, names};

/// Why a fill failed: a list longer than its block capacity (`Capacity`, naming the field), or
/// a state without a field the block reads (`Shape`, an engine and block that do not match).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FillError {
    Capacity {
        field: String,
        len: usize,
        cap: usize,
    },
    Shape(String),
}

impl std::fmt::Display for FillError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FillError::Capacity { field, len, cap } => {
                write!(f, "capacity: {field} holds {len} entries, the block {cap}")
            }
            FillError::Shape(s) => write!(f, "shape: {s}"),
        }
    }
}

type R<T> = Result<T, FillError>;

fn shape(path: &str, what: &str) -> FillError {
    FillError::Shape(format!("{path}: {what}"))
}

/// `key`'s path under `path` (the state's root is "").
fn join(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_string()
    } else {
        format!("{path}.{key}")
    }
}

/// The value at `key` of object `v` (`path` names `v` in errors).
fn at<'v>(v: &'v Value, path: &str, key: &str) -> R<&'v Value> {
    v.get(key).ok_or_else(|| shape(&join(path, key), "missing"))
}

fn int(v: &Value, path: &str, key: &str) -> R<i64> {
    at(v, path, key)?
        .as_i64()
        .ok_or_else(|| shape(&join(path, key), "not an integer"))
}

fn i32_(v: &Value, path: &str, key: &str) -> R<i32> {
    let x = int(v, path, key)?;
    i32::try_from(x).map_err(|_| shape(&join(path, key), "out of i32 range"))
}

fn flag(v: &Value, path: &str, key: &str) -> R<u32> {
    at(v, path, key)?
        .as_bool()
        .map(u32::from)
        .ok_or_else(|| shape(&join(path, key), "not a bool"))
}

/// A string field's name id; `null` is 0.
fn name(n: &Names, v: &Value, path: &str, key: &str) -> R<u32> {
    let x = at(v, path, key)?;
    if x.is_null() {
        return Ok(0);
    }
    x.as_str()
        .map(|s| n.intern(s))
        .ok_or_else(|| shape(&join(path, key), "not a string"))
}

fn list<'v>(v: &'v Value, path: &str, key: &str, cap: usize) -> R<&'v [Value]> {
    let a = at(v, path, key)?
        .as_array()
        .ok_or_else(|| shape(&join(path, key), "not a list"))?;
    if a.len() > cap {
        return Err(FillError::Capacity {
            field: join(path, key),
            len: a.len(),
            cap,
        });
    }
    Ok(a)
}

/// A card ordinal list (`null` entries as -1) into `out`; returns its length.
fn ordinals(v: &Value, path: &str, key: &str, out: &mut [i32]) -> R<u32> {
    let a = list(v, path, key, out.len())?;
    for (i, x) in a.iter().enumerate() {
        out[i] = if x.is_null() {
            -1
        } else {
            let o = x
                .as_i64()
                .ok_or_else(|| shape(&format!("{path}.{key}[{i}]"), "not an ordinal"))?;
            i32::try_from(o).map_err(|_| shape(&format!("{path}.{key}[{i}]"), "out of range"))?
        };
    }
    Ok(a.len() as u32)
}

fn pile(v: &Value, path: &str, key: &str, out: &mut StsPile) -> R<()> {
    out.n = ordinals(v, path, key, &mut out.ord)?;
    Ok(())
}

fn powers(n: &Names, v: &Value, path: &str, out: &mut [StsPower]) -> R<u32> {
    let a = list(v, path, "powers", out.len())?;
    for (i, p) in a.iter().enumerate() {
        let path = format!("{path}.powers[{i}]");
        out[i] = StsPower {
            id: name(n, p, &path, "id")?,
            kind: name(n, p, &path, "type")?,
            amount: i32_(p, &path, "amount")?,
            priority: i32_(p, &path, "priority")?,
            can_go_negative: flag(p, &path, "can_go_negative")?,
            is_post_action_power: flag(p, &path, "is_post_action_power")?,
            is_turn_based: flag(p, &path, "is_turn_based")?,
            reserved: 0,
        };
    }
    Ok(a.len() as u32)
}

/// Writes the block of step result `r` into `out` (zeroed first).
pub fn fill(r: &StepResult, out: &mut StsStateBlock) -> R<()> {
    // SAFETY: every field of the block is an integer or an array of them, for which all-zero
    // bytes are a valid value.
    unsafe { std::ptr::write_bytes(out as *mut StsStateBlock, 0, 1) };
    let n = names();
    let st = &r.state;
    out.header = StsHeader {
        magic: STS_BLOCK_MAGIC,
        abi_version: STS_ABI_VERSION,
        block_size: std::mem::size_of::<StsStateBlock>() as u32,
        reserved: 0,
        layout_hash: layout_hash(),
        step: r.step,
        kind: n.intern(r.kind.protocol_name()),
        outcome: r.outcome.map_or(0, |o| n.intern(o.protocol_name())),
    };
    run(n, at(st, "", "run")?, &mut out.run)?;
    rng(n, at(st, "", "rng")?, &mut out.rng)?;
    player(n, at(st, "", "player")?, &mut out.player)?;
    out.n_monsters = monsters(n, st, &mut out.monsters)?;
    out.n_cards = cards(n, st, &mut out.cards)?;
    ui(n, at(st, "", "ui")?, &mut out.ui)?;
    room(n, at(st, "", "room")?, &mut out.room)?;
    out.n_legal = legal(&r.legal, &mut out.legal)?;
    Ok(())
}

fn run(_n: &Names, v: &Value, out: &mut StsRun) -> R<()> {
    let p = "run";
    out.act = i32_(v, p, "act")?;
    out.ascension = i32_(v, p, "ascension")?;
    out.floor = i32_(v, p, "floor")?;
    (out.map_x, out.map_y) = (-1, -1);
    if let Some(node) = v.get("curr_map_node").and_then(Value::as_array) {
        let xy: Vec<i32> = node
            .iter()
            .filter_map(|x| x.as_i64().and_then(|x| i32::try_from(x).ok()))
            .collect();
        if let [x, y] = xy[..] {
            (out.map_x, out.map_y) = (x, y);
        }
    }
    Ok(())
}

fn rng(n: &Names, v: &Value, out: &mut [StsRng; STS_RNG_STREAMS]) -> R<()> {
    let m = v.as_object().ok_or_else(|| shape("rng", "not an object"))?;
    if m.len() > STS_RNG_STREAMS {
        return Err(FillError::Capacity {
            field: "rng".into(),
            len: m.len(),
            cap: STS_RNG_STREAMS,
        });
    }
    for (i, (k, s)) in m.iter().enumerate() {
        out[i].name = n.intern(k);
        if s.is_null() {
            continue;
        }
        let a = s
            .as_array()
            .filter(|a| a.len() == 3)
            .ok_or_else(|| shape(&format!("rng.{k}"), "not [s0, s1, counter]"))?;
        let get = |j: usize| {
            a[j].as_i64()
                .ok_or_else(|| shape(&format!("rng.{k}[{j}]"), "not an integer"))
        };
        out[i].present = 1;
        out[i].s0 = get(0)?;
        out[i].s1 = get(1)?;
        out[i].counter = get(2)?;
    }
    Ok(())
}

fn player(n: &Names, v: &Value, out: &mut StsPlayer) -> R<()> {
    let p = "player";
    out.hp = i32_(v, p, "hp")?;
    out.max_hp = i32_(v, p, "max_hp")?;
    out.block = i32_(v, p, "block")?;
    out.gold = i32_(v, p, "gold")?;
    out.energy = i32_(v, p, "energy")?;
    out.potion_slots = i32_(v, p, "potion_slots")?;
    out.is_dead = flag(v, p, "is_dead")?;
    out.flip_horizontal = flag(v, p, "flip_horizontal")?;
    out.n_powers = powers(n, v, p, &mut out.powers)?;
    let relics = list(v, p, "relics", STS_MAX_RELICS)?;
    for (i, r) in relics.iter().enumerate() {
        let path = format!("player.relics[{i}]");
        out.relics[i] = StsRelic {
            id: name(n, r, &path, "id")?,
            counter: i32_(r, &path, "counter")?,
            grayscale: flag(r, &path, "grayscale")?,
            used_up: flag(r, &path, "used_up")?,
        };
    }
    out.n_relics = relics.len() as u32;
    let potions = list(v, p, "potions", STS_MAX_POTIONS)?;
    for (i, s) in potions.iter().enumerate() {
        out.potions[i] = if s.is_null() {
            0
        } else {
            name(n, s, &format!("player.potions[{i}]"), "id")?
        };
    }
    out.n_potions = potions.len() as u32;
    pile(v, p, "master_deck", &mut out.master_deck)?;
    pile(v, p, "hand", &mut out.hand)?;
    pile(v, p, "draw", &mut out.draw)?;
    pile(v, p, "discard", &mut out.discard)?;
    pile(v, p, "exhaust", &mut out.exhaust)?;
    pile(v, p, "limbo", &mut out.limbo)?;
    Ok(())
}

fn monsters(n: &Names, st: &Value, out: &mut [StsMonster]) -> R<u32> {
    let a = list(st, "", "monsters", out.len())?;
    for (i, m) in a.iter().enumerate() {
        let p = format!("monsters[{i}]");
        let o = &mut out[i];
        o.id = name(n, m, &p, "id")?;
        o.hp = i32_(m, &p, "hp")?;
        o.max_hp = i32_(m, &p, "max_hp")?;
        o.block = i32_(m, &p, "block")?;
        o.next_move = i32_(m, &p, "next_move")?;
        o.intent = name(n, m, &p, "intent")?;
        let masked = |k: &str| -> R<i32> {
            let x = at(m, &p, k)?;
            if x.is_null() { Ok(0) } else { i32_(m, &p, k) }
        };
        o.intent_dmg = masked("intent_dmg")?;
        o.intent_multi_amt = masked("intent_multi_amt")?;
        o.is_dying = flag(m, &p, "is_dying")?;
        o.is_dead = flag(m, &p, "is_dead")?;
        o.half_dead = flag(m, &p, "half_dead")?;
        o.is_escaping = flag(m, &p, "is_escaping")?;
        o.escaped = flag(m, &p, "escaped")?;
        o.n_powers = powers(n, m, &p, &mut o.powers)?;
    }
    Ok(a.len() as u32)
}

fn cards(n: &Names, st: &Value, out: &mut [StsCard]) -> R<u32> {
    let a = list(st, "", "cards", out.len())?;
    for (i, c) in a.iter().enumerate() {
        let p = format!("cards[{i}]");
        out[i] = StsCard {
            id: name(n, c, &p, "id")?,
            uuid: i32_(c, &p, "uuid")?,
            upgraded: flag(c, &p, "upgraded")?,
            times_upgraded: i32_(c, &p, "times_upgraded")?,
            misc: i32_(c, &p, "misc")?,
            cost: i32_(c, &p, "cost")?,
            cost_for_turn: i32_(c, &p, "cost_for_turn")?,
            base_damage: i32_(c, &p, "base_damage")?,
            damage: i32_(c, &p, "damage")?,
            base_block: i32_(c, &p, "base_block")?,
            block: i32_(c, &p, "block")?,
            base_magic: i32_(c, &p, "base_magic")?,
            magic: i32_(c, &p, "magic")?,
            exhaust: flag(c, &p, "exhaust")?,
            is_ethereal: flag(c, &p, "is_ethereal")?,
            retain: flag(c, &p, "retain")?,
        };
    }
    Ok(a.len() as u32)
}

fn ui(n: &Names, v: &Value, out: &mut StsUi) -> R<()> {
    out.screen = name(n, v, "ui", "screen")?;
    out.is_screen_up = flag(v, "ui", "is_screen_up")?;
    if let Some(c) = v.get("card_reward") {
        let p = "ui.card_reward";
        out.card_reward_present = 1;
        out.card_reward_discovery = flag(c, p, "discovery")?;
        out.card_reward_r_item = flag(c, p, "r_item")?;
        out.n_card_reward_group = ordinals(c, p, "reward_group", &mut out.card_reward_group)?;
    }
    if let Some(g) = v.get("grid") {
        let p = "ui.grid";
        out.grid_present = 1;
        out.grid_num_cards = i32_(g, p, "num_cards")?;
        out.grid_n_selected = list(g, p, "selected", usize::MAX)?.len() as u32;
        match at(g, p, "target")? {
            Value::Str(s) => out.grid_target_pile = n.intern(s),
            Value::Null => {}
            _ => pile(g, p, "target", &mut out.grid_target)?,
        }
    }
    if let Some(c) = v.get("combat_reward") {
        let p = "ui.combat_reward";
        out.combat_reward_present = 1;
        out.combat_reward_smoke = flag(c, p, "smoke")?;
        out.combat_reward_label_override = flag(c, p, "label_override")?;
        let items = list(c, p, "rewards", STS_MAX_ITEMS)?;
        for (i, it) in items.iter().enumerate() {
            let p = format!("{p}.rewards[{i}]");
            out.rewards[i] = StsReward {
                kind: name(n, it, &p, "type")?,
                relic: name(n, it, &p, "relic")?,
                potion: name(n, it, &p, "potion")?,
                gold: i32_(it, &p, "gold")?,
                bonus_gold: i32_(it, &p, "bonus_gold")?,
                is_done: flag(it, &p, "is_done")?,
            };
        }
        out.n_rewards = items.len() as u32;
    }
    if let Some(s) = v.get("shop") {
        shop(n, s, out)?;
    }
    Ok(())
}

fn shop(n: &Names, s: &Value, out: &mut StsUi) -> R<()> {
    let p = "ui.shop";
    out.shop_present = 1;
    out.shop_purge_available = flag(s, p, "purge_available")?;
    out.shop_purge_cost = i32_(s, p, "actual_purge_cost")?;
    out.n_shop_colored = ordinals(s, p, "colored_cards", &mut out.shop_colored)?;
    out.n_shop_colorless = ordinals(s, p, "colorless_cards", &mut out.shop_colorless)?;
    let prices = at(s, p, "prices")?;
    ordinals(
        prices,
        "ui.shop.prices",
        "colored",
        &mut out.shop_colored_price,
    )?;
    ordinals(
        prices,
        "ui.shop.prices",
        "colorless",
        &mut out.shop_colorless_price,
    )?;
    for (key, items, count) in [
        ("relics", &mut out.shop_relics, &mut out.n_shop_relics),
        ("potions", &mut out.shop_potions, &mut out.n_shop_potions),
    ] {
        let a = list(s, p, key, STS_MAX_ITEMS)?;
        for (i, it) in a.iter().enumerate() {
            let path = format!("{p}.{key}[{i}]");
            items[i] = StsShopItem {
                id: name(n, it, &path, "id")?,
                price: i32_(it, &path, "price")?,
                is_purchased: flag(it, &path, "is_purchased")?,
                reserved: 0,
            };
        }
        *count = a.len() as u32;
    }
    Ok(())
}

fn room(n: &Names, v: &Value, out: &mut StsRoom) -> R<()> {
    let p = "room";
    out.class = name(n, v, p, "class")?;
    out.phase = name(n, v, p, "phase")?;
    out.smoked = flag(v, p, "smoked")?;
    out.reward_time = match v.get("reward_time") {
        Some(_) => flag(v, p, "reward_time")?,
        None => 0,
    };
    if let Some(c) = v.get("campfire").filter(|c| !c.is_null()) {
        out.campfire_present = 1;
        let buttons = list(c, "room.campfire", "buttons", STS_MAX_ITEMS)?;
        for (i, b) in buttons.iter().enumerate() {
            let path = format!("room.campfire.buttons[{i}]");
            out.buttons[i] = StsButton {
                class: name(n, b, &path, "class")?,
                usable: flag(b, &path, "usable")?,
            };
        }
        out.n_buttons = buttons.len() as u32;
    }
    if let Some(e) = v.get("event").filter(|e| !e.is_null()) {
        let p = "room.event";
        out.event_present = 1;
        out.event_class = name(n, e, p, "class")?;
        out.event_screen_num = i32_(e, p, "screen_num")?;
        let d = list(e, p, "dialog_options", STS_MAX_ITEMS)?;
        for (i, x) in d.iter().enumerate() {
            out.dialog_disabled[i] = x
                .as_bool()
                .map(u32::from)
                .ok_or_else(|| shape(&format!("{p}.dialog_options[{i}]"), "not a bool"))?;
        }
        out.n_dialog_options = d.len() as u32;
    }
    Ok(())
}

pub(crate) fn legal(inputs: &[String], out: &mut [StsLegal]) -> R<u32> {
    if inputs.len() > out.len() {
        return Err(FillError::Capacity {
            field: "legal".into(),
            len: inputs.len(),
            cap: out.len(),
        });
    }
    let arg = |x: usize| i32::try_from(x).unwrap_or(i32::MAX);
    let target = |t: Option<usize>| t.map_or(-1, arg);
    for (i, s) in inputs.iter().enumerate() {
        let parsed: Input = s
            .parse()
            .map_err(|_| shape(&format!("legal[{i}]"), &format!("{s:?} does not parse")))?;
        let (verb, a, b) = match parsed {
            Input::Play { hand, target: t } => (StsVerb::Play, arg(hand), target(t)),
            Input::End => (StsVerb::End, -1, -1),
            Input::PickHand(k) => (StsVerb::PickHand, arg(k), -1),
            Input::PickGrid(k) => (StsVerb::PickGrid, arg(k), -1),
            Input::PickChoice(k) => (StsVerb::PickChoice, arg(k), -1),
            Input::Confirm => (StsVerb::Confirm, -1, -1),
            Input::Skip => (StsVerb::Skip, -1, -1),
            Input::Potion { slot, target: t } => (StsVerb::Potion, arg(slot), target(t)),
            Input::DiscardPotion(k) => (StsVerb::DiscardPotion, arg(k), -1),
            Input::Opt(k) => (StsVerb::Opt, arg(k), -1),
            Input::AutoWin => (StsVerb::AutoWin, -1, -1),
        };
        out[i] = StsLegal {
            verb: verb as u32,
            a,
            b,
        };
    }
    Ok(inputs.len() as u32)
}
