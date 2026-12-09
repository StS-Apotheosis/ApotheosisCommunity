//! The block's layout as data (`sts_layout_json`): each struct's fields with offset, type and
//! count, so a consumer can build its own view (a numpy structured dtype, a checked C mirror)
//! and check it against `sts_layout_hash`, the FNV-1a-64 of that JSON.

use std::mem::{offset_of, size_of};
use std::sync::OnceLock;

use sts_engine::canonical::json::{Value, fnv1a64};

use crate::block::*;
use crate::view::*;

/// One field: its name, byte offset in its struct, element type (`i32`, `u32`, `i64`, `u64` or a
/// struct's name), element count (1 for a scalar) and element size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Field {
    pub name: &'static str,
    pub offset: usize,
    pub ty: &'static str,
    pub count: usize,
    pub size: usize,
}

/// A field type's (type name, element count, element size).
pub trait Desc {
    fn desc() -> (&'static str, usize, usize);
}

macro_rules! prim {
    ($($t:ty),*) => { $( impl Desc for $t {
        fn desc() -> (&'static str, usize, usize) { (stringify!($t), 1, size_of::<$t>()) }
    } )* };
}
prim!(i32, u32, i64, u64);

impl<T: Desc, const N: usize> Desc for [T; N] {
    fn desc() -> (&'static str, usize, usize) {
        let (ty, count, size) = T::desc();
        assert_eq!(count, 1, "no arrays of arrays in the block");
        (ty, N, size)
    }
}

/// A block struct: its name and fields.
pub trait Layout {
    const NAME: &'static str;
    fn fields() -> Vec<Field>;
}

fn field<S, T: Desc>(name: &'static str, offset: usize, _: fn(&S) -> &T) -> Field {
    let (ty, count, size) = T::desc();
    Field {
        name,
        offset,
        ty,
        count,
        size,
    }
}

macro_rules! layout {
    ($list:ident; $($s:ident { $($f:ident),* $(,)? })*) => {
        $(
            impl Desc for $s {
                fn desc() -> (&'static str, usize, usize) { (stringify!($s), 1, size_of::<$s>()) }
            }
            impl Layout for $s {
                const NAME: &'static str = stringify!($s);
                fn fields() -> Vec<Field> {
                    vec![$( field::<$s, _>(stringify!($f), offset_of!($s, $f), |s| &s.$f) ),*]
                }
            }
        )*
        /// Every struct of the list, by name, with its size and fields.
        pub fn $list() -> Vec<(&'static str, usize, Vec<Field>)> {
            vec![$( ($s::NAME, size_of::<$s>(), $s::fields()) ),*]
        }
    };
}

layout! {
    structs;
    StsHeader { magic, abi_version, block_size, reserved, layout_hash, step, kind, outcome }
    StsRun { act, ascension, floor, map_x, map_y, reserved }
    StsRng { name, present, s0, s1, counter }
    StsPower { id, kind, amount, priority, can_go_negative, is_post_action_power, is_turn_based, reserved }
    StsRelic { id, counter, grayscale, used_up }
    StsCard {
        id, uuid, upgraded, times_upgraded, misc, cost, cost_for_turn, base_damage, damage,
        base_block, block, base_magic, magic, exhaust, is_ethereal, retain,
    }
    StsPile { n, reserved, ord }
    StsMonster {
        id, hp, max_hp, block, next_move, intent, intent_dmg, intent_multi_amt, is_dying, is_dead,
        half_dead, is_escaping, escaped, n_powers, powers,
    }
    StsPlayer {
        hp, max_hp, block, gold, energy, potion_slots, is_dead, flip_horizontal, n_powers,
        n_relics, n_potions, reserved, powers, relics, potions, master_deck, hand, draw, discard,
        exhaust, limbo,
    }
    StsReward { kind, relic, potion, gold, bonus_gold, is_done }
    StsShopItem { id, price, is_purchased, reserved }
    StsButton { class, usable }
    StsUi {
        screen, is_screen_up, card_reward_present, card_reward_discovery, card_reward_r_item,
        n_card_reward_group, card_reward_group, grid_present, grid_target_pile, grid_num_cards,
        grid_n_selected, grid_target, combat_reward_present, combat_reward_smoke,
        combat_reward_label_override, n_rewards, rewards, shop_present, shop_purge_available,
        shop_purge_cost, n_shop_colored, n_shop_colorless, n_shop_relics, n_shop_potions,
        reserved, shop_colored, shop_colored_price, shop_colorless, shop_colorless_price,
        shop_relics, shop_potions,
    }
    StsRoom {
        class, phase, reward_time, smoked, campfire_present, n_buttons, buttons, event_present,
        event_class, event_screen_num, n_dialog_options, dialog_disabled,
    }
    StsLegal { verb, a, b }
    StsStateBlock {
        header, run, rng, player, n_monsters, n_cards, n_legal, reserved, monsters, cards, ui,
        room, legal,
    }
}

layout! {
    view_structs;
    StsEventFields {
        present, screen_num_tag, screen_num, screen_tag, screen, chosen_card_tag, chosen_card,
        has_cards,
    }
    StsView {
        magic, capi_version, view_size, n_regions, view_layout_hash, view_id, generation, event,
        block,
    }
}

/// The view's layout as JSON (canonical bytes): `{"block_layout_hash", "capi_version", "regions",
/// "root", "size", "structs"}`, `structs` holding the view's own structs (the block's are
/// [`layout_json`]'s, named by its hash).
pub fn view_layout_json() -> &'static str {
    static JSON: OnceLock<String> = OnceLock::new();
    JSON.get_or_init(|| {
        Value::obj([
            ("block_layout_hash", Value::Str(layout_hash().to_string())),
            ("capi_version", Value::int(STS_CAPI_VERSION as i64)),
            ("regions", Value::int(STS_VIEW_REGIONS as i64)),
            ("root", Value::str(StsView::NAME)),
            ("size", Value::int(size_of::<StsView>() as i64)),
            ("structs", structs_json(view_structs())),
        ])
        .to_canonical()
    })
}

/// FNV-1a-64 of [`view_layout_json`].
pub fn view_layout_hash() -> u64 {
    static HASH: OnceLock<u64> = OnceLock::new();
    *HASH.get_or_init(|| fnv1a64(view_layout_json().as_bytes()))
}

fn structs_json(list: Vec<(&'static str, usize, Vec<Field>)>) -> Value {
    let structs = list
        .into_iter()
        .map(|(name, size, fields)| {
            let fields = fields
                .iter()
                .map(|f| {
                    Value::obj([
                        ("name", Value::str(f.name)),
                        ("offset", Value::int(f.offset as i64)),
                        ("type", Value::str(f.ty)),
                        ("count", Value::int(f.count as i64)),
                        ("size", Value::int(f.size as i64)),
                    ])
                })
                .collect();
            (
                name,
                Value::obj([
                    ("size", Value::int(size as i64)),
                    ("fields", Value::Arr(fields)),
                ]),
            )
        })
        .collect::<Vec<_>>();
    Value::obj(structs)
}

/// The layout JSON (canonical bytes): `{"abi_version", "root", "size", "structs": {name:
/// {"size", "fields": [{"name", "offset", "type", "count", "size"}]}}}`.
pub fn layout_json() -> &'static str {
    static JSON: OnceLock<String> = OnceLock::new();
    JSON.get_or_init(|| {
        Value::obj([
            ("abi_version", Value::int(STS_ABI_VERSION as i64)),
            ("root", Value::str(StsStateBlock::NAME)),
            ("size", Value::int(size_of::<StsStateBlock>() as i64)),
            ("structs", structs_json(structs())),
        ])
        .to_canonical()
    })
}

/// FNV-1a-64 of [`layout_json`].
pub fn layout_hash() -> u64 {
    static HASH: OnceLock<u64> = OnceLock::new();
    *HASH.get_or_init(|| fnv1a64(layout_json().as_bytes()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every byte of every struct belongs to exactly one listed field: a field added to a struct
    /// but not to its layout (or a padding hole) fails here.
    #[test]
    fn the_fields_tile_each_struct_with_no_gap_or_overlap() {
        for (name, size, fields) in structs().into_iter().chain(view_structs()) {
            let mut fs = fields.clone();
            fs.sort_by_key(|f| f.offset);
            let mut at = 0;
            for f in &fs {
                assert_eq!(
                    f.offset, at,
                    "{name}.{}: a gap or overlap before it",
                    f.name
                );
                at += f.size * f.count;
            }
            assert_eq!(
                at, size,
                "{name}: its fields end at {at}, the struct at {size}"
            );
        }
    }
}
