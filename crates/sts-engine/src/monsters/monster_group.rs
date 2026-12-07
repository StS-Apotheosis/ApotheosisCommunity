//! Java: com/megacrit/cardcrawl/monsters/MonsterGroup.java

use crate::creature::{self, Creature, has_power};
use crate::game::Game;
use crate::generated::ids::PowerId;
use crate::monsters::{MonRef, abstract_monster};
use crate::powers;
use crate::rng;
use crate::site;

/// `showIntent()` (:47-51): `createIntent` on every monster in the list (dead ones too).
pub fn show_intent(g: &mut Game) {
    let mut mi = 0;
    while let Some(m) = g.mons.ref_at(mi) {
        let cme_len = g.mons.list.len();
        mi += 1;
        abstract_monster::create_intent(g, m);
        crate::cme_guard!(cme_len, g.mons.list.len(), mi);
    }
}

/// `init()` (:53-57). Under Runic Dome the determinizer tracks this combat's rolls from here
/// ([`crate::determinize::DomeRolls`]).
pub fn init(g: &mut Game) {
    crate::determinize::track_dome_combat(g);
    let mut mi = 0;
    while let Some(m) = g.mons.ref_at(mi) {
        let cme_len = g.mons.list.len();
        mi += 1;
        abstract_monster::init(g, m);
        crate::cme_guard!(cme_len, g.mons.list.len(), mi);
    }
}

/// `usePreBattleAction()` (:63-70); `useUniversalPreBattleAction` only acts under daily mods
/// and Endless blights.
pub fn use_pre_battle_action(g: &mut Game) {
    // !loading_post_combat: always, in a fresh combat
    let mut mi = 0;
    while let Some(m) = g.mons.ref_at(mi) {
        let cme_len = g.mons.list.len();
        mi += 1;
        crate::monsters::use_pre_battle_action(g, m);
        crate::cme_guard!(cme_len, g.mons.list.len(), mi);
    }
}

/// `areMonstersDead()` (:72-80).
pub fn are_monsters_dead(g: &Game) -> bool {
    g.mons.list.iter().all(|m| m.c.is_dead || m.escaped)
}

/// `areMonstersBasicallyDead()` (:82-90).
pub fn are_monsters_basically_dead(g: &Game) -> bool {
    g.mons.list.iter().all(|m| m.c.is_dying || m.c.is_escaping)
}

/// `applyPreTurnLogic()` (:92-102).
pub fn apply_pre_turn_logic(g: &mut Game) {
    let mut mi = 0;
    while let Some(m) = g.mons.ref_at(mi) {
        let cme_len = g.mons.list.len();
        mi += 1;
        let me = Creature::Monster(m);
        if !g.core(me).is_dying && !g.core(me).is_escaping {
            if !has_power(g, me, PowerId::Barricade) {
                creature::lose_block_all(g, me);
            }
            creature::apply_start_of_turn_powers(g, me);
        }
        crate::cme_guard!(cme_len, g.mons.list.len(), mi);
    }
}

/// `queueMonsters()` (:115-121).
pub fn queue_monsters(g: &mut Game) {
    let mut mi = 0;
    while let Some(m) = g.mons.ref_at(mi) {
        let cme_len = g.mons.list.len();
        mi += 1;
        let mo = g.mons.get(m);
        if !mo.is_dead_or_escaped() || mo.c.half_dead {
            g.am.monster_queue.push_back(m);
        }
        crate::cme_guard!(cme_len, g.mons.list.len(), mi);
    }
}

/// `haveMonstersEscaped()` (:123-131).
pub fn have_monsters_escaped(g: &Game) -> bool {
    g.mons.list.iter().all(|m| m.escaped)
}

/// `getRandomMonster(exception, aliveOnly, rng)` (:161-207) with a seeded stream. Java copies
/// the candidates into a temporary list and draws an index into it; the port counts them and
/// takes the drawn one in list order (the same pick, without allocating).
pub fn get_random_monster_card_random(
    g: &mut Game,
    exception: Option<MonRef>,
    alive_only: bool,
) -> Option<MonRef> {
    if are_monsters_basically_dead(g) {
        return None;
    }
    let alive = |m: &crate::monsters::Monster| !m.c.half_dead && !m.c.is_dying && !m.c.is_escaping;
    match exception {
        None => {
            if alive_only {
                let n = g.mons.list.iter().filter(|m| alive(m)).count() as i32;
                if n == 0 {
                    None
                } else {
                    let i = rng!(
                        g,
                        CardRandomRng.random_range(0, n - 1),
                        site!("MonsterGroup#getRandomMonster")
                    );
                    g.mons
                        .list
                        .iter()
                        .filter(|m| alive(m))
                        .nth(i as usize)
                        .map(|m| m.r)
                }
            } else {
                let n = g.mons.list.len() as i32;
                let i = rng!(
                    g,
                    CardRandomRng.random_range(0, n - 1),
                    site!("MonsterGroup#getRandomMonster")
                );
                Some(g.mons.list[i as usize].r)
            }
        }
        Some(ex) => {
            if g.mons.list.len() == 1 {
                return Some(g.mons.list[0].r);
            }
            let candidate = |m: &crate::monsters::Monster| m.r != ex && (!alive_only || alive(m));
            let n = g.mons.list.iter().filter(|m| candidate(m)).count() as i32;
            if n == 0 {
                if alive_only {
                    return None;
                }
                // Java would throw on tmp.get(random(0, -1)); unreachable with >= 2 monsters.
                unreachable!("getRandomMonster: no candidate besides the exception");
            }
            let i = rng!(
                g,
                CardRandomRng.random_range(0, n - 1),
                site!("MonsterGroup#getRandomMonster")
            );
            g.mons
                .list
                .iter()
                .filter(|m| candidate(m))
                .nth(i as usize)
                .map(|m| m.r)
        }
    }
}

/// `applyEndOfTurnPowers()` (:321-339).
pub fn apply_end_of_turn_powers(g: &mut Game) {
    let mut mi = 0;
    while let Some(m) = g.mons.ref_at(mi) {
        let cme_len = g.mons.list.len();
        mi += 1;
        let me = Creature::Monster(m);
        if !g.core(me).is_dying && !g.core(me).is_escaping {
            creature::apply_end_of_turn_triggers(g, me);
        }
        crate::cme_guard!(cme_len, g.mons.list.len(), mi);
    }
    let mut i = 0;
    while i < g.player.c.powers.len() {
        let cme_len = g.player.c.powers.len();
        let p = g.player.c.powers[i];
        powers::at_end_of_round(g, p);
        i += 1;
        crate::cme_guard!(cme_len, g.player.c.powers.len(), i);
    }
    let mut mi = 0;
    while let Some(m) = g.mons.ref_at(mi) {
        let cme_len = g.mons.list.len();
        mi += 1;
        let me = Creature::Monster(m);
        if !g.core(me).is_dying && !g.core(me).is_escaping {
            let mut i = 0;
            while i < g.core(me).powers.len() {
                let cme_len = g.core(me).powers.len();
                let p = g.core(me).powers[i];
                powers::at_end_of_round(g, p);
                i += 1;
                crate::cme_guard!(cme_len, g.core(me).powers.len(), i);
            }
        }
        crate::cme_guard!(cme_len, g.mons.list.len(), mi);
    }
}

/// `MonsterGroup.update()` (:257-283): per monster, `update()`; its only logic is the expiry of
/// the death and escape timers, which R-DEATH/R-ESCAPE run only at release points
/// ([`abstract_monster::finalize_pending`]). Hover bookkeeping is UI.
pub fn update_at_release_point(g: &mut Game) {
    // DESIGN §4.8: only deaths and escapes pending at the boundary finalise, and none can start
    // between the release test and here.
    debug_assert_eq!(
        crate::settle::pending_monsters(g),
        g.release.pending_monsters,
        "a monster death or escape started between the release test and its finalisation"
    );
    g.release.finalising = true;
    // Index loop: `endBattle` may run inside, and the list never shrinks.
    let mut i = 0;
    while i < g.mons.list.len() {
        let cme_len = g.mons.list.len();
        let m = g.mons.list[i].r;
        abstract_monster::finalize_pending(g, m);
        i += 1;
        crate::cme_guard!(cme_len, g.mons.list.len(), i);
    }
    g.release.finalising = false;
}
