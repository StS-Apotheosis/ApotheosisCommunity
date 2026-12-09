//! Name ids: the block holds every string of the state as a `u32` into one process-wide table.
//! The table starts with 0 = "" (none), then the engine's id vocabularies in order (cards,
//! relics, potions, powers, ...: `sts_env::sts::meta::vocab_names`), so those ids are fixed for
//! a build; any other string (a screen, a room class, an intent, an event's class) gets the next
//! id the first time a block holds it, so its id can differ between processes. Ids never change
//! or go away within a process.
//!
//! Lookups take a read lock, so fills on several threads do not wait on each other; only a
//! string the table has never seen takes the write lock.

use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

#[derive(Default)]
struct Table {
    text: Vec<String>,
    id: HashMap<String, u32>,
}

impl Table {
    fn add(&mut self, s: &str) -> u32 {
        if let Some(&i) = self.id.get(s) {
            return i;
        }
        let i = u32::try_from(self.text.len()).expect("fewer than 2^32 names");
        self.text.push(s.to_string());
        self.id.insert(s.to_string(), i);
        i
    }
}

pub struct Names(RwLock<Table>);

impl Names {
    fn seeded() -> Names {
        let mut t = Table::default();
        t.add("");
        for (_, vocab) in sts_env::sts::meta::vocab_names() {
            for s in vocab {
                t.add(&s);
            }
        }
        Names(RwLock::new(t))
    }

    /// The id of `s`, added when new.
    pub fn intern(&self, s: &str) -> u32 {
        if let Some(&i) = self.0.read().unwrap_or_else(|e| e.into_inner()).id.get(s) {
            return i;
        }
        self.0.write().unwrap_or_else(|e| e.into_inner()).add(s)
    }

    /// Calls `f` with the text of `id`, `None` for an id never assigned.
    pub fn with_text<T>(&self, id: u32, f: impl FnOnce(Option<&str>) -> T) -> T {
        let t = self.0.read().unwrap_or_else(|e| e.into_inner());
        f(t.text.get(id as usize).map(String::as_str))
    }

    /// The texts of ids `from..len()`, each followed by a NUL byte.
    pub fn table_from(&self, from: u32) -> String {
        let t = self.0.read().unwrap_or_else(|e| e.into_inner());
        let mut out = String::new();
        for s in t.text.iter().skip(from as usize) {
            out.push_str(s);
            out.push('\0');
        }
        out
    }

    pub fn len(&self) -> usize {
        self.0.read().unwrap_or_else(|e| e.into_inner()).text.len()
    }
}

/// The process's table.
pub fn names() -> &'static Names {
    static NAMES: OnceLock<Names> = OnceLock::new();
    NAMES.get_or_init(Names::seeded)
}
