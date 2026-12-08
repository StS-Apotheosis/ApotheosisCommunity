//! The env config's one parser, over any [`ConfigSource`]: a Python dict (crates/sts-py) or JSON
//! ([`JsonSource`], the C ABI's and any other caller's). Every binding builds its
//! [`EnvConfig`] and [`GameConfig`] here, so the keys, defaults and refusals cannot drift apart.
//!
//! A source answers typed reads of one table's keys; the parser owns everything else: which keys
//! exist, which combine, what each defaults to and every message. An absent key and a null value
//! read alike, as unset (`contains` tells them apart where a key's mere presence is refused).

use std::path::PathBuf;

use crate::config::{AutoPolicy, EnvConfig, decision_kind_code};
use crate::game::EnvGame;
use crate::sts::{
    Episode, ExamConfig, ExamHeal, Sampler, ScenarioPick, Scenarios, StsConfig, StsGame,
};
use crate::toy::{ToyConfig, ToyGame};

/// A parsed config: the game with its own settings, beside the [`EnvConfig`].
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq)]
pub enum GameConfig {
    Sts(StsConfig),
    Toy(ToyConfig),
}

/// One table of a config (the top level, or `sts`, `sts.exam`, `toy`, `auto`), read by key.
///
/// Each read returns `Ok(None)` for an absent key or a null value, and `Err` (the message naming
/// the key) for a value of another type. Integers are read wide and narrowed by the parser.
pub trait ConfigSource: Sized {
    /// The table's keys; `Err` when a key is not a string.
    fn keys(&self) -> Result<Vec<String>, String>;
    /// The key is present, even with a null value.
    fn contains(&self, key: &str) -> Result<bool, String>;
    fn bool(&self, key: &str) -> Result<Option<bool>, String>;
    fn int(&self, key: &str) -> Result<Option<i64>, String>;
    fn float(&self, key: &str) -> Result<Option<f64>, String>;
    fn string(&self, key: &str) -> Result<Option<String>, String>;
    fn strings(&self, key: &str) -> Result<Option<Vec<String>>, String>;
    /// An int or a list of ints, a bool refused anywhere in it (`Err`'s text is not shown: the
    /// parser names the rule).
    fn ints(&self, key: &str) -> Result<Option<Vec<i64>>, String>;
    /// A file path (Python: a `str` or any `os.PathLike`).
    fn path(&self, key: &str) -> Result<Option<PathBuf>, String> {
        Ok(self.string(key)?.map(PathBuf::from))
    }
    fn table(&self, key: &str) -> Result<Option<Self>, String>;
    /// Runs `f` (a file read) with the caller's interpreter lock released, where it has one.
    fn detached<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        f()
    }
}

/// A value the parser reads from a source.
trait Read: Sized {
    fn read<S: ConfigSource>(s: &S, key: &str) -> Result<Option<Self>, String>;
}

macro_rules! read_int {
    ($($t:ty),*) => {$(
        impl Read for $t {
            fn read<S: ConfigSource>(s: &S, key: &str) -> Result<Option<Self>, String> {
                s.int(key)?
                    .map(|v| {
                        <$t>::try_from(v).map_err(|_| {
                            format!("config[{key:?}]: {v} is out of range for {}", stringify!($t))
                        })
                    })
                    .transpose()
            }
        }
    )*};
}
read_int!(u8, u32, i32);

impl Read for bool {
    fn read<S: ConfigSource>(s: &S, key: &str) -> Result<Option<Self>, String> {
        s.bool(key)
    }
}
impl Read for f64 {
    fn read<S: ConfigSource>(s: &S, key: &str) -> Result<Option<Self>, String> {
        s.float(key)
    }
}
impl Read for String {
    fn read<S: ConfigSource>(s: &S, key: &str) -> Result<Option<Self>, String> {
        s.string(key)
    }
}
impl Read for Vec<String> {
    fn read<S: ConfigSource>(s: &S, key: &str) -> Result<Option<Self>, String> {
        s.strings(key)
    }
}

fn get<T: Read, S: ConfigSource>(s: &S, key: &str) -> Result<Option<T>, String> {
    T::read(s, key)
}

pub const ENV_KEYS: &[&str] = &[
    "game",
    "sts",
    "decision_cap",
    "turn_cap",
    "stall_turns",
    "turn_stall_plays",
    "caps_lose",
    "stall_best",
    "revive_turn_cap",
    "auto",
    "single_legal_auto",
    "final_obs",
    "illegal",
    "hand_dmg",
    "max_auto_chain",
    "max_start_attempts",
    "crash_dir",
    "toy",
];

pub const STS_KEYS: &[&str] = &[
    "character",
    "episode",
    "neow_fraction",
    "final_act",
    "neow_ascension",
    "sampler",
    "hp_min",
    "encounters",
    "hp",
    "max_hp",
    "debug_hand_dmg_hash",
    "free_kill",
    "gold_escrow",
    "key_forfeit",
    "auto_claim_potions",
    "deck_select_no_potions",
    "afterstate_nodes",
    "match_game_auto",
    "match_game_solver",
    "discard_only_for_waiting_potion",
    "run_ends_at_kill",
    "secret_portal_decline",
    "deck_extra",
    "relics_extra",
    "potions",
    "potions_random",
    "content",
    "ascension",
    "scenarios",
    "scenario_pick",
    "exam",
];
/// The keys of `sts.exam` (the Act-2 exam, schema 1.12).
const EXAM_KEYS: &[&str] = &["encounters", "heal"];
/// The `sts` keys only the uniform sampler takes.
const UNIFORM_KEYS: &[&str] = &["encounters", "hp", "max_hp"];
/// The `sts` keys the file sampler refuses besides [`UNIFORM_KEYS`] and `hp_min`: they would
/// change the scenarios' loadouts (`ascension` is refused unless 0, by `StsConfig::validate`).
const FILE_REFUSED_KEYS: &[&str] = &["deck_extra", "relics_extra", "potions", "potions_random"];
pub const TOY_KEYS: &[&str] = &[
    "max_hp",
    "potion_chance_pct",
    "encounter",
    "panic_per_mille",
];

fn check_keys<S: ConfigSource>(d: &S, allowed: &[&str], what: &str) -> Result<(), String> {
    for k in d.keys()? {
        if !allowed.contains(&k.as_str()) {
            return Err(format!("unknown {what} key {k:?} (allowed: {allowed:?})"));
        }
    }
    Ok(())
}

fn sts_err(e: impl std::fmt::Display) -> String {
    format!("sts config: {e}")
}

/// Sets `$dst` to the key's value when the config names one.
macro_rules! set {
    ($src:expr, $key:literal => $dst:expr) => {
        if let Some(v) = get($src, $key)? {
            $dst = v;
        }
    };
}

/// The env and game configs of `cfg` (`None`: every default, the real game).
pub fn parse_config<S: ConfigSource>(cfg: Option<&S>) -> Result<(EnvConfig, GameConfig), String> {
    let mut env = EnvConfig::default();
    let Some(d) = cfg else {
        return Ok((env, GameConfig::Sts(StsConfig::default())));
    };
    check_keys(d, ENV_KEYS, "config")?;
    let game = get::<String, _>(d, "game")?.unwrap_or_else(|| StsGame::NAME.to_string());
    if game != StsGame::NAME && game != ToyGame::NAME {
        return Err(format!(
            "game {game:?} is not available (have: 'sts', the real engine, and 'toy', the \
             placeholder test fixture)"
        ));
    }
    for (key, owner) in [("sts", StsGame::NAME), ("toy", ToyGame::NAME)] {
        if game != owner && d.contains(key)? {
            return Err(format!(
                "config[{key:?}] configures game {owner:?}, but game is {game:?}"
            ));
        }
    }
    set!(d, "decision_cap" => env.decision_cap);
    set!(d, "turn_cap" => env.turn_cap);
    set!(d, "stall_turns" => env.stall_turns);
    set!(d, "turn_stall_plays" => env.turn_stall_plays);
    set!(d, "caps_lose" => env.caps_lose);
    set!(d, "stall_best" => env.stall_best);
    set!(d, "revive_turn_cap" => env.revive_turn_cap);
    set!(d, "single_legal_auto" => env.single_legal_auto);
    set!(d, "hand_dmg" => env.hand_dmg);
    set!(d, "max_auto_chain" => env.max_auto_chain);
    set!(d, "max_start_attempts" => env.max_start_attempts);
    if let Some(v) = d.path("crash_dir")? {
        env.crash_dir = Some(v);
    }
    if let Some(v) = get::<String, _>(d, "final_obs")? {
        env.final_obs_all_done = match v.as_str() {
            "truncated" => false,
            "all" => true,
            _ => return Err("final_obs must be 'truncated' or 'all'".into()),
        };
    }
    if let Some(v) = get::<String, _>(d, "illegal")? {
        env.raise_on_illegal = match v.as_str() {
            "flag" => false,
            "raise" => true,
            _ => return Err("illegal must be 'flag' or 'raise'".into()),
        };
    }
    if let Some(auto) = d.table("auto")? {
        for k in auto.keys()? {
            let kind = decision_kind_code(&k)?;
            let pol = get::<String, _>(&auto, &k)?
                .ok_or_else(|| format!("config[\"auto\"][{k:?}] must be a policy name"))?;
            env.auto[kind] = AutoPolicy::parse(&pol)?;
        }
    }
    if game == StsGame::NAME {
        let sts = parse_sts(d, &mut env)?;
        return Ok((env, GameConfig::Sts(sts)));
    }
    let mut toy = ToyConfig::default();
    if let Some(t) = d.table("toy")? {
        check_keys(&t, TOY_KEYS, "toy config")?;
        set!(&t, "max_hp" => toy.max_hp);
        set!(&t, "potion_chance_pct" => toy.potion_chance_pct);
        if let Some(v) = get::<u8, _>(&t, "encounter")? {
            if !(1..=3).contains(&v) {
                return Err("toy encounter must be 1, 2 or 3".into());
            }
            toy.encounter = Some(v);
        }
        set!(&t, "panic_per_mille" => toy.panic_per_mille);
    }
    Ok((env, GameConfig::Toy(toy)))
}

/// The real game's config from the top-level table `d` (its `sts` table and the scenario file);
/// a run episode's caps default in `env` here.
fn parse_sts<S: ConfigSource>(d: &S, env: &mut EnvConfig) -> Result<StsConfig, String> {
    let mut sts = StsConfig::default();
    // The scenario file's path (`sts.scenarios`), loaded once the content mode is known.
    let mut scenarios: Option<PathBuf> = None;
    if let Some(t) = d.table("sts")? {
        check_keys(&t, STS_KEYS, "sts config")?;
        // The class every episode plays (absent or "ironclad": the Ironclad). Its starting HP is
        // the Uniform sampler's default `max_hp`, which `max_hp` sets.
        if let Some(c) = get::<String, _>(&t, "character")? {
            sts = sts.with_character(crate::sts::parse_character(&c).map_err(sts_err)?);
        }
        // `episode` ("combat" | "act" | "run") and `neow_fraction` (act and run only). A run
        // episode's decision cap defaults to `RUN_DECISION_CAP` and its combats' turn cap to
        // `RUN_TURN_CAP` when the config names none.
        if let Some(e) = get::<String, _>(&t, "episode")? {
            sts.episode = Episode::parse(&e).map_err(sts_err)?;
            if sts.episode == Episode::Run && get::<u32, _>(d, "decision_cap")?.is_none() {
                env.decision_cap = crate::sts::RUN_DECISION_CAP;
            }
            if sts.episode == Episode::Run && get::<u32, _>(d, "turn_cap")?.is_none() {
                env.turn_cap = crate::sts::RUN_TURN_CAP;
            }
        }
        if let Some(f) = get::<f64, _>(&t, "neow_fraction")? {
            sts.neow_fraction = f as f32;
        }
        // Left out, the env's default (`StsConfig::plays_final_act`); `StsConfig::validate` owns
        // the rules.
        if let Some(b) = get::<bool, _>(&t, "final_act")? {
            sts.final_act = Some(b);
        }
        // The Act-2 exam: `{"encounters": [...], "heal": "ascension"}`, act episodes only
        // (`StsConfig::validate`).
        if let Some(x) = t.table("exam")? {
            check_keys(&x, EXAM_KEYS, "sts.exam config")?;
            let encounters = get::<Vec<String>, _>(&x, "encounters")?
                .ok_or("sts config: exam needs encounters (a list of keys)")?;
            let heal = match get::<String, _>(&x, "heal")? {
                None => ExamHeal::default(),
                Some(h) => ExamHeal::parse(&h).map_err(sts_err)?,
            };
            sts.exam = Some(ExamConfig {
                encounters: encounters
                    .iter()
                    .map(|n| StsConfig::parse_encounter(n))
                    .collect::<Result<_, _>>()
                    .map_err(|e| format!("sts config: exam: {e}"))?,
                heal,
            });
        }
        let name = get::<String, _>(&t, "sampler")?.unwrap_or_else(|| "uniform".to_string());
        sts.sampler = Sampler::parse(&name, get(&t, "hp_min")?).map_err(sts_err)?;
        let file = matches!(sts.sampler, Sampler::File { .. });
        if let Some(p) = get::<String, _>(&t, "scenario_pick")? {
            if !file {
                return Err(format!(
                    "sts config: scenario_pick applies to the file sampler only (sampler is \
                     {name:?})"
                ));
            }
            sts.sampler = Sampler::File {
                pick: ScenarioPick::parse(&p).map_err(sts_err)?,
            };
        }
        if sts.sampler != Sampler::Uniform {
            for k in UNIFORM_KEYS {
                if t.contains(k)? {
                    let why = if file {
                        "plays each scenario's encounter and HP as written"
                    } else {
                        "draws its own encounter and HP (hp_min sets the HP range)"
                    };
                    return Err(format!(
                        "sts config: {k:?} applies to the uniform sampler only; sampler \
                         {name:?} {why}"
                    ));
                }
            }
        }
        if file {
            for k in FILE_REFUSED_KEYS {
                if t.contains(k)? {
                    return Err(format!(
                        "sts config: {k:?} does not apply to the file sampler, which plays \
                         each scenario's loadout as written"
                    ));
                }
            }
        }
        scenarios = t.path("scenarios")?;
        // The switches; each field's doc in `StsConfig` says what it does and its default.
        set!(&t, "debug_hand_dmg_hash" => sts.debug_hand_dmg_hash);
        set!(&t, "free_kill" => sts.free_kill);
        set!(&t, "gold_escrow" => sts.gold_escrow);
        set!(&t, "key_forfeit" => sts.key_forfeit);
        set!(&t, "auto_claim_potions" => sts.auto_claim_potions);
        set!(&t, "deck_select_no_potions" => sts.deck_select_no_potions);
        set!(&t, "afterstate_nodes" => sts.afterstate_nodes);
        set!(&t, "match_game_auto" => sts.match_game_auto);
        set!(&t, "match_game_solver" => sts.match_game_solver);
        set!(&t, "discard_only_for_waiting_potion" => sts.discard_only_for_waiting_potion);
        set!(&t, "run_ends_at_kill" => sts.run_ends_at_kill);
        set!(&t, "secret_portal_decline" => sts.secret_portal_decline);
        if let Some(v) = get::<Vec<String>, _>(&t, "encounters")? {
            sts.encounters = v
                .iter()
                .map(|n| StsConfig::parse_encounter(n))
                .collect::<Result<_, _>>()?;
        }
        set!(&t, "max_hp" => sts.max_hp);
        if let Some(v) = get(&t, "hp")? {
            sts.hp = Some(v);
        }
        if let Some(v) = get::<Vec<String>, _>(&t, "deck_extra")? {
            sts.deck_extra = v
                .iter()
                .map(|n| StsConfig::parse_card(n))
                .collect::<Result<_, _>>()
                .map_err(|e| format!("sts config: deck_extra: {e}"))?;
        }
        if let Some(v) = get::<Vec<String>, _>(&t, "relics_extra")? {
            sts.relics_extra = v
                .iter()
                .map(|n| StsConfig::parse_relic(n))
                .collect::<Result<_, _>>()
                .map_err(|e| format!("sts config: relics_extra: {e}"))?;
        }
        if let Some(v) = get::<Vec<String>, _>(&t, "potions")? {
            sts.potions = v
                .iter()
                .map(|n| StsConfig::parse_potion(n))
                .collect::<Result<_, _>>()
                .map_err(|e| format!("sts config: potions: {e}"))?;
        }
        set!(&t, "potions_random" => sts.potions_random);
        if let Some(v) = get::<String, _>(&t, "content")? {
            sts.content = StsConfig::parse_content(&v).map_err(sts_err)?;
        }
        // One level (an int) or the levels drawn per episode (a list of ints): `ascension`, and
        // `neow_ascension` (the levels of the Neow starts).
        sts.ascension = levels(&t, "ascension")?.unwrap_or(sts.ascension);
        sts.neow_ascension = levels(&t, "neow_ascension")?.unwrap_or(sts.neow_ascension);
    }
    // The file sampler's table: read and checked here, once per config (a VecEnv shares it
    // between its slots), off the caller's interpreter lock.
    match (matches!(sts.sampler, Sampler::File { .. }), scenarios) {
        (true, Some(path)) => {
            let content = sts.content.clone();
            let table = d
                .detached(|| Scenarios::load(&path, content.as_deref()))
                .map_err(|e| format!("sts config: scenarios: {e}"))?;
            sts.scenarios = Some(table);
        }
        (true, None) => {
            return Err(
                "sts config: sampler \"file\" needs scenarios (a scenario file's path)".into(),
            );
        }
        (false, Some(_)) => {
            return Err(format!(
                "sts config: scenarios apply to the file sampler only (sampler is {:?})",
                sts.sampler.name()
            ));
        }
        (false, None) => {}
    }
    sts.validate().map_err(sts_err)?;
    Ok(sts)
}

/// Ascension levels: one int or a list of ints, never a bool.
fn levels<S: ConfigSource>(t: &S, key: &str) -> Result<Option<Vec<i32>>, String> {
    let bad = || format!("sts config: {key} must be an int or a list of ints (not a bool)");
    let Some(v) = t.ints(key).map_err(|_| bad())? else {
        return Ok(None);
    };
    v.into_iter()
        .map(|x| i32::try_from(x).map_err(|_| bad()))
        .collect::<Result<_, _>>()
        .map(Some)
}

/// A config as JSON: an object whose keys and values are the Python dict's, with paths as strings.
pub struct JsonSource<'a>(pub &'a serde_json::Map<String, serde_json::Value>);

impl JsonSource<'_> {
    fn value(&self, key: &str) -> Option<&serde_json::Value> {
        self.0.get(key).filter(|v| !v.is_null())
    }

    fn typed<T>(
        &self,
        key: &str,
        what: &str,
        f: impl FnOnce(&serde_json::Value) -> Option<T>,
    ) -> Result<Option<T>, String> {
        match self.value(key) {
            None => Ok(None),
            Some(v) => f(v)
                .map(Some)
                .ok_or_else(|| format!("config[{key:?}]: expected {what}, got {v}")),
        }
    }
}

impl<'a> ConfigSource for JsonSource<'a> {
    fn keys(&self) -> Result<Vec<String>, String> {
        Ok(self.0.keys().cloned().collect())
    }
    fn contains(&self, key: &str) -> Result<bool, String> {
        Ok(self.0.contains_key(key))
    }
    fn bool(&self, key: &str) -> Result<Option<bool>, String> {
        self.typed(key, "a bool", |v| v.as_bool())
    }
    fn int(&self, key: &str) -> Result<Option<i64>, String> {
        self.typed(key, "an integer", |v| v.as_i64())
    }
    fn float(&self, key: &str) -> Result<Option<f64>, String> {
        self.typed(key, "a number", |v| v.as_f64())
    }
    fn string(&self, key: &str) -> Result<Option<String>, String> {
        self.typed(key, "a string", |v| v.as_str().map(str::to_string))
    }
    fn strings(&self, key: &str) -> Result<Option<Vec<String>>, String> {
        self.typed(key, "a list of strings", |v| {
            v.as_array()?
                .iter()
                .map(|x| x.as_str().map(str::to_string))
                .collect()
        })
    }
    fn ints(&self, key: &str) -> Result<Option<Vec<i64>>, String> {
        self.typed(key, "an int or a list of ints", |v| match v {
            serde_json::Value::Array(a) => a.iter().map(|x| x.as_i64()).collect(),
            _ => v.as_i64().map(|x| vec![x]),
        })
    }
    fn table(&self, key: &str) -> Result<Option<Self>, String> {
        let map: &'a serde_json::Map<String, serde_json::Value> = self.0;
        match map.get(key).filter(|v| !v.is_null()) {
            None => Ok(None),
            Some(v) => v
                .as_object()
                .map(|o| Some(JsonSource(o)))
                .ok_or_else(|| format!("config[{key:?}]: expected an object, got {v}")),
        }
    }
}

/// The config in `json` (an object, or `null` for every default), parsed by [`parse_config`].
pub fn parse_config_json(json: &str) -> Result<(EnvConfig, GameConfig), String> {
    let v: serde_json::Value =
        serde_json::from_str(json).map_err(|e| format!("config JSON: {e}"))?;
    match &v {
        serde_json::Value::Null => parse_config::<JsonSource>(None),
        serde_json::Value::Object(m) => parse_config(Some(&JsonSource(m))),
        _ => Err("config JSON: expected an object or null".into()),
    }
}

/// A config from `(key, value)` pairs, parsed by [`parse_config`]: a key is a dotted path of
/// tables (`"sts.episode"`, `"auto.MAP"`), a value is JSON text (`20`, `true`, `[0, 20]`) or else
/// a bare string (`run`). A repeated key, or one both a value and a table, is refused.
pub fn parse_config_pairs<'k, 'v>(
    pairs: impl IntoIterator<Item = (&'k str, &'v str)>,
) -> Result<(EnvConfig, GameConfig), String> {
    let mut root = serde_json::Map::new();
    for (key, text) in pairs {
        let value = serde_json::from_str(text)
            .unwrap_or_else(|_| serde_json::Value::String(text.to_string()));
        let mut parts: Vec<&str> = key.split('.').collect();
        let last = parts.pop().filter(|k| !k.is_empty());
        let (Some(last), false) = (last, parts.iter().any(|p| p.is_empty())) else {
            return Err(format!("config key {key:?}: an empty part"));
        };
        let mut table = &mut root;
        for p in parts {
            let next = table
                .entry(p.to_string())
                .or_insert_with(|| serde_json::Value::Object(Default::default()));
            table = next
                .as_object_mut()
                .ok_or_else(|| format!("config key {key:?}: {p:?} already holds a value"))?;
        }
        if table.insert(last.to_string(), value).is_some() {
            return Err(format!("config key {key:?}: given twice"));
        }
    }
    parse_config(Some(&JsonSource(&root)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sts(c: &(EnvConfig, GameConfig)) -> &StsConfig {
        match &c.1 {
            GameConfig::Sts(s) => s,
            GameConfig::Toy(_) => panic!("not the real game"),
        }
    }

    #[test]
    fn json_and_pairs_agree() {
        let j = parse_config_json(
            r#"{"sts": {"episode": "run", "ascension": 20, "final_act": true,
                "neow_fraction": 1, "character": "ironclad"}, "auto": {"MAP": "first_legal"}}"#,
        )
        .unwrap();
        let p = parse_config_pairs([
            ("sts.episode", "run"),
            ("sts.ascension", "20"),
            ("sts.final_act", "true"),
            ("sts.neow_fraction", "1.0"),
            ("sts.character", "\"ironclad\""),
            ("auto.MAP", "first_legal"),
        ])
        .unwrap();
        assert_eq!(j.0, p.0);
        assert_eq!(sts(&j).ascension, vec![20]);
        assert_eq!(sts(&j).final_act, Some(true));
        assert_eq!(sts(&j).episode, Episode::Run);
        assert_eq!(j.0.decision_cap, crate::sts::RUN_DECISION_CAP);
        assert!(sts(&j) == sts(&p));
    }

    #[test]
    fn defaults_for_null_and_empty() {
        let n = parse_config_json("null").unwrap();
        let e = parse_config_json("{}").unwrap();
        assert_eq!(n.0, e.0);
        assert!(sts(&n) == sts(&e));
    }

    #[test]
    fn refusals_name_the_key() {
        let err = |j: &str| parse_config_json(j).unwrap_err();
        assert!(err(r#"{"bogus": 1}"#).contains("unknown config key \"bogus\""));
        assert!(err(r#"{"sts": {"bogus": 1}}"#).contains("unknown sts config key"));
        assert!(err(r#"{"decision_cap": -1}"#).contains("out of range for u32"));
        assert!(err(r#"{"decision_cap": "x"}"#).contains("config[\"decision_cap\"]"));
        assert!(err(r#"{"sts": {"ascension": true}}"#).contains("not a bool"));
        assert!(err(r#"{"sts": {"ascension": [0, false]}}"#).contains("not a bool"));
        assert!(err(r#"{"game": "toy", "sts": {}}"#).contains("configures game"));
        assert!(err(r#"{"sts": {"sampler": "file"}}"#).contains("needs scenarios"));
        assert!(err("[1]").contains("an object or null"));
        let pairs = parse_config_pairs([("sts.episode", "run"), ("sts.episode", "act")]);
        assert!(pairs.unwrap_err().contains("given twice"));
        let pairs = parse_config_pairs([("sts", "1"), ("sts.episode", "act")]);
        assert!(pairs.unwrap_err().contains("already holds a value"));
    }
}
