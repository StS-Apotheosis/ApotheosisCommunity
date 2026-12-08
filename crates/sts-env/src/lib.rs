//! The RL layer over the simulator (DESIGN §7, §8): the fixed flat action layout, the typed
//! observation schema, the batched `VecEnvCore` (rayon, per-env panic isolation, same-step
//! autoreset, final pool, seed queues), and the [`game::EnvGame`] contract a game implements.
//!
//! No PyO3 here: `sts-py` binds this crate to Python. The env drives the real game,
//! [`sts::StsGame`] (`sts-engine` combats, read through [`sts::PublicView`]); the placeholder
//! [`toy::ToyGame`] is kept as a test fixture of the env machinery (it can inject panics and
//! has a HAND_SELECT decision).

#![forbid(unsafe_code)]

pub mod buffers;
pub mod config;
pub mod config_source;
pub mod derive;
pub mod episode;
pub mod game;
pub mod layout;
pub mod preview;
pub mod prof;
pub mod schema;
pub mod search;
pub mod seed;
pub mod sizes;
pub mod slot;
pub mod sts;
pub mod toy;
pub mod vec_env;

pub use config::{AutoPolicy, EnvConfig};
pub use game::{EnvGame, GameStats, StaticTables, Status};
pub use vec_env::{CHUNK, CoreError, VecEnvCore};
