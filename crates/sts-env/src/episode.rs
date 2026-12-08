//! One env episode of the real game, stepped by hand: the env's machinery for one slot (an
//! [`EnvSlot`] with the env and game configs, the single-legal auto-applies and the `auto`
//! policies), kept between calls, with no autoreset. The Python binding's `EnvEpisode` and the C
//! ABI's `StsEnv` both wrap it, so creating, copying and stepping an episode mean one thing.

use sts_engine::input::Input;

use crate::EnvGame;
use crate::buffers::RingStore;
use crate::config::EnvConfig;
use crate::config_source::GameConfig;
use crate::slot::EnvSlot;
use crate::sts::{StsConfig, StsGame};

/// Why a [`EnvEpisode::step`] was refused or failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepError {
    /// The episode had already ended.
    Over,
    /// The action is masked out (and, `unmasked`, the engine has no such input either).
    Illegal(i32),
    /// The `input` override does not parse, or the engine does not allow it in place of the
    /// action's own input.
    BadInput(String),
    /// The engine panicked: the game may be half-updated, and the episode is over.
    Engine(String),
}

impl std::fmt::Display for StepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StepError::Over => write!(f, "the episode is over"),
            StepError::Illegal(a) => write!(f, "action {a} is masked out"),
            StepError::BadInput(m) => write!(f, "{m}"),
            StepError::Engine(m) => write!(f, "engine error: {m}"),
        }
    }
}

pub struct EnvEpisode {
    pub slot: EnvSlot<StsGame>,
    /// The game config, for `copy` (whose slot runs the pool's: `EnvGame::pool_config`).
    pub sts: StsConfig,
    pub cfg: EnvConfig,
    /// One ring row: the current decision's observation, mask and step outputs.
    pub ring: RingStore,
    pub ended: bool,
}

impl EnvEpisode {
    /// The episode `seed` plays under a parsed config (the real game only), settled to its first
    /// agent decision. Refuses a seed that spells a trial name, a start that ends before any
    /// agent decision, and a broken start.
    pub fn new(env: EnvConfig, game: GameConfig, seed: u64) -> Result<Self, String> {
        let GameConfig::Sts(sts) = game else {
            return Err("an env episode needs the real game (game='sts')".into());
        };
        env.validate()?;
        sts.validate()?;
        if !StsGame::seed_allowed(seed) {
            return Err(format!(
                "seed {seed:#x} spells a trial name; no episode plays it"
            ));
        }
        let cfg = env.episode();
        let mut slot = EnvSlot::<StsGame>::new(0, 0, &sts);
        slot.set_seed_queue(&[seed]);
        let mut ring = RingStore::new(1, 1);
        {
            let mut view = ring.view();
            let (mut out, _) = view.slot(0, None);
            let mut row = out.row(0);
            slot.reset_into(&mut row, &cfg);
        }
        if let Some(why) = &slot.broken {
            return Err(format!("seed {seed:#x}: {why}"));
        }
        Ok(Self {
            slot,
            sts,
            cfg,
            ring,
            ended: false,
        })
    }

    /// A copy at the current decision (the search pool's clone, `EnvSlot::copy_episode_from`):
    /// the same observation, and the same steps from here under the pool's game config
    /// (`EnvGame::pool_config`: the free-kill detector off). Its input log starts empty.
    pub fn copy(&self) -> Result<Self, String> {
        if self.ended {
            return Err("the episode is over: nothing to copy".into());
        }
        let sts = StsGame::pool_config(&self.sts);
        let mut slot = EnvSlot::<StsGame>::new(0, 0, &sts);
        slot.copy_episode_from(&self.slot);
        Ok(Self {
            slot,
            sts,
            cfg: self.cfg.clone(),
            ring: self.ring.clone(),
            ended: false,
        })
    }

    /// Takes one agent action (no autoreset); `Ok(true)` when the episode ended. A refusal
    /// leaves the decision as it was. `unmasked`: the action is taken when the engine allows its
    /// input, whatever the env's conventions mask. `input`: an engine input (protocol string)
    /// the action applies in place of its own.
    pub fn step(
        &mut self,
        action: i32,
        unmasked: bool,
        input: Option<&str>,
    ) -> Result<bool, StepError> {
        if self.ended {
            return Err(StepError::Over);
        }
        let open = self.slot.is_legal(action)
            || (unmasked
                && u16::try_from(action)
                    .is_ok_and(|a| self.slot.game.engine_actions().iter().any(|&(b, _)| b == a)));
        if !open {
            return Err(StepError::Illegal(action));
        }
        if let Some(text) = input {
            let parsed: Input = text
                .parse()
                .map_err(|e| StepError::BadInput(format!("{e}")))?;
            if !self.slot.game.override_next_input(action as u16, parsed) {
                return Err(StepError::BadInput(format!(
                    "the engine does not allow {text:?} in place of action {action}'s own input at this decision"
                )));
            }
        }
        if !self.slot.is_legal(action) {
            self.slot.game.unmask(action as u16);
            self.slot.reread_mask();
        }
        let mut view = self.ring.view();
        let (mut out, _) = view.slot(0, None);
        let mut row = out.row(0);
        match self.slot.step_no_reset(action, &mut row, &self.cfg) {
            Ok(ended) => {
                self.ended = ended;
                Ok(ended)
            }
            Err(m) => {
                self.ended = true;
                Err(StepError::Engine(m))
            }
        }
    }

    /// Every flat action whose engine input the engine allows at the current decision, whatever
    /// the env's conventions mask, with that input. Empty after the episode's end.
    pub fn engine_actions(&mut self) -> Vec<(u16, Input)> {
        if self.ended {
            return Vec::new();
        }
        self.slot.game.engine_actions()
    }

    /// Every engine input the episode applied, in order (auto-applied ones included); a copy's
    /// log starts at the copy.
    pub fn inputs(&self) -> &[Input] {
        self.slot.game.inputs()
    }
}
