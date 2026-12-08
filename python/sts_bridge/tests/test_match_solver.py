"""Match and Keep's solver always in the bridge's played run (`sts_bridge.launch`, `sts_bridge.agent`, `sts_bridge.shadow`),
never in training: the engine's default is the rule, and the mod refuses, naming what is missing, where the solver cannot
run (no switch back to the rule)."""

from pathlib import Path

import numpy as np
import pytest

from sts_bridge import batch, launch, shadow
from sts_bridge.estimate import Rollout
from sts_bridge.match_values import no_match_solver
from sts_bridge.shadow import Shadow, env_config, match_solver_refusal, with_match_solver
from sts_bridge.winif import SimpleValues
from sts_env._native import EnvEpisode

# A20 Ironclad seed whose Act 1 holds Match and Keep under the random policy below (found by a scan of seeds 1-400).
MK_SEED = 10


def play(seed: int, match_solver, after_table: int | None = None) -> Shadow:
    """The random policy's run of ``seed``; with ``after_table``, stopped that many actions after the first table."""
    rng = np.random.default_rng(seed)
    sh = Shadow(seed, 20, stop="act_end", match_solver=match_solver)
    while not sh.done and len(sh.actions) < 3000:
        if after_table is not None and sh.match_sets and len(sh.actions) >= sh.match_sets[0][0] + after_table:
            break
        sh.step(int(rng.choice(np.flatnonzero(sh.mask().reshape(-1)))))
    return sh


def test_training_plays_the_rule():
    # The engine's default (`StsConfig::match_game_solver` false) is every trainer's: no training config turns it on.
    cfg = env_config(20)
    assert "match_game_solver" not in cfg["sts"]
    assert EnvEpisode(cfg, MK_SEED).match_game_solver is False
    trainer = Path(__file__).resolve().parents[2] / "sts_train"
    assert not [p for p in trainer.rglob("*.py") if "match_game_solver" in p.read_text()]


def test_launch_and_batch_have_no_switch_back_to_the_rule(capsys):
    for flag in ("--match-solver", "--no-match-solver"):
        with pytest.raises(SystemExit):
            launch.parse_args(["--seed-long", "5", flag])
        with pytest.raises(SystemExit):
            batch.main(["--n", "1", "--policy", "random", flag])


def test_launch_refuses_a_missing_w_export_naming_it(tmp_path):
    with pytest.raises(SystemExit, match="no W export at .*w_p3c10") as e:
        launch.match_solver_path(None, None, str(tmp_path / "model"), "random", 20, "none", True, "ironclad",
                                 root=tmp_path)
    assert "rule" not in str(e.value)


def test_launch_main_refuses_instead_of_playing_the_rule(monkeypatch, capsys):
    def missing(*a, **k):
        raise SystemExit("Match and Keep's solver: no W export at models/w_p3c10")

    monkeypatch.setattr(launch, "match_solver_path", missing)
    launched = []
    monkeypatch.setattr(launch.subprocess, "Popen", lambda *a, **k: launched.append(a) or pytest.fail("launched"))
    assert launch.main(["--seed-long", "5", "--policy", "random", "--no-hud", "--w-model", "none"]) == 2
    assert "no W export" in capsys.readouterr().out and not launched


def test_a_shadow_job_without_a_w_export_is_refused(tmp_path):
    from sts_bridge.agent import run_shadow

    job = {"mode": "shadow", "seed": "5", "seed_long": 5, "ascension": 20, "policy": "random", "policy_seed": 5,
           "fps": 60, "pause": 0, "out": str(tmp_path), "predict": False}
    r = run_shadow(job, None)
    assert r["ok"] is False and r["class"] == "match_solver" and 'job["match_solver"]' in r["why"]
    r = run_shadow({**job, "match_solver": str(tmp_path / "absent")}, None)
    assert r["ok"] is False and r["class"] == "match_solver" and "absent" in r["why"]


def test_an_engine_without_the_solver_is_refused(monkeypatch):
    class OldEpisode:  # the v1.1.0 wheel's EnvEpisode: no table, no switch, no pools
        pass

    monkeypatch.setattr(shadow, "EnvEpisode", OldEpisode)
    why = match_solver_refusal(env_config(20))
    assert "set_match_values" in why and "rule" not in why
    with pytest.raises(RuntimeError, match="set_match_values"):
        with_match_solver(env_config(20))


def test_a_config_the_solver_cannot_drive_is_refused():
    assert "match_game_auto" in match_solver_refusal({"sts": {"match_game_auto": False}})
    assert "afterstate_nodes" in match_solver_refusal({"sts": {"afterstate_nodes": False}})


def test_the_switch_needs_the_rule_and_copies_inherit_it():
    ep = EnvEpisode(env_config(20), MK_SEED)
    ep.match_game_solver = True
    assert ep.copy().match_game_solver is True
    off = EnvEpisode({**env_config(20), "sts": {**env_config(20)["sts"], "match_game_auto": False}}, MK_SEED)
    with pytest.raises(ValueError, match="match_game_auto"):
        off.match_game_solver = True


def test_the_played_run_sets_the_table_before_the_first_flip_and_replays_it():
    # The solver refuses (an engine panic) a flip without the floor's table, so stepping past the event proves the table
    # came first; the rebuilt env (`rebuild_env`, a resync's) replays it at the same action count, and the same actions
    # without it are refused.
    sh = play(MK_SEED, SimpleValues(), after_table=3)
    assert sh.env.match_game_solver is True and not sh.done
    assert len(sh.match_sets) == 1
    at, table = sh.match_sets[0]
    assert at < len(sh.actions) and len(table) > 1
    rebuilt = sh.rebuild_env([])
    for k, v in sh.env.observation().items():
        assert np.array_equal(rebuilt.observation()[k], v), k
    bare = EnvEpisode(sh.cfg, sh.seed_u64)
    with pytest.raises(BaseException, match="no value table was set .*set_match_values"):
        for a in sh.actions:
            bare.step(a)


def test_a_shadow_without_a_solver_outside_the_mod_plays_the_rule():
    sh = play(MK_SEED, None)
    assert sh.match_sets == [] and sh.env.match_game_solver is False
    assert "match_game_solver" not in sh.cfg["sts"]


def test_lookahead_copies_play_the_rule():
    sh = Shadow(MK_SEED, 20, stop="act_end", match_solver=SimpleValues())
    assert sh.env.match_game_solver is True
    copy = sh.env.copy()
    no_match_solver(copy)
    assert copy.match_game_solver is False and sh.env.match_game_solver is True
    assert Rollout(sh.env, 1, "act", "act_end", 10).ep.match_game_solver is False
