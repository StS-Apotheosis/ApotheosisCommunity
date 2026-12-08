"""`EnvEpisode.inputs(start)` is the input history from index ``start`` on, so a reader can take only the new inputs
after each step: run with ``python -m pytest python/sts_bridge/tests/test_env_inputs.py``."""

from __future__ import annotations

import numpy as np

from sts_bridge.shadow import Shadow


def _played(steps: int) -> Shadow:
    sh = Shadow(1, 20, None, "none", True)
    for _ in range(steps):
        if sh.done:
            break
        sh.step(int(np.flatnonzero(sh.mask())[0]))
    return sh


def test_inputs_from_start_is_the_tail_of_the_history():
    env = _played(40).env
    whole = env.inputs()
    assert len(whole) > 10
    assert env.inputs(0) == whole
    for k in range(len(whole) + 3):
        assert env.inputs(k) == whole[k:]


def test_new_inputs_taken_step_by_step_add_up_to_the_history():
    sh = Shadow(1, 20, None, "none", True)
    taken: list[str] = []
    for _ in range(40):
        if sh.done:
            break
        sh.step(int(np.flatnonzero(sh.mask())[0]))
        taken += sh.env.inputs(len(taken))
    assert taken == sh.env.inputs()
