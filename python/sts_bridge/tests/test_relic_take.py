"""The bridge takes a reward relic first (`sts_bridge.relic`), bar the excluded ones and Sapphire-key screens:
run with ``python -m pytest python/sts_bridge/tests/test_relic_take.py``."""

from __future__ import annotations

import numpy as np
import pytest

from sts_bridge.relic import ITEM0, RELIC_TAKE_EXCLUDED, RelicTaker, relic_index


def _mask(*legal: int) -> np.ndarray:
    m = np.zeros(256, dtype=bool)
    m[list(legal)] = True
    return m


ALL = _mask(*range(ITEM0, ITEM0 + 4))


def test_first_relic_not_excluded():
    assert relic_index(["GOLD", "RELIC:Vajra", "CARD"], ALL) == 1
    assert relic_index(["RELIC:Bottled Flame", "RELIC:Vajra"], ALL) == 1


@pytest.mark.parametrize("name", sorted(RELIC_TAKE_EXCLUDED))
def test_excluded_left_to_network(name):
    assert relic_index(["GOLD", "RELIC:" + name, "CARD"], ALL) is None


def test_sapphire_key_screen_left_to_network():
    assert relic_index(["RELIC:Vajra", "SAPPHIRE_KEY"], ALL) is None


def test_masked_item_not_taken():
    assert relic_index(["GOLD", "RELIC:Vajra"], _mask(ITEM0)) is None


def _reward_screen():
    """A shadow at its first reward screen with an item to take (Neow's has none), played there by the bridge's biased
    random policy."""
    from sts_bridge.agent import choose_random
    from sts_bridge.search import KIND_NAMES
    from sts_bridge.shadow import Shadow

    reward = KIND_NAMES.index("COMBAT_REWARD")
    rng = np.random.default_rng(0)
    for seed in range(1, 20):
        sh = Shadow(seed, 0, None, stop="none", final_act=True)
        for _ in range(3000):
            if sh.done or (int(sh.observation()["scalars"][0][0]) == reward and sh.mask()[ITEM0:ITEM0 + 32].any()):
                break
            sh.step(choose_random("biased", sh.mask(), rng))
        if not sh.done:
            return sh
    raise AssertionError("no seed reached a reward screen")


def test_reward_labels_read_the_screen_and_leave_the_replica():
    from sts_bridge.relic import reward_labels

    sh = _reward_screen()
    before = sh.replica.step
    labels = reward_labels(sh)
    assert labels and sh.replica.step == before
    assert [i for i in range(32) if sh.mask()[ITEM0 + i]] == list(range(len(labels)))


def test_taker_takes_the_relic_and_leaves_other_screens(monkeypatch):
    import sts_bridge.relic as relic

    sh = _reward_screen()
    first = int(np.flatnonzero(sh.mask()[ITEM0:ITEM0 + 32])[0])
    labels = ["GOLD"] * 32
    labels[first] = "RELIC:Vajra"
    monkeypatch.setattr(relic, "reward_labels", lambda s: labels)
    calls = []
    taker = RelicTaker(lambda s: calls.append(1) or 239)
    assert taker(sh) == ITEM0 + first and taker.taken == 1 and not calls
    labels[first] = "RELIC:Omamori"
    assert taker(sh) == 239 and taker.taken == 1 and calls == [1]
