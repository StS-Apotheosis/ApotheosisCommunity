"""An egg goes before a card reward unless `egg.card_first` keeps the card first:
run with ``python -m pytest python/sts_bridge/tests/test_egg_card.py``."""

from __future__ import annotations

import numpy as np

from sts_bridge.egg import EGGS, card_first
from sts_bridge.relic import ITEM0, RelicTaker


def test_not_an_egg_never_consults_the_net():
    assert card_first(None, None, ["RELIC:Vajra", "CARD"], 0) is None


def test_egg_without_a_card_reward_is_taken():
    for egg in sorted(EGGS):
        assert card_first(None, None, ["GOLD", "RELIC:" + egg], 1) is None


def test_taker_takes_the_card_when_card_first_says_so(monkeypatch):
    import sts_bridge.egg as egg
    import sts_bridge.relic as relic
    from sts_bridge.tests.test_relic_take import _reward_screen

    sh = _reward_screen()
    legal = [int(i) for i in np.flatnonzero(sh.mask()[ITEM0:ITEM0 + 32])]
    labels = ["GOLD"] * 32
    labels[legal[0]] = "RELIC:Frozen Egg 2"
    card_item = (legal[0] + 1) % 32  # card_first is stubbed, so this item need not be legal
    labels[card_item] = "CARD"
    monkeypatch.setattr(relic, "reward_labels", lambda s: labels)
    record = {"card": "Limit Break", "card_item": card_item}
    monkeypatch.setattr(egg, "card_first", lambda s, n, l, i: record)
    taker = RelicTaker(lambda s: 239, net=object())
    assert taker(sh) == ITEM0 + card_item and taker.taken == 0 and taker.cards_first == [record]
    monkeypatch.setattr(egg, "card_first", lambda s, n, l, i: None)
    assert taker(sh) == ITEM0 + legal[0] and taker.taken == 1


def test_taker_without_net_takes_the_egg(monkeypatch):
    import sts_bridge.relic as relic
    from sts_bridge.tests.test_relic_take import _reward_screen

    sh = _reward_screen()
    first = int(np.flatnonzero(sh.mask()[ITEM0:ITEM0 + 32])[0])
    labels = ["CARD"] * 32
    labels[first] = "RELIC:Molten Egg 2"
    monkeypatch.setattr(relic, "reward_labels", lambda s: labels)
    taker = RelicTaker(lambda s: 239)
    assert taker(sh) == ITEM0 + first and taker.taken == 1 and taker.cards_first == []
