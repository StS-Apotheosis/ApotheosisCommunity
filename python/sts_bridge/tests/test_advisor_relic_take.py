"""A reward relic glows green whatever the network picks, except a bottle, Juzu, Tiny Chest, Omamori, Dead Branch, Necronomicon, or any relic
while the Sapphire key is offered: run with ``python -m pytest python/sts_bridge/tests/test_advisor_relic_take.py``."""

from __future__ import annotations

from sts_bridge.advisor import relic_take

CANDS = [(207, "opt 0"), (208, "opt 1"), (209, "opt 2"), (239, "confirm")]


def _gs(*rewards: dict) -> dict:
    return {"screen_type": "COMBAT_REWARD", "screen_state": {"rewards": list(rewards)}}


GOLD = {"reward_type": "GOLD", "gold": 20}
CARD = {"reward_type": "CARD"}


def _relic(name: str) -> dict:
    return {"reward_type": "RELIC", "relic": {"name": name, "id": name}}


def test_takes_a_never_worse_relic():
    assert relic_take("COMBAT_REWARD", CANDS, _gs(GOLD, _relic("Darkstone Periapt"), CARD)) == 208


def test_leaves_excluded_relics_to_the_network():
    for name in ("Bottled Flame", "Bottled Lightning", "Bottled Tornado", "Juzu Bracelet", "Tiny Chest", "Omamori",
                 "Dead Branch", "Necronomicon"):
        assert relic_take("COMBAT_REWARD", CANDS, _gs(GOLD, _relic(name), CARD)) is None


def test_sapphire_key_screen_left_to_the_network():
    key = {"reward_type": "SAPPHIRE_KEY"}
    assert relic_take("COMBAT_REWARD", CANDS, _gs(_relic("Vajra"), key)) is None


def test_other_screens_untouched():
    assert relic_take("SHOP", CANDS, _gs(_relic("Vajra"))) is None
    assert relic_take("COMBAT_REWARD", CANDS, {"screen_type": "CARD_REWARD"}) is None
