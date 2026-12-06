"""The bridge takes a reward relic first, whatever the network picks (on by default, ``launch
--no-take-relics`` off; the network's policy only).

On a COMBAT_REWARD screen, a relic not in `RELIC_TAKE_EXCLUDED` is taken before anything else.
Skipping a relic never returns it to the pool, and these relics only add. Left to the network:
- a bottle (its pick is forced and can be a misplay);
- Juzu Bracelet (it loses ? fights);
- Tiny Chest (it loses events);
- Omamori (it can block a curse that Darkstone Periapt or Du-Vu Doll would pay for);
- Dead Branch (its cards can fill the hand and block draws);
- Necronomicon (an unremovable curse);
- any relic while the Sapphire key is offered (the key-or-relic choice).

An egg is a relic like any other here, so it goes before a card reward and upgrades the card, except where
`egg.card_first` keeps the card first (a card whose upgrade can be worse, by the network's value).

`RelicTaker` wraps a policy ``choose(sh) -> action``. The agent gives the run and the simulator's
prediction (`shadow.simulate`) one each, so the prediction takes the same relics. The advisor's
green glow reads the same list (`advisor.relic_take`).
"""

from __future__ import annotations

import json

KIND_COL = 0  # scalars' decision-kind column (as `take`'s)
ITEM0 = 207  # the first reward-item action (32 of them); PROCEED, 239, follows
ITEMS = 32

RELIC_TAKE_EXCLUDED = frozenset({"Bottled Flame", "Bottled Lightning", "Bottled Tornado", "Juzu Bracelet", "Tiny Chest",
                                 "Omamori", "Dead Branch", "Necronomicon"})


def relic_index(labels: list[str], mask) -> int | None:
    """The reward item to take at a COMBAT_REWARD screen whose items are ``labels`` (``"RELIC:<name>"``,
    ``"SAPPHIRE_KEY"``, other types by name), or None: the first relic not excluded whose action is legal."""
    if "SAPPHIRE_KEY" in labels:
        return None
    for i, label in enumerate(labels[:ITEMS]):
        if label.startswith("RELIC:") and label[6:] not in RELIC_TAKE_EXCLUDED and mask[ITEM0 + i]:
            return i
    return None


def reward_labels(sh) -> list[str]:
    """The shadow's reward items at its current decision, read from a copy of its replica brought up to
    the env's inputs (the replica itself is left as it was)."""
    rep = sh.replica.copy()
    for x in sh.inputs[rep.step:]:
        rep.act(x)
    return replica_labels(rep)


def replica_labels(rep) -> list[str]:
    """`reward_labels` of a replica at the reward screen itself."""
    import sts_env._native as nat

    names = nat.vocab_names()["relic"]
    out = []
    for r in json.loads(rep.state_json())["ui"]["combat_reward"]["rewards"]:
        label = r["type"]
        if label == "RELIC":
            label = "RELIC:" + (r["relic"] if isinstance(r["relic"], str) else names[r["relic"]])
        out.append(label)
    return out


class RelicTaker:
    """``choose`` with the relic rule (module docs); ``taken`` counts the relics it took in place of
    the network's action. With ``net``, an egg before a card reward follows `egg.card_first`; without, the egg
    is taken first like any relic."""

    def __init__(self, choose, net=None):
        from .search import KIND_NAMES

        self.choose, self.net, self.kind, self.taken = choose, net, KIND_NAMES.index("COMBAT_REWARD"), 0
        self.cards_first: list[dict] = []

    def __call__(self, sh) -> int:
        obs = sh.observation()
        if int(obs["scalars"][0][KIND_COL]) == self.kind:
            labels = reward_labels(sh)
            i = relic_index(labels, sh.mask())
            if i is not None:
                if self.net is not None:
                    from .egg import card_first

                    held = card_first(sh, self.net, labels, i)
                    if held is not None:
                        self.cards_first.append(held)
                        return ITEM0 + held["card_item"]
                self.taken += 1
                return ITEM0 + i
        return self.choose(sh)
