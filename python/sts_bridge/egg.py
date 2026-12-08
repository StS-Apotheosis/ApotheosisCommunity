"""An egg (Frozen, Molten, Toxic) is taken before a card reward, so the card arrives upgraded, unless the card the
network picks is one whose upgrade can be worse (`SITUATIONAL`) and the network's value prefers it unupgraded by more
than `MARGIN`. A card off the list never consults the value: the egg goes first.

`SITUATIONAL`: cards whose upgrade drops a keyword a deck can want. Exhaust: Limit Break, Calculated Gamble, Hologram,
Rainbow, Discovery, Secret Technique, Secret Weapon, Thinking Ahead. Ethereal: Echo Form, Apparition (``Ghostly``).
Example: a Limit Break that exhausts, for Feel No Pain or Dead Branch.

`MARGIN`: in pi3c10's own A20 play (244 screens where the card came unupgraded but the egg would have upgraded it), the
value moved from -0.016 to +0.059 between the card and its upgrade (5 % quantile -0.002). Every one of those runs ended
the same with the card upgraded or not, so differences of this size are noise; 0.01 keeps them from deciding.

`card_first` plays both orders on copies (the run's env and replica stay as they are), the card picked by the network
on the egg-first copy, the same slot on the other, every other reward by the relic rule and the network.
"""

from __future__ import annotations

from .relic import ITEM0, KIND_COL, relic_index, replica_labels

EGGS = frozenset({"Frozen Egg 2", "Molten Egg 2", "Toxic Egg 2"})
SITUATIONAL = frozenset({"Limit Break", "Calculated Gamble", "Hologram", "Rainbow", "Discovery", "Secret Technique",
                         "Secret Weapon", "Thinking Ahead", "Echo Form", "Ghostly"})
MARGIN = 0.01
SCREEN_STEPS = 64  # actions to leave the reward screens on a copy; more means a copy that never left them


class _Branch:
    """A copy of a shadow's env and replica, stepped together."""

    def __init__(self, sh):
        self.env, self.rep = sh.env.copy(), sh.replica.copy()
        for x in sh.env.inputs()[sh.replica.step:]:
            self.rep.act(x)
        self.seen = len(self.env.inputs())  # an env copy's input log does not carry the original's

    def _sync(self) -> None:
        inputs = self.env.inputs()
        for x in inputs[self.seen:]:
            self.rep.act(x)
        self.seen = len(inputs)

    def step(self, action: int) -> None:
        self.env.step(int(action))
        self._sync()

    def kind(self) -> int:
        return int(self.env.observation()["scalars"][0][KIND_COL])

    def value_after_screens(self, net, reward: int, card: int) -> float | None:
        """The network's value at the first decision past the reward screens (relics by the relic rule, the rest
        greedy), or None if the run ended or never left them."""
        for _ in range(SCREEN_STEPS):
            if self.env.done:
                return None
            obs = self.env.observation()
            mask = obs["mask"][0]
            k = int(obs["scalars"][0][KIND_COL])
            if k not in (reward, card):
                return float(net.value(obs, mask))
            i = relic_index(replica_labels(self.rep), mask) if k == reward else None
            self.step(ITEM0 + i if i is not None else net.greedy(obs, mask))
        return None


def card_first(sh, net, labels: list[str], relic_item: int) -> dict | None:
    """At a COMBAT_REWARD screen whose items are ``labels`` and whose relic to take is item ``relic_item``: when it is
    an egg, a card reward is on offer and the network's pick there is a `SITUATIONAL` card the egg would upgrade, and
    the network values the run with it unupgraded above the upgraded run by more than `MARGIN`, the record of that
    case (``card_item``, the item to take instead); otherwise None."""
    from .search import KIND_NAMES

    reward, card = KIND_NAMES.index("COMBAT_REWARD"), KIND_NAMES.index("CARD_REWARD")
    if labels[relic_item][6:] not in EGGS or "CARD" not in labels:
        return None
    card_item = labels.index("CARD")
    deck0 = len(sh.env.deck())

    up = _Branch(sh)
    up.step(ITEM0 + relic_item)
    up_labels = replica_labels(up.rep)
    if "CARD" not in up_labels:
        return None
    up.step(ITEM0 + up_labels.index("CARD"))
    if up.kind() != card:
        return None
    obs = up.env.observation()
    pick = int(net.greedy(obs, obs["mask"][0]))
    up.step(pick)
    deck = up.env.deck()
    if len(deck) <= deck0 or deck[deck0]["id"] not in SITUATIONAL or deck[deck0]["upgrades"] == 0:
        return None
    name = deck[deck0]["id"]

    plain = _Branch(sh)
    plain.step(ITEM0 + card_item)
    if plain.kind() != card or not plain.env.observation()["mask"][0][pick]:
        return None
    plain.step(pick)
    deck = plain.env.deck()
    if len(deck) <= deck0 or deck[deck0]["id"] != name or deck[deck0]["upgrades"] != 0:
        return None

    v_up, v_plain = up.value_after_screens(net, reward, card), plain.value_after_screens(net, reward, card)
    if v_up is None or v_plain is None or v_plain <= v_up + MARGIN:
        return None
    return {"floor": int(sh.env.floor), "card": name, "card_item": card_item, "egg": labels[relic_item][6:],
            "v_unupgraded": v_plain, "v_upgraded": v_up}
