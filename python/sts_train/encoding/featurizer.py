"""Observation tables -> token bags (docs/encoding/encoding.pdf §3-§5), batched, on the device.

A token is a sum of table rows (spec §2.4), so the featurizer's whole output is integers: for
every token, the indices of its rows in the `inventory.RowSpace` (0 = no row), plus where the
token sits and the two relation ids of spec §2.5. Nothing here is learned; `model.TokenEncoder`
turns the bags into vectors.

Tokens exist only for non-empty rows and legal actions. Each sample's tokens are compacted to
the front, in the spec's order (GLOBAL, VALUE, PLAYER, monsters, card rows, powers, relics,
potions, orbs, then with the ``meta`` switch the options and the map nodes, then actions:
`spec_data.TOKEN_ORDER`), and the batch is padded to its longest sample: the trunk never runs over
the tables' capacity.

**Draft 7** (`EncodingConfig.meta`; the spec's "Out-of-combat tokens"): GLOBAL gains the run
scalars, CARD rows a shop price and the bottle flag, OPTION tokens read the ``options`` rows
(their content ``O(r)`` per kind, from `spec_data.OPTION_CONTENT`), MAPNODE tokens the ``map``
rows (at MAP decisions by default), and a CHOOSE_OPTION action carries its option's ``O(r)``
with the option row as its source, except a MAP option's, whose source is its node's MAPNODE
token (the row ``options.ref_row`` names; ``map_src="option"`` is the ablation: the option row,
and no node is a source). A reward item is an owner of the creature relation: the REWARD option
of row k, its CHOOSE_OPTION and the OFFER_REWARD card rows whose ``group`` is k carry the
creature id ``ITEM_CREATURE_BASE + k`` (`spec_data.CREATURE_OF`). Off, the featurizer is draft 6's
to the row.

**Draft 8** (`EncodingConfig.history`, on top of ``meta``; schema 1.11): GLOBAL gains the run's
history scalars, ``cardBlizzRandomizer``, ``blizzardPotionMod`` and the ``?`` room's three chances
(in percent: the per-mille columns divided by 10) (`spec_data.HISTORY_FEATURES`), as its last
slots. Off, the featurizer is draft 7's to the row (and reads a schema before 1.11).

**Draft 9** (`EncodingConfig.acts`, on top of any lower draft; schema 1.13; the M5 run episodes):
GLOBAL gains the act (``scalars.act``, a categorical ``E_act``) as its last slot, and POWER the
card a power holds (``powers.card_id`` in ``E_card``, the CARD tokens' identity table, and
``powers.card_upgrades`` as a number of class ``C``; StasisPower's stolen card) after its own
slots (`spec_data.ACTS_FEATURES`). Every slot is a direct column read. Off, the featurizer is the
lower drafts' to the row (and reads a schema before 1.13).

**Draft 10** (`EncodingConfig.final`, on top of any lower draft; schema 1.16; the final act):
flags alone (`spec_data.FINAL_FEATURES`), each a token's last slot: GLOBAL the final act's
availability and the three keys, PLAYER its facing while Surrounded; with ``meta`` a MAPNODE the
``burning`` flag of the burning elite's node, whose symbol EMERALD then reads as ELITE (on the
gathered rows, in place: the slot keeps its place), and O(r) (an OPTION and its CHOOSE_OPTION)
the same for a MAP option's ``p2``, and ``key_link`` for a REWARD item with a key-pair partner
(``p3`` above 0, a direct read). Off, the featurizer is the lower drafts' to the row (and reads a
schema before 1.16, where EMERALD is never written).

**Draft 11** (`EncodingConfig.paths`, on top of ``meta`` and ``final``; schema 1.19; the map paths
spec, docs/research/2026-10-11-map-paths-spec.md section 3; `spec_data.PATHS_FEATURES`): a token
type ROOM, one token per sample whose ``map`` has a node (every decision of an act or run episode,
combat included; none in combat episodes), read from ``paths`` row 0 (the current node): its
symbol in ``E_room`` (EMERALD as ELITE plus ``room.burning``, draft 10's reading), its row in
``E_mapy`` (a MAP option's ``map_y`` reads the same y + 1 there), and its path features P(r), a
derived block of the path keys ``path.*`` (to the boss, the 14 counts, ``rest_none``, the 4-way
``E_greenkey``); with no current node (a zero row 0; from schema 1.26 the env writes the root there
before the act's first map click, ``exists`` 1 with ``row`` 0, which reads as a zero row:
`Featurizer._node_row`, the guard of docs/research/2026-11-11-map-route-spec.md section 3) none of
these adds a row. Its four bags are
the one part of a token that is not a sum of rows: for each the references of its ids and their
probabilities (``bags.p`` / 10000, float64 like the HP fractions) go out in ``Bags.mix``, and the
encoder sums ``p E[id]`` per bag through the bag's own learned map (`model.TokenEncoder`); an
empty bag adds nothing. An encounter's embedding (bags 1-2; the spec's 2.2b) is ``E_encounter[id]``
plus its expected monsters' ``E_monster`` rows (the static ``encounter_meta``, read once into
buffers as the card table is; the table's summands go out once per batch as
``Bags.mix["ENCOUNTER"]``). A MAP option's CHOOSE_OPTION adds P(r) of ``paths`` row 1 + its option row
(the same slots, so the same rows: the destination and the room it becomes read alike; its O(r)
already holds the destination's symbol and row) and takes its option row as source; no MAPNODE
token is made (MAPNODE keeps its type code and rows, unused). Off, the featurizer is the lower
drafts' to the row (and reads a schema before 1.19). **Wing Boots** (schema 1.20, the spec's 2.1b;
`EncodingConfig.wing`, resolved from the schema: on wherever ``paths`` has the columns): P(r) gains
the flights to the burning elite (``E_flights``: none, one, or unreachable; no row where
``green_key`` says it carries no meaning), and a MAP option's CHOOSE_OPTION the flag
``action.needs_wing`` (its move spends a charge); a schema-1.19 checkpoint is built and read
without them (`spec_data.WING_FEATURES`).

**Draft 12** (`EncodingConfig.draw`, on top of any lower draft; schema 1.21; the user's design of
2026-10-14, notes/design.md "Draw-odds features"; `spec_data.DRAW_FEATURES`): the env's
``cards_draw`` and ``next_hand`` tables (both zero out of combat). CARD gains three number slots
after every other: the odds that a copy of a draw-pile row's card is among the next D, D + 3 and 2D
cards drawn from the pile alone, ``cards_draw`` / 100 rounded to the integer percent (class O, the
fractions' knots every 10; 0, no row, on every other row: so the hand's, discard's and exhaust's
CARD bags are the lower draft's plus empty slots and still deduplicate). PLAYER gains nine after
every other: ``next_draw`` (D, class C) and the min and max over ten sampled next-turn hands of the
block, attack, best-block and best-attack totals (class Q, the shared quantity line). Every slot is
a column read (a block of derived values: another table than the token's own). Number keys alone,
after every other key: `--init-grow 1` starts them at zero (`TransformerAgent.zero_on_grow`), and
the grown model computes the checkpoint's function. Off, the featurizer is the lower drafts' to the
row (and reads a schema before 1.21; a 1.21 schema off reads as 1.20 does).

**Draft 13** (`EncodingConfig.gold`, on top of any lower draft; schema 1.24, the env's
``sts.gold_escrow``; reward fix II, docs/research/2026-10-19-persistent-charges-design.md "The
observation"; `spec_data.GOLD_FEATURES`): MONSTER gains two number slots after every other, direct
column reads of the gold line (class G): ``monsters.stolen_gold`` (a Looter's or Mugger's escrow, the
gold its death returns and its escape keeps) and ``monsters.gold_at_risk`` (the escrow while the
thief's escape is its next move); 0 (no row) for every other monster and with the env flag off.
Number keys alone, after every other key: `--init-grow 1` starts them at zero. Off, the featurizer is
the lower drafts' to the row (and reads a schema before 1.24, which it refuses with the switch on).

**Draft 14** (`EncodingConfig.s`, on top of ``paths``; no schema change; the S language,
docs/research/2026-10-30-s-language/s-language.pdf, and the build brief
docs/research/2026-10-31-s-build-brief.md, whose section A is the contract; `spec_data.S_FEATURES`):
the S tokens, read by the entity/action network alone (`encoding/v2.py`; `model.TransformerAgent`
refuses the switch). The obs dict carries, outside the env's schema as the WhatIf tokens were
carried, the key ``preview``: ``int16 [B, P, PCOLS]`` (`spec_data.PREVIEW_COLS`, P at most
`spec_data.PREVIEW_P_MAX`), the engine's consequences of each legal action played on K_S
determinized copies and diffed against the root, one row per token: the owning action's index,
the kind (`spec_data.S_KINDS`), the subject (`spec_data.S_SUBJ`), the kind's slots and the
``varies`` qualifier. One S token per row whose owner is a legal action of the sample (a row with
``action`` -1 is padding; a row owned by an illegal action is no token: the contract names the
owner a legal action, and the network never sees an orphan). The S tokens come after the ACTION
tokens, in the array's order (action-major, the contract's priority within an action). A token's
bag: the type row, ``E_skind``, ``E_ssubj``, the subject as its table reads it (a card row's
``E_card`` identity from the ``cards`` table, a card id, a relic's, a pile in ``E_loc``, a class; a potion
slot's token carries the slot's source id and POTION's ``new`` is its potion after: one id per table per bag),
a class), then each column as `spec_data.S_READ` reads it for the row's kind: a number on the
key of its class (``s.<column>_<class>``, the quantity line for HP, block and damage, the count
line for counts, gold, a relic counter, a power amount signed), an id in its entity table, a small
enumeration in the column's own table (``E_saux``, ``E_ssub``, ``E_sext``: the kind row tells the
meanings apart); ``min``, ``max`` and ``share`` (the writer's percent, class O) on ``varies`` tokens
alone; the flags' five bits and SELECT's skip as flag rows. The relation ids: ``action`` is the
owner (the per-action stage's mask reads it: the token is seen by its action and its siblings
and by nothing else; the kind tells an S token from an ACTION token); ``creature`` the subject's
creature id when the subject is a creature; ``src`` the subject's card row's or potion slot's
source id. The ACTION token gains the flag ``action.s_overflow``: its preview dropped tokens to the
budget. Absent ``preview`` key, or ``s`` off: no S tokens, and ``s`` off is the lower drafts' to the
row. The static (jagged) pass refuses a batch with S tokens (NotImplementedError: stage 2 of the
brief). `drop_preview` is the S dropout: a sample's rows emptied with a probability, so one network
trains with and without S (the user's half).

**Draft 15** (`EncodingConfig.route`, on top of ``paths``; schema 1.26; the map route spec,
docs/research/2026-11-11-map-route-spec.md section 3; `spec_data.ROUTE_FEATURES`): P(r) gains the 26
route columns of ``paths`` (columns 22-47: when rooms come and what one path can hold together) as
number slots of class M, direct column reads in the table's order, after every other slot of P(r)
(Wing Boots' flights included), so the ROOM token and a MAP option's CHOOSE_OPTION both read them.
And the root is read: before an act's first map click the env writes a virtual node in row 0
(``exists`` 1, ``symbol`` 0, ``row`` 0: `Featurizer.is_root`), whose row the ROOM token then reads as
a node's (its symbol and row add no row of ``E_room`` or ``E_mapy``), with one difference: P(root),
every slot of it, goes out as its own bag of rows (``Bags.mix["ROOM"]``'s fourth entry, no row at a
node) and reaches the token through the encoder's learned map ``room_root`` (`model.TokenEncoder`:
the bags' idiom), not as the token's own summands; at a node P(r) is the token's own, as before.
Off, the featurizer is the lower drafts' to the row and the root reads as no node (`_node_row`, the
guard). Number keys and one map alone: `--init-grow 1` starts them at zero
(`TransformerAgent.zero_on_grow`), and the grown model computes the checkpoint's function on every
observation of schema 1.26 (a root's ROOM token is then the checkpoint's "no current node").

**Draft 16** (the switch: schema 2.0, the other characters; docs/research/2026-11-22-multichar/switch section 2;
the features at the end of `spec_data.FEATURES`). **No switch**: every configuration reads it, and a schema before 2.0
is refused by name (`DRAFT16_COLUMNS`). A token type ORB, one token per ``orbs`` row whose ``orb_id`` is not 0 (an
empty slot is a token too), after the POTION tokens (`spec_data.TOKEN_ORDER`): its identity in ``E_orb``, its slot (the
row + 1: 1 is the orb evoked next) and its passive and evoke amounts as displayed (class Q); its creature is the player
and it has no source. PLAYER gains the character (``E_char``), the stance (``E_stance``; Neutral, 0, adds nothing) and
the number of orb slots (the ``orbs`` rows in use); GLOBAL the type of the last card played this combat (``E_lasttype``)
and three counters (Mantra gained, Frost and Lightning channelled this combat), and its select opener is looked up in
``E_power`` when its kind is POWER (`spec_data.SEL_SOURCE_TABLES`). C(r) gains twelve effect keys and ten effect flags
after today's (`spec_data.EFFECT_KEYS`, ``EFFECT_FLAGS``), and the card table covers every card id. The new slots of
GLOBAL and PLAYER follow the combat slots and come before every draft layer's; within a bag the slots that existed
keep their order (a bag is a sum in slot order, so an Ironclad's sums are those of before plus zero rows wherever the
migration starts a table at zero). In an Ironclad observation there is no ORB token, the stance and the three
counters add no row, and ``E_char`` and ``E_lasttype`` are the two tables a row of which is read.

The static per-card table (type, target per upgrade, where each typed effect's value comes from)
is built once from `spec_data.CARD_EFFECTS`, the env's `card_meta` and the generated card
definitions, and kept in buffers, so a checkpoint carries the table it was trained with.

**How a bag is computed.** Every summand is one *slot* of its token type's bag, and every slot
turns an integer ``v`` into a row the same way: ``c = clamp(v, lo, hi)``, row ``c + off`` when
``c > lo``, else no row. A number key has its knot range as ``lo..hi``; a categorical table
``0..rows-1`` (``-1..rows-1`` when index 0 is a real value); a flag ``0..1``. So a token type's
bags are one clamp, one compare and one add over a value matrix ``[tokens, slots]`` (`_Group`),
whose columns are observation columns taken as they are, or values derived from them. A value
below every range (`MISSING`) switches a slot off. This keeps the featurizer to a few dozen
tensor operations per batch, whatever the number of features.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from . import card_defs, gauntlet, inventory
from . import spec_data as S

# Token type codes: the combat types first, so their codes are the same with and without `meta`.
TYPE = {name: i for i, name in enumerate(inventory.token_types(meta=True, paths=True, s=True))}
# Spec §2.5 source ids (`spec_data.SOURCE_BASE`): 1 + card row, 97 + potion slot; draft 7:
# 102 + option row, 134 + map row.
CARD_SRC_BASE, POTION_SRC_BASE, OPTION_SRC_BASE, MAP_SRC_BASE = (S.SOURCE_BASE[t] for t in ("cards", "potions", "options", "map"))
PLAYER_CREATURE = 1
MONSTER_CREATURE_BASE = 2  # 2 + monster row
ITEM_CREATURE_BASE = S.ITEM_CREATURE_BASE  # draft 7: 8 + reward item (the option row of a REWARD option)
# The map table (draft 7): row y * 7 + x; row 105 is the boss, Java's (-1, 15).
MAP_WIDTH, MAP_BOSS_ROW, MAP_BOSS_XY = 7, 105, (-1, 15)
# Option content read as the stored value plus one (the map's x and y: E_mapx[x + 1], E_mapy[y + 1]).
OPTION_SHIFT = {"map_x": 1, "map_y": 1}

# Where a typed effect's value comes from (the `eff_src` buffer).
SRC_NONE, SRC_D, SRC_B, SRC_M, SRC_CONST = 0, 1, 2, 3, 4

MISSING = -(1 << 40)  # a value below every slot's range: the slot contributes no row
# Draft 8's scalars (schema 1.11): the three `?` chances (per mille), then the two pity counters.
HISTORY_COLUMNS = ("event_chance_monster", "event_chance_shop", "event_chance_treasure", "card_blizz_randomizer", "blizzard_potion_mod")
# Draft 9's power columns (schema 1.13): the card a power holds, its id + 1 and upgrades.
ACTS_POWER_COLUMNS = ("card_id", "card_upgrades")
# Draft 10's scalars (schema 1.16): the final act's availability, the three keys, the facing.
FINAL_COLUMNS = ("final_act", "ruby_key", "emerald_key", "sapphire_key", "facing_left")
# Draft 11's tables (schema 1.19): the map nodes' paths and the next rooms' bags.
PATHS_TABLES = ("paths", "bags")
BAG_COLUMNS = ("bag", "id", "p")
# A bag's probabilities are in units of 1/10000 (each non-empty bag sums to exactly 10000).
BAG_UNIT = 10000
# Draft 11's Wing Boots columns (schema 1.20), and the `green_key` codes under which the flights mean
# something (the burning elite reachable with the charges left, or not; 3 is the key held, 0 the final
# act off).
WING_COLUMNS = ("needs_wing", "flights_to_burning")
GREEN_KEY_REACHABLE, GREEN_KEY_UNREACHABLE = 1, 2
# Draft 11's static table: each encounter's expected monsters, `(monster_id, count)` pairs, the
# count in units of COUNT_UNIT (the spec's 2.2b).
ENCOUNTER_META = "encounter_meta"
COUNT_UNIT = 100
# The buffers that carry it (persistent: a checkpoint keeps the table it was trained with;
# `eval.encounter_table_note`, `ppo.check_encounter_table`).
ENCOUNTER_BUFFERS = ("featurizer.enc_monster", "featurizer.enc_count")
# Draft 12's tables (schema 1.21) and the columns its slots read, in the slots' order: CARD's three
# odds (in 1/10000, read as the rounded percent), PLAYER's D and eight totals.
DRAW_TABLES = S.DRAW_TABLES
DRAW_CARD_COLUMNS = tuple(name for token, name, *_ in S.DRAW_FEATURES if token == "CARD")
DRAW_PLAYER_COLUMNS = tuple(name for token, name, *_ in S.DRAW_FEATURES if token == "PLAYER")
# Draft 13's `monsters` columns (schema 1.24), in the slots' order.
GOLD_COLUMNS = S.GOLD_COLUMNS
# Draft 15's `paths` columns (schema 1.26), in the slots' order: the 26 route columns.
ROUTE_COLUMNS = S.ROUTE_COLUMNS
# Draft 16's reads (schema 2.0; no switch): the six scalars and the `orbs` table's columns. A schema without them is
# refused by name (`Featurizer.__init__`).
DRAFT16_COLUMNS = {"scalars": ("character", "stance", "last_card_type", "mantra_gained", "frost_channeled", "lightning_channeled"),
                   "orbs": ("orb_id", "passive", "evoke")}
# Draft 14's `preview` array (the S tokens' contract, docs/research/2026-10-31-s-build-brief.md section A):
# its columns by name, its bounds, the kinds' and subjects' codes.
PREVIEW_COLS = S.PREVIEW_COLS
PV = {name: i for i, name in enumerate(PREVIEW_COLS)}
PREVIEW_P_MAX, PREVIEW_PCOLS = S.PREVIEW_P_MAX, S.PREVIEW_PCOLS
S_KIND = {name: i for i, name in enumerate(S.S_KINDS)}
S_SUBJ = {name: i for i, name in enumerate(S.S_SUBJ)}
# The S kinds' number columns and the readings `spec_data.S_READ` gives them (the slots' classes per column).
S_NUM_COLUMNS = ("new", "delta", "n", "sub")


@dataclass
class EncodingConfig:
    """The spec's switches (§6 "Variants"). The defaults are the spec's baseline."""

    hints: bool = True  # the six summary hints of §5
    effects: bool = True  # the typed card effects of §4: the effect keys, raw magic and the effect flags
    mixer: bool = True  # MLP_tau on every token (off: t = x)
    value_token: bool = True  # a VALUE readout token (off: V = v(R))
    numbers: str = "shared"  # "shared": one number line for class Q; "own": a table per key; "linear": one interval per key
    upgrade: str = "delta"  # "delta": E_card + Delta_card; "separate": an identity row of its own for the upgraded card
    siblings: bool = True  # the sibling relation bias beta_sib of §2.5 (off: the model of before 2026-10-02)
    meta: bool = False  # draft 7: the out-of-combat tokens (off: the combat encoding to the row)
    map_tokens: str = "map"  # with meta: MAPNODE tokens at MAP decisions only ("map") or on every decision ("always")
    map_src: str = "node"  # with meta: a MAP option's action takes its node's token as source ("node") or its option row ("option")
    history: bool = False  # draft 8 (needs meta): the run's history scalars on GLOBAL (schema 1.11)
    acts: bool = False  # draft 9: the act on GLOBAL, a power's held card on POWER (schema 1.13)
    final: bool = False  # draft 10: the keys, the facing, the burning elite, a reward's key link (schema 1.16)
    paths: bool = False  # draft 11 (needs meta and final): the ROOM token, MAP actions' destinations, no MAPNODE (schema 1.19)
    # Draft 11's Wing Boots columns (schema 1.20): None (the default) resolves from the schema (`Featurizer`:
    # on when `paths` has them), so a schema-1.19 checkpoint keeps its model and a 1.20 one gains them.
    wing: bool | None = None
    draw: bool = False  # draft 12: the draw odds on CARD, the next turn's sampled hands on PLAYER (schema 1.21)
    gold: bool = False  # draft 13: the thieves' escrow on MONSTER (schema 1.24, the env's gold_escrow)
    s: bool = False  # draft 14 (needs paths): the S tokens of the obs dict's `preview` array (the entity/action network's)
    route: bool = False  # draft 15 (needs paths): P(r)'s 26 route columns, the root read on the ROOM token (schema 1.26)

    def __post_init__(self) -> None:
        if self.history and not self.meta:
            raise ValueError("history=1 (draft 8) needs meta=1: its scalars are read beside draft 7's")
        if self.paths and not (self.meta and self.final):
            raise ValueError("paths=1 (draft 11) needs meta=1 and final=1: its MAP actions carry O(r) and its symbols read EMERALD as draft 10 does")
        if self.paths and self.map_tokens != "map":
            raise ValueError(f"paths=1 (draft 11) makes no MAPNODE token: map_tokens={self.map_tokens!r} contradicts it")
        if self.wing and not self.paths:
            raise ValueError("wing=1 (Wing Boots' columns, schema 1.20) is draft 11's: it needs paths=1")
        if self.s and not self.paths:
            raise ValueError("s=1 (the S tokens, draft 14) needs paths=1: the S type's code follows ROOM's")
        if self.route and not self.paths:
            raise ValueError("route=1 (draft 15) needs paths=1: its columns are P(r)'s, and the root is the ROOM token's")
        if self.numbers not in ("shared", "own", "linear"):
            raise ValueError(f"numbers must be shared, own or linear, not {self.numbers!r}")
        if self.upgrade not in ("delta", "separate"):
            raise ValueError(f"upgrade must be delta or separate, not {self.upgrade!r}")
        if self.map_tokens not in ("map", "always"):
            raise ValueError(f"map_tokens must be map or always, not {self.map_tokens!r}")
        if self.map_src not in S.MAP_SRC:
            raise ValueError(f"map_src must be node or option, not {self.map_src!r}")

    def token_types(self) -> list[str]:
        return inventory.token_types(self.meta, self.paths, self.s)

    def knots(self) -> dict[str, list]:
        if self.numbers == "linear":
            return {c: (ks if c == inventory.FRACTION_CLASS else [ks[0], ks[-1]]) for c, ks in S.KNOTS.items()}
        return dict(S.KNOTS)

    def shared(self) -> dict[str, int]:
        return dict(S.SHARED) if self.numbers == "shared" else {}

    def row_space(self) -> inventory.RowSpace:
        extra = {"E_card_up": inventory.cat_tables()["E_card"]} if self.upgrade == "separate" else {}
        return inventory.RowSpace(knots=S.KNOTS, extra_cat=extra, meta=self.meta, history=self.history, acts=self.acts,
                                  final=self.final, paths=self.paths, wing=bool(self.wing), draw=self.draw, gold=self.gold, s=self.s,
                                  route=self.route)


@dataclass
class Bags:
    """A batch's tokens, flat. Tokens of one type are contiguous (`slices`), and within a type
    they are ordered by sample, then by table row."""

    batch: int
    length: int  # the padded sequence length (the longest sample)
    lengths: torch.Tensor  # [B] tokens per sample
    slices: dict[str, slice]  # token type -> its range in the flat arrays
    idx: dict[str, torch.Tensor]  # token type -> [M_type, K_type] int32 row indices (0 = none)
    frac: dict[str, torch.Tensor]  # "PLAYER", "MONSTER" -> [M_type] float64: hp / max_hp
    b: torch.Tensor  # [M] sample
    pos: torch.Tensor  # [M] position in the sample's sequence
    kind: torch.Tensor  # [M] token type (index into spec_data.TOKEN_TYPES)
    creature: torch.Tensor  # [M] 0 none, 1 player, 2 + monster row; draft 7: 8 + reward item
    src: torch.Tensor  # [M] 0 none, 1 + card row, 97 + potion slot; draft 7: 102 + option row, 134 + map row
    action: torch.Tensor  # [M] action index, -1 for a state token
    counts: dict[str, torch.Tensor] = field(default_factory=dict)  # token type -> [B] tokens of that type
    # The static slots (`Featurizer.forward`'s ``caps``): token type -> [M_type] bool, False on
    # the slots past the type's tokens (their ``pos`` is -1); None without caps.
    valid: dict[str, torch.Tensor] | None = None
    # Draft 11's bags: "ROOM" -> ``(ref [M, R] long, p [M, R] float64, bag [M, R] long)``, each bag
    # entry's reference (a row of the embedding matrix, or for an encounter its row of the
    # encounter table), probability and bag (`Featurizer._bags`); "ENCOUNTER" -> ``(rows [E, 9]
    # int32, w [E, 9] float64)``, the encounter table's summands (`Featurizer._encounters`).
    # Draft 15 (``route``): "ROOM" has a fourth entry, ``root [M, P] int32``: the row indices of P(root)
    # at a ROOM token whose `paths` row 0 is the root (0, no row, at every other), which the encoder
    # sums through its map ``room_root``.
    mix: dict[str, tuple[torch.Tensor, ...]] = field(default_factory=dict)
    # The deck evaluator's units (`gauntlet.units`; ``--gauntlet``), or None: no unit in this batch, or off.
    gauntlet: dict[str, torch.Tensor] | None = None
    # Optional CPU-side pre-deduplication hints (``name -> (unique_idx [U, K], inv [M])``) and
    # uniform token types (all ``M`` rows identical, e.g. ROOM across combat rollout lines): exact
    # acceleration hints read by `TokenEncoder.embed`, None/empty by default.
    pre_unique: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
    uniform: set[str] | None = None


class _Group(nn.Module):
    """The slots of one token type's bag (module docs). Slots are declared once, each with its
    source: a column of the type's row tensor (``col``), or a derived value named ``derived`` (a
    vector, or a matrix for a block of slots) that the caller computes per batch."""

    def __init__(self, rows: inventory.RowSpace, columns: dict[str, int]):
        super().__init__()
        self._rows, self._columns = rows, columns
        self._direct: list[tuple[int, tuple[int, int, int]]] = []
        self._derived: list[tuple[str, list[tuple[int, int, int]]]] = []

    def _cat(self, table: str) -> tuple[int, int, int]:
        lo = -1 if table in inventory.FULL_TABLES else 0
        return lo, self._rows.cat[table] - 1, self._rows.cat_base[table]

    def _num(self, key: str) -> tuple[int, int, int]:
        nr = self._rows.num[key]
        return nr.lo, nr.hi, nr.base - nr.lo - 1

    def _flag(self, name: str) -> tuple[int, int, int]:
        return 0, 1, self._rows.flag_row[name] - 1

    def _add(self, meta: tuple[int, int, int], col: str | None, derived: str | None) -> None:
        if (col is None) == (derived is None):
            raise ValueError("a slot reads a column or a derived value")
        if col is not None:
            self._direct.append((self._columns[col], meta))
        else:
            self._derived.append((derived, [meta]))

    def cat(self, table: str, col: str | None = None, derived: str | None = None) -> None:
        self._add(self._cat(table), col, derived)

    def num(self, key: str, col: str | None = None, derived: str | None = None) -> None:
        self._add(self._num(key), col, derived)

    def flag(self, name: str, col: str | None = None, derived: str | None = None) -> None:
        self._add(self._flag(name), col, derived)

    def block(self, derived: str, slots: list[tuple[str, str]]) -> None:
        """A derived matrix: one ``(kind, name)`` slot per column."""
        self._derived.append((derived, [getattr(self, "_" + kind)(name) for kind, name in slots]))

    def finish(self) -> "_Group":
        metas = [m for _, m in self._direct] + [m for _, ms in self._derived for m in ms]
        for i, name in enumerate(("lo", "hi", "off")):
            self.register_buffer(name, torch.tensor([m[i] for m in metas], dtype=torch.long), persistent=False)
        self.register_buffer("cols", torch.tensor([c for c, _ in self._direct], dtype=torch.long), persistent=False)
        return self

    def forward(self, x: torch.Tensor | None, derived: dict[str, torch.Tensor], type_row: int) -> torch.Tensor:
        """``[M, slots + 1]`` int32 rows: the slots of row tensor ``x [M, columns]`` (long) and of
        the derived values, then the type's own row."""
        parts = [x.index_select(1, self.cols)] if self.cols.numel() else []
        for name, metas in self._derived:
            v = derived[name]
            v = v[:, None] if v.dim() == 1 else v
            if v.shape[1] != len(metas):
                raise ValueError(f"derived value {name!r} has {v.shape[1]} columns, its slots {len(metas)}")
            parts.append(v if v.dtype == torch.long else v.long())
        m = (parts[0] if parts else derived["_like"]).shape[0]
        device = self.lo.device
        if not torch.compiler.is_compiling() and m == 0:
            return torch.empty((0, self.lo.shape[0] + 1), dtype=torch.int32, device=device)
        if not parts:
            return torch.full((m, 1), type_row, dtype=torch.int32, device=device)
        c = torch.clamp(torch.cat(parts, 1), self.lo, self.hi)
        rows = torch.where(c > self.lo, c + self.off, 0)
        if not torch.compiler.is_compiling() and device.type == "cpu":
            out = torch.empty((m, rows.shape[1] + 1), dtype=torch.int32, device=device)
            out[:, :-1] = rows
            out[:, -1] = type_row
            return out
        return torch.cat([rows, torch.full((m, 1), type_row, dtype=torch.long, device=device)], 1).to(torch.int32)


def _refresh_upgradable(feat, _incompatible) -> None:
    """`Featurizer.enable_xattn`'s ``x_upgradable`` recomputed in place from a loaded ``ctype``."""
    from . import xattn_units

    with torch.no_grad():
        feat.x_upgradable.copy_(xattn_units.upgradable(feat))


class Featurizer(nn.Module):
    def __init__(self, schema, layout: dict, static_tables: dict, vocab_names: dict, cfg: EncodingConfig | None = None):
        super().__init__()
        self.col = {t: {c.name: c.offset for c in schema[t].columns} for t in schema.obs_tables if schema[t].columns}
        self.obs_tables = list(schema.obs_tables)  # the schema's order: the env's ``hashes`` rows (`envsizes`)
        # Draft 16 (no switch): every configuration reads schema 2.0's columns.
        missing = [f"{t}.{c}" for t, cols in DRAFT16_COLUMNS.items() for c in cols if c not in self.col.get(t, {})]
        if missing:
            raise ValueError(f"encoding draft 16 reads schema 2.0's {', '.join(missing)}; this schema is {tuple(schema.version)} "
                             "(a schema of before the switch: its checkpoints are migrated, not read)")
        self.cfg = self._resolve(cfg or EncodingConfig(), schema)
        self.gauntlet_slots = 0  # the deck evaluator's deck slots (`enable_gauntlet`; ``--gauntlet``); 0: off
        self.gauntlet_options = True  # whether the options are priced (False in a search line's pass: `gauntlet.unit_exists`)
        self.xattn_cfg = None  # the per-option cross-attention's settings (`enable_xattn`; ``--xattn``); None: off
        self.rows = self.cfg.row_space()
        if self.cfg.history:
            missing = [c for c in HISTORY_COLUMNS if c not in self.col["scalars"]]
            if missing:
                raise ValueError(f"history=1 reads schema 1.11's {', '.join(missing)}; this schema is {tuple(schema.version)}")
        if self.cfg.acts:
            missing = [f"powers.{c}" for c in ACTS_POWER_COLUMNS if c not in self.col["powers"]]
            if missing:
                raise ValueError(f"acts=1 reads schema 1.13's {', '.join(missing)}; this schema is {tuple(schema.version)}")
        if self.cfg.final:
            missing = [f"scalars.{c}" for c in FINAL_COLUMNS if c not in self.col["scalars"]]
            if missing:
                raise ValueError(f"final=1 reads schema 1.16's {', '.join(missing)}; this schema is {tuple(schema.version)}")
        if self.cfg.draw:  # draft 12: the two tables of schema 1.21, every column its slots read
            want = {"cards_draw": DRAW_CARD_COLUMNS, "next_hand": DRAW_PLAYER_COLUMNS}
            missing = [t for t in want if t not in self.col]
            if not missing:
                missing = [f"{t}.{c}" for t, cols in want.items() for c in cols if c not in self.col[t]]
            if missing:
                raise ValueError(f"draw=1 reads schema 1.21's {', '.join(missing)}; this schema is {tuple(schema.version)}")
            self.register_buffer("draw_card_cols", torch.tensor([self.col["cards_draw"][c] for c in DRAW_CARD_COLUMNS]), persistent=False)
            self.register_buffer("draw_player_cols", torch.tensor([self.col["next_hand"][c] for c in DRAW_PLAYER_COLUMNS]),
                                 persistent=False)
        if self.cfg.gold:  # draft 13: the two `monsters` columns of schema 1.24
            missing = [f"monsters.{c}" for c in GOLD_COLUMNS if c not in self.col["monsters"]]
            if missing:
                raise ValueError(f"gold=1 reads schema 1.24's {', '.join(missing)}; this schema is {tuple(schema.version)}")
        if self.cfg.s:  # draft 14: per kind, which slot each preview column feeds (`spec_data.S_READ`; `_s_values`)
            for col in S_NUM_COLUMNS:  # the class index of the column's number slot, -1 none
                codes = [S.S_NUM_CLASSES[col].index(S.S_READ[k][col]) if S.S_READ[k].get(col) in S.S_NUM_CLASSES[col] else -1
                         for k in S.S_KINDS]
                self.register_buffer(f"s_num_{col}", torch.tensor(codes, dtype=torch.long), persistent=False)
            for col in ("aux", "sub", "ext"):  # the kinds whose column is a small enumeration of its own table
                self.register_buffer(f"s_cat_{col}", torch.tensor([S.S_READ[k].get(col) == "cat" for k in S.S_KINDS]), persistent=False)
            # `min` and `max` read as `new` where it is a number, else as `n` (an event kind's count).
            mm = [S.S_NUM_CLASSES["min"].index(S.S_READ[k]["new"]) if S.S_READ[k].get("new") in S.S_NUM_CLASSES["min"]
                  else (S.S_NUM_CLASSES["min"].index(S.S_READ[k]["n"]) if S.S_READ[k].get("n") in S.S_NUM_CLASSES["min"] else -1)
                  for k in S.S_KINDS]
            self.register_buffer("s_num_minmax", torch.tensor(mm, dtype=torch.long), persistent=False)
        # Draft 11: P(r)'s slots, each ``(paths column, slot kind, key or table)`` in the features'
        # order (the column bears the feature's name), and the bags' tables in `bags.bag`'s coding.
        self.path_slots = [(name, kind.lower(), f"path.{name}" if kind != "CAT" else arg[0])
                           for token, name, _s, kind, arg, _n in S.PATHS_FEATURES if token == "PATH"]
        bag_table = {name: arg[0] for token, name, _s, kind, arg, _n in S.PATHS_FEATURES if kind == "BAG"}
        self.bag_tables = [bag_table[name] for name in S.ROOM_BAGS]
        if self.cfg.paths:
            missing = [t for t in PATHS_TABLES if t not in schema.obs_tables] + [
                f"static {t}" for t in (ENCOUNTER_META,) if t not in schema.static_tables or t not in static_tables]
            if not missing:
                missing = [f"paths.{c}" for c, _k, _n in self.path_slots + [("exists", 0, 0), ("symbol", 0, 0), ("row", 0, 0)]
                           if c not in self.col["paths"]] + [f"bags.{c}" for c in BAG_COLUMNS if c not in self.col["bags"]]
            if missing:
                raise ValueError(f"paths=1 reads schema 1.19's {', '.join(missing)}; this schema is {tuple(schema.version)}")
            pcols = [self.col["paths"][c] for c, _k, _n in self.path_slots]
            self.register_buffer("path_cols", torch.tensor(pcols, dtype=torch.long), persistent=False)
            if self.cfg.wing:  # Wing Boots (schema 1.20): the flights, a derived slot after the direct ones (`_path`)
                self.path_slots = self.path_slots + [(name, kind.lower(), arg[0]) for token, name, _s, kind, arg, _n in S.WING_FEATURES
                                                     if token == "PATH"]
            if self.cfg.route:  # draft 15 (schema 1.26): the 26 route columns, direct reads after every other slot of P(r)
                missing = [f"paths.{c}" for c in ROUTE_COLUMNS if c not in self.col["paths"]]
                if missing:
                    raise ValueError(f"route=1 reads schema 1.26's {', '.join(missing)}; this schema is {tuple(schema.version)}")
                self.path_slots = self.path_slots + [(name, "num", f"path.{name}") for name in ROUTE_COLUMNS]
                self.register_buffer("route_cols", torch.tensor([self.col["paths"][c] for c in ROUTE_COLUMNS], dtype=torch.long),
                                     persistent=False)
                self.paths_width = int(schema["paths"].shape[-1])  # (`check_paths`: the table's columns under this schema)
            # Each bag's id -> its row, as a categorical slot of its table reads a value (`_Group._cat`);
            # an encounter's monsters -> their E_monster rows (the MONSTER tokens' identity table).
            meta = lambda t: (-1 if t in inventory.FULL_TABLES else 0, self.rows.cat[t] - 1, self.rows.cat_base[t])  # noqa: E731
            self.bag_meta = [meta(t) for t in self.bag_tables]
            self.monster_meta = meta("E_monster")
        bases = list(S.SOURCE_BASE.items())
        for (t, base), (t2, base2) in zip(bases, bases[1:]):
            if base + schema[t].shape[0] > base2:
                raise ValueError(f"the {schema[t].shape[0]} {t} rows' source ids from {base} overlap the {t2} ids from {base2}")
        self.enum = {name: {v: i for i, v in enumerate(vals)} for name, vals in schema.enums.items()}
        verbs = self.enum["verb"]
        self.verb = {v: verbs[v] for v in ("END_TURN", "PLAY", "USE_POTION", "DISCARD_POTION", "SELECT_CARD", "CHOOSE_OPTION", "CONFIRM", "SKIP")}
        # Draft 7: the option features' encoders by name, and per option kind which column each reads;
        # draft 10 adds its own (`option_layer` says whose: their slots follow every other's).
        layers = [("meta", S.META_FEATURES, S.OPTION_CONTENT)] + ([("final", S.FINAL_FEATURES, S.FINAL_OPTION_CONTENT)] if self.cfg.final else [])
        self.option_features = {name: (kind, arg) for _, feats, _c in layers for token, name, _s, kind, arg, _n in feats if token == "OPTION"}
        self.option_layer = {name: layer for layer, feats, _c in layers for token, name, *_ in feats if token == "OPTION"}
        self.option_reads = [
            (self.enum["option_kind"][kind], col, feature)
            for _, _f, content in layers for kind, cols in content.items() for col, feature in cols.items()
        ]
        # Draft 10: the burning elite's symbol and the one it reads as (`spec_data.EMERALD_AS`).
        self.emerald, self.emerald_as = (self.enum["room_symbol"][v] for v in S.EMERALD_AS)
        # The entity an EVENT row names (schema 1.10): its id column read into the feature its kind names.
        self.entity_kind = self.enum["option_kind"][S.OPTION_ENTITY_KIND]
        self.entity_reads = [(self.enum["option_entity"][name], feature) for name, feature in S.OPTION_ENTITY.items()]
        buf = lambda name, a, dt: self.register_buffer(name, torch.as_tensor(np.asarray(a), dtype=dt))  # noqa: E731
        buf("lay_verb", layout["verb"], torch.long)
        buf("lay_src", layout["src_row"], torch.long)
        buf("lay_tgt", layout["tgt_row"], torch.long)
        self.effect_keys = list(S.EFFECT_KEYS)
        self.effect_flags = list(S.EFFECT_FLAGS)
        for name, a in self._card_table(schema, static_tables, vocab_names).items():
            buf(name, a, torch.long)
        if self.cfg.paths:
            # Draft 11's encounters (the spec's 2.2b): each one's expected monsters, `encounter_meta`'s
            # rows (the bags' and `act_boss_id`'s encounter coding) of `(monster_id, count)` pairs, the
            # count in 1/100; read once, as the card table is, so a checkpoint carries the table it was
            # trained with. An all-zero table adds no monster (each encounter its E_encounter row alone).
            em = np.asarray(static_tables[ENCOUNTER_META])
            ecol = {c.name: c.offset for c in schema.static_tables[ENCOUNTER_META].columns}
            buf("enc_monster", em[..., ecol["monster_id"]], torch.long)
            buf("enc_count", em[..., ecol["count"]], torch.long)
        # A card row here is its `cards` columns followed by its `cards_b` columns.
        n_cards = schema["cards"].shape[-1]
        self.card_col = {**self.col["cards"], **{k: n_cards + v for k, v in self.col["cards_b"].items()}}
        self.type_row = {name: self.rows.cat_base["E_type"] + TYPE[name] for name in self.cfg.token_types()}
        self.groups = nn.ModuleDict({name: g.finish() for name, g in self._declare().items()})
        # Draft 15: P(root)'s rows, the slots of P(r) read on their own (no token type: the root's bag of rows, which the
        # encoder sums through its map ``room_root``; `forward`).
        self.root_path = None
        if self.cfg.route:
            g = _Group(self.rows, self.col["paths"])
            self._declare_path(g)
            self.root_path = g.finish()

    # ---- the slots of every token type (spec §3) ---------------------------------------------
    def _declare(self) -> dict[str, _Group]:
        cfg = self.cfg
        new = lambda columns: _Group(self.rows, columns)  # noqa: E731

        g = new(self.col["scalars"])
        g.cat("E_dk", "decision_kind")
        g.cat("E_selkind", "select_source_kind")
        g.cat("E_card", derived="source_card")  # the select's opener, in the table its kind names
        g.cat("E_relic", derived="source_relic")
        g.cat("E_potion", derived="source_potion")
        g.cat("E_power", derived="source_power")  # draft 16: a select a power's hook opens
        g.cat("E_purpose", "select_purpose")
        g.num("global.sel_min", "select_min")
        g.num("global.sel_max", "select_max")
        g.num("global.sel_picked", "select_picked")
        g.flag("global.sel_any_number", "select_any_number")
        g.flag("global.sel_can_cancel", "select_can_cancel")
        g.flag("global.sel_can_pick_zero", "select_can_pick_zero")
        g.cat("E_skip", "skip_meaning")
        g.num("global.turn", "turn")
        g.num("global.no_progress", "no_progress_turns")
        g.num("global.cards_played", "cards_played_this_turn")
        g.num("global.attacks_played", "attacks_played_this_turn")
        g.num("global.discarded", "discarded_this_turn")
        g.num("global.hand_size", "hand_size")
        g.num("global.draw_size", "draw_size")
        g.num("global.discard_size", "discard_size")
        g.num("global.exhaust_size", "exhaust_size")
        g.flag("global.frozen_eye", "frozen_eye")
        g.flag("global.runic_dome", "runic_dome")
        g.cat("E_room", "room_kind")
        g.num("global.ascension", "ascension")
        g.flag("global.overflow", "obs_overflow")  # set when the count is above 0
        # Draft 16 (no switch): what the last card, the Mantra and the channelled orbs leave behind.
        g.cat("E_lasttype", "last_card_type")
        g.num("global.mantra_gained", "mantra_gained")
        g.num("global.frost_channeled", "frost_channeled")
        g.num("global.lightning_channeled", "lightning_channeled")
        if cfg.meta:  # draft 7: the run scalars
            g.num("global.gold", "gold")
            g.num("global.deck_size", "deck_size")
            g.num("global.floor", "floor")
            g.cat("E_encounter", "act_boss_id")
            g.cat("E_event", "event_id")
            g.num("global.event_screen", "event_screen")
            g.num("global.purge_cost", "purge_cost")
        if cfg.history:  # draft 8: the run's history scalars, GLOBAL's last slots
            g.num("global.card_blizz", "card_blizz_randomizer")
            g.num("global.potion_mod", "blizzard_potion_mod")
            # The `?` chances in percent: the per-mille columns divided by 10 (`forward`).
            g.block("chances", [("num", "global.event_monster"), ("num", "global.event_shop"), ("num", "global.event_treasure")])
        if cfg.acts:  # draft 9: the act, GLOBAL's last slot
            g.cat("E_act", "act")
        if cfg.final:  # draft 10: the final act's key slots, GLOBAL's last direct slots
            for c in FINAL_COLUMNS[:4]:
                g.flag("global." + c, c)
        groups = {"GLOBAL": g, "VALUE": new({})}

        g = new(self.col["scalars"])
        g.num("player.hp", "hp")
        g.num("player.max_hp", "max_hp")
        g.num("player.block", "block")
        g.num("player.energy", "energy")
        g.num("player.energy_master", "energy_master")
        g.num("player.potion_slots", "potion_slots")
        g.num("player.hp_lost_combat", "hp_lost_this_combat")
        g.num("player.dmg_taken_combat", "damage_taken_this_combat")
        if cfg.hints:
            g.num("player.incoming", derived="incoming")
            g.num("player.incoming_net", derived="incoming_net")
        # Draft 16 (no switch): who plays, the stance (Neutral, 0, adds nothing) and the orb slots (the `orbs` rows in use).
        g.cat("E_char", "character")
        g.cat("E_stance", "stance")
        g.num("player.orb_slots", derived="orb_slots")
        if cfg.final:  # draft 10: the facing while Surrounded, PLAYER's last direct slot
            g.flag("player.facing_left", "facing_left")
        if cfg.draw:  # draft 12: the next turn's numbers (`next_hand`), PLAYER's last slots
            g.block("next_hand", [("num", "player." + c) for c in DRAW_PLAYER_COLUMNS])
        groups["PLAYER"] = g

        g = new(self.col["monsters"])
        g.cat("E_monster", "monster_id")
        g.num("monster.hp", "hp")
        g.num("monster.max_hp", "max_hp")
        g.num("monster.block", "block")
        g.cat("E_intent", "intent")
        g.num("monster.intent_dmg", "intent_dmg")
        g.num("monster.intent_hits", "intent_hits")
        g.cat("E_move1", "last_move_1")
        g.cat("E_move2", "last_move_2")
        g.cat("E_move3", "last_move_3")
        g.num("monster.turns_taken", "turns_taken")
        g.num("monster.aux0", "aux0")
        g.num("monster.aux1", "aux1")
        for name in ("half_dead", "dying", "escaping", "minion", "card_targetable", "potion_targetable"):
            g.flag("monster." + name, name)
        g.num("monster.list_pos", "list_pos")
        g.num("monster.spawn", "spawn")
        if cfg.hints:
            g.num("monster.hp_block", derived="hp_block")
            g.num("monster.intent_total", derived="intent_total")
        if cfg.gold:  # draft 13: the thieves' escrow, MONSTER's last slots (direct reads)
            for c in GOLD_COLUMNS:
                g.num("monster." + c, c)
        groups["MONSTER"] = g

        g = new(self.card_col)
        g.cat("E_loc", "loc")
        g.cat("E_grp", "group")  # a GRID row's source pile, 0 on every other row (spec §3.4; see forward)
        g.num("card.count", "count")
        g.flag("card.pos_known", "pos_known")
        g.num("card.pos", derived="pos")  # pos + 1 on pos_known rows only
        g.flag("card.playable_now", "playable_now")
        g.flag("card.eligible", "eligible")
        g.flag("card.selected", "selected")
        if cfg.meta:  # draft 7: out of combat
            g.num("card.price", derived="price")  # OFFER_SHOP rows only
            g.flag("card.bottled", "bottled")
        self._declare_content(g)
        if cfg.draw:  # draft 12: the draw odds in percent (`cards_draw`), CARD's last slots
            g.block("draw_odds", [("num", "card." + c) for c in DRAW_CARD_COLUMNS])
        groups["CARD"] = g

        g = new(self.col["powers"])
        g.cat("E_side", derived="side")
        g.cat("E_power", "power_id")
        g.num("power.amount", "amount")  # a signed key: the positive table reads v, the negative one -v
        g.num("power.amount-", derived="amount_neg")
        g.num("power.amount2", "amount2")
        g.num("power.amount2-", derived="amount2_neg")
        g.flag("power.just_applied", "just_applied")
        g.cat("E_ptype", "power_type")
        if cfg.acts:  # draft 9: the card the power holds, in the CARD tokens' identity table
            g.cat("E_card", "card_id")
            g.num("power.card_upgrades", "card_upgrades")
        groups["POWER"] = g

        g = new(self.col["relics"])
        g.cat("E_relic", "relic_id")
        g.num("relic.counter", "counter")
        g.flag("relic.used_up", "used_up")
        g.flag("relic.grayscale", "grayscale")
        g.num("relic.aux0", "aux0")
        g.num("relic.aux1", "aux1")
        groups["RELIC"] = g

        g = new(self.col["potions"])
        g.cat("E_potion", "potion_id")
        g.num("potion.potency", "potency")
        g.flag("potion.can_use_now", "can_use_now")
        g.flag("potion.target_required", "target_required")
        g.flag("potion.can_discard", "can_discard")
        groups["POTION"] = g

        g = new(self.col["orbs"])  # draft 16: one token per orb slot (an empty slot's id is Empty's; 0 is no slot)
        g.cat("E_orb", "orb_id")
        g.num("orb.slot", derived="slot")  # the row + 1: 1 is the orb evoked next
        g.num("orb.passive", "passive")
        g.num("orb.evoke", "evoke")
        groups["ORB"] = g

        g = new(self.card_col)  # its row tensor is the source card's row (MISSING for other actions)
        g.cat("E_verb", derived="verb")
        self._declare_content(g)
        g.cat("E_potion", derived="potion_id")
        g.num("potion.potency", derived="potency")
        g.flag("action.targeted", derived="targeted")
        g.num("action.hover_dmg", derived="hover_dmg")
        if cfg.hints:
            g.num("action.target_left", derived="target_left")
            g.flag("action.lethal", derived="lethal")
        g.cat("E_purpose", derived="purpose")
        g.cat("E_loc", derived="sel_loc")
        g.cat("E_skip", derived="skip")
        if cfg.meta:  # draft 7: CHOOSE_OPTION carries O(r); SELECT_CARD on a shop row its price
            self._declare_option_content(g)
            g.num("action.price", derived="price")
            if cfg.final:  # draft 10's part of O(r), the action's last slots
                self._declare_option_content(g, "final")
            if cfg.paths:  # draft 11: a MAP option's destination's P(r), after every other slot
                self._declare_path(g)
                if cfg.wing:  # Wing Boots (schema 1.20): the move spends a charge, the action's last slot
                    g.flag("action.needs_wing", derived="needs_wing")
        if cfg.s:  # draft 14: the action's preview dropped tokens to the budget (the overflow flag reaches the action)
            g.flag("action.s_overflow", derived="s_overflow")
        groups["ACTION"] = g

        if cfg.meta:
            g = new(self.col["options"])
            g.flag("option.enabled", "enabled")
            self._declare_option_content(g)
            if cfg.final:
                self._declare_option_content(g, "final")
            groups["OPTION"] = g

            if not cfg.paths:  # draft 11 makes no MAPNODE token
                g = new(self.col["map"])
                g.cat("E_room", "symbol")  # draft 10: EMERALD reads as ELITE (`forward`)
                g.cat("E_mapx", derived="x1")  # x + 1
                g.cat("E_mapy", derived="y1")  # y + 1
                g.block("edges", [("flag", "mapnode.edge_left"), ("flag", "mapnode.edge_mid"), ("flag", "mapnode.edge_right")])
                g.block("dyn", [("flag", "mapnode.visited"), ("flag", "mapnode.current"), ("flag", "mapnode.reachable")])
                if cfg.final:  # draft 10: the burning elite's node
                    g.flag("mapnode.burning", derived="burning")
                groups["MAPNODE"] = g
            else:  # draft 11: the current node (`paths` row 0); its bags go to the encoder (`Bags.mix`)
                g = new(self.col["paths"])
                g.cat("E_room", derived="room_symbol")  # EMERALD reads as ELITE, as draft 10's MAPNODE
                g.cat("E_mapy", "row")  # 1-based: y + 1, a MAP option's map_y
                g.flag("room.burning", derived="burning")
                self._declare_path(g)
                groups["ROOM"] = g

        if cfg.s:  # draft 14: one token per preview row (module docs; the slots' values from `_s_values`)
            g = new(PV)
            g.cat("E_skind", derived="kind")
            g.cat("E_ssubj", "subj_type")
            g.cat("E_card", derived="subj_card")
            g.cat("E_relic", derived="subj_relic")
            g.cat("E_loc", derived="subj_pile")
            g.cat("E_sclass", derived="subj_class")
            g.cat("E_power", derived="aux_power")
            g.cat("E_loc", derived="aux_pile")
            g.cat("E_saux", derived="aux_cat")
            g.cat("E_intent", derived="sub_intent")
            g.cat("E_ssub", derived="sub_cat")
            g.cat("E_sext", derived="ext_cat")
            g.cat("E_card", derived="ext_card")
            g.cat("E_potion", derived="new_potion")
            for col in S_NUM_COLUMNS + ("min", "max"):  # one slot per class the column takes, a signed class two (v and -v)
                g.block(col, [("num", f"s.{col}_{c.lower()}{sign}") for c in S.S_NUM_CLASSES[col]
                              for sign in (("", "-") if c in S.S_SIGNED[col] else ("",))])
            g.num("s.share", derived="share")
            g.block("flags", [("flag", f"s.{name}") for name in S.S_FLAG_BITS])
            g.flag("s.pick_skip", derived="pick_skip")
            groups["S"] = g
        return groups

    def enable_gauntlet(self, slots: int = gauntlet.DECK_SLOTS) -> None:
        """The deck evaluator's units (``--gauntlet``; `gauntlet` module docs): `exists` and `counts` gain the
        auxiliary types `gauntlet.AUX` and `forward` the evaluator's inputs (``Bags.gauntlet``). Its buffers are not
        persistent: the state dict is unchanged."""
        if not self.cfg.meta:
            raise ValueError("--gauntlet reads the out-of-combat card rows (DECK, OFFER_REWARD, OFFER_SHOP): it needs --enc meta=1")
        self.gauntlet_slots = int(slots)
        sel = (self.lay_verb == self.verb["SELECT_CARD"]).nonzero().flatten()
        self.register_buffer("g_sel_idx", sel, persistent=False)
        self.register_buffer("g_sel_row", self.lay_src.index_select(0, sel), persistent=False)
        self.register_buffer("g_scal_cols", torch.tensor([self.col["scalars"][c] for c in gauntlet.SCALAR_COLUMNS]), persistent=False)
        self.register_buffer("g_scal_div", torch.tensor(gauntlet.SCALAR_DIV, dtype=torch.float64), persistent=False)
        g = torch.Generator().manual_seed(gauntlet.HASH_SEED)  # the deck groups' hash (`gauntlet.deck_groups`)
        self.register_buffer("g_coef", torch.randint(0, 1 << 62, (gauntlet.HASH_WORDS,), generator=g) * 2 + 1, persistent=False)
        gauntlet.check_layout(self)

    def enable_xattn(self, xc) -> None:
        """The per-option cross-attention's counts (``--xattn``; `xattn` module docs): `counts` gains `xattn.NAMES`
        (the units, the groups, the Y tokens, the eligible rows' tokens, the evaluator's widths), read in a pass's host
        sync beside the tokens'. ``xc``: an `xattn.XattnConfig`. Needs draft 7 (the DECK rows) and draft 11 (the
        ``bags`` table, the encounters' rows)."""
        if not (self.cfg.meta and self.cfg.paths):
            raise ValueError("--xattn reads the DECK rows (--enc meta=1) and the next rooms' bags (--enc paths=1)")
        from . import xattn

        self.xattn_cfg = xc
        # The sync's unit keys' coefficients (`xattn._unit_keys`), moved with the model: no compiled set-up makes one.
        self.register_buffer("x_keys", xattn.key_coefs(), persistent=False)
        # The unit library's device-free caches made now, before any compiled function reads them: the vocabulary's
        # codes (`xattn_units.warm_codes`) and the upgradable card codes (`xattn_units.upgrade_table`, from ``ctype``).
        # A checkpoint's ``ctype`` (persistent: the card table it was trained with) refreshes it in place on load.
        xattn.X.warm_codes()
        self.register_buffer("x_upgradable", xattn.X.upgradable(self), persistent=False)
        self.register_load_state_dict_post_hook(_refresh_upgradable)

    @torch.no_grad()
    def gauntlet_units(self, obs: dict[str, torch.Tensor], caps: dict[str, int], action_cap: int | None = None) -> dict[str, torch.Tensor]:
        """The deck evaluator's units of a static pass (`gauntlet.units`), built eagerly before the policy's compiled
        function, which takes their indices (`gauntlet.INDEX_KEYS`) and `gauntlet.evaluate`'s features of them as
        inputs and does no unit work of its own (`TransformerAgent.jagged_heads`): ``caps`` holds each `gauntlet.AUX` type's slots and the
        `gauntlet.WIDTHS`; ``action_cap`` the pass's ACTION slots (its static featurizer's, so ``act_unit`` lines up
        with them; None: no ``act_unit``). The options follow the featurizer's switch, read here."""
        ex, parts = gauntlet.unit_parts(self, obs)
        pres = {}
        for name in gauntlet.AUX:
            pb, pr, _k, _n, ok = _present_static(ex[name], caps[name])
            pres[name] = (pb, pr, ok)
        if action_cap is not None:
            pb, pa, _k, _n, ok = _present_static(obs["mask"] != 0, action_cap)
            pres["ACTION"] = (pb, pa, ok)
        return gauntlet.units(self, obs, pres, self._gauntlet_width(obs, caps), parts)

    def _gauntlet_width(self, obs: dict[str, torch.Tensor], caps: dict[str, int] | None) -> tuple[int, int]:
        """The evaluator's deck slots and relics for a pass (`gauntlet.WIDTHS`): the caps' (the pass's maxima, read
        in its host sync), else the tables' (`DECK_SLOTS`, every relic row)."""
        full = (self.gauntlet_slots, obs["relics"].shape[1])
        if caps is None:
            return full
        # As they are (at most the tables' by construction): an int() or min() here would make a compiled pass
        # specialise on each width.
        return tuple(caps.get(k, f) for k, f in zip(gauntlet.WIDTHS, full))

    def _resolve(self, cfg: EncodingConfig, schema) -> EncodingConfig:
        """``cfg`` with ``wing`` resolved against ``schema`` (a copy; the caller's is left as it is):
        under ``paths``, None reads Wing Boots' columns where the schema has them (1.20) and not
        before; True refuses a schema without them; off ``paths`` it is False."""
        has = "paths" in self.col and all(c in self.col["paths"] for c in WING_COLUMNS)
        wing = bool(cfg.paths) and (has if cfg.wing is None else bool(cfg.wing))
        if wing and not has:
            raise ValueError(f"wing=1 reads schema 1.20's paths.{', paths.'.join(WING_COLUMNS)}; this schema is {tuple(schema.version)}")
        return dataclasses.replace(cfg, wing=wing)

    def _declare_path(self, g: _Group) -> None:
        """P(r) of draft 11: a node's path features (module docs), one derived block (`_path`), the
        same slots in ROOM and ACTION."""
        g.block("path", [(kind, key) for _col, kind, key in self.path_slots])

    def _declare_option_content(self, g: _Group, layer: str = "meta") -> None:
        """O(r) of the spec's draft 7: the option's kind, then every OPTION content feature as a
        derived value (`_option_content` reads it from the column its kind names, or MISSING);
        ``layer="final"``: draft 10's features alone (declared after every other slot)."""
        if layer == "meta":
            g.cat("E_okind", derived="o_kind")
        for name, (kind, arg) in self.option_features.items():
            if name in ("kind", "enabled") or self.option_layer[name] != layer:
                continue
            if kind in ("CAT", "ID"):
                g.cat(arg[0], derived="o_" + name)
            elif kind == "NUM":
                g.num("option." + name, derived="o_" + name)
            elif kind == "FLAG":
                g.flag("option." + name, derived="o_" + name)
            else:
                raise ValueError(f"option feature {name!r} of kind {kind!r}")

    def _declare_content(self, g: _Group) -> None:
        """C(r) of spec §3.4: what the card is and does (the same slots in CARD and ACTION)."""
        if self.cfg.upgrade == "separate":
            g.cat("E_card", derived="id_base")
            g.cat("E_card_up", derived="id_upgraded")
        else:
            g.cat("E_card", "card_id")
            g.cat("Delta_card", derived="id_upgraded")
        g.num("content.upgrades", "upgrades")
        g.cat("E_ctype", derived="ctype")
        g.cat("E_ctarget", derived="ctarget")
        g.cat("E_costkind", derived="cost_kind")
        g.num("content.cost_now", "cost_for_turn")  # max(v, 0): a negative cost is below the range
        g.num("content.cost", "cost")
        g.flag("content.cost_modified", "cost_modified")
        g.flag("content.cost_modified_turn", "cost_modified_for_turn")
        g.flag("content.free_once", "free_to_play_once")
        g.flag("content.ethereal", "ethereal")
        g.flag("content.exhaust", "exhaust")
        g.flag("content.retain", "retain")
        g.flag("content.innate", "innate")
        if self.cfg.effects:
            g.block("effects", [("num", "effect." + k) for k in self.effect_keys])
            g.block("effect_flags", [("flag", "effect." + k) for k in self.effect_flags])
        g.num("content.dmg_live", derived="dmg_live")
        g.num("content.blk_live", derived="blk_live")

    # ---- the static per-card table ------------------------------------------------------------
    def _card_table(self, schema, static_tables: dict, vocab_names: dict) -> dict[str, np.ndarray]:
        # Over every card id of the vocabulary (draft 16, the switch: the port's cut at the pre-port ids is gone, and a
        # checkpoint of before has these buffers rebuilt by the migration, `sts_train.migrate_switch`). Every card
        # needs its generated definition and its CARD_EFFECTS entry, and CARD_EFFECTS names no other card.
        meta = static_tables["card_meta"]
        mcol = {c.name: c.offset for c in schema.static_tables["card_meta"].columns}
        n = meta.shape[0]
        names = vocab_names["card"]
        defs = card_defs.card_defs()
        target_code = {rust: self.enum["card_target"][name] for rust, name in card_defs.TARGET_ENUM.items()}
        ctype = meta[:, mcol["type"]].astype(np.int64)
        ctarget = np.stack([meta[:, mcol["target"]]] * 2, axis=1).astype(np.int64)
        k_n, f_n = len(self.effect_keys), len(self.effect_flags)
        eff_src = np.zeros((n, k_n), dtype=np.int64)
        eff_const = np.zeros((n, k_n, 2), dtype=np.int64)
        eff_flag = np.zeros((n, f_n), dtype=np.int64)
        letter = {"D": SRC_D, "B": SRC_B, "M": SRC_M}
        extra = sorted(set(S.CARD_EFFECTS) - set(names))
        if extra:
            raise RuntimeError(f"CARD_EFFECTS names cards that are not in the vocabulary: {extra}")
        for i, cid in enumerate(names):
            row = i + 1  # the id columns hold id + 1
            d = defs[cid]
            if target_code[d["base"]["target"]] != ctarget[row, 0]:
                raise RuntimeError(f"card {cid!r}: the generated definition's target differs from card_meta's")
            ctarget[row, 1] = target_code[d["upgraded"]["target"]]
            for key, v in S.CARD_EFFECTS[cid].items():
                if key in S.EFFECT_FLAGS:
                    eff_flag[row, self.effect_flags.index(key)] = int(bool(v))
                    continue
                k = self.effect_keys.index(key)
                if v in letter:
                    eff_src[row, k] = letter[v]
                else:
                    eff_src[row, k] = SRC_CONST
                    eff_const[row, k] = v if isinstance(v, tuple) else (v, v)
        # Raw magic (spec §4): N_magic of the live column for every card, typed or not. A card
        # without a magic number shows -1 there, which encodes as zero; Regret has none in its
        # definition but sets one in combat (the HP it will cost), and that is encoded too.
        eff_src[1:, self.effect_keys.index("magic")] = SRC_M
        return {"ctype": ctype, "ctarget": ctarget, "eff_src": eff_src, "eff_const": eff_const, "eff_flag": eff_flag}

    # ---- single values (tests, debugging) -----------------------------------------------------
    def num(self, key: str, v: torch.Tensor) -> torch.Tensor:
        """The row of ``N_key(v)`` for integer ``v`` (0 = the zero vector)."""

        def one(nr: inventory.NumRows, v: torch.Tensor) -> torch.Tensor:
            c = v.clamp(nr.lo, nr.hi)
            return torch.where(c > nr.lo, c + (nr.base - nr.lo - 1), 0)

        if key in self.rows.signed:
            return torch.where(v >= 0, one(self.rows.num[key], v), one(self.rows.num[key + "-"], -v))
        return one(self.rows.num[key], v)

    # ---- derived values -----------------------------------------------------------------------
    def _option_content(self, o: torch.Tensor, present: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """The derived values of O(r) for option rows ``o [M, columns]`` (long): the kind, and
        each content feature read from the column its kind names in `spec_data.OPTION_CONTENT`,
        or for an EVENT row's named entity from its id column when its kind column names the
        feature (`spec_data.OPTION_ENTITY`; MISSING where the row does not name it); ``present``
        masks rows that are no option (an action of another verb)."""
        oc = self.col["options"]
        kind = o[:, oc["kind"]]
        if not torch.compiler.is_compiling() and kind.device.type == "cpu":
            M = kind.shape[0]
            if M == 0:
                d = {"o_kind": kind}
                for name in self.option_features:
                    if name not in ("kind", "enabled"):
                        d["o_" + name] = kind
                if self.cfg.final:
                    d["o_burning"] = kind
                return d
            if present is not None and not bool(present.any()):
                miss = torch.full((M,), MISSING, dtype=torch.long)
                d = {"o_kind": miss}
                for name in self.option_features:
                    if name not in ("kind", "enabled"):
                        d["o_" + name] = miss
                if self.cfg.final:
                    d["o_burning"] = miss
                return d
            if present is None:
                present = torch.ones((M,), dtype=torch.bool)
                active_kinds = set(kind.tolist())
            else:
                active_kinds = set(kind[present].tolist())
            miss = torch.full((M,), MISSING, dtype=torch.long)
            d = {"o_kind": torch.where(present, kind, MISSING)}
            for name in self.option_features:
                if name not in ("kind", "enabled"):
                    d["o_" + name] = miss
            for code, col, feature in self.option_reads:
                if code not in active_kinds:
                    continue
                v = o[:, oc[col]] + OPTION_SHIFT.get(feature, 0)
                d["o_" + feature] = torch.where(present & (kind == code), v, d["o_" + feature])
            if self.entity_kind in active_kinds:
                sel, eid = (o[:, oc[c]] for c in S.OPTION_ENTITY_COLS)
                named = present & (kind == self.entity_kind)
                active_sel = set(sel[named].tolist())
                for code, feature in self.entity_reads:
                    if code not in active_sel:
                        continue
                    d["o_" + feature] = torch.where(named & (sel == code), eid, d["o_" + feature])
            if self.cfg.final:
                map_code = self.enum["option_kind"]["MAP"]
                if map_code in active_kinds:
                    to_map = present & (kind == map_code)
                    burning = to_map & (o[:, oc["p2"]] == self.emerald)
                    d["o_map_symbol"] = torch.where(burning, self.emerald_as, d["o_map_symbol"])
                    d["o_burning"] = torch.where(to_map, burning.long(), MISSING)
                else:
                    d["o_burning"] = miss
            return d
        if present is None:
            present = torch.ones_like(kind, dtype=torch.bool)
        d = {"o_kind": torch.where(present, kind, MISSING)}
        for name in self.option_features:
            if name not in ("kind", "enabled"):
                d["o_" + name] = torch.full_like(kind, MISSING)
        for code, col, feature in self.option_reads:
            v = o[:, oc[col]] + OPTION_SHIFT.get(feature, 0)
            d["o_" + feature] = torch.where(present & (kind == code), v, d["o_" + feature])
        # An EVENT row's named entity: its id, in the table its kind column names.
        sel, eid = (o[:, oc[c]] for c in S.OPTION_ENTITY_COLS)
        named = present & (kind == self.entity_kind)
        for code, feature in self.entity_reads:
            d["o_" + feature] = torch.where(named & (sel == code), eid, d["o_" + feature])
        if self.cfg.final:  # draft 10: a MAP option to the burning elite reads ELITE, plus its flag
            to_map = present & (kind == self.enum["option_kind"]["MAP"])
            burning = to_map & (o[:, oc["p2"]] == self.emerald)
            d["o_map_symbol"] = torch.where(burning, self.emerald_as, d["o_map_symbol"])
            d["o_burning"] = torch.where(to_map, burning.long(), MISSING)
        return d

    def _content(self, x: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """The derived values of C(r) for card rows ``x`` (`card_col` columns), and the number of
        hits of each card (its typed `hits` effect, else 1)."""
        c, loc = self.card_col, self.enum["loc"]
        cid = x[:, c["card_id"]].clamp(0, self.ctype.shape[0] - 1)
        upgraded = x[:, c["upgrades"]] > 0
        cost = x[:, c["cost"]]
        d = {
            "id_upgraded": torch.where(upgraded, cid, MISSING),
            "ctype": self.ctype[cid],
            "ctarget": self.ctarget[cid, upgraded.long()],
            "cost_kind": (cost == -1).long() + 2 * (cost == -2).long(),  # normal, X, unplayable
        }
        if self.cfg.upgrade == "separate":
            d["id_base"] = torch.where(upgraded, MISSING, cid)
        # The typed effects: each key's value from the column (or constant) the card's table names.
        src = self.eff_src[cid]  # [M, keys]
        const = self.eff_const[cid]  # [M, keys, 2]
        const = torch.where(upgraded[:, None], const[:, :, 1], const[:, :, 0])
        col = lambda name: x[:, c[name]][:, None]  # noqa: E731
        value = torch.where(
            src == SRC_D, col("base_damage"),
            torch.where(src == SRC_B, col("base_block"), torch.where(src == SRC_M, col("magic"), const)),
        )
        present = src != SRC_NONE
        if self.cfg.effects:
            d["effects"] = torch.where(present, value, MISSING)
            d["effect_flags"] = self.eff_flag[cid]
        # The displayed numbers: only in hand and in play, stale elsewhere (spec §4 "Live values"),
        # and only on cards with a dmg / block effect (the columns hold Java's raw fields, which
        # are computed for every card).
        live = (x[:, c["loc"]] == loc["HAND"]) | (x[:, c["loc"]] == loc["LIMBO"])
        k_dmg, k_blk, k_hits = (self.effect_keys.index(k) for k in ("dmg", "block", "hits"))
        d["dmg_live"] = torch.where(live & present[:, k_dmg], x[:, c["damage"]], MISSING)
        d["blk_live"] = torch.where(live & present[:, k_blk], x[:, c["block"]], MISSING)
        return d, torch.where(present[:, k_hits], value[:, k_hits], 1)

    def _card_rows(self, obs: dict[str, torch.Tensor], b: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return torch.cat([obs["cards"][b, r].long(), obs["cards_b"][b, r].long()], 1)

    def _action(self, obs: dict[str, torch.Tensor], scal: torch.Tensor, mon: torch.Tensor, b: torch.Tensor, a: torch.Tensor,
                overflow: torch.Tensor | None = None):
        """Bags, creature and source ids of the legal actions ``(b, a)`` (spec §3.9); ``overflow [B, A]`` (draft 14, with a
        preview in the batch): which actions' previews dropped tokens to the budget, the flag ``action.s_overflow``."""
        if not torch.compiler.is_compiling() and a.device.type == "cpu":
            return self._action_cpu(obs, scal, mon, b, a, overflow)
        sc, cc, mc, pc = self.col["scalars"], self.card_col, self.col["monsters"], self.col["potions"]
        loc = self.enum["loc"]
        V = self.verb
        verb, srow, tgt = self.lay_verb[a], self.lay_src[a], self.lay_tgt[a]
        play, select = verb == V["PLAY"], verb == V["SELECT_CARD"]
        is_card = play | select
        is_pot = (verb == V["USE_POTION"]) | (verb == V["DISCARD_POTION"])
        targeted = tgt >= 0
        row = srow.clamp(min=0)
        x = self._card_rows(obs, b, row.clamp(max=obs["cards"].shape[1] - 1))
        d, hits = self._content(x)
        gate = lambda cond, v: torch.where(cond if v.dim() == 1 else cond[:, None], v, MISSING)  # noqa: E731
        d = {k: gate(is_card, v) for k, v in d.items()}
        sel_loc = x[:, cc["loc"]]
        price = x[:, cc["price"]]
        x = gate(is_card, x)
        pot = obs["potions"][b, row.clamp(max=obs["potions"].shape[1] - 1)].long()
        # PLAY with a target: the damage per hit the UI shows on hover, when the env gives one.
        t = tgt.clamp(min=0)
        hover = obs["hand_dmg"][b, row.clamp(max=obs["hand_dmg"].shape[1] - 1), t].long()
        aimed = play & targeted
        d.update(
            verb=verb,
            potion_id=gate(is_pot, pot[:, pc["potion_id"]]),
            potency=gate(is_pot, pot[:, pc["potency"]]),
            targeted=targeted,
            hover_dmg=gate(aimed, hover),  # -1 (no hover damage) is below the range
            purpose=gate(select | (verb == V["CONFIRM"]), scal[b, sc["select_purpose"]]),
            sel_loc=gate(select, sel_loc),
            skip=gate(verb == V["SKIP"], scal[b, sc["skip_meaning"]]),
        )
        if self.cfg.hints:
            # What a targeted play leaves of its target: HP + block minus hits x the hover damage
            # (no hover damage, e.g. a targeted skill: the target keeps everything).
            target = mon[b, t]
            left = (target[:, mc["hp"]] + target[:, mc["block"]] - hits * hover.clamp(min=0)).clamp(min=0)
            d.update(target_left=gate(aimed, left), lethal=aimed & (left == 0))
        creature = torch.where(targeted, tgt + MONSTER_CREATURE_BASE, 0)
        src = torch.where(is_card, srow + CARD_SRC_BASE, torch.where(is_pot, srow + POTION_SRC_BASE, 0))
        if self.cfg.meta:  # draft 7: CHOOSE_OPTION carries its option's O(r); a shop card's SELECT_CARD its price
            choose = verb == V["CHOOSE_OPTION"]
            orow = obs["options"][b, row.clamp(max=obs["options"].shape[1] - 1)].long()
            d.update(self._option_content(orow, choose))
            d["price"] = gate(select & (sel_loc == loc["OFFER_SHOP"]), price)
            src = torch.where(choose, srow + OPTION_SRC_BASE, src)
            # A reward item's CHOOSE_OPTION belongs to the item, as its option and its cards do.
            reward = choose & (orow[:, self.col["options"]["kind"]] == self.enum["option_kind"]["REWARD"])
            creature = torch.where(reward, srow + ITEM_CREATURE_BASE, creature)
            oc = self.col["options"]
            to_map = choose & (orow[:, oc["kind"]] == self.enum["option_kind"]["MAP"])
            if self.cfg.map_src == "node" and not self.cfg.paths:  # a MAP option's source: its node's MAPNODE token
                src = torch.where(to_map, orow[:, oc["ref_row"]] + MAP_SRC_BASE, src)
            if self.cfg.paths:  # draft 11: a MAP option's destination, `paths` row 1 + its option row
                n = obs["paths"].shape[1]
                dest = obs["paths"][b, (srow + 1).clamp(0, n - 1)].long()
                on = to_map & (srow + 1 < n)
                d["path"] = torch.where(on[:, None], self._path(dest), MISSING)
                if self.cfg.wing:  # Wing Boots: the move spends a charge
                    d["needs_wing"] = torch.where(on, dest[:, self.col["paths"]["needs_wing"]], MISSING)
        if self.cfg.s:  # draft 14: the budget's overflow flag reaches the action token (no preview in the batch: no row)
            d["s_overflow"] = torch.full_like(a, MISSING) if overflow is None else overflow[b, a].long()
        return self.groups["ACTION"](x, d, self.type_row["ACTION"]), creature, src

    def _action_cpu(self, obs: dict[str, torch.Tensor], scal: torch.Tensor, mon: torch.Tensor, b: torch.Tensor, a: torch.Tensor,
                    overflow: torch.Tensor | None = None):
        """CPU fast path of `_action`: skips unused verb branches (options/paths on combat batches, cards on map/event batches)
        with zero host syncs; bit-for-bit identical to `_action`."""
        sc, cc, mc, pc = self.col["scalars"], self.card_col, self.col["monsters"], self.col["potions"]
        loc = self.enum["loc"]
        V = self.verb
        M = a.shape[0]
        if M == 0:
            K = self.groups["ACTION"].lo.shape[0] + 1
            return torch.empty((0, K), dtype=torch.int32), b, b
        verb, srow, tgt = self.lay_verb[a], self.lay_src[a], self.lay_tgt[a]
        play, select = verb == V["PLAY"], verb == V["SELECT_CARD"]
        is_card = play | select
        is_pot = (verb == V["USE_POTION"]) | (verb == V["DISCARD_POTION"])
        targeted = tgt >= 0
        row = srow.clamp(min=0)
        miss = torch.full((M,), MISSING, dtype=torch.long)
        gate = lambda cond, v: torch.where(cond if v.dim() == 1 else cond[:, None], v, MISSING)  # noqa: E731
        has_card = bool(is_card.any())
        has_pot = bool(is_pot.any())
        aimed = play & targeted
        has_aimed = bool(aimed.any())
        if has_card:
            x = self._card_rows(obs, b, row.clamp(max=obs["cards"].shape[1] - 1))
            d, hits = self._content(x)
            sel_loc = x[:, cc["loc"]]
            price = x[:, cc["price"]]
            if not bool(is_card.all()):
                d = {k: gate(is_card, v) for k, v in d.items()}
                x = gate(is_card, x)
        else:
            x = miss.unsqueeze(1).expand(M, obs["cards"].shape[-1] + obs["cards_b"].shape[-1])
            d = {"id_upgraded": miss, "ctype": miss, "ctarget": miss, "cost_kind": miss, "dmg_live": miss, "blk_live": miss}
            if self.cfg.upgrade == "separate":
                d["id_base"] = miss
            if self.cfg.effects:
                d["effects"] = miss.unsqueeze(1).expand(M, len(self.effect_keys))
                d["effect_flags"] = miss.unsqueeze(1).expand(M, len(self.effect_flags))
            hits = torch.ones((M,), dtype=torch.long)
            sel_loc = price = miss
        if has_pot:
            pot = obs["potions"][b, row.clamp(max=obs["potions"].shape[1] - 1)].long()
            d["potion_id"] = gate(is_pot, pot[:, pc["potion_id"]])
            d["potency"] = gate(is_pot, pot[:, pc["potency"]])
        else:
            d["potion_id"] = d["potency"] = miss
        t = tgt.clamp(min=0)
        if has_aimed:
            hover = obs["hand_dmg"][b, row.clamp(max=obs["hand_dmg"].shape[1] - 1), t].long()
            d["hover_dmg"] = gate(aimed, hover)
        else:
            hover = torch.zeros((M,), dtype=torch.long)
            d["hover_dmg"] = miss
        has_sel = bool(select.any())
        has_conf = bool((verb == V["CONFIRM"]).any())
        has_skip = bool((verb == V["SKIP"]).any())
        d.update(
            verb=verb,
            targeted=targeted,
            purpose=gate(select | (verb == V["CONFIRM"]), scal[b, sc["select_purpose"]]) if (has_sel or has_conf) else miss,
            sel_loc=gate(select, sel_loc) if has_sel else miss,
            skip=gate(verb == V["SKIP"], scal[b, sc["skip_meaning"]]) if has_skip else miss,
        )
        if self.cfg.hints:
            if has_aimed:
                target = mon[b, t]
                left = (target[:, mc["hp"]] + target[:, mc["block"]] - hits * hover.clamp(min=0)).clamp(min=0)
                d.update(target_left=gate(aimed, left), lethal=aimed & (left == 0))
            else:
                d.update(target_left=miss, lethal=torch.zeros((M,), dtype=torch.bool))
        creature = torch.where(targeted, tgt + MONSTER_CREATURE_BASE, 0)
        src = torch.where(is_card, srow + CARD_SRC_BASE, torch.where(is_pot, srow + POTION_SRC_BASE, 0))
        if self.cfg.meta:
            choose = verb == V["CHOOSE_OPTION"]
            has_choose = bool(choose.any())
            if has_choose:
                orow = obs["options"][b, row.clamp(max=obs["options"].shape[1] - 1)].long()
                d.update(self._option_content(orow, choose))
                src = torch.where(choose, srow + OPTION_SRC_BASE, src)
                reward = choose & (orow[:, self.col["options"]["kind"]] == self.enum["option_kind"]["REWARD"])
                creature = torch.where(reward, srow + ITEM_CREATURE_BASE, creature)
                oc = self.col["options"]
                to_map = choose & (orow[:, oc["kind"]] == self.enum["option_kind"]["MAP"])
                has_map = bool(to_map.any())
            else:
                d["o_kind"] = miss
                for name in self.option_features:
                    if name not in ("kind", "enabled"):
                        d["o_" + name] = miss
                if self.cfg.final:
                    d["o_burning"] = miss
                has_map = False
            d["price"] = gate(select & (sel_loc == loc["OFFER_SHOP"]), price) if has_sel else miss
            if self.cfg.paths:
                if has_map:
                    n = obs["paths"].shape[1]
                    dest = obs["paths"][b, (srow + 1).clamp(0, n - 1)].long()
                    on = to_map & (srow + 1 < n)
                    d["path"] = torch.where(on[:, None], self._path(dest), MISSING)
                    if self.cfg.wing:
                        d["needs_wing"] = torch.where(on, dest[:, self.col["paths"]["needs_wing"]], MISSING)
                else:
                    path_w = len(self.path_cols) + (1 if self.cfg.wing else 0) + (len(self.route_cols) if self.cfg.route else 0)
                    d["path"] = miss.unsqueeze(1).expand(M, path_w)
                    if self.cfg.wing:
                        d["needs_wing"] = miss
            elif self.cfg.map_src == "node" and has_map:
                src = torch.where(to_map, orow[:, self.col["options"]["ref_row"]] + MAP_SRC_BASE, src)
        if self.cfg.s:
            d["s_overflow"] = miss if overflow is None else overflow[b, a].long()
        return self.groups["ACTION"](x, d, self.type_row["ACTION"]), creature, src

    def _s_values(self, obs: dict[str, torch.Tensor], x: torch.Tensor, b: torch.Tensor) -> dict[str, torch.Tensor]:
        """Draft 14's derived values of the S rows ``x [M, PCOLS]`` (long; `PV` names the columns) of samples ``b``
        (module docs): the kind; the subject as its table reads it (a card row's identity from ``cards``, a card id, a
        relic's from ``relics``, a pile, a class; a potion slot's one id is POTION's ``new``); each column as `spec_data.S_READ`
        reads it for the
        row's kind, through the lookups of `__init__` (``s_num_<column>`` the class index of its number slot, ``s_cat_<column>``
        the kinds whose column is an enumeration of its own table; the ids' tables by kind); ``min``, ``max`` and ``share`` on
        ``varies`` rows alone; the flags' bits; SELECT's skip. A number block holds one column per class the preview
        column takes (a signed class two: ``v`` for the positive table and ``-v`` for the negative), MISSING off the row's
        class."""
        kind = x[:, PV["kind"]].clamp(0, len(S.S_KINDS) - 1)
        st, subj = x[:, PV["subj_type"]], x[:, PV["subj"]]
        col = lambda name: x[:, PV[name]]  # noqa: E731
        aux, new, sub, ext, flags = (col(c) for c in ("aux", "new", "sub", "ext", "flags"))
        varies = (flags & 1) != 0
        row = lambda table, c: obs[table][b, subj.clamp(0, obs[table].shape[1] - 1), self.col[table][c]].long()  # noqa: E731
        k = lambda name: kind == S_KIND[name]  # noqa: E731
        d = {
            "kind": kind,
            "subj_card": torch.where(st == S_SUBJ["CARD_ROW"], row("cards", "card_id"),
                                     torch.where(st == S_SUBJ["CARD_ID"], subj + 1, MISSING)),
            "subj_relic": torch.where(st == S_SUBJ["RELIC_ROW"], row("relics", "relic_id"), MISSING),
            "subj_pile": torch.where(st == S_SUBJ["PILE"], subj, MISSING),
            "subj_class": torch.where(st == S_SUBJ["CLASS"], subj + 1, MISSING),
            "aux_power": torch.where(k("POWER"), aux + 1, MISSING),
            "aux_pile": torch.where(k("MOVED") | k("ADDED"), aux, MISSING),
            "aux_cat": torch.where(self.s_cat_aux[kind], aux, MISSING),
            "sub_intent": torch.where(k("INTENT"), sub, MISSING),
            "sub_cat": torch.where(self.s_cat_sub[kind], sub, MISSING),
            "ext_cat": torch.where(self.s_cat_ext[kind], ext + 2, MISSING),
            "ext_card": torch.where(k("SELECT") & (ext >= 0), ext + 1, MISSING),
            "new_potion": torch.where(k("POTION") & (new >= 0), new + 1, MISSING),
            "share": torch.where(varies, col("share"), MISSING),
            "flags": torch.stack([(flags >> i) & 1 for i in range(len(S.S_FLAG_BITS))], 1),
            "pick_skip": (k("SELECT") & (ext == -1)).long(),
        }
        for c in S_NUM_COLUMNS + ("min", "max"):
            minmax = c in ("min", "max")
            code = (self.s_num_minmax if minmax else getattr(self, f"s_num_{c}"))[kind]
            v = col(c)
            parts = []
            for i, cls in enumerate(S.S_NUM_CLASSES[c]):
                on = (code == i) & varies if minmax else code == i
                parts.append(torch.where(on, v, MISSING))
                if cls in S.S_SIGNED[c]:
                    parts.append(torch.where(on, -v, MISSING))
            d[c] = torch.stack(parts, 1)
        return d

    def _node_row(self, x: torch.Tensor) -> torch.Tensor:
        """``paths`` row-0 rows ``x [M, columns]`` (long) as the current node's: a row whose ``row`` is 0 reads as a
        zero row. Schema 1.26 writes the root there before the act's first map click (``exists`` 1 with ``row`` 0: Neow's
        decisions, each act's first map screen; docs/research/2026-11-11-map-route-spec.md section 2.3), where the
        schemas before wrote zeros; a node's ``row`` is 1-16. Every encoder before draft 15 reads no node there, as it
        was trained to (the spec's section 3, the guard): in every reader of row 0 (the ROOM token here,
        `model.WMap.rows_of`, `sts_bridge.net`). Draft 15 (``route``) lifts it where the root is read (the ROOM token,
        `model.WMap.rows_of`: `is_root`)."""
        return x * (x[:, self.col["paths"]["row"]] != 0).to(x.dtype)[:, None]

    def check_paths(self, obs: dict[str, torch.Tensor]) -> None:
        """Draft 15 reads ``paths`` to its last column: an observation whose table is narrower than this schema's (rows
        stored before schema 1.26, given to a model built on the live schema) is refused by name, where the gathers
        would index out of range. A shape check: no host sync, nothing data-dependent. Called by `forward` and by
        `model.WMap.rows_of`, the two readers of the route columns, and at the head of `model.TransformerAgent.forward`
        and ``forward_with_w``, before any layout. A compiled pass inlines `forward`, so the check also runs whenever one
        is traced for a narrower shape (the compiled whole pass, the compiled featurizer: the same ValueError, probed on
        CUDA); the agent's own check is for a CUDA graph's replay, which copies the batch into input buffers of the
        schema's width before any traced code runs. `graphs.StaticRunner.from_host` (the searches' leaf batches, the
        env's own rows in pinned memory) is not checked."""
        if self.cfg.route and obs["paths"].shape[-1] < self.paths_width:
            cols = [self.col["paths"][c] for c in ROUTE_COLUMNS]
            raise ValueError(f"route=1 (encoding draft 15) reads the paths table's columns {min(cols)}-{max(cols)} (schema 1.26): "
                             f"this observation's paths table has {obs['paths'].shape[-1]} columns, the schema's "
                             f"{self.paths_width} (rows of an older schema: they need the route columns and the root first, "
                             "docs/research/2026-11-11-map-route-spec.md section 4)")

    def is_root(self, x: torch.Tensor) -> torch.Tensor:
        """Which ``paths`` row-0 rows ``x [M, columns]`` hold the root (``[M]`` bool; schema 1.26, the route spec's section
        2.3): ``exists`` with ``row`` 0, the virtual node below the act's first row, written before the act's first map
        click (a node's ``row`` is 1-16; a zero row is neither)."""
        pc = self.col["paths"]
        return (x[:, pc["exists"]] != 0) & (x[:, pc["row"]] == 0)

    def _path(self, x: torch.Tensor) -> torch.Tensor:
        """Draft 11's P(r) block ``[M, slots]`` of ``paths`` rows ``x [M, columns]`` (long): direct
        reads, a zero row adding nothing; with Wing Boots' columns (``wing``) then the flights to the
        burning elite as ``E_flights`` reads them: 0 to `spec_data.FLIGHTS_MAX` flights one row each
        (the count + 1), more or none (255) the last row, and no row where the count carries no
        meaning (no node; ``green_key`` neither 1 nor 2: the key held, the final act off); with draft 15 (``route``)
        then the 26 route columns, direct reads (a 0, "none" or a true 0, adds no row)."""
        out = x.index_select(1, self.path_cols)
        if self.cfg.wing:
            pc = self.col["paths"]
            f, key = x[:, pc["flights_to_burning"]], x[:, pc["green_key"]]
            meant = (x[:, pc["exists"]] != 0) & ((key == GREEN_KEY_REACHABLE) | (key == GREEN_KEY_UNREACHABLE))
            flights = torch.where(meant, torch.where(f <= S.FLIGHTS_MAX, f + 1, S.FLIGHTS_MAX + 2), 0)
            out = torch.cat([out, flights[:, None]], 1)
        if self.cfg.route:
            out = torch.cat([out, x.index_select(1, self.route_cols)], 1)
        return out

    def _bags(self, bg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draft 11's ``Bags.mix["ROOM"]`` of ``bags`` tables ``bg [M, R, 3]`` (long): ``(ref [M, R]
        long, p [M, R] float64, bag [M, R] long)``, per entry its reference, its probability
        (``p`` / 10000) and its bag (an index of `spec_data.ROOM_BAGS`; -1, reference 0 and p 0 on an
        unused row). The reference of an encounter (bags 1-2) is its id, a row of the encounter
        table (`_encounters`); of the others, its id as its bag's table reads it (clamped and
        offset as a categorical slot's value, 0 no row): a row of the embedding matrix."""
        bc = self.col["bags"]
        kind, ident = bg[..., bc["bag"]], bg[..., bc["id"]]
        ref, bag = torch.zeros_like(ident), torch.full_like(ident, -1)
        for k, (lo, hi, off) in enumerate(self.bag_meta):
            c = ident.clamp(lo, hi)
            on = (kind == k + 1) & (c > lo)
            ref = torch.where(on, c + (0 if self.bag_tables[k] == "E_encounter" else off), ref)
            bag = torch.where(on, k, bag)
        return ref, torch.where(bag >= 0, bg[..., bc["p"]].double() / BAG_UNIT, 0.0), bag

    def _encounters(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Draft 11's encounter table (``Bags.mix["ENCOUNTER"]``; the spec's 2.2b): ``(rows [E, 9]
        int32, w [E, 9] float64)``, the summands of encounter id ``e``'s embedding: its
        ``E_encounter`` row (weight 1), then its `encounter_meta` monsters' ``E_monster`` rows
        (weight their expected count, the count / 100: a sum, so a fight's size shows). Row 0, no
        encounter, is empty (the zero vector); an all-zero `encounter_meta` leaves each encounter its
        ``E_encounter`` row alone."""
        if not torch.compiler.is_compiling():
            key = (self.enc_monster.data_ptr(), self.enc_monster._version, self.enc_count.data_ptr(),
                   self.enc_count._version, self.enc_monster.device)
            cached = getattr(self, "_enc_cache", None)
            if cached is not None and cached[0] == key:
                return cached[1]
        E = self.enc_monster.shape[0]
        ids = torch.arange(E, device=self.enc_monster.device)
        lo, hi, off = self.bag_meta[self.bag_tables.index("E_encounter")]
        c = ids.clamp(lo, hi)
        own = torch.where(c > lo, c + off, 0)
        lo, hi, off = self.monster_meta
        mid = self.enc_monster.clamp(lo, hi)
        mon = mid > lo
        rows = torch.cat([own[:, None], torch.where(mon, mid + off, 0)], 1)
        w = torch.cat([(own > 0).double()[:, None], torch.where(mon, self.enc_count.double() / COUNT_UNIT, 0.0)], 1)
        res = (rows.to(torch.int32), w)
        if not torch.compiler.is_compiling():
            self._enc_cache = (key, res)
        return res

    # ---- the batch ----------------------------------------------------------------------------
    @property
    def fixed_types(self) -> list[str]:
        """The token types every sample has exactly one of, in token order."""
        return ["GLOBAL"] + (["VALUE"] if self.cfg.value_token else []) + ["PLAYER"]

    def exists(self, obs: dict[str, torch.Tensor], options: bool | None = None, aux: bool = True) -> dict[str, torch.Tensor]:
        """Which table rows make a token, ``[B, R]`` bool per variable token type, in token order
        (`spec_data.TOKEN_ORDER`: MONSTER, CARD, POWER, RELIC, POTION, ORB (draft 16: an ``orbs`` row with a slot), with
        ``meta`` OPTION and MAPNODE (with ``paths`` ROOM
        instead, ``[B, 1]``: the sample's map has a node), then ACTION: a legal action index); with the deck
        evaluator (`enable_gauntlet`) then its units `gauntlet.AUX` (`gauntlet.unit_exists`)."""
        sc, mc, cc, pw, rc, po = (self.col[t] for t in ("scalars", "monsters", "cards", "powers", "relics", "potions"))
        out = {
            "MONSTER": obs["monsters"][:, :, mc["monster_id"]] != 0,
            "CARD": obs["cards"][:, :, cc["card_id"]] != 0,
            "POWER": obs["powers"][:, :, pw["power_id"]] != 0,
            "RELIC": obs["relics"][:, :, rc["relic_id"]] != 0,
            "POTION": obs["potions"][:, :, po["slot_exists"]] != 0,
            "ORB": obs["orbs"][:, :, self.col["orbs"]["orb_id"]] != 0,
        }
        if self.cfg.meta:
            out["OPTION"] = obs["options"][:, :, self.col["options"]["kind"]] != 0
            exists = obs["map"][:, :, self.col["map"]["symbol"]] != 0
            if self.cfg.paths:  # draft 11: one ROOM token wherever there is a map, no MAPNODE token
                out["ROOM"] = exists.any(1, keepdim=True)
            else:
                if self.cfg.map_tokens == "map":  # at MAP decisions only
                    kind = obs["scalars"][:, sc["decision_kind"]].long()
                    exists = exists & (kind == self.enum["decision_kind"]["MAP"])[:, None]
                out["MAPNODE"] = exists
        out["ACTION"] = obs["mask"] != 0
        if self.cfg.s and "preview" in obs:  # draft 14: a preview row owned by a legal action of the sample (module docs)
            out["S"] = preview_exists(obs["preview"], obs["mask"])
        if self.gauntlet_slots and aux:  # the deck evaluator's units (`gauntlet.AUX`): counted beside the tokens, not tokens
            out.update(gauntlet.unit_exists(self, obs, options))
        return out

    def counts(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Tokens per sample of each variable token type ``[B]`` (long), as `forward`'s ``counts``; with the deck
        evaluator (`enable_gauntlet`) also its units per sample, `gauntlet.AUX` (not tokens); with the per-option
        cross-attention (`enable_xattn`) its counts per sample, `xattn.NAMES` (not tokens)."""
        out = {name: e.sum(1) for name, e in self.exists(obs).items()}
        if self.xattn_cfg is not None:
            from . import xattn

            lengths = sum(c for name, c in out.items() if name not in gauntlet.AUX) + len(self.fixed_types)
            out.update(xattn.counts(self, obs, self.xattn_cfg, lengths))
        return out

    @torch.no_grad()
    def forward(self, obs: dict[str, torch.Tensor], caps: dict[str, int] | None = None) -> Bags:
        """The batch's bags (module docs). With ``caps`` (the jagged layout, `model`): every
        variable type ``t`` has exactly ``caps[t]`` token slots (at least its tokens in the
        batch), its tokens first, in the packed order, then slots of no token (``valid`` False,
        position -1, no rows); ``length`` is then -1 (not computed). No shape then depends on the
        data, and nothing syncs with the host."""
        static = caps is not None
        self.check_paths(obs)  # (draft 15: a paths table narrower than the schema's is refused by name)
        scal = obs["scalars"].long()
        mon = obs["monsters"].long()
        B, dev = scal.shape[0], scal.device
        every = torch.arange(B, device=dev)
        zero = torch.zeros(B, dtype=torch.long, device=dev)
        sc, mc, cc, pw, rc, po = (self.col[t] for t in ("scalars", "monsters", "cards", "powers", "relics", "potions"))
        bag = lambda name, x, d: self.groups[name](x, d, self.type_row[name])  # noqa: E731
        # A static pass builds no unit (`gauntlet_units` does, before it): its exists leave the units out.
        ex = self.exists(obs, aux=not static)
        valid: dict[str, torch.Tensor] = {}

        def present(name):
            if not static:
                return _present(ex[name])
            b, r, rank, n, ok = _present_static(ex[name], caps[name])
            valid[name] = ok
            return b, r, rank, n

        parts: list[tuple] = []  # (type, idx, b, rank, creature, src, action)
        frac: dict[str, torch.Tensor] = {}
        mix: dict[str, tuple[torch.Tensor, ...]] = {}
        counts: dict[str, torch.Tensor] = {}

        def add(name, idx, b, rank, count, creature=None, src=None, action=None, bags=None):
            z = torch.zeros_like(b)
            if static and name in valid:  # the slots past the type's tokens: no rows (embedded as zero)
                idx = torch.where(valid[name][:, None], idx, 0)
                if bags is not None:
                    ok = valid[name][:, None]
                    bags = (torch.where(ok, bags[0], 0), torch.where(ok, bags[1], 0.0), torch.where(ok, bags[2], -1),
                            *(torch.where(ok, t, 0) for t in bags[3:]))  # (draft 15: the root's rows)
            if bags is not None:
                mix[name] = bags
            parts.append((name, idx, b, rank, z if creature is None else creature, z if src is None else src,
                          z - 1 if action is None else action))
            counts[name] = count

        one = torch.ones_like(zero)
        kind = self.enum["select_source_kind"]
        sk, sid = scal[:, sc["select_source_kind"]], scal[:, sc["select_source_id"]]
        gd = {
            "source_card": torch.where(sk == kind["CARD"], sid, MISSING),
            "source_relic": torch.where(sk == kind["RELIC"], sid, MISSING),
            "source_potion": torch.where(sk == kind["POTION"], sid, MISSING),
            "source_power": torch.where(sk == kind["POWER"], sid, MISSING),
        }
        if self.cfg.history:  # draft 8: per mille -> percent (exact: every chance is 10k per mille)
            gd["chances"] = torch.div(scal[:, [sc[c] for c in HISTORY_COLUMNS[:3]]], 10, rounding_mode="floor")
        add("GLOBAL", bag("GLOBAL", scal, gd), every, zero, one)
        if self.cfg.value_token:
            add("VALUE", bag("VALUE", None, {"_like": zero}), every, zero, one)

        d = {}
        if self.cfg.hints:
            incoming = (mon[:, :, mc["intent_dmg"]] * mon[:, :, mc["intent_hits"]]).sum(1)
            d = {"incoming": incoming, "incoming_net": (incoming - scal[:, sc["block"]]).clamp(min=0)}
        if self.cfg.draw:  # draft 12: the next turn's numbers, read from `next_hand`
            d["next_hand"] = obs["next_hand"].long().index_select(1, self.draw_player_cols)
        d["orb_slots"] = ex["ORB"].sum(1)  # draft 16: the `orbs` rows in use (0 for a character without orbs, and out of combat)
        add("PLAYER", bag("PLAYER", scal, d), every, zero, one, creature=zero + PLAYER_CREATURE)
        frac["PLAYER"] = _fraction(scal[:, sc["hp"]], scal[:, sc["max_hp"]])

        def empty_idx(name: str) -> torch.Tensor:
            return torch.empty((0, self.groups[name].lo.shape[0] + 1), dtype=torch.int32, device=dev)

        fast_cpu = not static and not torch.compiler.is_compiling() and dev.type == "cpu"
        fast_empty = not static and not torch.compiler.is_compiling()
        pre_unique: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        uniform: set[str] = set()

        b, r, rank, n = present("MONSTER")
        if fast_empty and b.shape[0] == 0:
            add("MONSTER", empty_idx("MONSTER"), b, rank, n, creature=b)
            frac["MONSTER"] = torch.empty((0,), dtype=torch.float64, device=dev)
        else:
            x = mon[b, r]
            d = {}
            if self.cfg.hints:
                d = {"hp_block": x[:, mc["hp"]] + x[:, mc["block"]], "intent_total": x[:, mc["intent_dmg"]] * x[:, mc["intent_hits"]]}
            add("MONSTER", bag("MONSTER", x, d), b, rank, n, creature=r + MONSTER_CREATURE_BASE)
            frac["MONSTER"] = _fraction(x[:, mc["hp"]], x[:, mc["max_hp"]])

        b, r, rank, n = present("CARD")
        if fast_empty and b.shape[0] == 0:
            add("CARD", empty_idx("CARD"), b, rank, n, creature=b if self.cfg.meta else None, src=b)
        else:
            x = self._card_rows(obs, b, r)
            card_creature = None
            if self.cfg.meta:
                item = x[:, cc["group"]]
                reward_row = (x[:, cc["loc"]] == self.enum["loc"]["OFFER_REWARD"]) & (item >= 0)
                card_creature = torch.where(reward_row, item + ITEM_CREATURE_BASE, 0)
            x[:, cc["group"]] *= x[:, cc["loc"]] == self.enum["loc"]["GRID"]
            if fast_cpu and x.shape[0] > 32:
                cd_raw = obs["cards_draw"][b, r].long().index_select(1, self.draw_card_cols) if self.cfg.draw else None
                raw = torch.cat([x, cd_raw], 1) if cd_raw is not None else x
                raw_u, inv_raw = _unique_rows_cpu(raw)
                x_u = raw_u[:, : x.shape[1]] if cd_raw is not None else raw_u
                d_u, _ = self._content(x_u)
                d_u["pos"] = torch.where(x_u[:, self.card_col["pos_known"]] != 0, x_u[:, self.card_col["pos"]] + 1, MISSING)
                if self.cfg.meta:
                    d_u["price"] = torch.where(x_u[:, cc["loc"]] == self.enum["loc"]["OFFER_SHOP"], x_u[:, cc["price"]], MISSING)
                if cd_raw is not None:
                    d_u["draw_odds"] = draw_percent(raw_u[:, x.shape[1] :])
                idx_u = bag("CARD", x_u, d_u)
                pre_unique["CARD"] = (idx_u, inv_raw)
                idx_card = idx_u.index_select(0, inv_raw)
            else:
                d, _ = self._content(x)
                d["pos"] = torch.where(x[:, self.card_col["pos_known"]] != 0, x[:, self.card_col["pos"]] + 1, MISSING)
                if self.cfg.meta:  # a shop card's price (OFFER_SHOP rows only; the column is stale elsewhere)
                    d["price"] = torch.where(x[:, cc["loc"]] == self.enum["loc"]["OFFER_SHOP"], x[:, cc["price"]], MISSING)
                if self.cfg.draw:  # draft 12: the odds in 1/10000 as the rounded percent (0, no row, off the draw pile)
                    d["draw_odds"] = draw_percent(obs["cards_draw"][b, r].long().index_select(1, self.draw_card_cols))
                idx_card = bag("CARD", x, d)
            add("CARD", idx_card, b, rank, n, creature=card_creature, src=r + CARD_SRC_BASE)

        b, r, rank, n = present("POWER")
        if fast_empty and b.shape[0] == 0:
            add("POWER", empty_idx("POWER"), b, rank, n, creature=b)
        else:
            x = obs["powers"][b, r].long()
            owner = x[:, pw["owner"]]  # 0 the player, k monster row k - 1
            d = {"side": (owner > 0).long(), "amount_neg": -x[:, pw["amount"]], "amount2_neg": -x[:, pw["amount2"]]}
            add("POWER", bag("POWER", x, d), b, rank, n,
                creature=torch.where(owner > 0, owner - 1 + MONSTER_CREATURE_BASE, PLAYER_CREATURE))

        b, r, rank, n = present("RELIC")
        if fast_empty and b.shape[0] == 0:
            add("RELIC", empty_idx("RELIC"), b, rank, n)
        else:
            add("RELIC", bag("RELIC", obs["relics"][b, r].long(), {}), b, rank, n)

        b, r, rank, n = present("POTION")
        if fast_empty and b.shape[0] == 0:
            add("POTION", empty_idx("POTION"), b, rank, n, src=b)
        else:
            add("POTION", bag("POTION", obs["potions"][b, r].long(), {}), b, rank, n, src=r + POTION_SRC_BASE)

        # Draft 16: the orb slots, after the potions (`spec_data.TOKEN_ORDER`). The player's own (the creature relation
        # ties them to PLAYER and to the player's powers); no source: no action names an orb.
        b, r, rank, n = present("ORB")
        if fast_empty and b.shape[0] == 0:
            add("ORB", empty_idx("ORB"), b, rank, n, creature=b)
        else:
            add("ORB", bag("ORB", obs["orbs"][b, r].long(), {"slot": r + 1}), b, rank, n, creature=torch.zeros_like(b) + PLAYER_CREATURE)

        if self.cfg.meta:  # draft 7: the options, then the map's nodes (draft 11: the ROOM token)
            oc, mp = self.col["options"], self.col["map"]
            b, r, rank, n = present("OPTION")
            if fast_empty and b.shape[0] == 0:
                add("OPTION", empty_idx("OPTION"), b, rank, n, creature=b, src=b)
            else:
                x = obs["options"][b, r].long()
                # A REWARD option of row r is reward item r (`opt i` is item i): the owner of its cards.
                reward = x[:, oc["kind"]] == self.enum["option_kind"]["REWARD"]
                add("OPTION", bag("OPTION", x, self._option_content(x)), b, rank, n,
                    creature=torch.where(reward, r + ITEM_CREATURE_BASE, 0), src=r + OPTION_SRC_BASE)

        if self.cfg.paths:  # draft 11: the current node (`paths` row 0; the root, schema 1.26, as none without draft 15) and the bags
            b, _r, rank, n = present("ROOM")

            def _room_bag(p0_t: torch.Tensor, bg_t: torch.Tensor):
                x = p0_t.long()
                if not self.cfg.route:
                    x = self._node_row(x)
                sym = x[:, self.col["paths"]["symbol"]]
                burning = sym == self.emerald
                path = self._path(x)
                rb = self._bags(bg_t.long())
                if self.cfg.route:
                    # Draft 15: the root's row is read as a node's (its symbol 0 and row 0 add no row), but its P(r) goes out
                    # as the root's own bag of rows (the mix's fourth entry: no row at a node), which the encoder sums through
                    # its map ``room_root``; at a node P(r) is the token's own, as before.
                    root = self.is_root(x)[:, None]
                    rb = (*rb, self.root_path(None, {"path": torch.where(root, path, MISSING)}, 0)[:, :-1])
                    path = torch.where(root, MISSING, path)
                d = {"room_symbol": torch.where(burning, self.emerald_as, sym), "burning": burning.long(), "path": path}
                return bag("ROOM", x, d), rb

            M_room = b.shape[0]
            p0_raw = obs["paths"][b, 0]
            bg_raw = obs["bags"][b]
            if fast_cpu and M_room > 1 and bool((p0_raw == p0_raw[:1]).all()) and bool((bg_raw == bg_raw[:1]).all()):
                idx1, rb1 = _room_bag(p0_raw[:1], bg_raw[:1])
                add("ROOM", idx1.expand(M_room, -1), b, rank, n, bags=tuple(t.expand(M_room, *t.shape[1:]) for t in rb1))
                uniform.add("ROOM")
            else:
                idx_r, room_bags = _room_bag(p0_raw, bg_raw)
                add("ROOM", idx_r, b, rank, n, bags=room_bags)
            mix["ENCOUNTER"] = self._encounters()
        elif self.cfg.meta:
            b, r, rank, n = present("MAPNODE")  # at MAP decisions only, unless map_tokens is "always"
            x = obs["map"][b, r].long()
            boss = r == MAP_BOSS_ROW
            bits = lambda col: torch.stack([(x[:, col] >> k) & 1 for k in range(3)], 1)  # noqa: E731
            d = {
                "x1": torch.where(boss, MAP_BOSS_XY[0] + 1, r % MAP_WIDTH + 1),
                "y1": torch.where(boss, MAP_BOSS_XY[1] + 1, r // MAP_WIDTH + 1),
                "edges": bits(mp["edges"]),
                "dyn": bits(mp["dyn"]),
            }
            if self.cfg.final:  # draft 10: the burning elite's node is an ELITE plus its flag (in
                # place: `x` is a fresh gather, and the symbol slot keeps its place)
                burning = x[:, mp["symbol"]] == self.emerald
                x[:, mp["symbol"]] = torch.where(burning, self.emerald_as, x[:, mp["symbol"]])
                d["burning"] = burning.long()
            add("MAPNODE", bag("MAPNODE", x, d), b, rank, n, src=r + MAP_SRC_BASE if self.cfg.map_src == "node" else None)

        s_rows = overflow = None
        if "S" in ex:  # draft 14: the preview's rows that make tokens, and which actions' previews overflowed
            if static:
                raise NotImplementedError("the S tokens (draft 14) run in the padded layout alone: the static (jagged) pass is stage 2 of "
                                          "docs/research/2026-10-31-s-build-brief.md")
            sb, sr, srank, sn = present("S")
            s_rows = obs["preview"][sb, sr].long()
            A = obs["mask"].shape[1]
            hit = ((s_rows[:, PV["flags"]] >> 1) & 1).to(torch.long)
            overflow = torch.zeros(B, A, dtype=torch.long, device=dev).index_put_((sb, s_rows[:, PV["action"]]), hit, accumulate=True) > 0

        b, a, rank, n = present("ACTION")
        idx, creature, src = self._action(obs, scal, mon, b, a, overflow)
        add("ACTION", idx, b, rank, n, creature=creature, src=src, action=a)
        if s_rows is not None:  # draft 14: the S tokens, after the actions, in the array's order; the owner is `action`
            st, subj = s_rows[:, PV["subj_type"]], s_rows[:, PV["subj"]]
            s_cre = torch.where(st == S_SUBJ["CREATURE"], subj, 0)
            s_src = torch.where(st == S_SUBJ["CARD_ROW"], subj + CARD_SRC_BASE, torch.where(st == S_SUBJ["POTION_SLOT"], subj + POTION_SRC_BASE, 0))
            add("S", bag("S", s_rows, self._s_values(obs, s_rows, sb)), sb, srank, sn, creature=s_cre, src=s_src, action=s_rows[:, PV["action"]])
        # The deck evaluator's units (``--gauntlet``): the padded layout's pass builds them here; a static pass's
        # come from `gauntlet_units`, built before it (`TransformerAgent.jagged_heads`).
        units = None
        if self.gauntlet_slots and not static:
            pres = {"ACTION": (b, a, None)}
            for name in gauntlet.AUX:
                pb, pr, _k, _n = present(name)
                pres[name] = (pb, pr, None)
            units = gauntlet.units(self, obs, pres)

        # Positions: each sample's tokens in the spec's order, compacted to the front.
        offset = torch.zeros(B, dtype=torch.long, device=dev)
        slices, start = {}, 0
        pos_parts = []
        for name, idx, b, rank, *_ in parts:
            pos = offset[b] + rank
            pos_parts.append(torch.where(valid[name], pos, -1) if name in valid else pos)
            offset = offset + counts[name]
            slices[name] = slice(start, start + idx.shape[0])
            start += idx.shape[0]
        cat = lambda i: torch.cat([p[i] for p in parts])  # noqa: E731
        return Bags(
            batch=B,
            length=-1 if static else int(offset.max()),
            lengths=offset,
            slices=slices,
            idx={p[0]: p[1] for p in parts},
            frac=frac,
            b=cat(2),
            pos=torch.cat(pos_parts),
            kind=torch.cat([torch.full_like(p[2], TYPE[p[0]]) for p in parts]),
            creature=cat(4),
            src=cat(5),
            action=cat(6),
            counts=counts,
            valid=valid if static else None,
            mix=mix,
            gauntlet=units,
            pre_unique=pre_unique or None,
            uniform=uniform or None,
        )

    # ---- symbolic view (tests, debugging) ------------------------------------------------------
    def explain(self, bags: Bags, sample: int) -> list[dict]:
        """Sample `sample`'s tokens in `symbolic`'s form, in sequence order (draft 11's bags as
        ``("bag", name, ((summand, p), ...))``, an empty bag left out; draft 15's root as
        ``("root", "room_root", (summand, ...))``, P(root)'s rows, left out at a node)."""
        out = []
        sel = (bags.b == sample).nonzero().flatten().tolist()
        frac_key = {"PLAYER": "player.hp_frac", "MONSTER": "monster.hp_frac"}
        types = inventory.token_types(meta=True, paths=True, s=True)
        for i in sel:
            name = types[int(bags.kind[i])]
            j = i - bags.slices[name].start
            summands = []
            for row in bags.idx[name][j].tolist():
                d = self.rows.describe(row)
                if d is not None and d != ("cat", "E_type", TYPE[name]):
                    summands.append(d)
            if name in frac_key:
                summands.append(("num", frac_key[name], float(bags.frac[name][j])))
            if name in bags.mix:
                ref, p, which = (t[j].tolist() for t in bags.mix[name][:3])
                if len(bags.mix[name]) > 3:  # draft 15: the root's P(r), through the map room_root
                    inner = tuple(d for d in (self.rows.describe(r) for r in bags.mix[name][3][j].tolist()) if d is not None)
                    if inner:
                        summands.append(("root", "room_root", inner))
                erows, ew = (t.tolist() for t in bags.mix["ENCOUNTER"])
                for k, bag_name in enumerate(S.ROOM_BAGS):
                    entries = []
                    for r, q, w in zip(ref, p, which):
                        if w != k or q <= 0:
                            continue
                        if self.bag_tables[k] == "E_encounter":  # the encounter's summands, each times q
                            entries += [(self.rows.describe(er), q * x) for er, x in zip(erows[r], ew[r]) if x > 0]
                        else:
                            entries.append((self.rows.describe(r), q))
                    if entries:
                        summands.append(("bag", f"room.{bag_name}", tuple(entries)))
            out.append({
                "type": name, "creature": int(bags.creature[i]), "src": int(bags.src[i]),
                "action": int(bags.action[i]), "summands": summands, "pos": int(bags.pos[i]),
            })
        return sorted(out, key=lambda t: t["pos"])


_CPU_HASH_MULT = torch.randint(1, 1 << 62, (256,), generator=torch.Generator().manual_seed(0xC0FFEE)) | 1


def _unique_rows_cpu(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU unique rows of ``x [M, K]`` (int64): 64-bit hash with collision verification."""
    key = (x * _CPU_HASH_MULT[: x.shape[1]]).sum(1)
    keys, inverse = torch.unique(key, return_inverse=True)
    member = torch.empty(keys.shape[0], dtype=torch.long)
    member.scatter_(0, inverse, torch.arange(x.shape[0], dtype=torch.long))
    rows = x[member]
    if not bool((rows[inverse] == x).all()):
        rows, inverse = torch.unique(x, dim=0, return_inverse=True)
    return rows, inverse


def _present(exists: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """For ``exists [B, R]``: the ``(sample, row)`` pairs in order, each pair's rank among its
    sample's rows, and the count per sample."""
    b, r = exists.nonzero(as_tuple=True)
    csum = exists.long().cumsum(1)
    return b, r, csum[b, r] - 1, csum[:, -1] if exists.shape[1] else exists.new_zeros(exists.shape[0], dtype=torch.long)  # (a 0-wide table)


def cumsum1d(x: torch.Tensor, width: int = 256) -> torch.Tensor:
    """``x.cumsum(0)`` of an integer vector as a scan per row of ``width`` and one over the rows'
    totals: the compiler's scan of a long vector runs in one program, so a batch-long one costs
    about 0.3 ms at 16k rows where this costs a few microseconds. Exact (integers)."""
    n = x.shape[0]
    pad = (-n) % width + width  # at least two rows: no size-1 specialisation of the row count
    rows = torch.nn.functional.pad(x, (0, pad)).view(-1, width).cumsum(1)
    carry = rows[:, -1].cumsum(0) - rows[:, -1]
    return (rows + carry[:, None]).reshape(-1)[:n]


def cummax1d(x: torch.Tensor, width: int = 256) -> torch.Tensor:
    """``x.cummax(0).values`` of an integer vector as a scan per row of ``width`` and one over the rows' maxima
    (`cumsum1d`'s reason: the compiler's scan of a long vector runs in one program). Exact."""
    n = x.shape[0]
    pad = (-n) % width + width
    low = torch.iinfo(x.dtype).min
    rows = torch.nn.functional.pad(x, (0, pad), value=low).view(-1, width).cummax(1).values
    last = rows[:, -1].cummax(0).values
    carry = torch.cat([last.new_full((1,), low), last[:-1]])
    return torch.maximum(rows, carry[:, None]).reshape(-1)[:n]


def _present_static(exists: torch.Tensor, cap: int) -> tuple[torch.Tensor, ...]:
    """`_present` with ``cap`` slots (no host sync): the first slots are `_present`'s pairs in its
    order, the rest point at ``(0, 0)``; also returns which slots hold a pair ``[cap]``. ``cap``
    must be at least the number of pairs (pairs past it are dropped)."""
    B, R = exists.shape
    dev = exists.device
    csum = exists.long().cumsum(1)
    n = csum[:, -1]
    # Each present cell's rank in the whole batch: the samples before it, then its own row (a
    # row-wise scan and one over the samples, not one scan over every cell).
    g = ((cumsum1d(n) - n)[:, None] + csum - 1).reshape(-1)
    slot = torch.where(exists.reshape(-1) & (g < cap), g, cap)
    cells = torch.zeros(cap + 1, dtype=torch.long, device=dev).scatter_(0, slot, torch.arange(B * R, device=dev))[:cap]
    b, r = cells // R, cells % R
    ok = torch.arange(cap, device=dev) < n.sum()
    return b, r, csum[b, r] - 1, n, ok


def draw_percent(p: torch.Tensor) -> torch.Tensor:
    """Draft 12's reading of ``cards_draw`` (units of 1/10000): the integer percent, rounded half up."""
    unit = S.DRAW_UNIT // S.DRAW_PERCENT
    return torch.div(p + unit // 2, unit, rounding_mode="floor")


def _fraction(hp: torch.Tensor, max_hp: torch.Tensor) -> torch.Tensor:
    """hp / max_hp (0 where max_hp is 0), in float64: the encoder casts it to its own precision."""
    return torch.where(max_hp > 0, hp.double() / max_hp.clamp(min=1).double(), 0.0)


# ---- draft 14: the preview array (module docs) --------------------------------------------------
def preview_exists(preview: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Which rows of ``preview [B, P, PCOLS]`` make an S token, ``[B, P]`` bool: the rows whose owner (column ``action``) is
    a legal action of the sample (``mask [B, A]`` non-zero there); a padding row (-1) and a row owned by an illegal action
    make none."""
    act = preview[..., PV["action"]].long()
    A = mask.shape[1]
    legal = (mask != 0).gather(1, act.clamp(0, A - 1))
    return (act >= 0) & (act < A) & legal


def empty_preview(batch: int, device=None) -> torch.Tensor:
    """A preview of no rows for ``batch`` samples, ``int16 [batch, 0, PCOLS]``: the S-less mode's input, which gives the
    tokens of no ``preview`` key."""
    return torch.empty(batch, 0, PREVIEW_PCOLS, dtype=torch.int16, device=device)


def drop_preview(preview: torch.Tensor, p: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """The S dropout (module docs; the brief's item C.3): ``preview`` with every row of a sample emptied (``action`` -1, so
    the sample makes no S token) with probability ``p``, one draw per sample from ``generator`` (a `torch.Generator` on the
    preview's device; the default generator without one), so one network trains with and without S and plays both modes.
    ``p`` 0 returns the input itself; 1 empties every sample."""
    if p <= 0:
        return preview
    drop = torch.rand(preview.shape[0], generator=generator, device=preview.device) < p
    out = preview.clone()
    out[..., PV["action"]] = torch.where(drop[:, None], torch.full_like(out[..., PV["action"]], -1), out[..., PV["action"]])
    return out
