"""A second network as W: a W network whose output is a **win logit** (the W fits of 2026-11-10/11, "W as P(win)").

The checkpoint is the fit script's (``runs/analysis/2026-11-10-wfit2/wfit2.py``, ``final.pt`` / ``best.pt``): ``model`` (the whole
agent's state dict, a copy of the fit's init checkpoint fine-tuned: the trunk and the W tower moved, the agent's own ``w`` head
left frozen and **unused**), ``whead`` (the trained copy of the W head, whose output is the logit of P(the run kills the Heart)),
``init_args`` (the init checkpoint's ``ppo.py`` arguments: the architecture). `load_wnet` builds the agent those arguments name,
loads ``model`` strictly, loads ``whead`` **into the agent's ``w``** (the frozen original is dropped: one module, one head) and
wraps it in a `WNet`.

`WNet`'s forward is the fit's own (``wfit2.tower_rep`` and ``tower_value``, ported here: the pass that trained the head and that
scored the realize tests' ``p_new``, ``runs/analysis/2026-11-10-realize-w/realize_score.py``): the featurizer, the encoder's
embedding, the padded pack in the agent's length buckets, the macro stack's trunk, the W tower over its outputs, the tower's
output at the VALUE token (GLOBAL without one), the head. For an agent whose W tower takes nothing else it is the agent's own
padded ``agent(obs, stack="macro")[1]`` without the policy's heads (tests/test_w_net.py holds the two equal). **The pass feeds the
tower the trunk's outputs alone, as the fit did**: an init checkpoint's WhatIf tokens, the tower's own inputs (``w_boss`` /
``w_map``), the gauntlet evaluator's features and the option cross-attention are not fed (the fit trained the head without
them, so this is the function that was fit, not the agent's routed pass; `feeds_less` names what an agent has of them).
**Float32** (the realize scorer's numerics): the agent is built with ``amp`` 0 whatever the init checkpoint
trained with; bfloat16 and the kernels may come later behind their own switches. ``compiled`` (`load_wnet`, `cached`): the
trunk and the W tower torch.compiled (still float32, the same function to float32 rounding), which `search.Lookahead` asks
for under the one pass per call on CUDA.

The users: `search.Lookahead`'s ``macro_w_net`` (module docs "The second W at the one room close": the value of a macro
line at its one room close, ``sigmoid`` of this logit), ``combat_v_net`` / ``combat_w_net`` (the win-probability mode of the
combat search) and ``combat_exit_w_net`` (module docs "The separate W in the combat exit term": `ScaledW`), and ``vfit
fight --combat-exit-w-net``. Each takes a `WNet`, any module of the same contract (``net(obs) -> [B]`` logits from a dict of
the tables ``net.tables`` on the device), or a path, which `cached` loads once per process, device and ``compiled``.

**`ScaledW`** (the user's decision of 2026-11-18: "all uses of W should be using the separate W network", the multiplier 4;
notes/design.md "The separate W in the combat exit term (2026-11-18)"): the separate network read where the HP-shaped combat
search and V's fight targets read the policy's own W head, in the reward's units: ``W_sep(row) = scale * sigmoid(z(row))``,
float32, so a W difference of two rows is ``scale * sigmoid(z(a)) - scale * sigmoid(z(b))``, which is ``scale *
(sigmoid(z(a)) - sigmoid(z(b)))`` to the bit for a power-of-two scale (the user's 4: a multiplication by 4 rounds nothing)
and to float32 rounding for any other."""

from __future__ import annotations

import math
import os

import torch
from torch import nn


class WNet(nn.Module):
    """A win-logit network over observation tables: ``agent`` (a `TransformerAgent` with the macro critic ``w`` behind a W
    tower, its ``w`` the trained head) evaluated by the fit's pass (module docs). ``tables``: the observation tables it reads
    (the agent's, and ``mask``); ``source``: where it came from (a path and its step, for messages). ``forward(obs)``: the
    logits ``[B]`` (float32) of the rows of ``obs`` (a dict of those tables on the module's device), without gradients."""

    def __init__(self, agent, tables: list[str], source: str | None = None):
        super().__init__()
        why = wnet_refusal(agent)
        if why is not None:
            raise ValueError(f"WNet{'' if source is None else f' ({source})'}: {why}")
        self.agent = agent
        self.tables = list(dict.fromkeys(list(tables) + ["mask"]))
        self.source = source

    @torch.no_grad()
    def forward(self, obs: dict[str, torch.Tensor], feat=None) -> torch.Tensor:
        agent = self.agent
        rep = tower_rep(agent, obs, feat=feat)
        kind = None
        if agent.value_heads == "kind":
            scal = obs["scalars"]
            kind = agent.kinds({"scalars": scal.to(rep.device, non_blocking=rep.is_cuda) if scal.device != rep.device else scal})
        return agent._critic(agent.w, rep, kind).float()


class ScaledW:
    """The separate W in the reward's units (module docs "`ScaledW`"): ``scale * sigmoid(net(obs))``, float32 ``[B]`` on the
    rows' device, without gradients. ``net``: a `WNet` or a module of its contract (its ``tables`` the tables passed to it;
    a module without ``tables`` gets the whole dict); ``scale``: a finite positive number (the user's multiplier, 4). The
    callable a `combat_charges.CombatCharges` tracker takes as its ``w_fn``, and the exit term's pass in
    `search.Lookahead._exit_pass` and ``vfit fight``; ``net`` and ``scale`` stay readable (a driver's tracker is checked
    against the search's by them)."""

    def __init__(self, net, scale: float):
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)) or float(scale) <= 0:
            raise ValueError(f"ScaledW: the scale (the multiplier of the separate W's win probabilities) must be a finite "
                             f"positive number, not {scale!r}")
        self.net, self.scale = net, float(scale)
        self.tables = list(getattr(net, "tables", None) or [])

    def __call__(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        with torch.no_grad():
            z = self.net({t: obs[t] for t in self.tables} if self.tables else obs).float().reshape(-1)
        return torch.sigmoid(z) * self.scale

    def __repr__(self) -> str:
        return f"ScaledW({getattr(self.net, 'source', None) or type(self.net).__name__}, scale {self.scale})"


def wnet_refusal(agent) -> str | None:
    """Why ``agent`` cannot serve as a `WNet` (module docs), or None."""
    if getattr(agent, "w", None) is None or not hasattr(agent, "_tower"):
        return "the network has no macro critic W (stacks 'one', or not the transformer)"
    if getattr(agent, "w_tower", None) is None:
        return "the network has no W tower (w_tower 0): the fit's pass reads W through the tower"
    if getattr(agent, "stacks", None) != "shared":
        return f"the W tower is the shared stack's (stacks 'shared'), not {getattr(agent, 'stacks', None)!r}"
    if getattr(agent, "value_dist", None) is not None and agent.value_dist.has("w"):
        return "W is an HL-Gauss head (value_dist): the fit's head is a scalar logit"
    return None


def feeds_less(agent) -> list[str]:
    """What ``agent``'s own macro pass feeds its W tower or its embedding that the fit's pass does not (module docs): the
    names, empty for a plain agent (the two passes are then one function)."""
    out = [name for name in ("wi", "gauntlet", "xattn") if getattr(agent, name, None) is not None]
    if getattr(getattr(agent, "w_tower", None), "inputs", None) is not None:
        out.append("w_tower.inputs")
    return out


def tower_value(agent, trunk, tower, t) -> torch.Tensor:
    """The W tower's output at the token W reads (``tw_v`` of `TransformerAgent._stack_heads`) for the padded tokens ``t``:
    the trunk's output, the tower over it, the VALUE token's row (GLOBAL without ``cfg.value_token``), float32. (Ported
    from ``wfit2.tower_value``, less its gradient switches.)"""
    from .encoding.model import TYPE, relations

    rel = relations(t)
    with torch.autocast(t.x.device.type, dtype=torch.bfloat16, enabled=bool(agent.amp)):
        tw = tower(trunk(t.x, *rel), *rel)
    if tw.dtype in (torch.bfloat16, torch.float16):
        tw = tw.float()
    B, L, d = tw.shape
    pos = (t.kind == TYPE["VALUE" if agent.cfg.value_token else "GLOBAL"]).long().argmax(1)
    return tw.reshape(B * L, d).index_select(0, torch.arange(B, device=tw.device) * L + pos)


def tower_rep(agent, obs: dict[str, torch.Tensor], feat=None) -> torch.Tensor:
    """``[B, d]``: `TransformerAgent.forward`'s padded path (the featurizer, the encoder's embedding, the length buckets,
    `pack`) to the W tower's readout (`tower_value`). (Ported from ``wfit2.tower_rep``, less its gradient switches.)
    ``feat``: optional CPU featurizer when ``obs`` is on CPU and ``agent`` runs on CUDA."""
    from .encoding.model import _round_up, pack

    trunk = agent._trunks("macro")[0]
    tower = agent._tower("macro")
    bags = (agent.featurizer if feat is None else feat)(obs)
    flat = agent.encoder.embed(bags)
    dev = flat.device
    nb = dev.type == "cuda"
    B = bags.batch
    b_all = bags.b.to(dev, non_blocking=nb) if bags.b.device != dev else bags.b
    pos_all = bags.pos.to(dev, non_blocking=nb) if bags.pos.device != dev else bags.pos
    lengths = bags.lengths.to(dev, non_blocking=nb) if bags.lengths.device != dev else bags.lengths
    meta = tuple(m.to(dev, non_blocking=nb) if m.device != dev else m
                 for m in (bags.kind, bags.creature, bags.src, bags.action))
    k = max(1, min(agent.buckets, B // agent.min_bucket))
    if B > 192 and not getattr(agent, "compiled", False):
        k = max(k, -(-B // 192))
    if k == 1:
        return tower_value(agent, trunk, tower, pack(flat, b_all, pos_all, *meta, B, _round_up(bags.length, agent.pad_multiple)))
    order = lengths.argsort()
    rank = torch.empty_like(order)
    rank[order] = torch.arange(B, device=order.device)
    size = -(-B // k)
    part = rank[b_all] // size
    rep = flat.new_zeros(B, agent.d, dtype=torch.float32)
    for c in range(k):
        sel = (part == c).nonzero().flatten()
        samples = order[c * size: (c + 1) * size]
        length = _round_up(int(lengths[samples].max()), agent.pad_multiple)
        toks = pack(flat.index_select(0, sel), rank[b_all[sel]] - c * size, pos_all[sel], *(m[sel] for m in meta), samples.shape[0], length)
        rep[samples] = tower_value(agent, trunk, tower, toks)
    return rep


def can_compile(device) -> bool:
    """Whether ``torch.compile`` (Inductor) can compile a `WNet` on ``device``: CUDA with Triton
    available. Official Windows CUDA builds of PyTorch ship without Triton, where
    `load_wnet(..., compiled=True)` succeeds lazily at load time and fails with ``TritonMissing``
    on the first forward pass."""
    if torch.device(device).type != "cuda":
        return False
    try:
        from torch.utils._triton import has_triton

        return bool(has_triton())
    except Exception:  # noqa: BLE001
        import importlib.util

        return importlib.util.find_spec("triton") is not None


def load_wnet(path: str, schema, device, args: dict | None = None, env=None, compiled: bool = False) -> WNet:
    """The `WNet` of a W fit's checkpoint ``path`` (module docs): the agent of ``args`` (the architecture: the policy
    checkpoint's ``ppo.py`` arguments when the fit started from it; None: the checkpoint's own ``init_args``, which every
    wfit2 checkpoint holds) built in float32 on ``schema`` (``env``: `models.build_agent`'s, for the static tables), ``model``
    loaded strictly, ``whead`` loaded into its ``w``; padded layout, eval mode, on ``device``. ``compiled``: the trunk and the
    W tower torch.compiled (`TransformerAgent.compile_trunk`: the padded pass's compiled twins, which `tower_rep` then calls;
    still float32, the logits the eager pass's to float32 rounding: on 300 play steps the mean q of a call's options moved by
    at most 4.5e-8; worth it where a pass holds thousands of rows: -10% of the labelling's wall at 4,096 envs, level at 256;
    a process pays the compile once, tens of seconds, and `compile_trunk` raises Dynamo's recompile limit process-wide).
    Raises ValueError (naming the path) on a file of another format, on arguments that do not fit the weights and on an
    architecture `WNet` refuses, and on a W of before the switch (`migrate_switch.pre_switch`: draft 15's effect columns,
    or ``E_type``'s row count of draft 15 for the architecture), naming the migration (the switch's README 3.4)."""
    from .migrate_switch import pre_switch_refusal
    from .models import build_agent

    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "model" not in ck or "whead" not in ck:
        have = sorted(ck) if isinstance(ck, dict) else type(ck).__name__
        raise ValueError(f"{path} is not a W fit's checkpoint (wfit2's final.pt: 'model', the agent's state dict, and 'whead', the "
                         f"W head's): it holds {have}")
    a = args if args is not None else ck.get("init_args")
    if a is None:
        raise ValueError(f"{path} names no architecture ('init_args') and none was given (the policy checkpoint's arguments)")
    refusal = pre_switch_refusal(ck, path, dict(a))
    if refusal:
        raise ValueError(refusal)
    a = {**dict(a), "amp": 0}  # float32: the realize scorer's numerics (module docs)
    agent, tables = build_agent(a, schema, env)
    try:
        agent.load_state_dict(ck["model"])
        agent.w.load_state_dict(ck["whead"])
    except (RuntimeError, AttributeError) as e:
        raise ValueError(f"{path} does not fit the architecture of {'the arguments given' if args is not None else 'its init_args'}: "
                         f"{str(e)[:600]}") from None
    if hasattr(agent, "use_layout"):
        agent.use_layout("padded")
    net = WNet(agent, tables, source=f"{path}, step {ck.get('step')}")
    for p in net.parameters():
        p.requires_grad_(False)
    net = net.to(device).eval()
    if compiled:
        agent.compile_trunk()
    return net


_CACHE: dict[tuple, WNet] = {}


def cached(path: str, schema, device, env=None, compiled: bool = False) -> WNet:
    """`load_wnet` of ``path`` by its own ``init_args``, once per process, file (its real path, size and mtime), device
    and ``compiled`` (`load_wnet`'s): `search.Lookahead`'s ``macro_w_net`` given as a path (every bind of a search policy
    builds a `Lookahead`)."""
    real = os.path.realpath(path)
    st = os.stat(real)
    key = (real, st.st_size, st.st_mtime_ns, str(torch.device(device)), bool(compiled))
    if key not in _CACHE:
        _CACHE[key] = load_wnet(real, schema, device, env=env, compiled=compiled)
    return _CACHE[key]
