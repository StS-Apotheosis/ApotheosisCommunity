"""The full-strength search at play time, by the trainer's own code (``launch --search full``; the user, 2026-12-02:
torch may run the bridge's inference; full strength, slow runs are fine): `sts_train.search.Lookahead`, built from a
recipe's search settings as the evaluation builds it (`sts_train.critic_rows.search_kw_with`: the checkpoint's own
settings with the recipe's keys over them, ``critic_rows --search-kw``'s rule), run on the shadow's state one decision
at a time. Nothing of the search is ported here: the win-probability mode of the combat search, the combat search by
room, the one room close with the second W, the staged macro search and every other piece are the trainer's, the code
that measured the recipe (`sts_bridge.search` is the numpy port of the older search, and the fallback without torch).

**This module imports torch** (through `sts_train`): it is imported only when the backend is asked for, by an
interpreter that has torch (``launch --search full`` starts the agent with ``--search-python``; module docs of
`launch`). Inference only.

**One decision** (`TorchPlayer.__call__`): the shadow's episode is copied into env 0 of a one-env `VecEnv`
(``VecEnv.load_episode``, as the numpy search does; the shadow's env is only read), its observation written into the
ring's row, the reward trackers reset to the row (`Lookahead.reset`: see "Limits"), the search's determinization
streams reseeded from ``seed`` (``--search-seed``) and the decision's index (`stream_seeds`: never from the game's
seed, and the same for a run and its replay), then the trainer's call, as `sts_train.search.search_policy`'s ``act``
makes it: the policy's pass of the root, ``Lookahead.improve``, and the argmax of ``last_act_score`` (the trainer's
plain argmax: its acting rule, the staged search's greedy-unless-confirmed included). The pool is the env's own and is
cleared by the call. The decision kinds searched are the recipe's ``kinds``; the forced rows and Match and Keep are the
network's, as in the trainer.

**The device** (``device`` ``"auto"``: cuda, else mps, else cpu). The passes are float32 and eager on every device:
no ``torch.compile``, no jagged layout, no tuned kernels, no bfloat16 leaves (``amp_leaf`` off, the agent's ``amp``
off), no pinned host memory off CUDA (`Lookahead`'s ``pin`` is CUDA's), TF32 off: the portable settings, the same on
the three devices up to their float32 rounding. **MPS** has no float64: the featurizer's float64 fractions are float32
there (`mps_float32`); ``--search-device cpu`` is the float64-exact route on a Mac.

**Limits, refused when the player is built:** a recipe whose lines read rewards along the root's own fight (the reward
state `Lookahead.advance` carries from step to step: reset here at each decision, which is exact for a search whose
values are win probabilities, the recipe's) is not checked for; the combat exit term's pre-fight snapshots and the
combat charges' price tables are trackers of every step of the episode and are not rebuilt here: a recipe with either
is refused (the 97.12% recipe has ``combat_exit`` ``"w"`` and no charges).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from sts_env import splitmix64

from .search import MACRO_KINDS

_MASK64 = (1 << 64) - 1

# ``launch --search full``'s defaults, relative to the checkout's root: the directory of the final triplet's migrated torch
# checkpoints (r2 ``runs/switch-ref/migrated/{pi3c10,Wp3c10,vp_c10}.pt``) with the recipe beside them (the 97.12% arm's
# ``kw_final_pw_staged.json``; its network paths are replaced by the directory's files, `full_job`), and the interpreter
# that has torch (its own environment, never the checkout's main ``.venv``: ``UV_PROJECT_ENVIRONMENT=.venv-torch uv sync
# --group bridge-torch``).
TORCH_DIR = "models/torch"
TORCH_DIR_R2 = "r2:xxxxxx/runs/switch-ref/migrated"
RECIPE = "recipe_full.json"
FILES = {"ckpt": "pi3c10.pt", "macro_w_net": "Wp3c10.pt", "combat_w_net": "Wp3c10.pt", "combat_v_net": "vp_c10.pt"}
PYTHON = ".venv-torch/bin/python"
PYTHON_WINDOWS = ".venv-torch/Scripts/python.exe"


def torch_python() -> str:
    """The torch environment's interpreter, relative to the checkout's root: `PYTHON`, on Windows `PYTHON_WINDOWS` (a
    venv keeps it under ``Scripts``)."""
    import sys

    return PYTHON_WINDOWS if sys.platform == "win32" else PYTHON


def full_job(root, torch_dir=None, recipe=None, device: str = "auto", threads: int | None = None,
             dedup: int | None = None, amp: str | None = None, cpu_featurizer: bool | None = None,
             combat_transposition: bool | None = None, combat_staged: str | None = None) -> dict:
    """The job keys of ``--search full`` (`from_job` reads them): the policy's checkpoint, the recipe file and the three
    network paths, from ``torch_dir`` (default `TORCH_DIR` under ``root``) and ``recipe`` (default the directory's
    `RECIPE`). Raises ValueError naming whatever is missing and where it comes from."""
    # Absolute (`absolute`, never `resolve`): the agent runs in the game's directory, so a relative path would name another file.
    d = Path(torch_dir).absolute() if torch_dir else Path(root).absolute() / TORCH_DIR
    rec = Path(recipe).absolute() if recipe else d / RECIPE
    missing = [str(p) for p in (rec, *sorted({d / f for f in FILES.values()})) if not p.exists()]
    if missing:
        raise ValueError(f"--search full needs {', '.join(missing)}: download pi3c10.pt, Wp3c10.pt and vp_c10.pt "
                         f"from the repository's Releases page into {d} (README.md, 'Playing with the search')")
    out = {"search": "full", "search_ckpt": str(d / FILES["ckpt"]), "search_recipe": str(rec), "search_device": device,
           "search_nets": {k: str(d / FILES[k]) for k in ("combat_v_net", "combat_w_net", "macro_w_net")}}
    if threads is not None:
        out["search_threads"] = int(threads)
    if dedup is not None:
        out["search_dedup"] = int(dedup)
    if amp is not None:
        out["search_amp"] = str(amp)
    if cpu_featurizer is not None:
        out["search_cpu_featurizer"] = bool(cpu_featurizer)
    if combat_transposition is not None:
        out["search_combat_transposition"] = bool(combat_transposition)
    if combat_staged is not None:
        out["search_combat_staged"] = str(combat_staged)
    return out


def from_job(job: dict, cfg: dict, log=None) -> "TorchPlayer":
    """The player of a job with ``search`` ``"full"`` (`full_job`'s keys) on the shadow's env config."""
    return TorchPlayer(job["search_ckpt"], load_recipe(job["search_recipe"], job.get("search_nets")), cfg,
                       seed=int(job.get("search_seed", 0) or 0), device=job.get("search_device") or "auto",
                       threads=job.get("search_threads"), dedup=job.get("search_dedup", 2),
                       amp=job.get("search_amp", "fp32"), cpu_featurizer=job.get("search_cpu_featurizer"),
                       combat_transposition=bool(job.get("search_combat_transposition", False)),
                       combat_hard_staged=job.get("search_combat_staged"),
                       log=log, trace=job.get("search_trace"))


def stream_seeds(seed: int, decision: int, n: int) -> list[int]:
    """The seeds of the search's ``n`` determinization streams at a decision: a function of ``seed`` (``--search-seed``)
    and the decision's index alone (the numpy search's `sts_bridge.search.root_seeds` rule, under another salt)."""
    key = splitmix64((int(seed) ^ splitmix64(((int(decision) << 8) | 0xF7) & _MASK64)) & _MASK64)
    return [splitmix64(key ^ (i + 1)) for i in range(n)]


def pick_device(device: str = "auto") -> str:
    """``auto``: cuda when available, else mps, else cpu; any other name as given."""
    import torch

    if device not in (None, "", "auto"):
        return str(device)
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


_MPS_SHIM = False


def mps_float32() -> None:
    """MPS has no float64, and the trainer's featurizer computes its HP fractions and bag probabilities in float64
    (``.double()``) before the embedding rounds them to float32: on an MPS tensor ``.double()`` gives float32 instead (the
    quotient rounded once to float32, not to float64 and then to float32: the same value but for a last-bit double
    rounding). Tensors of other devices are untouched. Installed once, by a player built on MPS."""
    global _MPS_SHIM
    if _MPS_SHIM:
        return
    import torch

    plain = torch.Tensor.double
    torch.Tensor.double = lambda self: self.float() if self.device.type == "mps" else plain(self)
    _MPS_SHIM = True


def load_recipe(path, nets: dict | None = None) -> dict:
    """A recipe file's search settings (``critic_rows --search-kw``'s JSON object) with its network paths set
    (``nets``: ``combat_v_net``, ``combat_w_net``, ``macro_w_net`` to local checkpoint paths; a key the recipe lacks is
    left out). The recipe's own paths are another machine's."""
    kw = json.loads(Path(path).read_text())
    for key, val in (nets or {}).items():
        if key in kw and val:
            kw[key] = str(val)
    return kw


def reseed(la, seed: int, decision: int) -> None:
    """The streams of a `sts_train.search.Lookahead` (its combat roots', its macro roots', and its staged stages' two
    each) set from ``seed`` and the decision's index (`stream_seeds`), so a call's worlds depend on nothing before it."""
    stages = [x for _, x in la.staged.stages()] if la.staged is not None else []
    seeds = iter(stream_seeds(seed, decision, 2 + 2 * len(stages)))
    for x in (la, *stages):
        x.rng = np.random.default_rng(next(seeds))
        x.macro_rng = np.random.default_rng(next(seeds))


class TorchPlayer:
    """The bridge's player under the trainer's search (module docs): ``player(sh) -> action``, with `search.Player`'s
    surface for the agent (``records``, ``failures``, ``last``, ``hud()``, ``summary()``, ``close()``). ``ckpt``: the
    policy's torch checkpoint; ``recipe``: the search settings laid over the checkpoint's own (`load_recipe`); ``cfg``:
    the shadow's env config; ``seed``: ``--search-seed``."""

    def __init__(self, ckpt: str, recipe: dict, cfg: dict, seed: int = 0, device: str = "auto", threads: int | None = None,
                 log=None, torch_threads: int | None = None, trace=None, dedup: int = 2, amp: str = "fp32",
                 cpu_featurizer: bool | None = None, combat_transposition: bool = False,
                 combat_hard_staged: dict | str | None = None):
        import os
        import torch

        from sts_env import VecEnv
        from sts_train.critic_rows import search_kw_with
        from sts_train.eval import load_checkpoint, search_kw_refusal
        from sts_train.search import Lookahead

        if amp not in ("fp32", "bf16"):
            raise ValueError(f"search amp must be 'fp32' or 'bf16', not {amp!r}")
        if dedup not in (0, 1, 2):
            raise ValueError(f"search dedup must be 0, 1, or 2, not {dedup!r}")
        if threads is None:
            threads = max(2, min(8, os.cpu_count() or 2))
        self.log = log or (lambda m: None)
        self.seed = int(seed)
        # ``trace`` (a path; None: none): one JSON line per decision as it is taken (its index, kind, seconds, whether it
        # was searched and changed): a slow run's times can be read while it plays.
        self.trace = open(trace, "a", buffering=1) if trace else None
        self.device = torch.device(pick_device(device))
        use_bf16 = amp == "bf16" and self.device.type == "cuda"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        if torch_threads:
            torch.set_num_threads(int(torch_threads))
        elif self.device.type == "cuda":
            # Keep PyTorch CPU thread count modest so tiny CPU featurizer ops avoid OpenMP barrier contention.
            torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))
        if self.device.type == "mps":
            mps_float32()
        self.agent, self.tables, _, ck = load_checkpoint(str(ckpt), self.device)
        if hasattr(self.agent, "amp"):
            self.agent.amp = bool(use_bf16)
        self.agent.eval()
        kw = search_kw_with(ck.get("args", {}), override=dict(recipe))
        kw["amp_leaf"] = bool(use_bf16)
        kw["dedup"] = int(dedup)
        why = search_kw_refusal(kw)
        if why:
            raise ValueError(f"the search settings are refused: {why}")
        self.kw = kw
        self.env = VecEnv(1, int(threads), 0, cfg)
        self.schema = self.env.schema()
        self.ring = self.env.alloc_ring(2)
        self.env.reset(0)
        # Pre-load path-valued W/V networks eager so play-time search stays strictly eager on every
        # device (module docs: no torch.compile) and never triggers Inductor/Triton compilation
        # (which crashes with TritonMissing on Windows CUDA). `self.kw` keeps the string paths.
        from sts_train import wnet

        la_kw = dict(kw)
        for net_key in ("macro_w_net", "combat_v_net", "combat_w_net"):
            val = la_kw.get(net_key)
            if isinstance(val, (str, os.PathLike)):
                la_kw[net_key] = wnet.cached(os.fspath(val), self.schema, self.device, self.env, compiled=False)
        # Default CPU featurizer on CUDA eager path: avoids GPU aten::nonzero and unique_rows stream syncs
        # with bit-for-bit identical outputs.
        la_kw["cpu_featurizer"] = (self.device.type == "cuda") if cpu_featurizer is None else bool(cpu_featurizer)
        la_kw["combat_transposition"] = bool(combat_transposition)
        la_kw["combat_hard_staged"] = combat_hard_staged
        self.la = Lookahead(self.env, self.agent, self.tables, self.device, pin=self.device.type == "cuda", **la_kw)
        if self.la.exit_snap is not None or self.la.charges is not None:
            raise ValueError("the combat exit term and the combat charges read trackers of every step of the episode, which "
                             "this backend does not rebuild at a decision: a recipe with combat_exit 'w' and no charges")
        self.names = list(dict.fromkeys([*self.tables, "mask"]))
        self.obs_names = [t for t in self.schema.obs_tables if t in self.ring]
        self.kind_names = list(self.schema.enums["decision_kind"])
        self.col_kind = self.schema.col("scalars", "decision_kind")
        self.kinds_spec = str(kw.get("kinds") or "all")
        self.records: list[dict] = []
        self.failures: list[dict] = []
        self.last: dict | None = None
        self.procs = 0
        self.pool = None
        self._torch = torch

    # -- one decision ---------------------------------------------------------------------------------
    def root(self, episode, obs: dict, decision: int) -> dict:
        """The trainer's search at ``episode``'s decision (an `EnvEpisode`, only read; ``obs`` its observation with the
        mask): the action (the acting scores' argmax), the policy's own, the masked logits, the acting scores, whether
        the row was searched, and the call's diagnostics (``Lookahead.last``)."""
        torch = self._torch
        la, ring = self.la, self.ring
        # The decision's row first: a failure from here on falls back to the network's action on this row (`_greedy`).
        for k in self.obs_names:
            if k in obs:
                ring[k][0][0] = np.asarray(obs[k]).reshape(ring[k][0][0].shape)
        ring["mask"][0][0] = np.asarray(obs["mask"]).reshape(-1)
        self.env.load_episode(0, episode)
        for k in ("terminated", "truncated"):
            if k in ring:
                ring[k][0][0] = 0
        la.reset(ring["monsters"][0])
        reseed(la, self.seed, decision)
        with torch.no_grad():
            from sts_train.models import masked_logits

            t = {k: torch.from_numpy(ring[k][0]).to(self.device) for k in self.names}
            logits, v = self.agent(t)
            ml = masked_logits(logits, t["mask"])
            la.improve(ring, 0, ml, v.float())
            score = la.last_act_score
            action = int(score.argmax(-1)[0])
            pol = int(ml.argmax(-1)[0])
        # Whether the search rooted the row: its kind is searched and it is no forced row out of combat (the trainer's rules).
        kind = self.kind_names[int(ring["scalars"][0][0, self.col_kind])]
        searched = bool(la.searched(ring, 0)[0]) and not (kind in MACRO_KINDS and bool(la.forced(ring["mask"][0])[0]))
        return {"action": action, "policy_action": pol, "ml": ml[0].float().cpu().numpy(), "score": score[0].float().cpu().numpy(),
                "searched": searched, "stats": dict(la.last or {})}

    def __call__(self, sh) -> int:
        obs = dict(sh.observation())
        obs["mask"] = sh.mask()
        kind = self.kind_names[int(np.asarray(obs["scalars"])[0, self.col_kind])]
        decision = len(sh.actions)
        t0 = time.perf_counter()
        try:
            r = self.root(sh.env, obs, decision)
        except BaseException as e:  # noqa: BLE001 - this decision is the network's (a failed search never stops the run)
            from .estimate import recoverable

            if not recoverable(e):  # (KeyboardInterrupt and the like; a Rust panic, a BaseException, is recoverable)
                raise
            self._clear()
            import traceback

            self.log("search failure:\n" + traceback.format_exc()[-3000:])
            a = self._greedy()  # (the root's row is in the ring: `root` writes it first)
            self.failures.append({"decision": decision, "kind": kind, "error": f"{type(e).__name__}: {e}"})
            self.records.append({"kind": kind, "searched": False, "failed": True})
            self.log(f"search failed at decision {decision} ({kind}): {type(e).__name__}: {e}; the network's action")
            return a
        sec = time.perf_counter() - t0
        self.last = r
        self.records.append({"kind": kind, "searched": r["searched"], "seconds": sec, "changed": r["action"] != r["policy_action"],
                             "leaves": 0})
        if self.trace is not None:
            sc = np.asarray(obs["scalars"])[0]
            self.trace.write(json.dumps({"d": decision, "kind": kind, "floor": int(sc[self.schema.col("scalars", "floor")]),
                                         "s": round(sec, 3), "searched": bool(r["searched"]), "changed": r["action"] != r["policy_action"],
                                         "t": round(time.time(), 1)}) + "\n")
        return r["action"]

    def _greedy(self) -> int:
        """The network's own action at the row in the ring (the trainer's plain argmax of the masked logits)."""
        from sts_train.models import masked_logits

        with self._torch.no_grad():
            t = {k: self._torch.from_numpy(self.ring[k][0]).to(self.device) for k in self.names}
            return int(masked_logits(self.agent(t)[0], t["mask"]).argmax(-1)[0])

    def _clear(self) -> None:
        try:
            self.env.pool_clear()
        except Exception:  # noqa: BLE001
            pass

    # -- `search.Player`'s surface for the agent ------------------------------------------------------------
    def hud(self) -> dict:
        recent = [r["seconds"] for r in self.records[-200:] if r.get("searched")][-20:]
        last = self.records[-1] if self.records else {}
        return {"kinds": self.kinds_spec, "mean_s": float(np.mean(recent)) if recent else None, "last_s": last.get("seconds"),
                "last_searched": bool(last.get("searched")), "failures": len(self.failures)}

    def close(self) -> None:
        self._clear()
        if self.trace is not None:
            self.trace.close()
            self.trace = None

    def summary(self) -> dict:
        recs = [r for r in self.records if "seconds" in r]
        by: dict[str, list[float]] = {}
        for r in recs:
            by.setdefault(r["kind"], []).append(r["seconds"])
        sec = [r["seconds"] for r in recs]
        searched = [r for r in recs if r.get("searched")]
        return {
            "backend": "torch", "device": str(self.device), "kinds": self.kinds_spec, "seed": self.seed, "procs": 0, "source": "recipe",
            "settings": {k: v for k, v in self.kw.items() if isinstance(v, (str, int, float, bool, dict, type(None)))},
            "decisions": len(self.records), "searched": len(searched), "changed": sum(bool(r.get("changed")) for r in searched),
            "refused": 0, "failures": len(self.failures), "failure_list": self.failures[:20], "pool_failure": None,
            "seconds": round(float(sum(sec)), 2), "median_s": round(float(np.median(sec)), 4) if sec else None,
            "p90_s": round(float(np.percentile(sec, 90)), 4) if sec else None, "leaves": 0,
            "per_kind": {k: {"n": len(v), "median_s": round(float(np.median(v)), 4), "p90_s": round(float(np.percentile(v, 90)), 4),
                             "max_s": round(float(np.max(v)), 3), "total_s": round(float(np.sum(v)), 2)} for k, v in sorted(by.items())},
        }
