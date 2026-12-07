"""Many bridge runs in a row, one game launch each, with a summary.

    uv run python -m sts_bridge.batch --n 20 --ascension 0 [--batch-seed 1] [--mode shadow] [--act1] [--act3-only]

Whole runs unless ``--act1``, heart runs unless ``--act3-only``, as `sts_bridge.launch`; with ``--policy
net`` the network (``--model``, else launch's default) is resolved once, before the first launch, and
the play-time search's knobs (``--search`` and the rest, launch's) pass on to every run.
Run seeds are random 64-bit longs drawn from ``--batch-seed`` (the game's seed string is
SeedHelper's of the long); the policy seed of run ``i`` is ``--batch-seed * 1000 + i``. Each run
writes its own ``runs/bridge/<name>_<unix seconds>/``; the batch appends one line per run to
``runs/bridge/<name>_batch_<unix seconds>.ndjson``. Exit 0 when every run's result says ok.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from . import gamedir, launch, seeds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sts_bridge.batch", description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--ascension", type=int, default=0)
    ap.add_argument("--batch-seed", type=int, default=1)
    ap.add_argument("--mode", default="shadow")
    ap.add_argument("--policy", default="random")
    ap.add_argument("--model", default=None)
    ap.add_argument("--fps", type=int, default=None)
    ap.add_argument("--name", default="batch")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--act1", action="store_true", help="Act 1 only (launch --act1; default: whole runs)")
    mode.add_argument("--full-run", action="store_true", help="whole runs: the default (accepted so older commands work)")
    ap.add_argument("--act3-only", action="store_true", help="the final act off (launch --act3-only; default: heart runs)")
    ap.add_argument("--timeout", type=float, default=None,
                    help=f"seconds per run before its game is closed (default {launch.TIMEOUT['run']:.0f}, 1800 with --act1)")
    ap.add_argument("--keep-going", action="store_true", help="continue after a failed run")
    ap.add_argument("--hud", action=argparse.BooleanOptionalAction, default=False,
                    help="the stats panel in the game window (launch --hud; off by default)")
    ap.add_argument("--open-portal", action=argparse.BooleanOptionalAction, default=True,
                    help="Secret Portal's gate open in the game (launch --open-portal; --no-open-portal: the game's gate)")
    ap.add_argument("--take-free-kills", action=argparse.BooleanOptionalAction, default=True,
                    help="the bridge takes the free kills the network passes up (launch --take-free-kills; "
                         "--no-take-free-kills: off)")
    ap.add_argument("--take-relics", action=argparse.BooleanOptionalAction, default=True,
                    help="the bridge takes a reward relic first (launch --take-relics; --no-take-relics: off)")
    ap.add_argument("--search", default=None, type=launch.search_spec,
                    help="the play-time search (launch --search; default: the network's own trained setting)")
    ap.add_argument("--search-k", type=int, default=None, help="launch --search-k")
    ap.add_argument("--search-beta", type=float, default=None, help="launch --search-beta")
    ap.add_argument("--search-macro-beta", type=float, default=None, help="launch --search-macro-beta")
    ap.add_argument("--search-max-plies", type=int, default=None, help="launch --search-max-plies")
    ap.add_argument("--search-macro-max-plies", type=int, default=None, help="launch --search-macro-max-plies")
    ap.add_argument("--search-combat-k", type=int, default=None, help="launch --search-combat-k")
    ap.add_argument("--search-horizon-turns", type=int, default=None, help="launch --search-horizon-turns")
    ap.add_argument("--search-procs", type=int, default=None, help=f"launch --search-procs (default {launch.SEARCH_PROCS})")
    ap.add_argument("--search-seed", type=int, default=None, help="launch --search-seed")
    ap.add_argument("--w-model", default="none", help="launch --w-model (default none: no win-probability display)")
    ap.add_argument("--match-solver", action=argparse.BooleanOptionalAction, default=None,
                    help="launch --match-solver (default: launch's, the solver where the engine can run it, else the rule)")
    args = ap.parse_args(argv)
    full = not args.act1
    search_args = []
    for flag in ("search", "search_k", "search_beta", "search_macro_beta", "search_max_plies", "search_macro_max_plies",
                 "search_combat_k", "search_horizon_turns", "search_procs", "search_seed"):
        v = getattr(args, flag)
        if v is not None:
            search_args += ["--" + flag.replace("_", "-"), str(v)]
    if args.timeout is None:
        args.timeout = launch.TIMEOUT["run"] if full else 1800.0
    if args.policy == "net":
        try:  # once, before any game: an absolute path every launch reads alike
            args.model = launch.model_path(args.model)
        except SystemExit as e:
            print(f"[batch] {e}", flush=True)
            return 2

    rng = np.random.default_rng(args.batch_seed)
    log = gamedir.repo_root() / "runs/bridge" / f"{args.name}_batch_{int(time.time())}.ndjson"
    log.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    for i in range(args.n):
        seed = int(rng.integers(0, 1 << 63)) | (int(rng.integers(0, 2)) << 63)
        seed_str = seeds.get_string(seed)
        t0 = time.time()
        runs = gamedir.repo_root() / "runs/bridge"
        before = set(runs.glob(f"{args.name}{i:03d}_*"))
        rc = launch.main([
            "--mode", args.mode, "--seed", seed_str, "--ascension", str(args.ascension),
            "--policy", args.policy, "--policy-seed", str(args.batch_seed * 1000 + i),
            "--name", f"{args.name}{i:03d}", "--timeout", str(args.timeout),
            *(["--model", args.model] if args.model else []),
            *(["--fps", str(args.fps)] if args.fps else []),
            *(["--act1"] if args.act1 else []),
            *(["--act3-only"] if args.act3_only else []),
            *(["--hud"] if args.hud else ["--no-hud"]),
            "--w-model", args.w_model, "--no-advisor", "--predict-auto",  # (the prediction as ever: a batch's check)
            *([] if args.take_free_kills else ["--no-take-free-kills"]),
            *([] if args.take_relics else ["--no-take-relics"]),
            *([] if args.open_portal else ["--no-open-portal"]),
            *({None: [], True: ["--match-solver"], False: ["--no-match-solver"]}[args.match_solver]),
            *search_args,
        ])
        found = sorted(set(runs.glob(f"{args.name}{i:03d}_*")) - before)
        if not found:  # refused before the launch (a heart run's network without draft 10)
            failed += 1
            print(f"[batch] {i + 1}/{args.n} {seed_str}: not launched (rc {rc})", flush=True)
            break
        out = found[-1]
        result = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else {}
        row = {"i": i, "seed": seed_str, "ascension": args.ascension, "rc": rc, "dir": out.name,
               "seconds": round(time.time() - t0, 1), **{k: result.get(k) for k in ("ok", "outcome", "why", "class", "diffs", "floor", "hp", "inputs", "predicted", "hazards")},
               **({"act": result.get("act")} if full else {}),
               "free_kills_taken": len(result.get("free_kills_taken") or []),
               **({"search": {k: (result.get("search") or {}).get(k) for k in ("kinds", "searched", "changed", "seconds",
                                                                                 "failures")}}
                  if result.get("search") else {}),
               **({k: result.get(k) for k in ("keys", "heart_killed")} if not args.act3_only else {}),
               "resyncs": [(r["stream"], r["input"], r.get("draws"), r.get("class"))
                           for r in result.get("resyncs") or []]}
        with open(log, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[batch] {i + 1}/{args.n} {seed_str} A{args.ascension}: rc {rc} {row['outcome'] or row['why']}", flush=True)
        if rc != 0:
            failed += 1
            if not args.keep_going:
                break
    print(f"[batch] {failed} failed; log {log}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
