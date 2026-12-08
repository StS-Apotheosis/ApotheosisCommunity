"""Records env episodes from the Python binding for the C ABI's parity test.

Usage: record_env.py OUT. Each episode is played by a seeded random choice among the mask's
legal actions, END_TURN only when nothing else is legal. The `end` line has the step count
and the terminal outcome (`-` for none). Per step: the action, done, truncated, the observation digest, the digest of the
inputs the step applied, and of the engine actions at the new decision. Every 25th step a copy
takes the same action first; its observation and inputs digests follow on a `c` line.
"""
import json
import random
import sys

import numpy as np
import sts_env._native as n

M = (1 << 64) - 1


def splitmix(i: np.ndarray) -> np.ndarray:
    z = (i + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(M)
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(M)
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(M)
    return z ^ (z >> np.uint64(31))


K = None


def digest(b: bytes) -> str:
    """sum((b[i] + 1) * splitmix64(i)) mod 2^64 (vectorised; the Rust test sums the same)."""
    global K
    a = np.frombuffer(b, dtype=np.uint8).astype(np.uint64) + np.uint64(1)
    if K is None or len(K) < len(a):
        with np.errstate(over="ignore"):
            K = splitmix(np.arange(max(len(a), 1 << 20), dtype=np.uint64))
    with np.errstate(over="ignore"):
        return f"{int((a * K[: len(a)]).sum(dtype=np.uint64)):016x}"


TABLES = None


def obs_digest(ep) -> str:
    o = ep.observation()
    return digest(b"".join(o[t].tobytes() for t in TABLES))


def text_digest(lines) -> str:
    return digest("".join(f"{x}\n" for x in lines).encode())


RUN_A20 = {"sts": {"episode": "run", "ascension": 20, "final_act": True, "neow_fraction": 1}}
RUN_A0 = {"sts": {"episode": "run", "ascension": 0, "neow_fraction": 1}}
EPISODES = [
    (RUN_A20, 11, 3000),
    (RUN_A20, 12, 3000),
    (RUN_A0, 21, 3000),
    (RUN_A0, 22, 3000),
    (RUN_A0, 23, 3000),
    (RUN_A0, 24, 3000),
    (RUN_A0, 25, 3000),
    (RUN_A0, 26, 3000),
    (RUN_A20, 27, 3000),
    (RUN_A20, 28, 3000),
    ({"hand_dmg": True, "sts": {"episode": "act", "neow_fraction": 1, "free_kill": True, "gold_escrow": True}}, 29, 3000),
    ({"hand_dmg": True, "sts": {"episode": "act", "neow_fraction": 1, "free_kill": True, "gold_escrow": True}}, 30, 3000),
    ({"sts": {"episode": "combat"}}, 13, 3000),
    ({"sts": {"episode": "combat", "character": "defect", "ascension": [0, 20]}}, 14, 3000),
    ({"sts": {"episode": "act", "neow_fraction": 1}}, 15, 3000),
    ({"sts": {"episode": "run", "character": "silent", "neow_fraction": 1}, "auto": {"MAP": "random"}}, 16, 3000),
    ({"sts": {"episode": "run", "character": "watcher", "neow_fraction": 1}}, 17, 3000),
]


def main() -> None:
    global TABLES
    TABLES = list(n.EnvEpisode(None, 1).observation().keys())
    out = open(sys.argv[1], "w")
    out.write("tables " + " ".join(TABLES) + "\n")
    for cfg, seed, cap in EPISODES:
        rng = random.Random(seed)
        ep = n.EnvEpisode(cfg, seed)
        out.write(f"config {json.dumps(cfg, separators=(',', ':'))}\nseed {seed}\n")
        out.write(f"start {obs_digest(ep)} {text_digest(ep.inputs())} {len(ep.inputs())}\n")
        steps = 0
        while not ep.done and steps < cap:
            legal = np.flatnonzero(ep.observation()["mask"][0])
            others = legal[legal != 0]
            a = int(rng.choice(others if len(others) else legal))
            if steps % 25 == 0:
                c = ep.copy()
                c.step(a)
                cd = obs_digest(c) if not c.done else "-"
                out.write(f"c {cd} {text_digest(c.inputs())} {len(c.inputs())}\n")
            have = len(ep.inputs())
            ep.step(a)
            new = ep.inputs(have)
            od = obs_digest(ep) if not ep.done else "-"
            ea = text_digest(f"{x} {s}" for x, s in ep.engine_actions())
            out.write(f"{a} {int(ep.done)} {int(ep.truncated)} {od} {text_digest(new)} {len(new)} {ea}\n")
            steps += 1
        out.write(f"end {steps} {ep.terminal or '-'}\n")
        print(cfg, seed, steps, ep.done, ep.terminal, file=sys.stderr)


main()
