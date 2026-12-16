"""Tests for within-world combat transposition aliasing and paired-world staged `combat_hard`."""

from copy import deepcopy
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sts_train.search import Lookahead


def test_parse_combat_hard_staged_presets_and_refusals():
    assert Lookahead._parse_combat_hard_staged(None) is None
    assert Lookahead._parse_combat_hard_staged("off") is None
    assert Lookahead._parse_combat_hard_staged(False) is None
    sp = Lookahead._parse_combat_hard_staged("speed")
    assert sp["k1"] == 12 and sp["k2"] == 52 and sp["turns2"] == 0
    st = Lookahead._parse_combat_hard_staged("strength")
    assert st["k1"] == 12 and st["k2"] == 96
    d4 = Lookahead._parse_combat_hard_staged("deep4")
    assert d4["k1"] == 12 and d4["k2"] == 52 and d4["turns2"] == 4
    custom = Lookahead._parse_combat_hard_staged({"k2": 64})
    assert custom["k1"] == 12 and custom["k2"] == 64
    with pytest.raises(ValueError):
        Lookahead._parse_combat_hard_staged("unknown_preset")


def test_transposition_aliases_identical_hand_cards_on_real_fight():
    from sts_bridge.search_torch import FILES, RECIPE, TORCH_DIR, TorchPlayer, load_recipe
    from sts_env._native import EnvEpisode

    root = Path(__file__).resolve().parents[3]
    torch_dir = Path(os.environ.get("STS_TORCH_DIR") or (root / TORCH_DIR))
    if not all((torch_dir / f).exists() for f in (RECIPE, *FILES.values())):
        pytest.skip("torch search checkpoints not downloaded under models/torch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = {k: str(torch_dir / FILES[k]) for k in ("combat_v_net", "combat_w_net", "macro_w_net")}
    recipe = load_recipe(torch_dir / RECIPE, nets)
    ck = torch.load(str(torch_dir / FILES["ckpt"]), map_location="cpu", weights_only=False)
    cfg = deepcopy(ck["env_config"])
    sts = dict(cfg.get("sts") or {})
    sts.update(
        episode="run", neow_ascension=[20], neow_fraction=1.0, final_act=True, character="ironclad",
        key_forfeit=False, free_kill=False, auto_claim_potions=True, deck_select_no_potions=True,
        afterstate_nodes=True, match_game_auto=True, discard_only_for_waiting_potion=True,
        run_ends_at_kill=True, secret_portal_decline=True,
    )
    for k in ("scenarios", "sampler", "scenario_pick", "exam"):
        sts.pop(k, None)
    cfg["sts"] = sts
    p = TorchPlayer(
        str(torch_dir / FILES["ckpt"]), recipe, cfg, seed=1, device=device, threads=4,
        dedup=0, amp="fp32", combat_transposition=True,
    )
    try:
        ep = EnvEpisode(cfg, 42)
        found_transposed = False
        for step in range(15):
            if ep.done:
                break
            obs = ep.observation()
            r = p.root(ep, obs, step)
            if r["searched"] and float(p.la.last.get("combat_v/transposed", 0.0)) > 0:
                found_transposed = True
                break
            ep.step(r["action"])
        assert found_transposed, "Expected within-world combat transposition aliasing on Floor 1 starter hand"
    finally:
        p.close()
