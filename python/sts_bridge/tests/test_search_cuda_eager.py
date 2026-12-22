"""`sts_train.wnet.can_compile` and `sts_bridge.search_torch`: eager W/V guard without Triton."""

from copy import deepcopy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sts_train import wnet


def test_can_compile_non_cuda_is_false():
    assert wnet.can_compile("cpu") is False
    assert wnet.can_compile(torch.device("cpu")) is False


def test_can_compile_cuda_matches_torch_triton():
    try:
        from torch.utils._triton import has_triton

        expected = bool(has_triton())
    except Exception:
        import importlib.util

        expected = importlib.util.find_spec("triton") is not None
    assert wnet.can_compile("cuda") is expected


def test_torch_player_keeps_wnets_eager():
    from sts_bridge.search_torch import FILES, RECIPE, TORCH_DIR, TorchPlayer, load_recipe

    import os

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
    sts.update(episode="run", neow_ascension=[20], neow_fraction=1.0, final_act=True, character="ironclad")
    for k in ("scenarios", "sampler", "scenario_pick", "exam"):
        sts.pop(k, None)
    cfg["sts"] = sts
    player = TorchPlayer(str(torch_dir / FILES["ckpt"]), recipe, cfg, seed=7, device=device, threads=2)
    try:
        for k in ("combat_v_net", "combat_w_net", "macro_w_net"):
            assert isinstance(player.kw[k], str)
            net = getattr(player.la, k)
            assert not getattr(net.agent, "compiled", False)
            tabs = list(getattr(net, "tables", None) or player.names)
            obs = {t: torch.from_numpy(player.ring[t][0]).to(player.device) for t in tabs}
            with torch.no_grad():
                z = net(obs)
            assert torch.isfinite(z).all()
    finally:
        player.close()
