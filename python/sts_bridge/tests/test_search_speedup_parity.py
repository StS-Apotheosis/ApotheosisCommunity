"""Parity tests for eager `--search full` speedups: `unique_rows_with_frac`, `_padded_blocks`,
CPU featurizer + encoder, and `policy_logits_padded`."""

from copy import deepcopy
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sts_train.encoding.model import Block, _padded_blocks, unique_rows_with_frac


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_unique_rows_with_frac_roundtrip(dtype):
    g = torch.Generator().manual_seed(123)
    mult = torch.randint(1, 1 << 62, (32,), generator=g) | 1
    idx = torch.tensor([[1, 2, 3], [1, 2, 3], [1, 2, 3], [4, 5, 6], [4, 5, 6]], dtype=torch.int32)
    frac = torch.tensor([0.5, 0.5, 0.25, 1.0, 1.0], dtype=dtype)
    rows, frac_u, inv = unique_rows_with_frac(idx, frac, mult)
    assert rows.shape[0] == 3
    assert frac_u.dtype == dtype
    assert torch.equal(rows[inv], idx)
    assert torch.equal(frac_u[inv], frac)


def test_padded_blocks_matches_reference_blocks():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, L, d, H = 4, 24, 64, 4
    blocks = torch.nn.ModuleList([Block(d, H, siblings=True).to(device).eval() for _ in range(3)])
    for blk in blocks:
        with torch.no_grad():
            blk.beta_same.normal_(0, 0.3)
            blk.beta_src.normal_(0, 0.3)
            blk.beta_sib.normal_(0, 0.3)
    x = torch.randn(B, L, d, device=device)
    same = (torch.rand(B, 1, L, L, device=device) > 0.8).float()
    src = (torch.rand(B, 1, L, L, device=device) > 0.85).float()
    sib = (torch.rand(B, 1, L, L, device=device) > 0.9).float()
    pad = torch.zeros(B, 1, 1, L, device=device)
    pad[:, :, :, -3:] = float("-inf")
    with torch.no_grad():
        ref = x
        for blk in blocks:
            ref = blk(ref, same, src, sib, pad)
        got = _padded_blocks(blocks, x, same, src, sib, pad)
    assert float((ref - got).abs().max()) <= 1e-6


def test_cpu_featurizer_and_policy_logits_padded_parity():
    from sts_bridge.search_torch import FILES, RECIPE, TORCH_DIR, load_recipe
    from sts_env import VecEnv
    from sts_train.eval import load_checkpoint

    root = Path(__file__).resolve().parents[3]
    torch_dir = Path(os.environ.get("STS_TORCH_DIR") or (root / TORCH_DIR))
    if not all((torch_dir / f).exists() for f in (RECIPE, *FILES.values())):
        pytest.skip("torch search checkpoints not downloaded under models/torch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    ck = torch.load(str(torch_dir / FILES["ckpt"]), map_location="cpu", weights_only=False)
    cfg = deepcopy(ck["env_config"])
    sts = dict(cfg.get("sts") or {})
    sts.update(episode="run", neow_ascension=[20], neow_fraction=1.0, final_act=True, character="ironclad")
    for k in ("scenarios", "sampler", "scenario_pick", "exam"):
        sts.pop(k, None)
    cfg["sts"] = sts
    agent, tables, _, _ = load_checkpoint(str(torch_dir / FILES["ckpt"]), device)
    agent.amp = False
    agent.eval()
    env = VecEnv(8, 2, 11, cfg)
    ring = env.alloc_ring(2)
    env.reset(0)
    names = list(dict.fromkeys([*tables, "mask"]))
    obs_cpu = {k: torch.from_numpy(ring[k][0].copy()) for k in names}
    obs_dev = {k: v.to(device) for k, v in obs_cpu.items()}
    feat_cpu = deepcopy(agent.featurizer).to("cpu").eval()
    with torch.no_grad():
        bags_ref = agent.featurizer(obs_dev)
        bags_cpu = feat_cpu(obs_cpu)
        for name in bags_ref.slices:
            assert torch.equal(bags_ref.idx[name].cpu(), bags_cpu.idx[name])
        for name, fr in bags_ref.frac.items():
            assert torch.equal(fr.cpu(), bags_cpu.frac[name])
        for attr in ("b", "pos", "kind", "creature", "src", "action", "lengths"):
            assert torch.equal(getattr(bags_ref, attr).cpu(), getattr(bags_cpu, attr))
        emb_ref = agent.encoder.embed(bags_ref)
        emb_cpu = agent.encoder.embed(bags_cpu)
        assert float((emb_ref - emb_cpu).abs().max()) <= 1e-5
        lg_ref, _ = agent(obs_dev)
        lg_fast = agent.policy_logits_padded(obs_cpu, feat=feat_cpu)
        assert float((lg_ref - lg_fast).abs().max()) <= 1e-5
