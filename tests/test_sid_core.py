"""SID 核心单元测试：RQ-VAE / 分配 dedup / 诊断。"""

import numpy as np
import torch

from src.sid.assign import DedupAssigner, assign_p1, assign_p2
from src.sid.diagnostics import diagnose
from src.sid.rqvae import RQVAE


def _clustered_embeddings(n=200, dim=16, n_clusters=4, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 3, (n_clusters, dim))
    assign = rng.integers(0, n_clusters, n)
    return torch.tensor(centers[assign] + rng.normal(0, 0.2, (n, dim)), dtype=torch.float32)


def test_rqvae_learns_clusters():
    """聚类结构明显的数据上：训练收敛（loss 下降）+ 一级码本利用率不为零。"""
    x = _clustered_embeddings()
    model = RQVAE(16, hidden_dim=32, num_levels=2, codebook_size=8, seed=0)
    hist = model.fit(x, epochs=15, batch_size=64, lr=1e-3, log_every=0)
    assert hist[-1]["recon"] < hist[0]["recon"], "重构 loss 应下降"
    codes = model.encode_codes(x)
    assert codes.shape == (200, 2)
    level0_used = len(set(codes[:, 0].tolist()))
    assert level0_used >= 4, f"一级码本利用率过低: {level0_used}/8（码本坍塌信号）"


def test_dedup_assigner_increments():
    a = DedupAssigner()
    t = (1, 2)
    assert a.register(t) == (1, 2)
    assert a.register(t) == (1, 2, 1)
    assert a.register(t) == (1, 2, 2)
    assert a.register((1, 3)) == (1, 3)
    assert a.collisions == 2  # collisions = 需要消歧的注册次数（第 2、3 次注册各计 1）


def test_dedup_assigner_raises_over_capacity():
    a = DedupAssigner(max_dedup_tokens=3)
    for _ in range(3):
        a.register((0, 0))
    import pytest

    with pytest.raises(ValueError):
        a.register((0, 0))


def test_assign_p2_unique_and_mask():
    """P2 协议：full_code 全局唯一；train/cold 掩码正确。"""
    x = _clustered_embeddings(n=100, seed=1)
    model = RQVAE(16, hidden_dim=32, num_levels=2, codebook_size=8, seed=1)
    model.fit(x[:60], epochs=5, batch_size=32, log_every=0)
    table = assign_p2(
        [f"i{k}" for k in range(60)], x[:60],
        [f"c{k}" for k in range(40)], x[60:],
        model,
    )
    assert len(set(table.full_codes)) == 100, "full_code 必须全局唯一"
    assert table.train_item_mask.sum() == 60 and (~table.train_item_mask).sum() == 40
    assert table.metadata["protocol"] == "p2_inductive"


def test_assign_p1_roundtrip_item_lookup():
    x = _clustered_embeddings(n=80, seed=2)
    model = RQVAE(16, hidden_dim=32, num_levels=2, codebook_size=8, seed=2)
    model.fit(x, epochs=5, batch_size=32, log_every=0)
    ids = [f"a{k}" for k in range(80)]
    table = assign_p1(ids, x, model)
    assert len(set(table.full_codes)) == 80
    fc = table.full_code_of("a7")
    assert table.item_of_full_code(fc) == "a7"
    assert table.item_of_full_code((999, 999)) is None


def test_diagnose_reports_fields():
    x = _clustered_embeddings(n=80, seed=3)
    model = RQVAE(16, hidden_dim=32, num_levels=2, codebook_size=8, seed=3)
    model.fit(x, epochs=5, batch_size=32, log_every=0)
    table = assign_p1([f"d{k}" for k in range(80)], x, model)
    table.metadata["codebook_sizes"] = [8, 8]
    rep = diagnose(table)
    for key in ("n_items", "collision_rate", "n_unique_tuples", "utilization_per_level", "prefix_fanout"):
        assert key in rep
    assert 0.0 <= rep["collision_rate"] <= 1.0
