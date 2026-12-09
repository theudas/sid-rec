"""GPU 阶段机器的本地集成冒烟（红线 6：远程跑的逻辑必须本地验证过）。

用 tiny-gpt2（GPT2 BPE——验证的正是真实 Qwen 路径：特殊 token 注册 + 文本往返 + 约束生成）
在 CPU 上跑通：prepare → 决策 → mock 编码 → _train_sid(P2) → _run_sft_variant → master_table。
不含：真实下载 / vLLM 编码 / RecBole / GRPO（GRPO 单独见 test_grpo_smoke）。
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.integration

BACKBONE = "sshleifer/tiny-gpt2"


def _make_raw_microlens(path: Path, n_users=30, n_items=80, n_topics=5, seed=0, lang="zh"):
    rng = np.random.default_rng(seed)
    items = [f"i{k:03d}" for k in range(n_items)]
    topic = {i: int(rng.integers(0, n_topics)) for i in items}
    lines_i, lines_t = [], []
    for i in items:
        if lang == "zh":
            text = f"短视频主题{topic[i]}第{i}号内容 #话题标签"
        else:
            text = f"video about topic {topic[i]} number {i}"
        lines_t.append(f"{i},{text}")
    rows = ["user,item,timestamp"]
    for u in range(n_users):
        cur = int(rng.integers(0, n_topics))
        used: set = set()  # 每用户不重复（跨用户可重复）
        for t in range(12):
            cur = cur if rng.random() < 0.7 else int(rng.integers(0, n_topics))
            cand = [i for i in items if topic[i] == cur and i not in used]
            if not cand:
                cand = [i for i in items if i not in used]
            it = str(rng.choice(cand))
            used.add(it)
            rows.append(f"u{u:02d},{it},{1700000000000 + t * 1000 + u}")
    (path / "pairs.csv").write_text("\n".join(rows), encoding="utf-8")
    (path / "title.csv").write_text("\n".join(lines_t), encoding="utf-8")


@pytest.fixture
def ctx(tmp_path):
    """构造与远程 stages_gpu.main 相同形状的 ctx（全部指向 tmp）。"""
    cfg = {
        "data": {"max_history": 10, "min_user_len": 5, "min_item_inter": 1},
        "encoding": {"main_model": "mock", "ablation_encoder": "mock"},
        "sid": {"num_levels": 2, "codebook_size": 16, "hidden_dim": 64, "epochs": 10,
                "batch_size": 256, "lr": 1e-3, "commitment": 0.25, "max_dedup": 32,
                "protocol": "p2"},
        "model": {"main_backbone": BACKBONE, "small_backbone": BACKBONE, "max_len": 512},
        "train_sft": {"epochs": 1, "batch_size": 8, "grad_accum": 1, "lr": 3e-4,
                      "warmup_ratio": 0.03, "logging_steps": 5, "seed": 42},
        "eval": {"k_list": [5, 10], "main_beam": 5, "beam_sweep": [5], "ild_k": 5, "n_seeds": 1},
        "baselines": {"models": [], "recbole_venv": ".venv-recbole"},
        "ablations": {"a3_codebook_grid": []},
        "train_grpo": {"enabled": False},
        "anchor": {"enabled": False},
    }
    return {
        "root": str(tmp_path), "cfg": cfg,
        "raw_dir": str(tmp_path / "raw"), "processed_dir": str(tmp_path / "processed"),
        "main_dir": str(tmp_path / "processed/main"), "results_dir": str(tmp_path / "results"),
        "runs_dir": str(tmp_path / "runs"),
    }


def test_gpu_stage_machinery_on_cpu(ctx, tmp_path):
    from src.data.prep import prepare_dataset
    from src.data.stats import decide, evaluate_criteria, text_stats
    from src.encoding.backend import MockEncoder
    from src.pipeline.runner import StageRunner
    from src.pipeline.stages_gpu import _run_sft_variant, _train_sid, stage_master_table
    from src.model.sequence import Split
    from src.sid.io import load_sid_table

    # ① 数据准备（合成 microlens 格式）
    raw = tmp_path / "raw/microlens_test"
    raw.mkdir(parents=True)
    _make_raw_microlens(raw)
    stats = prepare_dataset(raw, tmp_path / "processed/microlens_test", kind="microlens")
    stats["text"] = text_stats(pd.read_parquet(tmp_path / "processed/microlens_test/items.parquet"))
    stats["checks"] = evaluate_criteria(stats, "zh")
    decision = decide({"microlens_test": {"stats": stats, "checks": stats["checks"], "desc": "t"}})
    assert decision["choice"] == "microlens_test"

    main = tmp_path / "processed/main"
    main.symlink_to(tmp_path / "processed/microlens_test")
    items = pd.read_parquet(main / "items.parquet")
    split = Split(train=pd.read_parquet(main / "inter_train.parquet"),
                  valid=pd.read_parquet(main / "inter_valid.parquet"),
                  test=pd.read_parquet(main / "inter_test.parquet"))

    # ② mock 编码 + ③ SID（P2）
    emb = MockEncoder(dim=32, n_clusters=5).encode(items["text"].tolist())
    Path(ctx["runs_dir"]).mkdir(parents=True, exist_ok=True)
    table, sid_m = _train_sid(ctx, emb, items, split, 2, 16, "p2", "sid_main")
    assert sid_m["diagnostics"]["collision_rate"] <= 1.0
    table2 = load_sid_table(tmp_path / "runs/sid_main")
    assert table2.full_codes == table.full_codes

    # ④ SFT 变体（tiny-gpt2，BPE + 特殊 token 真实路径）+ 评测
    runner = StageRunner(results_dir=ctx["results_dir"], data_version="test")
    m = _run_sft_variant(ctx, "sft_main", BACKBONE, table, split, items, emb,
                          epochs=1, eval_beam=5)
    assert m["legal_rate"] == 1.0
    assert 0.0 <= m["Recall@10"] <= 1.0
    assert "latency_p50_ms" in m and "loss_curve" in m
    (tmp_path / "results/sft_main.json").write_text(json.dumps(
        {"stage": "sft_main", "metrics": {k: v for k, v in m.items() if k != "loss_curve"}}))

    # ⑤ 主表聚合
    out = stage_master_table(ctx)
    mt = tmp_path / "results/master_table.md"
    assert mt.exists()
    assert "Ours-SFT-1.5B" in mt.read_text()  # 展示名与 tag 无关，主表行存在
    assert any(r["tag"] == "sft_main" for r in out["master_table"])
    # 消融结论句在缺消融时不报错（空列表 OK）
    assert isinstance(out["ablation_conclusions"], list)
