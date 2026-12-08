"""mini 端到端冒烟流水线（W0 验收物，CPU <10 分钟）。

全链路：合成数据 → mock 编码 → leave-one-out 切分 → RQ-VAE（P2 协议）→ 语义 ID + dedup
→ trie → tiny GPT2 SFT → 约束 beam 解码 → all-rank 评测 + 冷启动分桶。

验证的是「机制正确性」而非效果：
- 断言 1：生成合法率 100%（红线）
- 断言 2：泄漏检查通过（红线 4）
- 断言 3：指标可计算、preds 全在 catalog 内
- 断言 4：SID token ↔ full_code round-trip 一致

运行：uv run python -m scripts.local.mini_e2e
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.decoding.trie import build_trie, prefix_allowed_tokens_fn
from src.encoding.backend import MockEncoder
from src.eval.allrank import evaluate_by_bucket, evaluate_retrieval, intra_list_diversity, summarize_legal_rate
from src.model.sequence import build_sft_examples, check_leakage, leave_one_out_split, render_prompt
from src.model.vocab import (
    SID_START,
    build_smoke_tokenizer,
    full_code_to_tokens,
    tokens_to_full_code,
)
from src.sid.assign import assign_p2
from src.sid.diagnostics import diagnose, format_report
from src.sid.rqvae import RQVAE
from src.train.sft import train_sft

CONFIG = {
    "n_topics": 6,
    "n_items": 120,
    "n_users": 40,
    "seq_len": 14,
    "seed": 42,
    # RQ-VAE
    "emb_dim": 32,
    "hidden_dim": 64,
    "num_levels": 2,
    "codebook_size": 16,
    "rq_epochs": 30,
    # SFT（tiny GPT2，随机初始化，无网络下载）
    "gpt_n_embd": 128,
    "gpt_n_layer": 4,
    "gpt_n_head": 4,
    "sft_epochs": 4,
    "sft_batch": 16,
    "sft_lr": 3e-4,
    # 评测（beam=10 → k 上限 10；真实管线 beam=50 覆盖 @20）
    "beam": 10,
    "k_list": (5, 10),
}


def make_synthetic(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """合成数据：主题马尔可夫（用户偏好相邻主题），文本带主题词供 mock 编码聚类。"""
    rng = np.random.default_rng(cfg["seed"])
    n_topics, n_items = cfg["n_topics"], cfg["n_items"]
    items = [f"item_{i:03d}" for i in range(n_items)]
    item_topic = {i: rng.integers(0, n_topics) for i in items}
    texts = {i: f"video about topic {item_topic[i]} number {i}" for i in items}
    rows = []
    for u in range(cfg["n_users"]):
        cur = rng.integers(0, n_topics)
        used: set[str] = set()  # 同一用户不重复交互同一 item（否则 leave-one-out 泄漏检查误报）
        for t in range(cfg["seq_len"]):
            # 70% 留在当前主题（可学习的转移结构），30% 跳到随机主题
            cur = cur if rng.random() < 0.7 else rng.integers(0, n_topics)
            topic_items = [i for i in items if item_topic[i] == cur and i not in used]
            if not topic_items:  # 防御：该主题物品耗尽
                topic_items = [i for i in items if i not in used]
            item = str(rng.choice(topic_items))
            used.add(item)
            rows.append({"user": f"u{u:03d}", "item": item, "ts": t})
    items_df = pd.DataFrame({"item": items, "text": [texts[i] for i in items], "topic": [item_topic[i] for i in items]})
    inter_df = pd.DataFrame(rows)
    return items_df, inter_df


def main() -> dict:
    t0 = time.time()
    cfg = CONFIG
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    # ① 合成数据 + 编码
    items_df, inter_df = make_synthetic(cfg)
    print(f"[1/8] 合成数据：{len(items_df)} items / {inter_df['user'].nunique()} users / {len(inter_df)} 交互")
    encoder = MockEncoder(dim=cfg["emb_dim"], n_clusters=cfg["n_topics"])
    embeddings = encoder.encode(items_df["text"].tolist())
    print(f"[2/8] mock 编码：{embeddings.shape}")

    # ② leave-one-out 切分 + 泄漏检查（红线 4）
    split = leave_one_out_split(inter_df, min_len=3)
    check_leakage(split)
    print(f"[3/8] 切分：{split.stats()}，泄漏检查通过")

    # ③ P2 协议：RQ-VAE 只训训练期 item，冷启动物品冻结分配（PLAN.md D02）
    train_items_mask = items_df["item"].isin(split.train["item"].unique())
    train_items = items_df.loc[train_items_mask, "item"].tolist()
    cold_items = items_df.loc[~train_items_mask, "item"].tolist()
    x_train = torch.tensor(embeddings[np.where(train_items_mask)[0]], dtype=torch.float32)
    x_cold = torch.tensor(embeddings[np.where(~train_items_mask)[0]], dtype=torch.float32)
    rq = RQVAE(cfg["emb_dim"], cfg["hidden_dim"], cfg["num_levels"], cfg["codebook_size"], seed=cfg["seed"])
    rq.fit(x_train, epochs=cfg["rq_epochs"], batch_size=64, lr=1e-3, log_every=10)
    sid_table = assign_p2(train_items, x_train, cold_items, x_cold, rq)
    sid_table.metadata["codebook_sizes"] = [cfg["codebook_size"]] * cfg["num_levels"]
    diag = diagnose(sid_table)
    print(f"[4/8] 语义ID：{len(sid_table.item_ids)} items（train {len(train_items)} / cold {len(cold_items)}），"
          f"冲突率 {diag['collision_rate']:.1%}，唯一 tuple {diag['n_unique_tuples']}")

    # ④ round-trip 校验（断言 4）
    for fc in sid_table.full_codes:
        toks = full_code_to_tokens(fc, cfg["num_levels"])
        assert tokens_to_full_code(toks, cfg["num_levels"]) == fc, f"round-trip 失败: {fc}"

    # ⑤ tokenizer + trie（覆盖全部 item——P1 修正点）
    tokenizer = build_smoke_tokenizer(cfg["num_levels"], cfg["codebook_size"])
    full_code_lut = dict(zip(sid_table.item_ids, sid_table.full_codes))
    sid_seqs = {
        iid: tokenizer.convert_tokens_to_ids(full_code_to_tokens(fc, cfg["num_levels"]))
        for iid, fc in full_code_lut.items()
    }
    trie = build_trie(list(sid_seqs.values()))
    print(f"[5/8] trie：{trie.n_sequences} 条 SID（= catalog 全量 {len(sid_table.item_ids)}）")

    # ⑥ tiny GPT2 SFT（随机初始化，无下载）
    from transformers import GPT2Config, GPT2LMHeadModel

    vocab = tokenizer.get_vocab()
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(vocab),
            n_embd=cfg["gpt_n_embd"],
            n_layer=cfg["gpt_n_layer"],
            n_head=cfg["gpt_n_head"],
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    )
    examples = build_sft_examples(split, sid_table, cfg["num_levels"], max_history=10)
    print(f"[6/8] SFT 样本 {len(examples)} 条，训练 tiny GPT2 ...")
    train_sft(
        model,
        tokenizer,
        examples,
        {
            "output_dir": "runs/mini_e2e/sft",
            "epochs": cfg["sft_epochs"],
            "batch_size": cfg["sft_batch"],
            "lr": cfg["sft_lr"],
            "logging_steps": 20,
            "save_total_limit": 1,
            "seed": cfg["seed"],
        },
    )

    # ⑦ 约束 beam 生成（红线 1：合法率必须 100%）
    model.eval()
    sid_start_id = tokenizer.convert_tokens_to_ids([SID_START])[0]
    eos_id = tokenizer.eos_token_id
    fn = prefix_allowed_tokens_fn(trie, sid_start_id, eos_id)
    code_to_item = {tuple(v): k for k, v in sid_seqs.items()}  # id 序列 → item
    item_emb_lut = dict(zip(items_df["item"], embeddings))
    # 测试时刻的历史 = train + valid（除 test 目标外的全部交互），与训练构造保持一致
    hist_all = pd.concat([split.train, split.valid]).sort_values(["user", "ts"], kind="mergesort")
    preds: dict[str, list[str]] = {}
    n_generated = n_legal = 0
    model_device = next(model.parameters()).device
    for row in split.test.itertuples():
        user = row.user
        hist_items = hist_all[hist_all["user"] == user]["item"].tolist()[-10:]
        if not hist_items or any(h not in full_code_lut for h in hist_items):
            continue
        prompt = ["<bos>"] + render_prompt([full_code_lut[i] for i in hist_items], cfg["num_levels"]) + [SID_START]
        input_ids = torch.tensor([tokenizer.convert_tokens_to_ids(prompt)], device=model_device)
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids,
                max_new_tokens=cfg["num_levels"] + 2,
                num_beams=cfg["beam"],
                prefix_allowed_tokens_fn=fn,
                num_return_sequences=cfg["beam"],
                early_stopping=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_id,
                return_dict_in_generate=True,  # out.sequences 需要显式开启
            )
        ranked: list[str] = []
        for seq in out.sequences:  # beam search 输出按得分降序
            gen = seq.tolist()[input_ids.shape[1]:]
            if eos_id in gen:
                gen = gen[: gen.index(eos_id)]
            n_generated += 1
            item = code_to_item.get(tuple(gen))
            if item is not None and item not in ranked:
                ranked.append(item)
                n_legal += 1
        preds[user] = ranked
    legal = summarize_legal_rate(n_generated, n_legal)
    print(f"[7/8] 约束生成：{n_generated} 条 beam 序列，合法率 {legal['legal_rate']:.1%}")
    assert legal["legal_rate"] == 1.0, f"合法率 {legal['legal_rate']} != 1.0（红线 1 违反）"

    # ⑧ all-rank 评测 + 冷启动分桶（红线 1：全量对比，无负采样）
    gt = dict(zip(split.test["user"], split.test["item"]))
    cat = set(items_df["item"])
    assert all(p in cat for pl in preds.values() for p in pl), "预测 item 不在 catalog 内"
    metrics = evaluate_retrieval(preds, gt, k_list=cfg["k_list"])
    ild = intra_list_diversity(preds, dict(zip(items_df["item"], embeddings)), k=10)
    buckets = evaluate_by_bucket(preds, gt, split.test, split.train, k=10)
    elapsed = time.time() - t0
    print(f"[8/8] 评测完成（{elapsed:.1f}s）")

    summary = {
        "config": {k: str(v) for k, v in cfg.items()},
        "split": split.stats(),
        "sid": {"collision_rate": diag["collision_rate"], "n_unique_tuples": diag["n_unique_tuples"],
                "utilization": diag["utilization_per_level"]},
        "legal_rate": legal["legal_rate"],
        "metrics": metrics,
        "ILD@10": ild,
        "cold_buckets": buckets,
        "elapsed_sec": elapsed,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    out_path = Path("reports/mini_e2e.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    diag_path = Path("reports/sid_diagnosis_mini.md")
    diag_path.write_text(format_report(diag))
    print(f"产物：{out_path} / {diag_path}")
    return summary


if __name__ == "__main__":
    main()
