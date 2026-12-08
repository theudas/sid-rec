"""all-rank 全量排序评测（红线 1：禁随机采样负例）。

生成式模型的「排序」= beam search 产出列表（与 SASRec 全库打分在同一协议下对比，
依据 KDD 2020 arXiv:1912.02263：采样指标系统性偏置，不可比）。

指标：Recall@k / NDCG@k / ILD@k；冷启动分桶（0 / 1-9 / 10-99 / >=100）。
延迟测量（P50/P99）在 W3 生成侧实现，此处只管正确性。
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd


def recall_at_k(hits_rank: int | None, k: int) -> float:
    """leave-one-out 单目标：目标出现在前 k 即 1.0。hits_rank 为目标的排名（1-based，None=未命中）。"""
    return 1.0 if (hits_rank is not None and hits_rank <= k) else 0.0


def ndcg_at_k(hits_rank: int | None, k: int) -> float:
    if hits_rank is None or hits_rank > k:
        return 0.0
    return 1.0 / math.log2(hits_rank + 1)


def evaluate_retrieval(
    preds: dict[str, list[str]],
    ground_truth: dict[str, str],
    k_list: tuple[int, ...] = (5, 10, 20),
    illegal_rate_fn: callable = None,  # noqa: ARG001 预留：生成不合法 item 的比例（调用方先过滤并统计）
) -> dict:
    """preds: user -> 有序 item 列表（去重后）；ground_truth: user -> 真实下一个 item。

    返回 {f"Recall@{k}": v, f"NDCG@{k}": v, "n_users": N}。
    """
    metrics: dict = {"n_users": len(ground_truth)}
    for k in k_list:
        r_list, n_list = [], []
        for user, gt in ground_truth.items():
            pred = preds.get(user, [])
            rank = pred.index(gt) + 1 if gt in pred else None
            r_list.append(recall_at_k(rank, k))
            n_list.append(ndcg_at_k(rank, k))
        metrics[f"Recall@{k}"] = float(np.mean(r_list)) if r_list else 0.0
        metrics[f"NDCG@{k}"] = float(np.mean(n_list)) if n_list else 0.0
    return metrics


def intra_list_diversity(
    preds: dict[str, list[str]],
    item_embeddings: dict[str, np.ndarray],
    k: int = 10,
) -> float:
    """ILD@k：列表内 1 - 平均两两余弦相似度（越大越多样）。embedding 缺失的 item 忽略该对。"""
    sims = []
    for user, pred in preds.items():
        embs = [item_embeddings[i] for i in pred[:k] if i in item_embeddings]
        for a in range(len(embs)):
            for b in range(a + 1, len(embs)):
                va, vb = embs[a], embs[b]
                denom = (np.linalg.norm(va) * np.linalg.norm(vb)) or 1e-12
                sims.append(float(np.dot(va, vb) / denom))
    return float(1 - np.mean(sims)) if sims else float("nan")


def evaluate_by_bucket(
    preds: dict[str, list[str]],
    ground_truth: dict[str, str],
    test_df: pd.DataFrame,  # 列: user, item
    train_df: pd.DataFrame,  # 列: user, item（统计 item 训练期交互数）
    k: int = 10,
) -> dict:
    """冷启动分桶评测：每桶报告 Recall@k 与桶内样本量（蓝图 §4.3 核心证据）。"""
    from ..model.sequence import cold_start_bucket

    test = test_df.copy()
    test["bucket"] = cold_start_bucket(train_df, test)
    out: dict = {}
    for bucket, g in test.groupby("bucket"):
        users = g["user"].tolist()
        gt = {u: ground_truth[u] for u in users if u in ground_truth}
        m = evaluate_retrieval({u: preds.get(u, []) for u in users}, gt, k_list=(k,))
        out[bucket] = {"Recall@k": m[f"Recall@{k}"], "n": len(gt)}
    return out


def summarize_legal_rate(n_generated: int, n_legal: int) -> dict:
    """合法率红线：必须 1.0（蓝图 W3 验收）。调用方在 SID→item 映射处统计。"""
    return {"legal_rate": n_legal / max(n_generated, 1), "n_generated": n_generated, "n_legal": n_legal}
