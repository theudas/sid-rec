"""批量约束生成评测：trie 约束 beam search + 全量指标 + 延迟测量。

从 mini_e2e 的单用户循环泛化：批处理 padding、逐批计时（P50/P99 延迟）、
合法率、Recall/NDCG/MRR/ILD/Coverage、冷启动分桶，全部一次跑完。
远程 GPU 主力路径 + 本地 tiny 模型冒烟共用。
"""

from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from ..decoding.trie import build_trie, prefix_allowed_tokens_fn
from ..model.sequence import cold_start_bucket, render_prompt
from ..model.vocab import SID_START, full_code_to_tokens
from .allrank import evaluate_by_bucket, evaluate_retrieval, intra_list_diversity


def build_sid_lookup(sid_table) -> dict:
    """item_id → full_code。"""
    return dict(zip(sid_table.item_ids, sid_table.full_codes))


def generate_and_eval(
    model,
    tokenizer,
    split,
    sid_table,
    embeddings: dict[str, np.ndarray],
    num_levels: int,
    beam: int = 50,
    batch_size: int = 8,
    k_list: tuple[int, ...] = (5, 10, 20, 50),
    ild_k: int = 10,
    max_history: int = 20,
    max_new_tokens: int | None = None,
    device: str | None = None,
    return_preds: bool = False,
    max_test_users: int | None = None,
) -> dict:
    """主评测入口。split 为 src.model.sequence.Split（用 train+valid 做历史，test 做目标）。

    返回指标 dict（含延迟/吞吐/合法率/分桶）。model 需已 eval() 且在目标 device 上。
    max_test_users：预算档开关——确定性采样测试用户（红线 1 的 all-rank 指对全库排序，
    与评测用户数无关；采样只影响统计强度，配合 bootstrap CI 使用）。
    """
    device = device or next(model.parameters()).device
    model.eval()  # 防御：确保评测关闭 dropout 等
    max_new = max_new_tokens or (num_levels + 2)
    sid_lut = build_sid_lookup(sid_table)
    sid_seqs = {
        iid: tokenizer.convert_tokens_to_ids(full_code_to_tokens(fc, num_levels))
        for iid, fc in sid_lut.items()
    }
    trie = build_trie(list(sid_seqs.values()))
    code_to_item = {tuple(v): k for k, v in sid_seqs.items()}
    sid_start_id = tokenizer.convert_tokens_to_ids([SID_START])[0]
    eos_id = tokenizer.eos_token_id
    allowed_fn = prefix_allowed_tokens_fn(trie, sid_start_id, eos_id)

    hist_all = pd.concat([split.train, split.valid]).sort_values(["user", "ts"], kind="mergesort")
    gt: dict[str, str] = {}
    prompt_texts: list[str] = []
    users: list[str] = []
    bos_id = tokenizer.bos_token_id  # 与 SFTSidDataset 的 [BOS] + ... 对齐（真实 bos，非字面量）
    for r in split.test.itertuples():
        hist = hist_all[hist_all["user"] == r.user]["item"].tolist()[-max_history:]
        if not hist or any(h not in sid_lut for h in hist) or r.item not in sid_lut:
            continue
        users.append(r.user)
        gt[r.user] = r.item
        toks = render_prompt([sid_lut[i] for i in hist], num_levels) + [SID_START]
        prompt_texts.append(" ".join(toks))

    # 预算档：确定性采样测试用户（all-rank 红线不受影响，见 docstring）
    if max_test_users is not None and len(users) > max_test_users:
        keep = set(np.random.default_rng(123).choice(len(users), max_test_users, replace=False).tolist())
        users = [users[j] for j in sorted(keep)]
        prompt_texts = [prompt_texts[j] for j in sorted(keep)]
        gt = {u: gt[u] for u in users}

    # 分批生成（左 padding；特殊 token 已注册，文本路径与训练侧一致；真实 BOS 手动前置）
    tokenizer.padding_side = "left"
    preds: dict[str, list[str]] = {}
    n_generated = n_legal = 0
    batch_latencies: list[float] = []
    model_device = next(model.parameters()).device
    for i in range(0, len(prompt_texts), batch_size):
        batch = prompt_texts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False)
        input_ids = enc["input_ids"]
        if bos_id is not None:  # 左 padding 场景：bos 要插在 padding 之后、正文之前
            new_rows, new_masks = [], []
            for row, mask in zip(input_ids.tolist(), enc["attention_mask"].tolist()):
                n_pad = len(row) - sum(mask)
                new_rows.append(row[:n_pad] + [bos_id] + row[n_pad:])
                new_masks.append(mask[:n_pad] + [1] + mask[n_pad:])
            input_ids = torch.tensor(new_rows, dtype=torch.long)
            enc["attention_mask"] = torch.tensor(new_masks, dtype=torch.long)
        input_ids = input_ids.to(model_device)
        attention_mask = enc["attention_mask"].to(model_device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new,
                num_beams=beam,
                num_return_sequences=beam,
                prefix_allowed_tokens_fn=allowed_fn,
                early_stopping=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_id,
                return_dict_in_generate=True,
            )
        if model_device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        batch_latencies.extend([dt / len(batch)] * len(batch))
        seqs = out.sequences.view(len(batch), beam, -1) if out.sequences.dim() == 2 else out.sequences
        prompt_len = int(input_ids.shape[1])  # 实际喂给 generate 的长度（含手动插入的 bos）
        for bi in range(len(batch)):
            user = users[i + bi]
            ranked: list[str] = []
            for seq in seqs[bi]:
                gen = seq.tolist()[prompt_len:]
                if eos_id in gen:
                    gen = gen[: gen.index(eos_id)]
                n_generated += 1
                item = code_to_item.get(tuple(gen))
                if item is not None and item not in ranked:
                    ranked.append(item)
                    n_legal += 1
            preds[user] = ranked

    lat = np.array(batch_latencies) if batch_latencies else np.array([0.0])
    metrics = evaluate_retrieval(preds, gt, k_list=tuple(k_list))
    # MRR@10
    rr = []
    for u, target in gt.items():
        p = preds.get(u, [])
        rr.append(1.0 / (p.index(target) + 1) if target in p[:10] else 0.0)
    metrics[f"MRR@10"] = float(np.mean(rr)) if rr else 0.0
    # 覆盖率（列表覆盖了多少 catalog）
    covered = {it for pl in preds.values() for it in pl[:10]}
    metrics["Coverage@10"] = len(covered) / max(len(sid_table.item_ids), 1)
    metrics["legal_rate"] = n_legal / max(n_generated, 1)
    metrics["ILD@10"] = intra_list_diversity(preds, embeddings, k=ild_k)
    # 延迟与吞吐（面试成本视角：P50/P99）
    metrics["latency_p50_ms"] = float(np.percentile(lat, 50) * 1000)
    metrics["latency_p99_ms"] = float(np.percentile(lat, 99) * 1000)
    metrics["throughput_qps"] = float(len(batch_latencies) / max(sum(batch_latencies), 1e-9))
    metrics["n_users_evaluated"] = len(gt)
    # 冷启动分桶
    buckets = evaluate_by_bucket(preds, gt, split.test, split.train, k=10)
    metrics["cold_buckets"] = {
        b: {"Recall@10": v["Recall@k"], "n": v["n"]} for b, v in buckets.items() if v["n"] > 0
    }
    out = {"metrics": metrics}
    if return_preds:
        out["preds"] = preds
        out["gt"] = gt
    return out
