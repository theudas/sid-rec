"""用户行为序列构造：按时间 leave-one-out 切分 + 指令模板渲染 + SFT 样本（prompt-mask）。

红线（蓝图 §12）：严禁随机切分（时间泄漏）。本模块是切分的唯一入口，切分结果落
data/processed/ 供生成式模型与 RecBole 基线共用（W4 同切分要求）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..sid.assign import SIDTable
from .vocab import SID_START, full_code_to_tokens


@dataclass
class Split:
    train: pd.DataFrame  # (user, item, ts)
    valid: pd.DataFrame
    test: pd.DataFrame

    def stats(self) -> dict:
        return {
            "n_users": int(self.train["user"].nunique()),
            "n_items_catalog": int(self.train["item"].nunique()),
            "n_inter_train": len(self.train),
            "n_inter_valid": len(self.valid),
            "n_inter_test": len(self.test),
        }


def leave_one_out_split(interactions: pd.DataFrame, min_len: int = 3) -> Split:
    """按时间 leave-one-out：每用户最后 1 条→test，倒数第 2 条→valid，其余→train。

    min_len：序列短于 min_len 的用户丢弃（无法同时训练+验证+测试）。
    """
    df = interactions.sort_values(["user", "ts"], kind="mergesort")
    groups = df.groupby("user")
    train_rows, valid_rows, test_rows = [], [], []
    for user, g in groups:
        n = len(g)
        if n < min_len:
            continue
        rows = g.to_dict("records")
        train_rows.extend(rows[:-2])
        valid_rows.append(rows[-2])
        test_rows.append(rows[-1])

    def _df(records: list[dict]) -> pd.DataFrame:
        return pd.DataFrame(records, columns=["user", "item", "ts"])

    return Split(train=_df(train_rows), valid=_df(valid_rows), test=_df(test_rows))


def check_leakage(split: Split) -> None:
    """红线 4：评测集与训练数据不得重叠（同 (user, item) 对不得同时出现在 train 和 test/valid）。"""
    train_pairs = set(zip(split.train["user"], split.train["item"]))
    for name, df in (("valid", split.valid), ("test", split.test)):
        overlap = set(zip(df["user"], df["item"])) & train_pairs
        if overlap:
            raise AssertionError(f"{name} 与 train 存在 (user,item) 泄漏 {len(overlap)} 条，例如 {list(overlap)[:3]}")


def render_prompt(history_full_codes: list[tuple[int, ...]], num_levels: int) -> list[str]:
    """指令模板（token 字符串序列）。W3 换 Qwen 后保持同构，模板词表见 vocab.DEFAULT_TEMPLATE_WORDS。

    模板（英文、紧凑，对 base 骨干友好）：
      a recommendation system predicts the next video for the user given watch history as
      sequence of semantic ids . history: <sid...> <sid...> ... next:
    """
    words = ["a", "recommendation", "system", "predicts", "the", "next", "video", "for", "the",
             "user", "given", "watch", "history", "as", "sequence", "of", "semantic", "ids"]
    toks = words + ["history:"]
    for fc in history_full_codes:
        toks.extend(full_code_to_tokens(fc, num_levels))
    toks.append("next:")
    return toks


def build_sft_examples(
    split: Split,
    sid_table: SIDTable,
    num_levels: int,
    max_history: int = 20,
    min_history: int = 1,
) -> list[dict]:
    """构造 SFT 样本：输入 = 模板 + 历史 SID，目标 = 下一个 item 的 SID（prompt-mask）。

    只用 train + valid 交互构造训练序列（test 的目标绝不进训练序列）。
    """
    item_to_full = dict(zip(sid_table.item_ids, sid_table.full_codes))
    train_df = pd.concat([split.train, split.valid]).sort_values(["user", "ts"], kind="mergesort")
    examples = []
    for user, g in train_df.groupby("user"):
        items = g["item"].tolist()
        for i in range(1, len(items)):
            if i < min_history:
                continue
            hist = items[max(0, i - max_history) : i]
            target = items[i]
            if target not in item_to_full or any(h not in item_to_full for h in hist):
                continue
            prompt_toks = render_prompt([item_to_full[h] for h in hist], num_levels)
            target_toks = full_code_to_tokens(item_to_full[target], num_levels)
            examples.append({
                "user": user,
                "prompt": prompt_toks + [SID_START],
                "target": target_toks,
            })
    return examples


def cold_start_bucket(train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    """冷启动分桶（蓝图 §4.3）：按 item 在训练集的交互数 0 / 1-9 / 10-99 / ≥100。"""
    counts = train["item"].value_counts()
    def bucket(item: str) -> str:
        c = counts.get(item, 0)
        if c == 0:
            return "0"
        if c < 10:
            return "1-9"
        if c < 100:
            return "10-99"
        return ">=100"
    return test["item"].map(bucket)


def popularity_buckets_report(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    buckets = cold_start_bucket(train, test)
    out: dict = {}
    for b in ["0", "1-9", "10-99", ">=100"]:
        mask = buckets == b
        out[b] = {"n_test_items": int(mask.sum())}
    out["_bucket_of"] = dict(zip(test["item"], buckets))
    return out
