"""语义 ID 诊断（面试素材：诊断一页纸的数据来源）。

指标体系参考 SIDInspector（arXiv:2606.10375）：
- 码本利用率：每级被使用的 codeword 占比（坍塌信号：<20% 触发预警，蓝图 §11）
- full-code 冲突率：量化后（消歧前）共享同一 codeword 元组的 item 比例
- 前缀扇出：每个 level-l 前缀下的平均/最大子节点数（层级结构是否被利用）
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .assign import SIDTable


def diagnose(sid_table: SIDTable) -> dict:
    codes = sid_table.codes
    n_items = len(codes)
    L = len(codes[0]) if codes else 0
    report: dict = {"n_items": n_items, "num_levels": L, "protocol": sid_table.metadata.get("protocol")}

    # 1) 码本利用率（从 full codes 的非 dedup 位统计）
    per_level_used: dict[int, set] = defaultdict(set)
    for c in codes:
        for l, v in enumerate(c):
            per_level_used[l].add(v)
    codebook_sizes = sid_table.metadata.get("codebook_sizes", [None] * L)
    report["codebook_size"] = codebook_sizes[0]
    report["utilization_per_level"] = {
        l: len(per_level_used[l]) for l in range(L)
    }
    if codebook_sizes[0] is not None:
        report["utilization_ratio_per_level"] = {
            l: len(per_level_used[l]) / codebook_sizes[l] for l in range(L)
        }

    # 2) full-code 冲突率（消歧前）
    tuple_count: dict[tuple[int, ...], int] = defaultdict(int)
    for c in codes:
        tuple_count[c] += 1
    colliding_items = sum(cnt for cnt in tuple_count.values() if cnt > 1)
    report["collision_rate"] = colliding_items / max(n_items, 1)
    report["n_colliding_items"] = colliding_items
    report["n_unique_tuples"] = len(tuple_count)

    # 3) 前缀扇出
    fanout: dict[int, list[int]] = defaultdict(list)
    for l in range(L - 1):
        children: dict[tuple[int, ...], set] = defaultdict(set)
        for c in codes:
            children[c[: l + 1]].add(c[l + 1])
        for ch in children.values():
            fanout[l].append(len(ch))
    fan_stats = {}
    for l, vals in fanout.items():
        arr = np.array(vals)
        fan_stats[l] = {
            "mean": float(arr.mean()),
            "max": int(arr.max()),
            "p50": float(np.percentile(arr, 50)),
        }
    report["prefix_fanout"] = fan_stats

    # 4) dedup 使用情况
    report["n_items_with_dedup"] = sum(1 for fc, c in zip(sid_table.full_codes, codes) if len(fc) > len(c))
    # dedup 序号 = full_code 多出来的那一位的值（不是长度差：长度差恒为 1）
    report["max_dedup_index_used"] = max(
        (max(fc[len(c):]) for fc, c in zip(sid_table.full_codes, codes) if len(fc) > len(c)),
        default=0,
    )
    report["overflow_reassigned"] = int(sid_table.metadata.get("overflow_reassigned", 0))
    return report


def format_report(report: dict) -> str:
    """诊断一页纸（存 reports/sid_diagnosis.md）。"""
    lines = [
        "# 语义 ID 诊断报告",
        "",
        f"- item 总数：{report['n_items']}，层级数 L：{report['num_levels']}，协议：{report['protocol']}",
        f"- 码本大小 K：{report.get('codebook_size', 'N/A')}",
        "",
        "## 码本利用率",
    ]
    for l, used in report["utilization_per_level"].items():
        ratio = report.get("utilization_ratio_per_level", {}).get(l)
        ratio_str = f"（{ratio:.1%}）" if ratio is not None else ""
        lines.append(f"- level {l}: 使用 {used} 个 codeword{ratio_str}")
    lines += [
        "",
        "## 冲突（消歧前）",
        f"- full-code 冲突率：{report['collision_rate']:.2%}（{report['n_colliding_items']}/{report['n_items']} 个 item）",
        f"- 唯一 tuple 数：{report['n_unique_tuples']}；需要 dedup 的 item：{report['n_items_with_dedup']}",
        f"- 最大 dedup 序号：{report.get('max_dedup_index_used', 0)}；兜底重分配 item：{report.get('overflow_reassigned', 0)}",
        "",
        "## 前缀扇出",
    ]
    for l, st in report.get("prefix_fanout", {}).items():
        lines.append(f"- 前缀深度 {l + 1} 后：mean={st['mean']:.1f} p50={st['p50']:.1f} max={st['max']}")
    return "\n".join(lines)
