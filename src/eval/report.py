"""主表聚合：results/*.json → results/master_table.{json,csv,md}。

设计目标（用户需求：简历量化数字 + 面试证据链）：
- 一张主表贯穿始终（蓝图 §8）：模型 × Recall@{5,10,20,50} / NDCG@{5,10,20,50} / MRR@10 /
  ILD@10 / Coverage@10 / 合法率 / 延迟 P50/P99 / 吞吐
- 主对比行 3 seed 报 mean±std + bootstrap 95% CI
- 冷启动分桶表、消融 Δ 表（A1-A5 每组一个结论句）、GRPO 前后对比表
- 所有数字可追溯到 results/<stage>.json 的 manifest（git commit + 数据版本）
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CORE_COLS = ["Recall@5", "Recall@10", "Recall@20", "NDCG@5", "NDCG@10", "NDCG@20",
             "MRR@10", "ILD@10", "Coverage@10", "legal_rate",
             "latency_p50_ms", "latency_p99_ms", "throughput_qps"]


def _read_stage(results: Path, name: str) -> dict | None:
    p = results / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _collect_model_rows(results: Path) -> list[dict]:
    """从各 SFT 变体的 stage json 抽取一行主表数据。"""
    rows = []
    for tag, display in [
        ("sft_main", "Ours-SFT-1.5B"),
        ("sft_seed43", "Ours-SFT-1.5B(seed43)"),
        ("sft_seed44", "Ours-SFT-1.5B(seed44)"),
        ("a1_random_id", "A1-RandomID-0.5B"),
        ("a2_st_encoder", "A2-SentenceT5-0.5B"),
        ("a3_semantic_2_256", "A3-L2K256-0.5B"),
        ("a3_semantic_3_256", "A3-L3K256-0.5B"),
        ("a3_semantic_4_256", "A3-L4K256-0.5B"),
        ("a3_semantic_3_1024", "A3-L3K1024-0.5B"),
    ]:
        st = _read_stage(results, tag)
        if not st:
            continue
        m = st["metrics"]
        row = {"model": display, "tag": tag}
        for c in CORE_COLS:
            if c in m:
                row[c] = m[c]
        rows.append(row)
    # 基线（recbole_baselines 阶段的 metrics.baselines.<model>.metrics）
    for tag in ("baseline_sasrec", "baseline_bert4rec"):
        st = _read_stage(results, tag)
        if not st:
            continue
        b = st.get("metrics", {}).get("baselines", {})
        for model_name, info in b.items():
            if "metrics" not in info:
                continue
            row = {"model": model_name, "tag": tag}
            for k, v in info["metrics"].items():
                norm = k.replace("recall", "Recall").replace("ndcg", "NDCG").replace("mrr", "MRR")
                row[norm] = v
            rows.append(row)
    # GRPO 后
    st = _read_stage(results, "grpo")
    if st and "post_eval" in st.get("metrics", {}):
        m = st["metrics"]["post_eval"]
        row = {"model": "Ours-GRPO-1.5B", "tag": "grpo"}
        for c in CORE_COLS:
            if c in m:
                row[c] = m[c]
        rows.append(row)
    return rows


def _bootstrap_ci(values: list[float], n: int = 1000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = [arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def build_master_table(results_dir: str | Path) -> dict:
    results = Path(results_dir)
    rows = _collect_model_rows(results)
    main_rows = [r for r in rows if r["tag"].startswith("sft_")]  # 主对比行（含 seeds）

    # seed 聚合（主行 mean±std + CI）
    aggregated = []
    for c in CORE_COLS:
        vals = [r[c] for r in main_rows if c in r]
        if not vals:
            continue
        entry = {"metric": c, "mean": round(float(np.mean(vals)), 4), "n_seeds": len(vals)}
        if len(vals) >= 2:
            entry["std"] = round(float(np.std(vals, ddof=1)), 4)
        if len(vals) >= 1:
            lo, hi = _bootstrap_ci(vals, n=1000)
            entry["ci95"] = [round(lo, 4), round(hi, 4)]
        aggregated.append(entry)

    # 消融结论句（每组一个）
    conclusions = []
    def _get(tag: str, key: str):
        st = _read_stage(results, tag)
        return st["metrics"].get(key) if st else None

    main_r10 = _get("sft_main", "Recall@10")
    a1_r10 = _get("a1_random_id", "Recall@10")
    a2_r10 = _get("a2_st_encoder", "Recall@10")
    a3_3_256_r10 = _get("a3_semantic_3_256", "Recall@10")
    a5 = a3_3_256_r10
    if a1_r10 is not None and a3_3_256_r10 is not None:
        d = (a3_3_256_r10 - a1_r10) / max(a1_r10, 1e-9)
        conclusions.append(f"A1 语义 ID vs 随机 ID（同 0.5B/L3K256）：Recall@10 {a3_3_256_r10:.4f} vs {a1_r10:.4f}（{d:+.1%}），语义结构的价值")
    if a2_r10 is not None and a3_3_256_r10 is not None:
        d = (a3_3_256_r10 - a2_r10) / max(a2_r10, 1e-9)
        conclusions.append(f"A2 Qwen3-Embedding vs SentenceT5（同 0.5B/L3K256）：Recall@10 {a3_3_256_r10:.4f} vs {a2_r10:.4f}（{d:+.1%}），LLM 编码增益")
    if main_r10 is not None and a5 is not None:
        d = (main_r10 - a5) / max(a5, 1e-9)
        conclusions.append(f"A5 0.5B vs 1.5B：Recall@10 {main_r10:.4f} vs {a5:.4f}（{d:+.1%}），scaling 方向性")
    st = _read_stage(results, "grpo")
    if st and "post_eval" in st.get("metrics", {}):
        g = st["metrics"]["post_eval"].get("Recall@10")
        if main_r10 is not None and g is not None:
            d = (g - main_r10) / max(abs(main_r10), 1e-9)
            conclusions.append(f"GRPO 相对 SFT：Recall@10 {main_r10:.4f} → {g:.4f}（{d:+.1%}）")

    # A3：码本 (L,K) 内部比较（快速档网格 [3,256] vs [4,256]，完整档四点）
    st = _read_stage(results, "a3_codebook")
    grid = (st or {}).get("metrics", {}).get("grid", {})
    pts = sorted(
        ((tag, m["Recall@10"], m.get("sid", {}).get("diagnostics", {}).get("collision_rate"))
         for tag, m in grid.items()),
        key=lambda x: x[1], reverse=True,
    )
    if len(pts) >= 2:
        (t_best, r_best, c_best), (t_worst, r_worst, _) = pts[0], pts[-1]
        col_str = f"，冲突率 {c_best:.1%}" if c_best is not None else ""
        conclusions.append(
            f"A3 码本扫描：{t_best} 最优 Recall@10 {r_best:.4f} vs {t_worst} {r_worst:.4f}"
            f"（{r_best - r_worst:+.4f} 绝对）{col_str}——容量与冲突率的 trade-off"
        )

    # A4：beam 宽度 trade-off（召回 vs 延迟/多样性）
    a4 = _read_stage(results, "a4_beam")
    sweep = (a4 or {}).get("metrics", {}).get("sweep", {})
    if len(sweep) >= 2 and main_r10 is not None:
        small_b = min(sweep.keys(), key=lambda k: int(k.replace("beam", "")))
        big_b = max(sweep.keys(), key=lambda k: int(k.replace("beam", "")))
        s_r, b_r = sweep[small_b]["Recall@10"], sweep[big_b]["Recall@10"]
        s_p, b_p = sweep[small_b]["latency_p99_ms"], sweep[big_b]["latency_p99_ms"]
        conclusions.append(
            f"A4 beam：{small_b} → {big_b} Recall@10 {s_r:.4f} → {b_r:.4f}（{(b_r - s_r) / max(s_r, 1e-9):+.1%}），"
            f"P99 延迟 {s_p:.0f}ms → {b_p:.0f}ms（×{b_p / max(s_p, 1e-9):.1f}）——召回/延迟 trade-off"
        )

    # 冷启动分桶（主模型）
    st = _read_stage(results, "sft_main")
    buckets = st["metrics"].get("cold_buckets", {}) if st else {}

    master = {
        "master_table": rows,
        "main_aggregated_seeds": aggregated,
        "cold_start_buckets": buckets,
        "ablation_conclusions": conclusions,
    }
    (results / "master_table.json").write_text(json.dumps(master, ensure_ascii=False, indent=2))
    _write_csv(results, rows)
    _write_md(results, master)
    return master


def _write_csv(results: Path, rows: list[dict]) -> None:
    import csv

    cols = ["model", "tag"] + CORE_COLS
    with open(results / "master_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _write_md(results: Path, master: dict) -> None:
    lines = ["# sid-rec 主表（自动生成，简历量化数字来源）", ""]
    lines += ["## 主表", "", "| 模型 | " + " | ".join(CORE_COLS) + " |", "|" + "---|" * (len(CORE_COLS) + 1)]
    for r in master["master_table"]:
        cells = [r.get("model", r["tag"])] + [
            f"{r[c]:.4f}" if isinstance(r.get(c), float) else str(r.get(c, "-")) for c in CORE_COLS
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## 主行 seed 聚合（mean±std + bootstrap 95% CI）", "",
              "| 指标 | mean | std | CI95 | n |", "|---|---|---|---|---|"]
    for a in master["main_aggregated_seeds"]:
        lines.append(f"| {a['metric']} | {a['mean']} | {a.get('std', '-')} | {a.get('ci95', '-')} | {a['n_seeds']} |")
    if master["cold_start_buckets"]:
        lines += ["", "## 冷启动分桶（主模型 Recall@10）", "", "| 桶 | Recall@10 | n |", "|---|---|---|"]
        for b, v in master["cold_start_buckets"].items():
            lines.append(f"| {b} | {v.get('Recall@10', v.get('Recall@k', '-'))} | {v.get('n', '-')} |")
    if master["ablation_conclusions"]:
        lines += ["", "## 消融结论句", ""]
        lines += [f"- {c}" for c in master["ablation_conclusions"]]
    lines += ["", "> 所有数字可追溯：results/<stage>.json 内含 manifest（git commit + config + 数据版本）。"]
    (results / "master_table.md").write_text("\n".join(lines))
