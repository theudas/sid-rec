"""数据集统计与自动决策（蓝图 §4.1 / PLAN.md D03/D12：判定标准代码化）。

四条硬标准（S1-S4，阈值语言无关；lang 仅记录供决策参考）：
  S1 用户数 ≥ 1 万；S2 item 池 1 万–50 万；S3 滤波后人均交互 ≥ 5；S4 文本平均长度 ≥ 10 字符
决策规则：按配置优先级取首个全过的候选；无全过者取违规最少（需人工复核，rule 字段标注）。
"""

from __future__ import annotations

_S1_USERS_MIN = 10_000
_S2_ITEMS_MIN, _S2_ITEMS_MAX = 10_000, 500_000
_S3_INTER_PER_USER_MIN = 5.0
_S4_TEXT_LEN_MIN = 10.0

# 判定键顺序（_n_fail 统计与 decide 的失败计数都基于它）
_CRITERIA = ["S1_users_ge_10k", "S2_items_10k_500k", "S3_inter_per_user_ge_5", "S4_text_len_ge_10"]


def _is_cjk(ch: str) -> bool:
    return "一" <= ch <= "鿿" or "㐀" <= ch <= "䶿" or "豈" <= ch <= "﫿"


def text_stats(items, sample: int = 1000) -> dict:
    """items 表（含 text 列）的文本统计；大表抽样前 1000 条（确定性）。

    cjk_ratio_of_sample：抽样文本中 CJK 字符占非空白字符的比例（语言判定依据）；
    avg_len_words：平均空白分词词数（英文按词、中文整行 1 词，仅作密度信号）。
    """
    texts = [str(t) for t in items["text"].tolist() if str(t).strip()]
    if not texts:
        return {"n_texts": 0, "cjk_ratio_of_sample": 0.0, "avg_len_words": 0.0, "avg_len_chars": 0.0}
    texts = texts[:sample]
    n_chars = sum(len(t) for t in texts)
    n_cjk = sum(1 for t in texts for ch in t if _is_cjk(ch))
    return {
        "n_texts": len(texts),
        "cjk_ratio_of_sample": float(n_cjk / n_chars) if n_chars else 0.0,
        "avg_len_words": float(sum(len(t.split()) for t in texts) / len(texts)),
        "avg_len_chars": float(n_chars / len(texts)),
    }


def evaluate_criteria(stats: dict, lang: str = "zh") -> dict:
    """S1-S4 判定（蓝图 §4.1）。输入 prepare_dataset 的 stats（多余键忽略），
    返回每条标准的 {pass, value, threshold} + _n_fail + lang。"""
    checks: dict = {
        "S1_users_ge_10k": {
            "pass": bool(stats.get("n_users", 0) >= _S1_USERS_MIN),
            "value": stats.get("n_users"), "threshold": f">= {_S1_USERS_MIN}",
        },
        "S2_items_10k_500k": {
            "pass": bool(_S2_ITEMS_MIN <= stats.get("n_items_with_text", 0) <= _S2_ITEMS_MAX),
            "value": stats.get("n_items_with_text"),
            "threshold": f"[{_S2_ITEMS_MIN}, {_S2_ITEMS_MAX}]",
        },
        "S3_inter_per_user_ge_5": {
            "pass": bool(stats.get("avg_inter_per_user", 0.0) >= _S3_INTER_PER_USER_MIN),
            "value": stats.get("avg_inter_per_user"), "threshold": f">= {_S3_INTER_PER_USER_MIN}",
        },
        "S4_text_len_ge_10": {
            "pass": bool(stats.get("avg_text_len_chars", 0.0) >= _S4_TEXT_LEN_MIN),
            "value": stats.get("avg_text_len_chars"), "threshold": f">= {_S4_TEXT_LEN_MIN}",
        },
        "lang": lang,
    }
    checks["_n_fail"] = sum(1 for k in _CRITERIA if not checks[k]["pass"])
    return checks


def decide(prepared: dict) -> dict:
    """主数据集自动决策（蓝图 §4.1：首个全过 → 否则违规最少）。

    prepared：{候选名: 含 "checks" 的 dict}，键序即配置优先级
    （stage_decide_dataset 传 stats dict；集成测试传 {"stats":..., "checks":...}，
    两种形状都以顶层 "checks" 为准）。
    """
    if not prepared:
        raise ValueError("无可选候选（全部下载或预处理失败）——检查 download_all/prep_and_stats 结果")
    order = list(prepared.keys())

    def _nfail(v: dict) -> int:
        checks = v.get("checks") or {}
        n = checks.get("_n_fail")
        return int(n) if n is not None else len(_CRITERIA)  # 无判定结果按全违规处理

    per_candidate = {n: _nfail(prepared[n]) for n in order}
    for name in order:  # 优先级序：首个全过者胜出
        if per_candidate[name] == 0:
            return {"choice": name, "rule": "first_all_pass", "per_candidate": per_candidate}
    best = min(order, key=lambda n: (per_candidate[n], order.index(n)))  # 违规最少，平局取高优先级
    return {
        "choice": best,
        "rule": "min_fail_needs_review",  # 蓝图：无全过者需人工复核并记录决策日志
        "per_candidate": per_candidate,
    }
