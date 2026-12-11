"""数据清洗、过滤与切分（prep：load → clean_and_filter → leave-one-out → 产物落盘）。

契约（tests/test_data_prep.py 锁定，重建于 2026-12-11，见 PLAN.md D15）：
- MicroLens schema（2026-12-09 实测，fixture 固化）：
    pairs.csv：表头 user,item,timestamp（毫秒时间戳）
    title.csv：无表头，item_id,title（1M 中文 / 100K 英文）
- title.csv 逐行 csv 宽松解析：引号不闭合的行仍可产出文本（引号被剥离，如
  102,"travel vlog day 3 → text="travel vlog day 3"，测试锁定 102 必须在 items 中）；
  真正被丢弃的坏行 = 字段数 ≠ 2、item 为空、或文本为空；重复 item 保留首个非空
- clean_and_filter（语义由 test_clean_filter_and_split 锁定）：
    * 先丢弃「无文本 item」的交互行（items 表外的 item；它们无法获得 SID），
      再过滤用户（闭下界 ≥ min_user_len）与 item（≥ min_item_inter）——
      测试注释「user2 的 105(空文本)/106(无标题) 被过滤」即此路径：
      user2 因此跌破阈值被剔除，而 user1 的 102（坏行宽松解析出了文本）保住了 3 条
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from ..model.sequence import check_leakage, leave_one_out_split
from .sources import md5_of_file

# leave-one-out 的最小序列长度（sequence.py 默认值；SFT 样本至少 1 历史 + 1 目标）
_SPLIT_MIN_LEN = 3


def _parse_title_line(line: str) -> tuple[str, str] | None:
    """解析 title.csv 单行 → (item_id, text)；坏行/空文本返回 None。

    逐行 csv 宽松解析（测试锁定）：引号不闭合的行仍可产出文本（引号被剥离，
    如 102,"travel vlog day 3 → ("102", "travel vlog day 3")）；丢弃的坏行为
    字段数 ≠ 2、item 为空、文本为空。
    """
    line = line.rstrip("\r\n")
    if not line.strip():
        return None
    try:
        parts = next(csv.reader([line]))
    except (csv.Error, StopIteration):
        return None
    if len(parts) != 2 or not parts[0].strip():
        return None
    item, text = parts[0].strip(), parts[1].strip()
    if not text:
        return None  # 空文本剔除
    return item, text


def _load_interactions(pairs_path: Path) -> pd.DataFrame:
    """pairs.csv → 统一交互表（user/item 转 str 保证与 items 表可 join，ts 保持整型）。"""
    inter = pd.read_csv(pairs_path)
    inter = inter.rename(columns={"timestamp": "ts"})[["user", "item", "ts"]]
    inter["user"] = inter["user"].astype(str)
    inter["item"] = inter["item"].astype(str)
    inter["ts"] = inter["ts"].astype("int64")
    return inter


def load_microlens(data_dir: str | Path, title_header: bool | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MicroLens 原始目录 → (inter, items)。

    inter：列 [user, item, ts]（ts 毫秒整型）；
    items：列 [item, text]（全部非空文本，重复 item 保留首个非空）。
    title_header：title.csv 首行是否为表头（MicroLens 两档均为无表头，None）。
    """
    data_dir = Path(data_dir)
    inter = _load_interactions(data_dir / "pairs.csv")

    with open(data_dir / "title.csv", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    if title_header:
        lines = lines[1:]
    rows: list[dict] = []
    seen: set[str] = set()
    for line in lines:
        parsed = _parse_title_line(line)
        if parsed is None:
            continue
        item, text = parsed
        if item in seen:
            continue  # 重复 item 保留首个非空
        seen.add(item)
        rows.append({"item": item, "text": text})
    items = pd.DataFrame(rows, columns=["item", "text"])
    return inter, items


def load_kuairand(data_dir: str | Path, title_header: bool | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """KuaiRand-Pure（兜底候选，无测试锁定，首次真实运行需按官方 schema 核对）。

    交互：log_standard_*.csv（列 user_id/video_id/time_ms，官方 README）；
    文本：kuairand_video_captions.csv（表头 final_video_id/caption/show_cover_text），
    caption 为空时回退 show_cover_text。
    """
    data_dir = Path(data_dir)
    logs = sorted(data_dir.rglob("log_standard_*.csv"))
    if not logs:
        raise FileNotFoundError(f"{data_dir} 下未找到 log_standard_*.csv")
    frames = []
    for p in logs:
        df = pd.read_csv(p, usecols=lambda c: c in {"user_id", "video_id", "time_ms"})
        frames.append(df.rename(columns={"user_id": "user", "video_id": "item", "time_ms": "ts"}))
    inter = pd.concat(frames, ignore_index=True)[["user", "item", "ts"]]
    inter["user"] = inter["user"].astype(str)
    inter["item"] = inter["item"].astype(str)
    inter["ts"] = inter["ts"].astype("int64")

    cap_path = next(data_dir.rglob("kuairand_video_captions.csv"), None)
    if cap_path is None:
        raise FileNotFoundError("未找到 kuairand_video_captions.csv（zenodo 补充文件）")
    cap = pd.read_csv(cap_path)
    cap["item"] = cap["final_video_id"].astype(str)
    cap["text"] = cap["caption"].fillna("").astype(str).str.strip()
    fallback = cap.get("show_cover_text")
    if fallback is not None:
        need = cap["text"] == ""
        cap.loc[need, "text"] = fallback.fillna("")[need].astype(str).str.strip()
    cap = cap[cap["text"] != ""]
    items = (
        cap[["item", "text"]]
        .drop_duplicates(subset="item", keep="first")
        .reset_index(drop=True)
    )
    return inter, items


_LOADERS = {"microlens": load_microlens, "kuairand": load_kuairand}


def clean_and_filter(
    inter: pd.DataFrame,
    items: pd.DataFrame,
    min_user_len: int = 5,
    min_item_inter: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """交互过滤（语义见模块 docstring；排他用户阈值是测试锁定行为）。

    返回 (inter2, items2)：inter2 为过滤后交互（时间稳定排序）；
    items2 为「有文本且出现在 inter2 中」的 item 子集。
    """
    # ① 丢弃无文本 item 的交互行（拿不到 SID，也无法被生成/评测）——先于用户过滤
    valid_items = set(items["item"])
    inter2 = inter[inter["item"].isin(valid_items)]
    # ② 用户过滤（闭下界）与 item 过滤（闭下界）
    user_counts = inter2["user"].value_counts()
    keep_users = user_counts[user_counts >= min_user_len].index
    inter2 = inter2[inter2["user"].isin(keep_users)]
    item_counts = inter2["item"].value_counts()
    keep_items = item_counts[item_counts >= min_item_inter].index
    inter2 = (
        inter2[inter2["item"].isin(keep_items)]
        .sort_values(["user", "ts"], kind="mergesort")
        .reset_index(drop=True)
    )
    items2 = items[items["item"].isin(set(inter2["item"]))].reset_index(drop=True)
    return inter2, items2


def prepare_dataset(
    raw_dir: str | Path,
    out_dir: str | Path,
    kind: str = "microlens",
    title_header: bool | None = None,
    min_user_len: int = 5,
    min_item_inter: int = 1,
) -> dict:
    """原始目录 → processed 产物 + 统计（stages_cpu.stage_prep_and_stats 的核心）。

    产物：items.parquet / inter_{train,valid,test}.parquet /
    recbole_data/sidrec/sidrec.inter（全量交互，LS valid_and_test 与我们的
    leave-one-out 对齐，test 用户数由 run_recbole.py 对账）。
    """
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    if kind not in _LOADERS:
        raise ValueError(f"未知 kind：{kind}（可选 {list(_LOADERS)}）")
    inter, items = _LOADERS[kind](raw_dir, title_header=title_header)
    print(f"[prep] {kind} 加载完成：{len(inter)} 交互，{len(items)} 有文本 item")

    inter2, items2 = clean_and_filter(inter, items, min_user_len=min_user_len, min_item_inter=min_item_inter)
    print(f"[prep] 过滤完成：{len(inter2)} 交互（保留 {len(inter2) / max(len(inter), 1):.1%}），{len(items2)} item")
    split = leave_one_out_split(inter2, min_len=_SPLIT_MIN_LEN)
    print(f"[prep] 切分完成：train {len(split.train)} / valid {len(split.valid)} / test {len(split.test)}")
    check_leakage(split)  # 红线 4：评测集与训练数据不得重叠，违例即炸
    print("[prep] 泄漏检查通过")

    out_dir.mkdir(parents=True, exist_ok=True)
    items2.to_parquet(out_dir / "items.parquet")
    split.train.to_parquet(out_dir / "inter_train.parquet")
    split.valid.to_parquet(out_dir / "inter_valid.parquet")
    split.test.to_parquet(out_dir / "inter_test.parquet")
    print(f"[prep] parquet 产物落盘 → {out_dir}")

    recbole_dir = out_dir / "recbole_data" / "sidrec"
    recbole_dir.mkdir(parents=True, exist_ok=True)
    # 向量化写 .inter（2026-12-11：iterrows 逐行写千万行需 10 分钟级，to_csv 快两个数量级）
    with open(recbole_dir / "sidrec.inter", "w", encoding="utf-8") as f:
        f.write("user_id:token\titem_id:token\ttimestamp:float\n")
        inter2.assign(ts=inter2["ts"].astype(float))[["user", "item", "ts"]].to_csv(
            f, sep="\t", header=False, index=False, lineterminator="\n"
        )
    print("[prep] recbole .inter 写入完成")

    n_users = int(split.train["user"].nunique())
    return {
        "kind": kind,
        "n_users": n_users,
        "n_items_with_text": int(len(items2)),
        "n_inter_train": int(len(split.train)),
        "n_inter_valid": int(len(split.valid)),
        "n_inter_test": int(len(split.test)),
        "avg_inter_per_user": float(len(inter2) / n_users) if n_users else 0.0,
        "avg_text_len_chars": float(items2["text"].str.len().mean()) if len(items2) else 0.0,
        "raw_md5": {p.name: md5_of_file(p) for p in sorted(raw_dir.glob("*")) if p.is_file()},
    }
