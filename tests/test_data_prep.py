"""数据模块单元测试：以合成 fixture 固化 MicroLens 真实 schema（2026-12-09 实测）。

真实 schema（验证后已删本地样本，此处用 fixture 复刻）：
  pairs.csv：表头 user,item,timestamp（毫秒时间戳）
  title.csv：无表头，item_id,title（1M=中文 / 100k=英文；含空文本/坏行/重复 item 边界）
"""

import pandas as pd
import pytest

from src.data.prep import clean_and_filter, load_microlens, prepare_dataset
from src.data.stats import evaluate_criteria, text_stats
from src.model.sequence import check_leakage, leave_one_out_split

PAIRS = """user,item,timestamp
1,101,1700000000000
1,102,1700000001000
1,103,1700000002000
2,101,1700000003000
2,104,1700000004000
2,105,1700000005000
2,106,1700000006000
3,101,1700000007000
3,103,1700000008000
3,107,1700000009000
3,108,1700000010000
3,109,1700000011000
"""

# 覆盖边界：中文文本、空文本、坏行（引号不闭合）、重复 item（保留首个非空）
TITLE = """101,美食探店的一天
102,"travel vlog day 3
103,宠物猫的日常
104,健身打卡
105,
107,音乐现场
108,学习分享
109,游戏实况
101,重复出现的标题
"""


@pytest.fixture
def sample_dir(tmp_path):
    (tmp_path / "pairs.csv").write_text(PAIRS, encoding="utf-8")
    (tmp_path / "title.csv").write_text(TITLE, encoding="utf-8")
    return tmp_path


def test_load_microlens_schema(sample_dir):
    inter, items = load_microlens(sample_dir, None)
    assert list(inter.columns) == ["user", "item", "ts"]
    assert inter["ts"].dtype.kind == "i"
    # 坏行被跳过；空文本被剔除；重复 item 保留首个非空
    assert set(items["item"]) == {"101", "102", "103", "104", "107", "108", "109"}
    assert items.loc[items["item"] == "101", "text"].iloc[0] == "美食探店的一天"


def test_clean_filter_and_split(sample_dir):
    inter, items = load_microlens(sample_dir, None)
    inter2, items2 = clean_and_filter(inter, items, min_user_len=3, min_item_inter=1)
    split = leave_one_out_split(inter2, min_len=3)
    check_leakage(split)
    assert split.stats()["n_users"] == 2  # user2 的 105(空文本)/106(无标题) 被过滤
    # 时间 leave-one-out：test 是每用户时间上最后一条
    for _, r in split.test.iterrows():
        hist = split.train[split.train["user"] == r["user"]]
        assert hist["ts"].max() < r["ts"]


def test_prepare_dataset_end_to_end(sample_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("processed")
    stats = prepare_dataset(sample_dir, out, kind="microlens", min_user_len=3, min_item_inter=1)
    assert (out / "items.parquet").exists()
    assert (out / "inter_train.parquet").exists()
    assert (out / "recbole_data/sidrec/sidrec.inter").exists()  # RecBole 约定：{data_path}/{dataset}/{dataset}.inter
    inter_head = (out / "recbole_data/sidrec/sidrec.inter").read_text().splitlines()
    assert inter_head[0] == "user_id:token\titem_id:token\ttimestamp:float"
    assert stats["n_users"] == 2 and stats["n_items_with_text"] >= 5
    assert "raw_md5" in stats and "pairs.csv" in stats["raw_md5"]


def test_text_stats_cjk_detection(sample_dir):
    _, items = load_microlens(sample_dir, None)
    ts = text_stats(items)
    assert 0 < ts["cjk_ratio_of_sample"] <= 1
    assert ts["avg_len_words"] > 0


def test_evaluate_criteria_bounds():
    ok = {"n_users": 12_000, "n_items_with_text": 50_000, "avg_inter_per_user": 6.0, "avg_text_len_chars": 20}
    assert evaluate_criteria(ok, "zh")["_n_fail"] == 0
    bad = {"n_users": 500, "n_items_with_text": 50_000, "avg_inter_per_user": 2.0, "avg_text_len_chars": 3}
    checks = evaluate_criteria(bad, "en")
    assert checks["_n_fail"] == 3  # S1/S3/S4 违规
    assert checks["S2_items_10k_500k"]["pass"] is True
