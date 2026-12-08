"""序列/切分/评测单元测试：时间切分、泄漏检查、trie 约束、指标手算对拍。"""

import numpy as np
import pandas as pd
import pytest

from src.decoding.trie import SIDTrie, build_trie, prefix_allowed_tokens_fn
from src.eval.allrank import evaluate_retrieval, intra_list_diversity, ndcg_at_k, recall_at_k
from src.model.sequence import (
    build_sft_examples,
    check_leakage,
    cold_start_bucket,
    leave_one_out_split,
    render_prompt,
)
from src.model.vocab import SID_START, build_smoke_tokenizer, full_code_to_tokens, tokens_to_full_code


# ---------- 切分与泄漏 ----------

def _toy_interactions():
    rows = []
    for u in range(5):
        for t in range(6):
            rows.append({"user": f"u{u}", "item": f"i{(u + t) % 7}", "ts": t})
    return pd.DataFrame(rows)


def test_leave_one_out_by_time():
    split = leave_one_out_split(_toy_interactions(), min_len=3)
    assert len(split.test) == 5 and len(split.valid) == 5
    for _, r in split.test.iterrows():
        hist = split.train[split.train["user"] == r["user"]]
        assert hist["ts"].max() < r["ts"], "test 必须是该用户时间上最后一条（禁随机切分，红线 2）"


def test_short_users_dropped():
    rows = [{"user": "short", "item": f"i{i}", "ts": i} for i in range(2)]
    split = leave_one_out_split(pd.concat([_toy_interactions(), pd.DataFrame(rows)]), min_len=3)
    assert "short" not in set(split.train["user"]) | set(split.test["user"])


def test_leakage_check_catches_overlap():
    split = leave_one_out_split(_toy_interactions(), min_len=3)
    check_leakage(split)  # 正常切分应通过
    # 人为制造泄漏：把 test 的一条 (user,item) 塞回 train
    bad = pd.concat([split.train, split.test.head(1)])
    poisoned = type(split)(bad, split.valid, split.test)
    with pytest.raises(AssertionError):
        check_leakage(poisoned)


def test_cold_start_buckets():
    train = pd.DataFrame({"user": ["u"] * 15, "item": [f"i{i % 5}" for i in range(15)]})
    test = pd.DataFrame({"item": ["i0", "i1", "new1", "new2"]})
    b = cold_start_bucket(train, test)
    # i0/i1 在 train 出现 3 次 → 1-9 桶；new1/new2 零交互 → 0 桶
    assert list(b) == ["1-9", "1-9", "0", "0"]


# ---------- 指标手算对拍 ----------

def test_recall_ndcg_handcomputed():
    assert recall_at_k(1, 10) == 1.0
    assert recall_at_k(10, 10) == 1.0
    assert recall_at_k(11, 10) == 0.0
    assert recall_at_k(None, 10) == 0.0
    assert ndcg_at_k(1, 10) == 1.0
    assert abs(ndcg_at_k(2, 10) - 1 / np.log2(3)) < 1e-9


def test_evaluate_retrieval_basic():
    preds = {"u1": ["a", "b", "c"], "u2": ["x", "y"], "u3": []}
    gt = {"u1": "b", "u2": "z", "u3": "a"}
    m = evaluate_retrieval(preds, gt, k_list=(1, 2))
    # u1: rank2 → R@1=0,R@2=1,N@2=1/log2(3)；u2/u3 未命中
    assert m["Recall@1"] == 0.0
    assert abs(m["Recall@2"] - 1 / 3) < 1e-9
    assert abs(m["NDCG@2"] - (1 / np.log2(3)) / 3) < 1e-9
    assert m["n_users"] == 3


def test_ild_identical_vs_diverse():
    e = {"a": np.array([1.0, 0]), "b": np.array([1.0, 0]), "c": np.array([0, 1.0])}
    same = intra_list_diversity({"u": ["a", "b"]}, e, k=10)
    diff = intra_list_diversity({"u": ["a", "c"]}, e, k=10)
    assert abs(same - 0.0) < 1e-6  # 完全相似 → ILD=0
    assert abs(diff - 1.0) < 1e-6  # 正交 → ILD=1


# ---------- trie 约束 ----------

def _toy_trie():
    return build_trie([[10, 20, 30], [10, 20, 31], [10, 21, 32], [11, 22, 33]])


def test_trie_allowed_next():
    t = _toy_trie()
    assert t.allowed_next([]) == {10, 11}
    assert t.allowed_next([10]) == {20, 21}
    assert t.allowed_next([10, 20]) == {30, 31}
    assert t.allowed_next([10, 20, 30]) == set()  # 完整 SID 后无后继（EOS 由生成层加）
    assert t.allowed_next([99]) == set()  # 非法前缀
    assert t.is_complete([10, 20, 30]) and not t.is_complete([10, 20])


def test_prefix_allowed_tokens_fn_with_marker():
    t = _toy_trie()
    SID_START_ID, EOS = 99, 0
    fn = prefix_allowed_tokens_fn(t, SID_START_ID, EOS)
    # prompt + <sid_start> + 前缀 [10, 20]
    ids = [5, 6, SID_START_ID, 10, 20]
    assert set(fn(0, ids)) == {30, 31}
    # 完整 SID 后允许 EOS
    ids2 = [5, 6, SID_START_ID, 10, 20, 30]
    assert EOS in fn(0, ids2)
    # 没有 sid_start 标记：只允许开始
    assert fn(0, [5, 6]) == [SID_START_ID]


# ---------- 模板与 round-trip ----------

def test_full_code_tokens_roundtrip():
    for fc in [(0, 0), (3, 7), (1, 2, 3), (5, 6, 2)]:
        toks = full_code_to_tokens(fc, num_levels=len(fc))
        assert tokens_to_full_code(toks, num_levels=len(fc)) == fc
    # 含 dedup 位
    fc = (1, 2, 3)
    toks = full_code_to_tokens(fc + (2,), num_levels=3)
    assert tokens_to_full_code(toks, num_levels=3) == (1, 2, 3, 2)


def test_render_prompt_contains_history():
    prompt = render_prompt([(1, 2), (3, 4)], num_levels=2)
    assert SID_START not in prompt
    assert "<sid_c0_1>" in prompt and "<sid_c1_4>" in prompt
    assert prompt[-1] == "next:"


def test_smoke_tokenizer_covers_vocab():
    tok = build_smoke_tokenizer(num_levels=3, codebook_size=16)
    toks = ["<sid_c0_0>", "<sid_c2_15>", "<sid_d5>", SID_START, "next:", "history:"]
    ids = tok.convert_tokens_to_ids(toks)
    assert all(i != tok.unk_token_id for i in ids), "模板/SID token 不应落到 unk"
    assert tok.convert_tokens_to_ids(["<sid_c3_0>"]) == [tok.unk_token_id]  # 超出层级未定义


def test_build_sft_examples_prompt_mask_shape():
    inter = _toy_interactions()
    split = leave_one_out_split(inter, min_len=3)
    fake_table = _fake_sid_table(split)
    examples = build_sft_examples(split, fake_table, num_levels=2, max_history=5)
    assert len(examples) > 0
    ex = examples[0]
    assert ex["prompt"][-1] == SID_START
    assert len(ex["target"]) == 2  # L=2 无 dedup


def _fake_sid_table(split):
    from src.sid.assign import SIDTable

    items = sorted(set(split.train["item"]) | set(split.valid["item"]) | set(split.test["item"]))
    codes = [tuple((i % 7, (i * 5) % 7)) for i in range(len(items))]  # 互不相同
    return SIDTable(
        item_ids=items, codes=codes, full_codes=codes,
        train_item_mask=np.ones(len(items), dtype=bool), metadata={},
    )
