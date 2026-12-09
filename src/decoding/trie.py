"""trie（前缀树）约束解码：保证生成式召回只产出合法 item 的语义 ID。

合法率 100% 是蓝图 W3 验收红线。trie 覆盖「全部 item」（训练 + 冷启动，PLAN.md D02/P1 修正），
否则冷启动 0 桶 Recall 恒为 0。

与 HF generate 的对接：prefix_allowed_tokens_fn(batch_id, input_ids)——我们从 prompt 末尾的
<sid_start> 标记之后取已生成前缀，查 trie 返回下一层允许的 token 集合（含整条 SID 结束后的 <eos>）。
"""

from __future__ import annotations


class SIDTrie:
    def __init__(self):
        self.root: dict = {}
        self._n_sequences = 0

    def add(self, token_ids: list[int]) -> None:
        node = self.root
        for tid in token_ids:
            node = node.setdefault(tid, {})
        # 叶子哨兵：None 表示一条完整 SID 在此结束
        if None not in node:
            node[None] = True
            self._n_sequences += 1

    @property
    def n_sequences(self) -> int:
        return self._n_sequences

    def allowed_next(self, prefix: list[int]) -> set[int]:
        """给定已生成的 SID token 前缀，返回下一位置允许的 token id 集合。"""
        node = self.root
        for tid in prefix:
            node = node.get(tid)
            if node is None:
                return set()
        return set(node.keys()) - {None}

    def is_complete(self, prefix: list[int]) -> bool:
        node = self.root
        for tid in prefix:
            node = node.get(tid)
            if node is None:
                return False
        return None in node

    def __contains__(self, prefix: list[int]) -> bool:
        node = self.root
        for tid in prefix:
            node = node.get(tid)
            if node is None:
                return False
        return True


def prefix_allowed_tokens_fn(trie: SIDTrie, sid_start_token_id: int, eos_token_id: int):
    """构造 HF generate 的 constraints 函数。

    input_ids 包含 prompt + 已生成部分；我们定位最后一个 <sid_start>，其后的 token 即 SID 前缀。
    """

    def fn(batch_id: int, input_ids) -> list[int]:
        ids = input_ids.tolist() if hasattr(input_ids, "tolist") else list(input_ids)
        try:
            start = len(ids) - 1 - ids[::-1].index(sid_start_token_id)
        except ValueError:
            # prompt 里没有 <sid_start>（异常情况）：只允许开始生成
            return [sid_start_token_id]
        prefix = ids[start + 1 :]
        if eos_token_id in prefix:
            # transformers 4.5x 的 beam search 会对已 finalize（含 EOS）的死行继续调用约束函数；
            # 返回 [eos] 让其无害地继续"生成"eos，beam scorer 会忽略这些行
            return [eos_token_id]
        allowed = trie.allowed_next(prefix)
        if trie.is_complete(prefix):
            allowed = allowed | {eos_token_id}
        if not allowed:  # 诊断信息：远程排障（正常不应触发）
            import sys

            print(f"[trie:ERROR] batch={batch_id} prefix_ids={prefix}（完整 ids 末 12 个：{ids[-12:]}）", file=sys.stderr)
        return sorted(allowed)

    return fn


def build_trie(sids_as_token_ids: list[list[int]]) -> SIDTrie:
    trie = SIDTrie()
    for seq in sids_as_token_ids:
        trie.add(seq)
    return trie
