"""语义 ID 分配：冲突处理（dedup token）+ 冷启动双协议（PLAN.md D02）。

协议定义：
- P1 传导式（TIGER 默认，对照组）：RQ-VAE 用全部 item embedding 训练，所有 item 直接量化。
- P2 严格归纳（主协议）：RQ-VAE 只用训练 item embedding 训练；冷启动物品（仅测试集出现）用冻结
  码本做贪心最近邻量化，冲突时追加 dedup token——等价线上「新物品入库」流程。

表示约定：
- 一个 item 的语义 ID = L 级 codeword 元组 +（仅冲突组内）dedup 序号。
  非冲突 item 无 dedup 位；同 tuple 的第 i 个 item 追加 (i,)，i 从 0 起。
- DedupAssigner.register() 按注册顺序增量消歧，天然支持「先训练物品、后冷启动物品」的 P2 流程。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class SIDTable:
    """item ↔ 语义 ID 映射表（processed/ 的核心产物）。"""

    item_ids: list[str]
    codes: list[tuple[int, ...]]  # 不含 dedup 位
    full_codes: list[tuple[int, ...]]  # 含 dedup 位（最终唯一标识）
    train_item_mask: np.ndarray  # True=训练期物品（P2 协议下 RQ-VAE 见过）
    metadata: dict = field(default_factory=dict)

    def full_code_of(self, item_id: str) -> tuple[int, ...]:
        return self.full_codes[self.item_ids.index(item_id)]

    def item_of_full_code(self, full_code: tuple[int, ...]) -> str | None:
        lut = {fc: i for i, fc in enumerate(self.full_codes)}
        idx = lut.get(tuple(full_code))
        return None if idx is None else self.item_ids[idx]


class DedupAssigner:
    """增量式冲突消解：同一个 codes tuple 重复出现时追加 dedup 序号保证唯一。"""

    def __init__(self, max_dedup_tokens: int = 32):
        self.max_dedup_tokens = max_dedup_tokens
        self._seen: dict[tuple[int, ...], int] = {}
        self.collisions = 0  # 需要消歧的 tuple 数（诊断用）

    def has_room(self, codes: tuple[int, ...]) -> bool:
        """该 tuple 是否还能再注册一个 item（dedup 序号 < max_dedup_tokens）。"""
        return self._seen.get(codes, -1) + 1 < self.max_dedup_tokens

    def register(self, codes: tuple[int, ...]) -> tuple[int, ...]:
        """注册一个 item 的 codeword 元组，返回全局唯一的 full_code。"""
        if codes not in self._seen:
            self._seen[codes] = 0
            return codes
        self.collisions += 1
        nxt = self._seen[codes] + 1
        if nxt >= self.max_dedup_tokens:
            raise ValueError(
                f"dedup 序号 {nxt} 超过 max_dedup_tokens={self.max_dedup_tokens}："
                "码本容量不足或坍塌，请检查诊断报告（src/sid/diagnostics.py）"
            )
        self._seen[codes] = nxt
        return codes + (nxt,)


def _allocate(
    codes: tuple[int, ...],
    assigner: DedupAssigner,
    codebook_size: int,
    stats: dict,
    rng,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """注册一个 codeword 元组；容量满时做确定性兜底重分配，保证 SID 表可构造。

    正常（码本健康）路径不触发，返回原 codes 与 full_code。兜底顺序：
    1) 保持前 L-1 级前缀，换末级 codeword（按 index 顺序找仍有容量的槽位）；
    2) 前缀内全部槽位都满（严重坍塌）→ 在 K^L 空间里确定性探测空槽。
    触发次数记入 stats["overflow_reassigned"] 并写入 SID 表 metadata（诊断可见）。
    """
    if assigner.has_room(codes):
        return codes, assigner.register(codes)
    L = len(codes)
    prefix, last = codes[:-1], codes[-1]
    for delta in range(1, codebook_size):
        alt = prefix + ((last + delta) % codebook_size,)
        if assigner.has_room(alt):
            stats["overflow_reassigned"] += 1
            return alt, assigner.register(alt)
    for _ in range(4096):
        alt = tuple(rng.randrange(codebook_size) for _ in range(L))
        if assigner.has_room(alt):
            stats["overflow_reassigned"] += 1
            return alt, assigner.register(alt)
    raise ValueError(
        f"dedup 容量耗尽且兜底重分配失败（codebook_size={codebook_size}, L={L}）：码本严重坍塌，"
        "请检查 RQ-VAE 码本利用率（src/sid/diagnostics.py）"
    )


def assign_p1(
    item_ids: list[str],
    all_embeddings: torch.Tensor,
    model,
    max_dedup_tokens: int = 32,
    seed: int = 0,
) -> SIDTable:
    """P1 传导式：全部 item 参与（模型应已在全量 embedding 上训练），全部直接量化后消歧。"""
    import random

    codes_all = model.encode_codes(all_embeddings)  # [N, L]
    assigner = DedupAssigner(max_dedup_tokens=max_dedup_tokens)
    stats = {"overflow_reassigned": 0}
    rng = random.Random(seed)
    codes: list[tuple[int, ...]] = []
    full_codes: list[tuple[int, ...]] = []
    for row in codes_all.tolist():
        c = tuple(int(x) for x in row)
        final_c, fc = _allocate(c, assigner, model.codebook_size, stats, rng)
        codes.append(final_c)
        full_codes.append(fc)
    if stats["overflow_reassigned"]:
        print(f"[sid] 警告：{stats['overflow_reassigned']} 个 item 因 tuple 的 dedup 容量满被兜底重分配")
    return SIDTable(
        item_ids=list(item_ids),
        codes=codes,
        full_codes=full_codes,
        train_item_mask=np.ones(len(item_ids), dtype=bool),
        metadata={"protocol": "p1_transductive", "collisions": assigner.collisions, **stats},
    )


def assign_p2(
    train_item_ids: list[str],
    train_embeddings: torch.Tensor,
    cold_item_ids: list[str],
    cold_embeddings: torch.Tensor,
    model,
    max_dedup_tokens: int = 32,
    seed: int = 0,
) -> SIDTable:
    """P2 严格归纳：model 只在 train_embeddings 上训练过；冷启动物品用冻结码本量化后增量消歧。"""
    import random

    codes_train = model.encode_codes(train_embeddings)  # [N_tr, L]
    codes_cold = model.encode_codes(cold_embeddings)  # [N_cold, L]（同一冻结模型，纯推理）
    assigner = DedupAssigner(max_dedup_tokens=max_dedup_tokens)
    stats = {"overflow_reassigned": 0}
    rng = random.Random(seed)
    item_ids: list[str] = []
    codes: list[tuple[int, ...]] = []
    full_codes: list[tuple[int, ...]] = []
    mask: list[bool] = []
    # 先注册训练物品（保证训练序列里的 SID 稳定）
    for iid, row in zip(train_item_ids, codes_train.tolist()):
        c = tuple(int(x) for x in row)
        final_c, fc = _allocate(c, assigner, model.codebook_size, stats, rng)
        item_ids.append(iid)
        codes.append(final_c)
        full_codes.append(fc)
        mask.append(True)
    # 再注册冷启动物品（线上新物品入库流程）
    for iid, row in zip(cold_item_ids, codes_cold.tolist()):
        c = tuple(int(x) for x in row)
        final_c, fc = _allocate(c, assigner, model.codebook_size, stats, rng)
        item_ids.append(iid)
        codes.append(final_c)
        full_codes.append(fc)
        mask.append(False)
    if stats["overflow_reassigned"]:
        print(f"[sid] 警告：{stats['overflow_reassigned']} 个 item 因 tuple 的 dedup 容量满被兜底重分配")
    return SIDTable(
        item_ids=item_ids,
        codes=codes,
        full_codes=full_codes,
        train_item_mask=np.array(mask, dtype=bool),
        metadata={"protocol": "p2_inductive", "collisions": assigner.collisions, **stats},
    )
