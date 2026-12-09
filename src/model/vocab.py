"""SID 词表与 tokenizer 适配。

- 语义 ID 的每个 codeword 是一个特殊 token：`<sid_c{level}_{code}>`；dedup 位：`<sid_d{index}>`。
- 远程主线（W3）：Qwen2.5 tokenizer + add_special_tokens + resize_token_embeddings。
- 本地冒烟：WordLevel 离线 tokenizer（无网络依赖，词表 = 模板词 + SID token）。
"""

from __future__ import annotations

import tokenizers as tk_lib
from transformers import PreTrainedTokenizerFast

from ..sid.assign import SIDTable

SID_START = "<sid_start>"


def sid_token(level: int, code: int) -> str:
    return f"<sid_c{level}_{code}>"


def dedup_token(index: int) -> str:
    return f"<sid_d{index}>"


def full_code_to_tokens(full_code: tuple[int, ...], num_levels: int) -> list[str]:
    """codes L 位 + 可选 dedup 位 → token 字符串列表。"""
    toks = [sid_token(l, c) for l, c in enumerate(full_code[:num_levels])]
    for d in full_code[num_levels:]:
        toks.append(dedup_token(d))
    return toks


def tokens_to_full_code(tokens: list[str], num_levels: int) -> tuple[int, ...]:
    """token 字符串列表 → full_code（round-trip 校验用）。"""
    out: list[int] = []
    for t in tokens[:num_levels]:
        out.append(int(t[len("<sid_c") : -1].split("_")[1]))
    for t in tokens[num_levels:]:
        out.append(int(t[len("<sid_d") : -1]))
    return tuple(out)


def build_sid_special_tokens(num_levels: int, codebook_size: int, max_dedup: int = 32) -> list[str]:
    toks = [SID_START]
    toks += [sid_token(l, k) for l in range(num_levels) for k in range(codebook_size)]
    toks += [dedup_token(i) for i in range(1, max_dedup)]  # 0 号不生成（首个 item 无 dedup 位）
    return toks


def adapt_tokenizer(tokenizer, num_levels: int, codebook_size: int, max_dedup: int = 32):
    """向任意 HF tokenizer 注入 SID 特殊 token（W3 主线用 Qwen2.5）。返回新增 token 数。

    Qwen2.5 无 bos_token、pad_token 可能缺失——训练/评测代码统一依赖 bos/eos/pad 三个
    控制位，此处补齐：bos 缺失时用 eos 充当（仅作序列起始标记），pad 缺失时用 <extra_pad_0>。
    """
    new_tokens = [t for t in build_sid_special_tokens(num_levels, codebook_size, max_dedup) if t not in tokenizer.get_vocab()]
    tokenizer.add_special_tokens({"additional_special_tokens": new_tokens})
    if tokenizer.bos_token_id is None:
        tokenizer.bos_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({"additional_special_tokens": ["<extra_pad_0>"]})
        tokenizer.pad_token = "<extra_pad_0>"
    return len(new_tokens)


def tokens_to_ids_via_text(tokenizer, toks: list[str]) -> list[int]:
    """token 字符串列表 → id 列表（通用路径）。

    走「空格连接成文本 → tokenizer 编码」而不是逐词映射：WordLevel 冒烟 tokenizer 与
    Qwen BPE 行为一致——已注册的特殊 token（<sid_c0_5> 等）在 BPE 下仍编码为单个 id，
    模板词则按各自 tokenizer 正常分词。训练与评测共用本函数保证一致。
    """
    return tokenizer(" ".join(toks), add_special_tokens=False)["input_ids"]


# ---------- 本地冒烟用 WordLevel tokenizer ----------

DEFAULT_TEMPLATE_WORDS = [
    "a", "recommendation", "system", "predicts", "the", "next", "video", "for", "user",
    "given", "watch", "history", "as", "sequence", "of", "semantic", "ids", "each", "item",
    "is", "code", "tokens", "history:", "next:", "videos,", "and", "in", "order", "watched",
]


def build_smoke_tokenizer(num_levels: int, codebook_size: int, max_dedup: int = 32) -> PreTrainedTokenizerFast:
    """离线 WordLevel tokenizer：模板词 + SID 特殊 token。无任何网络访问。"""
    vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
    for w in DEFAULT_TEMPLATE_WORDS:
        if w not in vocab:
            vocab[w] = len(vocab)
    for t in build_sid_special_tokens(num_levels, codebook_size, max_dedup):
        if t not in vocab:
            vocab[t] = len(vocab)
    tok = tk_lib.Tokenizer(tk_lib.models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = tk_lib.pre_tokenizers.Whitespace()
    hf = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    # 特殊 token 显式注册（generate 的约束函数需要 sid_start 的 id 稳定）
    hf.add_special_tokens({"additional_special_tokens": [SID_START]})
    return hf
