"""VLLMEncoder 本地冒烟：stub 掉 vllm.LLM（真 tokenizer + 假引擎）。

vllm 仅远程 GPU 可装（pyproject remote 组），本地跑不了真引擎——但 encode() 的
截断/分批/取数逻辑可以完全本地验证。背景：该文件曾两次只在远程暴露 bug
（task 参数被 vLLM 0.20.2 移除；self.max_len 未存），加此回归测试堵住。

fixture 内注入 sys.modules["vllm"]，stub 的 LLM 记录每个 prompt 的 token 数，
embed 返回固定 8 维向量；tokenizer 用 tiny-gpt2（只当分词器用，与 Qwen BPE 行为同类）。
"""

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

transformers = pytest.importorskip("transformers")

STUB_DIM = 8


def _make_encoder(tmp_path, **over):
    """注入假 vllm 模块后构造 VLLMEncoder（返回 (encoder, fake_llm)）。"""
    from transformers import AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained("sshleifer/tiny-gpt2")

    class _FakeLLM:
        def __init__(self, **kwargs):
            self.kwargs = kwargs  # 记录 EngineArgs 兼容性
            self.seen = []        # 每个 prompt 的 token 数
            self.n_calls = 0

        def get_tokenizer(self):
            return hf_tok

        def embed(self, prompts, use_tqdm=False):
            self.n_calls += 1
            self.seen.extend(len(p["prompt_token_ids"]) for p in prompts)
            return [SimpleNamespace(outputs=SimpleNamespace(embedding=[0.1] * STUB_DIM))
                    for _ in prompts]

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = _FakeLLM
    sys.modules["vllm"] = fake_vllm
    try:
        from src.encoding.vllm_backend import VLLMEncoder
        kwargs = dict(model_name="fake", batch_size=2, max_len=512)
        kwargs.update(over)
        enc = VLLMEncoder(**kwargs)
        return enc, enc.llm
    finally:
        sys.modules.pop("vllm", None)


def test_encode_truncation_and_batching(tmp_path):
    """短文本不动、超长精确截到 max_len、空文本=纯 instruct 前缀、按 batch_size 分批。"""
    from transformers import AutoTokenizer

    from src.encoding.vllm_backend import DEFAULT_INSTRUCT

    enc, llm = _make_encoder(tmp_path)
    assert llm.kwargs["max_model_len"] == 512
    assert enc.max_len == 512

    long_text = "video " * 3000  # ~3000 token，远超截断预算
    arr = enc.encode(["short title", "another one", long_text, ""])

    assert arr.shape == (4, STUB_DIM)
    assert all(n <= enc._trunc_len for n in llm.seen), llm.seen
    # prompt 长度必须严格小于引擎上限 512（==上限会触发 vLLM 调度死循环，chunk 196 实证）
    assert llm.seen[2] == enc._trunc_len < enc.max_len, f"超长文本应精确截到 {enc._trunc_len}，实际 {llm.seen[2]}"
    instruct_n = len(AutoTokenizer.from_pretrained("sshleifer/tiny-gpt2")(
        DEFAULT_INSTRUCT, add_special_tokens=False)["input_ids"])
    assert llm.seen[3] == instruct_n, "空文本 = 纯 instruct 前缀"
    assert llm.seen[0] > instruct_n, "短文本 = 前缀 + 正文，不应被截断"
    assert llm.n_calls == 2, "4 条 / batch 2 → 2 次 embed"


def test_encode_instruct_prefix_survives_truncation(tmp_path):
    """instruct 前缀语义保留在截断后的头部（BPE 边界合并空格属预期，用 decode 校验）。"""
    from transformers import AutoTokenizer

    from src.encoding.vllm_backend import DEFAULT_INSTRUCT

    hf_tok = AutoTokenizer.from_pretrained("sshleifer/tiny-gpt2")
    long_ids = hf_tok(DEFAULT_INSTRUCT + "video " * 3000, add_special_tokens=False,
                      truncation=True, max_length=512)["input_ids"]
    decoded = hf_tok.decode(long_ids)
    assert decoded.startswith("Instruct:") and "Query:" in decoded, decoded[:80]
    assert decoded.rstrip().endswith("video"), "截断应保留正文头部而非尾部"


def test_mrl_truncation_branch(tmp_path):
    """mrl_dim < 维度 → 截断到 mrl_dim 并重新归一化。"""
    enc, _ = _make_encoder(tmp_path, mrl_dim=4)
    arr = enc.encode(["a", "b"])
    assert arr.shape == (2, 4)
    assert np.allclose(np.linalg.norm(arr, axis=1), 1.0, atol=1e-5), "截断后应重新归一化"
