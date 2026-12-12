"""vLLM 编码 backend（仅远程 A100，本地 Mac 不可用——见 PLAN.md D08）。

主线编码：Qwen3-Embedding-0.6B（1024 维，MRL 32-1024，32K 上下文，多语言）。
注意：Qwen3-Embedding 是 instruct-aware 模型，编码时必须带指令前缀（模型卡要求），
last-token pooling 由 vLLM 内部处理（embedding 模型按架构自动识别，无需 task 参数）。
"""

from __future__ import annotations

import numpy as np

# Qwen3-Embedding 官方推荐的检索类指令前缀（模型卡示例）
DEFAULT_INSTRUCT = "Instruct: Given a short video title/description, retrieve the video's content embedding.\nQuery: "


class VLLMEncoder:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        instruct: str = DEFAULT_INSTRUCT,
        batch_size: int = 256,
        gpu_memory_utilization: float = 0.85,
        max_len: int = 512,
        mrl_dim: int | None = None,  # MRL 截断维度（None=不截断，1024）
        **kwargs,  # 兼容 config 里多余字段
    ):
        from vllm import LLM

        self.model_name = model_name
        self.instruct = instruct
        self.batch_size = batch_size
        self.mrl_dim = mrl_dim
        self.max_len = max_len  # 引擎上限（LLM max_model_len）
        # 截断预算必须 < 引擎上限：实测 prompt 长度 == max_model_len 的批次会拖死 vLLM 0.20.2
        # （调度器预填预算=0 死循环：255/256 永不完成、GPU ~30% 空转、显存钉死。chunk 196 max_tok=512 复现）
        self._trunc_len = max(1, max_len - 32)
        self.llm = LLM(
            model=model_name,
            # 不传 task：vLLM 0.10+ 已移除该参数（锁定 0.20.2 源码确认），runner=auto 按架构自动识别 embedding 模型
            # enforce_eager：关 CUDA graph / torch.compile。实测 255/256 单请求拖死（GPU ~30% 空转、
            # 显存钉死 40G），图形捕获路径是已知挂起类风险源；embedding 纯 prefill，关掉只慢几十秒
            enforce_eager=True,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_len,
            trust_remote_code=True,
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        # 先分词 + 截断到 max_len，以 prompt_token_ids 传入：vLLM 对超长输入直接报错不静默截断
        # （L40 实测：instruct 前缀 + 超长 item 文本 513 > 512 打断整个 encode 阶段）。
        # 截断 = 丢弃超长描述尾部，对 title/描述的 embedding 语义无损。
        tok = self.llm.get_tokenizer()
        prompts = [
            {"prompt_token_ids": tok(self.instruct + t, add_special_tokens=False,
                                     truncation=True, max_length=self._trunc_len)["input_ids"]}
            for t in texts
        ]
        outs = []
        n_chunks = (len(prompts) + self.batch_size - 1) // self.batch_size
        for ci, i in enumerate(range(0, len(prompts), self.batch_size), 1):
            batch = prompts[i : i + self.batch_size]
            # chunk 级定位日志（替代 tqdm）：挂死时看最后一行即知卡哪批、哪段 item，排查不靠猜
            print(f"[encode] chunk {ci}/{n_chunks} items[{i}:{i + len(batch)}] "
                  f"max_tok={max(len(p['prompt_token_ids']) for p in batch)}", flush=True)
            res = self.llm.embed(batch, use_tqdm=False)
            outs.extend(np.asarray(r.outputs.embedding) for r in res)
        arr = np.stack(outs).astype(np.float32)
        if self.mrl_dim is not None and self.mrl_dim < arr.shape[1]:
            arr = arr[:, : self.mrl_dim]  # MRL 截断（蓝图 A 消融备用）
            # 截断后需重新归一化以保持余弦语义
            arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        return arr
