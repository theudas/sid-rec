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
        self.llm = LLM(
            model=model_name,
            # 不传 task：vLLM 0.10+ 已移除该参数（锁定 0.20.2 源码确认），runner=auto 按架构自动识别 embedding 模型
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_len,
            trust_remote_code=True,
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        outs = []
        for i in range(0, len(texts), self.batch_size):
            batch = [self.instruct + t for t in texts[i : i + self.batch_size]]
            res = self.llm.embed(batch, use_tqdm=True)
            outs.extend(np.asarray(r.outputs.embedding) for r in res)
        arr = np.stack(outs).astype(np.float32)
        if self.mrl_dim is not None and self.mrl_dim < arr.shape[1]:
            arr = arr[:, : self.mrl_dim]  # MRL 截断（蓝图 A 消融备用）
            # 截断后需重新归一化以保持余弦语义
            arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        return arr
