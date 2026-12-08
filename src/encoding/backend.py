"""内容编码层：item 文本 → 连续向量。

双 backend（PLAN.md D08）：
- mock：确定性伪编码（文本主题哈希 → 聚类中心 + 噪声），本地冒烟/CI 用，无网络；
- sentence-transformers：本地真编码（A2 消融的 SentenceT5 也走这条路）；
- vllm：远程 A100 上 Qwen3-Embedding-0.6B 批量推理（主线编码，见 vllm_backend.py）。

接口统一：encoder.encode(texts: list[str]) -> np.ndarray [N, D]
"""

from __future__ import annotations

import hashlib

import numpy as np


class MockEncoder:
    """确定性伪编码：theme 词哈希 → 聚类中心；item 哈希 → 小噪声。

    合成数据的文本形如 "video about topic {T} number {i}"——theme_words=4 时
    主题词为 "video about topic {T}"，按主题聚成不同中心（RQ-VAE 冒烟才有可学的结构）。
    """

    def __init__(self, dim: int = 32, n_clusters: int = 8, noise: float = 0.2, seed: int = 0, theme_words: int = 4):
        self.dim = dim
        self.theme_words = theme_words
        rng = np.random.default_rng(seed)
        self.centers = rng.normal(0, 1.0, (n_clusters, dim))
        self.noise = noise

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            h = hashlib.md5(t.encode()).hexdigest()
            theme = " ".join(t.lower().split()[: self.theme_words])
            c = int(hashlib.md5(theme.encode()).hexdigest(), 16) % len(self.centers)
            jitter = np.random.default_rng(int(h[:8], 16)).normal(0, self.noise, self.dim)
            vecs.append(self.centers[c] + jitter)
        return np.stack(vecs).astype(np.float32)


class SentenceTransformerEncoder:
    """本地/远程通用：sentence-transformers 权重（含 A2 消融的 SentenceT5）。"""

    def __init__(self, model_name: str, device: str | None = None, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, batch_size=self.batch_size, show_progress_bar=False))


def get_encoder(cfg: dict):
    """cfg: {"backend": "mock"|"st"|"vllm", ...}。vllm 仅远程可用，走 vllm_backend。"""
    backend = cfg["backend"]
    if backend == "mock":
        return MockEncoder(dim=cfg.get("dim", 32), n_clusters=cfg.get("n_clusters", 8))
    if backend == "st":
        return SentenceTransformerEncoder(
            cfg["model_name"], device=cfg.get("device"), batch_size=cfg.get("batch_size", 64)
        )
    if backend == "vllm":
        from .vllm_backend import VLLMEncoder

        return VLLMEncoder(**{k: v for k, v in cfg.items() if k != "backend"})
    raise ValueError(f"未知编码 backend: {backend}")
