"""RQ-VAE：残差量化自编码器，产出层级语义 ID（推荐大模型的 tokenizer）。

参考：TIGER（Rajput et al., NeurIPS 2023, arXiv:2305.05065）。

设计要点（决策记录见 PLAN.md D02/D05）：
- encoder/decoder 为 2 层 MLP，量化为 L 级残差码本（每级 K 个 codeword）；
- 一级码本用 k-means 初始化（降低码本坍塌概率），训练用 straight-through + commitment loss；
- 每个 epoch 检查死码（未被任何样本选中），用当前 batch 的随机样本重播种；
- 设备无关：CPU（本地冒烟）/ CUDA（远程）均可。

W2 备注：真实数据上会对比 kmeans-init+ST vs EMA 码本更新（届时按实验记录扩展，不改本文件接口）。
"""

from __future__ import annotations

import torch
from torch import nn


def kmeans(x: torch.Tensor, k: int, n_iters: int = 20, seed: int = 0) -> torch.Tensor:
    """极简 Lloyd k-means（CPU 规模即可用），返回 [k, D] 质心。样本数 < k 时重复填充。"""
    g = torch.Generator(device=x.device).manual_seed(seed)
    n = x.shape[0]
    if n < k:
        reps = (k + n - 1) // n
        x = x.repeat(reps, 1)[:k]
        n = k
    perm = torch.randperm(n, generator=g, device=x.device)[:k]
    centroids = x[perm].clone()
    for _ in range(n_iters):
        dists = torch.cdist(x, centroids)  # [n, k]
        assign = dists.argmin(dim=1)  # [n]
        for j in range(k):
            mask = assign == j
            if mask.any():
                centroids[j] = x[mask].mean(dim=0)
            else:  # 空簇：随机重播种
                centroids[j] = x[torch.randint(0, n, (1,), generator=g, device=x.device)]
    return centroids


class RQVAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_levels: int = 3,
        codebook_size: int = 256,
        commitment: float = 0.25,
        seed: int = 0,
    ):
        super().__init__()
        self.num_levels = num_levels
        self.codebook_size = codebook_size
        self.commitment = commitment
        self.seed = seed
        # 确定性（D16）：码本 normal_ 初始化与 fit 内 randperm/死码重播种此前走全局
        # RNG 且未接种子，导致 test_sid_core 顺序依赖性偶发失败（码本坍塌 → dedup
        # 超 32）。同一 seed 必须可复现（蓝图 §6 统计规范红线），故两处显式接种。
        torch.manual_seed(seed)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, input_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, input_dim)
        )
        self.codebooks = nn.ModuleList(
            [nn.Embedding(codebook_size, input_dim) for _ in range(num_levels)]
        )
        for cb in self.codebooks:
            nn.init.normal_(cb.weight, std=0.5)
        # 运行时统计：每个码被选中的次数（死码检测用）
        self.register_buffer("code_usage", torch.zeros(num_levels, codebook_size), persistent=True)

    # ---------- 前向 ----------

    def quantize(self, z: torch.Tensor):
        """贪心残差量化。返回 (codes [B, L], z_q [B, D], per_level_usage)。"""
        residual = z
        codes = []
        z_q = torch.zeros_like(z)
        for level, cb in enumerate(self.codebooks):
            dists = (residual.unsqueeze(1) - cb.weight.unsqueeze(0)).pow(2).sum(-1)  # [B, K]
            idx = dists.argmin(dim=1)  # [B]
            q = cb(idx)
            z_q = z_q + q
            residual = residual - q
            codes.append(idx)
        return torch.stack(codes, dim=1), z_q

    def forward(self, x: torch.Tensor):
        z_e = self.encoder(x)
        codes, z_q = self.quantize(z_e)
        z_q_st = z_e + (z_q - z_e).detach()  # straight-through
        x_rec = self.decoder(z_q_st)
        recon_loss = torch.nn.functional.mse_loss(x_rec, x)
        # codebook loss：拉近 z_q 与 z_e（对 z_e 停梯度）。straight-through 下
        # z_q_st 对 z_q 的梯度恒为 0，重构 loss 到不了码本；缺这一项时码本除一级
        # kmeans 初始化外完全冻结（深层码本随机初始化后几乎不被选中 → 码本坍塌 →
        # 同一 codeword tuple 堆积超过 dedup 容量，真实数据 sid_main 的报错）。
        codebook_loss = torch.nn.functional.mse_loss(z_q, z_e.detach())
        # commitment：拉近 z_e 与 z_q（对 z_q 停梯度）
        commit_loss = torch.nn.functional.mse_loss(z_e, z_q.detach())
        loss = recon_loss + codebook_loss + self.commitment * commit_loss
        return loss, {"recon": recon_loss.item(), "commit": commit_loss.item(),
                      "codebook": codebook_loss.item()}, codes

    # ---------- 训练 ----------

    def fit(
        self,
        x: torch.Tensor,
        epochs: int = 50,
        batch_size: int = 256,
        lr: float = 1e-3,
        kmeans_init: bool = True,
        log_every: int = 10,
        device: str | torch.device | None = None,
    ) -> list[dict]:
        """在 item embedding 集合上训练。返回逐 epoch 指标（供训练曲线）。"""
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        x = x.to(device)
        n = x.shape[0]
        torch.manual_seed(self.seed)  # 确定性（D16）：__init__ 与 fit 间可能有其他 RNG 消耗
        if kmeans_init:
            # 一级码本在 encoder 输出 z_e 上做 kmeans（量化对象是 z_e，不是原始 x：
            # 用 x 的质心做初始化会与 encoder 输出分布错配，样本普遍落到离原点最近的
            # 同一个码 → 坍塌）。大样本只取确定性子样本，控制 cdist 的显存/耗时。
            with torch.no_grad():
                n_sub = min(n, 50000)
                g_init = torch.Generator(device=device).manual_seed(self.seed)
                sub_idx = torch.randperm(n, generator=g_init, device=device)[:n_sub]
                z_sub = self.encoder(x[sub_idx])
            self.codebooks[0].weight.data = kmeans(z_sub, self.codebook_size, seed=self.seed).to(device)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        history = []
        for epoch in range(epochs):
            perm = torch.randperm(n, device=device)
            epoch_log = {"epoch": epoch, "recon": 0.0, "commit": 0.0, "codebook": 0.0,
                         "batches": 0, "reseeded": 0}
            epoch_usage = torch.zeros(self.num_levels, self.codebook_size, device=device)
            for i in range(0, n, batch_size):
                xb = x[perm[i : i + batch_size]]
                loss, logs, codes = self(xb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    for level in range(self.num_levels):
                        epoch_usage[level] += torch.bincount(
                            codes[:, level], minlength=self.codebook_size
                        ).to(epoch_usage)
                epoch_log["recon"] += logs["recon"]
                epoch_log["commit"] += logs["commit"]
                epoch_log["codebook"] += logs["codebook"]
                epoch_log["batches"] += 1
            # epoch 结束：死码重播种。各级码本量化的是「前几级量化后的残差」，
            # 重播种必须用该级残差（旧实现把 encoder 输出 z_e 塞给所有层级，深层级
            # 与残差分布错配、永远选不中 → 每 epoch 反复重播种、利用率极低）。
            with torch.no_grad():
                dead_mask = epoch_usage == 0  # [L, K]
                dead_count = int(dead_mask.sum())
                if dead_count > 0 and n > 0:
                    g_dead = torch.Generator(device=device).manual_seed(self.seed + epoch + 1)
                    rand_idx = torch.randint(0, n, (dead_count,), generator=g_dead, device=device)
                    z_res = self.encoder(x[rand_idx])  # 当前级的残差（迭代更新）
                    cursor = 0
                    for level in range(self.num_levels):
                        k_dead = int(dead_mask[level].sum())
                        if k_dead > 0:
                            self.codebooks[level].weight.data[dead_mask[level]] = (
                                z_res[cursor : cursor + k_dead].clone()
                            )
                            cursor += k_dead
                        if level < self.num_levels - 1:
                            dists = (
                                z_res.unsqueeze(1) - self.codebooks[level].weight.unsqueeze(0)
                            ).pow(2).sum(-1)
                            z_res = z_res - self.codebooks[level](dists.argmin(dim=1))
                self.code_usage.copy_(epoch_usage)
            epoch_log["recon"] /= max(epoch_log["batches"], 1)
            epoch_log["commit"] /= max(epoch_log["batches"], 1)
            epoch_log["codebook"] /= max(epoch_log["batches"], 1)
            history.append(epoch_log)
            if log_every and (epoch + 1) % log_every == 0:
                util = (epoch_usage > 0).float().mean(dim=1).tolist()
                util_str = "/".join(f"{u:.0%}" for u in util)
                print(
                    f"[RQ-VAE] epoch {epoch + 1}/{epochs} recon={epoch_log['recon']:.4f} "
                    f"commit={epoch_log['commit']:.4f} reseeded={dead_count} util={util_str}"
                )
        return history

    # ---------- 推理 ----------

    @torch.no_grad()
    def encode_codes(self, x: torch.Tensor, batch_size: int = 1024) -> torch.Tensor:
        """x [N, D] → codes [N, L]。P1/P2 协议共用的量化入口。

        必须分批：quantize 里 `residual - cb` 的广播临时张量是 [B, K, D]，全量 9 万 item
        一次算是 90k×256×1024×4B ≈ 88G（L40 实测 OOM）——训练路径本就按 batch 走，
        只有这个推理入口漏了分批。
        """
        self.eval()
        device = self.codebooks[0].weight.device
        outs = []
        for i in range(0, x.shape[0], batch_size):
            codes, _ = self.quantize(self.encoder(x[i : i + batch_size].to(device)))
            outs.append(codes)
        if not outs:  # 空输入：返回 [0, L]
            return torch.empty(0, self.num_levels, dtype=torch.long, device=device)
        return torch.cat(outs)
