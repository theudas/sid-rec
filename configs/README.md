# configs/ 约定

每个实验一个 YAML，全参数化（数据/模型/训练/评测）。run 的可复现三要素 =
config + git commit + 数据版本（蓝图 §8）。

字段分段约定（W1 起的正式模板）：

```yaml
data:        # 数据集名、路径、切分参数、冷启动协议（p1/p2）
encoding:    # backend（vllm/st/mock）、模型名、MRL 维度
sid:         # RQ-VAE：num_levels、codebook_size、训练超参；dedup 上限
model:       # 骨干（Qwen2.5-1.5B/0.5B）、max_history、模板版本
train:       # SFT：lr、epochs、batch、bf16、seed；GRPO：group、KL、奖励权重
eval:        # k_list、beam、all-rank、冷启动分桶、延迟测量
```

当前文件：
- `pipeline.yaml`：完整档（约 15-30 卡时：3 seed、3 epoch 全量样本、A3 四点、GRPO 200 步、锚点开）
- `pipeline_fast.yaml`：快速档（约 4-5 GPU 小时，`run_gpu_all.sh --fast`，差异见 PLAN.md D14）
- `pipeline_l40_48g.yaml`：机型档·L40-48G（fast 派生：SFT 同基线，GRPO 预防性 checkpointing；约 8-13h）
- `pipeline_a100_40g.yaml`：机型档·A100-PCIE-40G（fast 派生：SFT batch 16×accum 4 + checkpointing，GRPO checkpointing；约 6-9h）
- 80G 卡（A800/A100）直接用 `pipeline_fast.yaml`（基准设计机型，无需机型文件）

机型档（PLAN.md D17）均为快速档派生：只有 `train_sft`/`train_grpo` 段按显存调整，其余与 fast 相同；
fast 档改动需同步两个机型档。机型入口：`scripts/remote/run_{a800_80g,l40_48g,a100_40g}.sh`。

`mini_e2e` 的参数仍内联在 `scripts/local/mini_e2e.py::CONFIG`（合成数据，无 config 必要）。
