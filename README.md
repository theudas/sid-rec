# sid-rec：基于 LLM 语义 ID 的生成式召回系统

单卡 A100 · 独立完成 · 开源。

**Pipeline**：短视频 item（标题/文本）→ Qwen3-Embedding 编码 → RQ-VAE 残差量化为层级语义 ID（推荐大模型的 tokenizer）→ Qwen2.5-1.5B 全参 SFT 自回归生成下一个 item 的语义 ID（生成式召回）→ trie 约束 beam 解码 → GRPO 偏好对齐。

**评测**：all-rank 全量排序协议 · 冷启动分桶（0 / 1-9 / 10-99 / ≥100 交互）· 五组消融（A1-A5）· SASRec/BERT4Rec 基线。

## 文档

- [项目蓝图-LLM语义ID生成式召回.md](./项目蓝图-LLM语义ID生成式召回.md)：方案级唯一事实来源（架构/数据/评测协议/风险）
- [PLAN.md](./PLAN.md)：执行计划活文档（进度/决策日志/远程会话记录/变更协议）
- [调研报告/](./调研报告/)：立项调研（技术脉络/数据集/面经）

## 快速开始（本地开发）

```bash
uv sync                     # 主环境（本地 CPU 可跑；国内网络已配清华镜像见 uv.toml）
uv run pytest               # 单元测试（含集成冒烟，全 CPU）
uv run python -m scripts.local.mini_e2e   # mini 端到端冒烟流水线
```

> 网络备注：若本机开了系统代理（如 Clash），uv 下载大文件可能极慢，加前缀 `NO_PROXY='*' uv sync`。
> huggingface.co 直连被污染时，用 `export HF_ENDPOINT=https://hf-mirror.com`。

## 远程服务器（一键跑完）

```bash
git clone <this-repo> && cd sid-rec

bash start.sh          # ① CPU 模式：装环境/预检 → 数据下载→清洗→切分→决策→模型预取→RecBole 基线
bash start.sh gpu      # ② GPU 模式：锚点→编码→SID→SFT→消融→GRPO→主表（断点续跑，中断后重跑即可）

# GPU 机型档位（D17，均为快速档派生，参数透传）：
#   bash start.sh gpu a800_80g   A800/A100-80G（基准设计机型，约 4-5h）
#   bash start.sh gpu a100_40g   A100-PCIE-40G（SFT 降 batch 保有效 batch，约 6-9h）
#   bash start.sh gpu l40_48g    L40-48G（默认；sm_89 零适配，GRPO 预防性 checkpointing，约 8-13h）
# 通用入口：run_gpu_all.sh --fast / --config <path>；默认完整档约 15-30 卡时（3 seed + 全量消融 + 200 步 GRPO）
# 省卡时：--skip-anchor / --skip grpo / --only sft_main（单阶段调试）；CPU 跳基线：bash start.sh cpu --skip-baselines
```

`start.sh`：裸机可用（自动装 tmux/git/curl/uv/Python 3.12 + 依赖），进度实时显示
（tmux 附着模式，SSH 断线进程不死，重跑同一条命令接回现场），网络预检不通过时直接打印解决命令。

所有指标落 `results/`（每阶段一个 JSON，含 git commit + config + 数据版本 manifest）；
最终主表 `results/master_table.{md,csv,json}` = 简历量化数字的唯一来源
（Recall/NDCG@{5,10,20,50}、MRR、ILD、覆盖率、合法率、延迟 P50/P99、吞吐、冷启动分桶、
消融 A1-A5、GRPO 前后对比、3 seed mean±std + bootstrap 95% CI）。

远程 GPU 卡型（sm_80/sm_89 均零适配，CPU/GPU 两阶段一键脚本 + 机型入口）：见 `scripts/remote/`，先跑 `preflight.sh` 自检。

## 目录

```
configs/     实验配置（YAML，数据/模型/训练/评测全参数化）
data/        raw/ + processed/（gitignore，版本由脚本+checksum 管理）
src/
  encoding/  内容编码（mock / sentence-transformers / vLLM 双 backend）
  sid/       RQ-VAE、语义 ID 分配（P1/P2 双协议）、冲突诊断、dedup
  model/     序列构造、指令模板、tokenizer 适配
  decoding/  trie 构建、约束 beam search
  train/     SFT、GRPO
  eval/      all-rank 评测、冷启动分桶、消融编排、延迟
scripts/     local/（本地入口）+ remote/（CPU/GPU 两阶段一键脚本 + RecBole 运行器 + preflight）
reports/    诊断、主表、训练曲线、fact_check
tests/      单元 + 集成冒烟
```

（W6 会补全「一键复现主表」部分；当前处于 W0 脚手架阶段，进度见 PLAN.md 第一节。）
