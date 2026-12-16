#!/usr/bin/env bash
# =============================================================================
# sid-rec GPU 阶段一键脚本（CPU 阶段完成后，切 GPU 模式运行）
#
# 顺序执行（断点续跑：中断后重跑本脚本，已完成阶段自动跳过）：
#   1. preflight 自检（GPU/磁盘/数据就绪）
#   2. 协议锚点（EdoardoBotta Beauty，±20% 验证评测协议；可 --skip-anchor）
#   3. Qwen3-Embedding 全量编码（vLLM）
#   4. RQ-VAE 语义 ID（P2 协议）+ 冲突诊断
#   5. Qwen2.5-1.5B 主 SFT + 3 seed + 全量评测（Recall/NDCG/MRR/ILD/Coverage/延迟）
#   6. 消融 A1-A5（0.5B 骨干，P4 收缩网格）
#   7. GRPO 对齐 + 前后对比
#   8. 主表聚合 results/master_table.{md,csv,json}（简历量化数字唯一来源）
#
# 用法（推荐直接用机型入口脚本，见下「机型适配」）：
#   bash scripts/remote/run_gpu_all.sh                     # 完整档（pipeline.yaml，约 15-30 卡时）
#   bash scripts/remote/run_gpu_all.sh --fast              # 快速档（pipeline_fast.yaml，约 4-5 小时）
#   bash scripts/remote/run_gpu_all.sh --config <path>     # 机型适配档（见 configs/pipeline_*_*.yaml）
#   bash scripts/remote/run_gpu_all.sh --skip-anchor       # 跳过锚点（省 GPU 时）
#   bash scripts/remote/run_gpu_all.sh --skip grpo         # 跳过指定阶段
#   bash scripts/remote/run_gpu_all.sh --only sft_main     # 只跑某阶段（调试）
#
# 机型适配（PLAN.md D17：有什么卡跑什么脚本；均为快速档派生，断点续跑语义相同，参数透传）：
#   bash scripts/remote/run_a800_80g.sh    # A800/A100-80G（基准设计机型，约 4-5h）
#   bash scripts/remote/run_a100_40g.sh    # A100-PCIE-40G（SFT 降 batch 保有效 batch，约 6-9h）
#   bash scripts/remote/run_l40_48g.sh     # L40-48G（sm_89 零适配，GRPO 预防性 checkpointing，约 8-13h）
#
# 强烈建议 tmux：tmux new -s gpu -d 'bash scripts/remote/run_gpu_all.sh --fast 2>&1 | tee logs_gpu.txt'
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG="configs/pipeline.yaml"

# ---- 1. preflight ----
echo "==== sid-rec GPU 阶段（$(date '+%F %T')）===="
bash scripts/remote/preflight.sh

if [ ! -e data/processed/main ]; then
  echo "!! data/processed/main 不存在：请先在 CPU 模式运行 scripts/remote/run_cpu_prep.sh"
  exit 1
fi

SKIP_ARGS=()
ONLY_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --fast) CONFIG="configs/pipeline_fast.yaml" ;;
    --config) shift; CONFIG="$1" ;;
    --skip-anchor) SKIP_ARGS+=("anchor_beauty") ;;
    --skip) shift; SKIP_ARGS+=("$1") ;;
    --only) shift; ONLY_ARGS+=("$1") ;;
    *) echo "未知参数：$1"; exit 1 ;;
  esac
  shift
done
echo "配置档：$CONFIG"

# ---- 2. GPU 依赖（vllm 组）----
if ! .venv/bin/python -c "import vllm" >/dev/null 2>&1; then
  echo "[env] 安装 vLLM（仅首次，约几分钟）..."
  uv sync --group dev --group remote
fi
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
# 所有模型已在 CPU 阶段 prefetch 到本地缓存 → GPU 阶段默认离线运行（preflight 已校验缓存）。
# 不按 curl 探测结果切换：hf-mirror 站点可达时 API 仍可能 429 限流（transformers 4.57 的
# tokenizer _patch_mistral_regex 会对模型名调 model_info → 实测 429 卡在 sft_main 入口）。
# 需要联网补拉模型时显式 HF_HUB_OFFLINE=0。
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-$HF_HUB_OFFLINE}"
if [ "$HF_HUB_OFFLINE" = "1" ]; then
  echo "[env] HF_HUB_OFFLINE=1（使用本地缓存模型，不访问 hf-mirror API）"
fi

# ---- 3. 运行全部 GPU 阶段 ----
ARGS="--config $CONFIG"
if [ ${#SKIP_ARGS[@]} -gt 0 ]; then
  ARGS="$ARGS --skip ${SKIP_ARGS[*]}"
fi
if [ ${#ONLY_ARGS[@]} -gt 0 ]; then
  ARGS="$ARGS --only ${ONLY_ARGS[*]}"
fi
PYTHONUNBUFFERED=1 uv run python -m src.pipeline.stages_gpu $ARGS

# ---- 4. 汇总 ----
echo ""
echo "==== GPU 阶段完成（$(date '+%F %T')）===="
echo ""
echo ">>> 主表（简历量化数字）：results/master_table.md <<<"
echo ">>> 回传本地：rsync -av <remote>:<repo>/results/ ./results_remote_backup/ <<<"
echo ""
cat results/master_table.md 2>/dev/null || echo "（主表未生成，检查上方日志中失败的阶段）"
