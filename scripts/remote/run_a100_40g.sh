#!/usr/bin/env bash
# 机型入口③：A100-PCIE-40G（sm_80）——SFT 降 batch 16×accum 4 保有效 batch，训练段开 checkpointing。
# 快速档约 6-9 GPU 小时。前置：先跑 run_cpu_prep.sh（CPU 模式）。
# 额外参数原样透传给 run_gpu_all.sh（如 --skip grpo / --only sft_main）。
set -euo pipefail
exec bash "$(dirname "$0")/run_gpu_all.sh" --config configs/pipeline_a100_40g.yaml "$@"
