#!/usr/bin/env bash
# 机型入口①：A800-80G / A100-80G（基准设计机型，sm_80）——直接用快速档基线配置，零调整。
# 快速档约 4-5 GPU 小时。前置：先跑 run_cpu_prep.sh（CPU 模式）。
# 额外参数原样透传给 run_gpu_all.sh（如 --skip grpo / --only sft_main）。
set -euo pipefail
exec bash "$(dirname "$0")/run_gpu_all.sh" --fast "$@"
