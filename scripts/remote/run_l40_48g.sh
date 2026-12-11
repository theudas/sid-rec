#!/usr/bin/env bash
# 机型入口②：L40-48G（Ada sm_89，零代码适配）——SFT 同基线，GRPO 预防性开 checkpointing。
# 快速档约 8-13 GPU 小时（吞吐约 A100 一半）。前置：先跑 run_cpu_prep.sh（CPU 模式）。
# 额外参数原样透传给 run_gpu_all.sh（如 --skip grpo / --only sft_main）。
set -euo pipefail
exec bash "$(dirname "$0")/run_gpu_all.sh" --config configs/pipeline_l40_48g.yaml "$@"
