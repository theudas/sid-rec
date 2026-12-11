#!/usr/bin/env bash
# =============================================================================
# sid-rec CPU 阶段一键脚本（在远程服务器的 CPU 模式下运行）
#
# 完成所有不需要 GPU 的工作：
#   1. 环境装配（uv + 主环境依赖）
#   2. 数据集下载（MicroLens-1M → 100K → KuaiRand-Pure 优先级，西湖门户直连）
#   3. 清洗 → 时间 leave-one-out 切分 → 统计 → 入选标准自动决策
#   4. HF 模型预下载（GPU 阶段零等待：Qwen3-Embedding/Qwen2.5/锚点 checkpoint）
#   5. RecBole 基线（SASRec/BERT4Rec，独立 venv，CPU 可跑；数据大时耗时较长，可 --skip）
#
# 用法：
#   bash scripts/remote/run_cpu_prep.sh                # 全部
#   bash scripts/remote/run_cpu_prep.sh --skip-baselines  # 跳过 RecBole 基线（改到 GPU 阶段跑）
#   断点续跑：直接重跑本脚本，已完成阶段自动跳过（marker 机制）
#
# 建议在 tmux 中运行：tmux new -s cpu -d 'bash scripts/remote/run_cpu_prep.sh 2>&1 | tee logs_cpu.txt'
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

SKIP_BASELINES=0
for arg in "$@"; do
  case "$arg" in
    --skip-baselines) SKIP_BASELINES=1 ;;
    *) echo "未知参数：$arg"; exit 1 ;;
  esac
done

echo "==== sid-rec CPU 阶段（$(date '+%F %T')）===="
echo "工作目录：$(pwd)"

# ---- 1. 环境装配 ----
if ! command -v uv >/dev/null 2>&1; then
  echo "[env] 安装 uv ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
if [ ! -x .venv/bin/python ]; then
  echo "[env] 创建主虚拟环境（Python 3.12）..."
  uv sync --group dev
else
  echo "[env] 主环境已存在"
fi
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
echo "[env] HF_ENDPOINT=$HF_ENDPOINT"

# ---- 2-4. 数据下载 / 预处理 / 决策 / 模型预取 ----
echo "---- 运行 CPU 阶段 ----"
# recbole_baselines 依赖下方 section 5 先创建独立 venv（鸡生蛋）：主运行固定只跑
# 前 4 阶段，recbole 一律由 venv 就绪后的专用调用执行。
# PYTHONUNBUFFERED：管道下 stdout 默认块缓冲，曾致日志里 traceback 先于进度行出现（假序）。
PYTHONUNBUFFERED=1 uv run python -m src.pipeline.stages_cpu \
  --only download_all prep_and_stats decide_dataset prefetch_models

# ---- 5. RecBole 基线（独立 venv，D09）----
if [ "$SKIP_BASELINES" = "0" ]; then
  # RecBole 1.2.1 依赖 ray<=2.6.3，其轮子最高支持 cp311（2026-12-11 租用机实测）→ venv 钉 3.11
  # 判定按「全套依赖可导入且版本达标」而非「venv 存在」：半途或旧清单建的 venv（缺 pyarrow/
  # pandas 3.x 等）自动重建——run_recbole.py 需要 pyarrow 读 parquet 对账、pandas<2.1 防 CoW
  VENV_PROBE='import recbole, pyarrow, numpy, pandas; assert numpy.__version__ < "2" and pandas.__version__ < "2.1", (numpy.__version__, pandas.__version__)'
  if [ ! -x .venv-recbole/bin/python ] || ! .venv-recbole/bin/python -c "$VENV_PROBE" >/dev/null 2>&1; then
    echo "[baselines] 创建 RecBole 独立 venv（Python 3.11）..."
    rm -rf .venv-recbole
    uv venv --python 3.11 .venv-recbole
    # 版本钉死组合（2026-12-11 沙盒实测）：py3.11（ray<=2.6.3 无 cp312 轮子）+
    # numpy<2 / torch<2.3 / pandas<2.1（recbole 1.2.1 早于三者的破坏性变更；pandas3 的 CoW
    # 会静默废掉 recbole 的 chained inplace 赋值）+ pyarrow<15（新版要求 numpy≥2）
    uv pip install --python .venv-recbole/bin/python "recbole==1.2.1" "numpy<2" "torch>=2.0,<2.3" "pandas<2.1" "pyarrow<15"
  fi
  echo "[baselines] 运行 SASRec / BERT4Rec（CPU，数据量大时较久）..."
  PYTHONUNBUFFERED=1 uv run python -m src.pipeline.stages_cpu --only recbole_baselines
fi

# ---- 汇总 ----
echo ""
echo "==== CPU 阶段完成（$(date '+%F %T')）===="
echo "关键产物："
ls -la results/*.json 2>/dev/null | head -20 || true
echo ""
echo "数据集决策：$(cat results/decide_dataset.json 2>/dev/null | head -c 600 || echo '未生成，检查日志')"
echo ""
echo "下一步：切到 GPU 模式（开机后同目录执行）："
echo "  bash scripts/remote/run_gpu_all.sh"
