#!/usr/bin/env bash
# =============================================================================
# sid-rec 一键启动（裸机可用：装环境 → 拉代码 → 装依赖 → 预检 → 起流水线）
#
# 用法（在租用机上）：
#   bash start.sh                       # CPU 阶段（默认）
#   bash start.sh gpu                   # GPU 阶段（默认 L40 档）
#   bash start.sh gpu a100_40g          # GPU 阶段（A100-40G 档；另有 a800_80g）
#   bash start.sh cpu --skip-baselines  # 跳过 RecBole 基线（挪到 GPU 阶段跑）
#
# 全新机器（啥都没装）：把本文件 scp 过去直接 bash start.sh，
# 自动装 tmux/git/curl/uv/Python 3.12/依赖，自动克隆仓库（REPO_URL 可覆盖）。
#
# 输出与断线：
#   - 进度实时打在本终端（tmux 附着模式），不用 tail 日志文件
#   - SSH 断线进程不死；回来重跑同一条命令自动接回现场
#   - 临时离开不中断：按 Ctrl-B 松开再按 D
#   - 中断后续跑：重跑同一条命令，已完成阶段自动跳过（marker 机制）
#
# 预检（排错前置，不让你猜）：
#   - 西湖数据门户不可达时，直接打印「在你自己电脑上执行」的解决命令
#   - HF 镜像可达性检查（不可达仅告警，fail-fast 拦在 GPU 计费之前）
# =============================================================================
set -euo pipefail

REPO_URL="${REPO_URL:-git@github.com:theudas/sid-rec.git}"
SESSION_CPU="sid-cpu"
SESSION_GPU="sid-gpu"

# 本脚本若在仓库内运行（常规情况）则直接用仓库目录，否则克隆到 SID_HOME（可用环境变量覆盖）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/pyproject.toml" ] && [ -d "$SCRIPT_DIR/.git" ]; then
  SID_HOME="$SCRIPT_DIR"
else
  SID_HOME="${SID_HOME:-$HOME/sid-rec}"
fi
SELF_MD5="$(md5sum "$0" 2>/dev/null | cut -d' ' -f1 || true)"

# ---- 参数解析 ----
PHASE="${1:-cpu}"
EXTRA=""
TIER="l40_48g"
for a in "${@:2}"; do
  case "$a" in
    --skip-baselines) EXTRA="--skip-baselines" ;;
    l40_48g|a100_40g|a800_80g) TIER="$a" ;;
    *) echo "未知参数：$a（gpu 档位 l40_48g/a100_40g/a800_80g；cpu 专用 --skip-baselines）"; exit 1 ;;
  esac
done
case "$PHASE" in
  cpu|gpu) ;;
  *) echo "用法：bash start.sh [cpu|gpu] [档位|参数]"; exit 1 ;;
esac

echo "==== sid-rec 一键启动（$PHASE）===="
echo "仓库目录：$SID_HOME"

# ---- 1/5 系统工具（缺失才装；需要 root 或 sudo）----
SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi
MISSING=""
for p in tmux git curl; do
  if ! command -v "$p" >/dev/null 2>&1; then MISSING="$MISSING $p"; fi
done
if [ -n "$MISSING" ]; then
  echo "[1/5] 安装系统工具：$MISSING"
  $SUDO apt-get update -qq
  $SUDO apt-get install -y $MISSING
fi

# ---- 2/5 官方 uv（固定 ~/.local/bin，规避 pyenv shim 劫持）----
export PATH="$HOME/.local/bin:$PATH"
if [ ! -x "$HOME/.local/bin/uv" ]; then
  echo "[2/5] 安装 uv（官方独立版）..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# ---- 3/5 代码（无则克隆，有则快进更新）----
if [ ! -d "$SID_HOME/.git" ]; then
  echo "[3/5] 克隆仓库 → $SID_HOME"
  git clone "$REPO_URL" "$SID_HOME"
else
  echo "[3/5] 更新代码 ..."
  git -C "$SID_HOME" pull --ff-only || {
    echo "     git pull 失败：本地有改动或历史分叉。"
    echo "     本地改动不需要保留的话：git -C $SID_HOME stash && 重跑 bash start.sh"
    exit 1
  }
fi
# bash 是逐块读脚本的：仓库更新可能改了 start.sh 自身 → 切到仓库内最新版重跑（防串档）
if [ -f "$SID_HOME/start.sh" ]; then
  REPO_MD5="$(md5sum "$SID_HOME/start.sh" 2>/dev/null | cut -d' ' -f1 || true)"
  if [ "$SCRIPT_DIR" != "$SID_HOME" ] || [ "$SELF_MD5" != "$REPO_MD5" ]; then
    echo "[3/5] start.sh 有更新，切换到仓库版本重跑 ..."
    exec bash "$SID_HOME/start.sh" "$@"
  fi
fi

cd "$SID_HOME"

# ---- 4/5 Python 3.12 + 依赖（uv 托管，不碰系统 python）----
echo "[4/5] Python 3.12 + 依赖（uv sync，已装则秒过）..."
uv python install 3.12
uv sync --group dev
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

# ---- 5/5 预检 + 启动 ----
probe() {  # probe <url>：浏览器 UA 探测；通返回 0（西湖门户拦截无 UA 请求，故必带）
  "$SID_HOME/.venv/bin/python" - "$1" <<'PYEOF'
import sys, urllib.request
url = sys.argv[1]
ua = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:120.0) Gecko/20100101 Firefox/120.0"}
try:
    r = urllib.request.urlopen(urllib.request.Request(url, headers=ua), timeout=20)
    print(f"  OK（HTTP {r.status}）")
except Exception as e:
    print(f"  不可达：{e}")
    sys.exit(1)
PYEOF
}

if [ "$PHASE" = "cpu" ] && [ ! -s "data/raw/microlens_1m/pairs.csv" ]; then
  echo "[5/5] 预检：西湖数据门户 ..."
  if ! probe "https://recsys.westlake.edu.cn/MicroLens-1M-Dataset/MicroLens-1M_title.csv"; then
    cat <<EOF

  诊断：租用机 IP 段被门户反爬拦截（与代码无关，加 UA 也绕不过）。
  解决（在你自己的电脑上执行，<服务器> 换成这台机器的地址）：

    curl -L -A 'Mozilla/5.0' -o MicroLens-1M_pairs.csv  'https://recsys.westlake.edu.cn/MicroLens-1M-Dataset/MicroLens-1M_pairs.csv'
    curl -L -A 'Mozilla/5.0' -o MicroLens-1M_title.csv 'https://recsys.westlake.edu.cn/MicroLens-1M-Dataset/MicroLens-1M_title.csv'
    ssh <服务器> 'mkdir -p $SID_HOME/data/raw/microlens_1m'
    scp MicroLens-1M_pairs.csv  <服务器>:$SID_HOME/data/raw/microlens_1m/pairs.csv
    scp MicroLens-1M_title.csv <服务器>:$SID_HOME/data/raw/microlens_1m/title.csv

  （落盘名必须是 pairs.csv / title.csv）传完后重跑：bash start.sh
EOF
    exit 1
  fi
fi
echo "[5/5] 预检：HF 镜像 ..."
if probe "https://hf-mirror.com" >/dev/null 2>&1; then
  echo "  OK $HF_ENDPOINT"
else
  echo "  ! HF 镜像暂不可达（先继续；模型预取若失败会明确报错，拦在 GPU 计费之前）"
fi

if [ "$PHASE" = "gpu" ]; then
  command -v nvidia-smi >/dev/null 2>&1 || { echo "× 本机无 GPU（nvidia-smi 不存在）——确认租用机已切到 GPU 模式再跑"; exit 1; }
fi

if [ "$PHASE" = "cpu" ]; then
  SCRIPT="scripts/remote/run_cpu_prep.sh"; LOG="logs_cpu.txt"; SESSION="$SESSION_CPU"
else
  case "$TIER" in
    l40_48g)  SCRIPT="scripts/remote/run_l40_48g.sh" ;;
    a100_40g) SCRIPT="scripts/remote/run_a100_40g.sh" ;;
    a800_80g) SCRIPT="scripts/remote/run_a800_80g.sh" ;;
  esac
  LOG="logs_gpu.txt"; SESSION="$SESSION_GPU"
fi

echo ""
echo "==== 启动 $PHASE 阶段（$(date '+%F %T')，日志 $LOG）===="
echo "  输出实时显示在本终端；SSH 断线进程不死（回来重跑 bash start.sh 接回）"
echo "  临时离开不中断：按 Ctrl-B 松开再按 D"
echo ""

FINISHED=yes
if [ -n "${TMUX:-}" ]; then
  # 已在 tmux 内：直接前台跑（外层会话已提供断线保护）
  if bash "$SCRIPT" $EXTRA 2>&1 | tee "$LOG"; then
    :
  else
    echo "× 阶段失败（退出码 $?）；日志末 50 行："
    tail -50 "$LOG"
    exit 1
  fi
elif tmux new -A -s "$SESSION" "cd '$SID_HOME' && bash '$SCRIPT' $EXTRA 2>&1 | tee '$LOG'"; then
  # 附着返回 = 任务完成（会话消失）或用户脱离（会话还在）
  if tmux has-session -t "$SESSION" 2>/dev/null; then FINISHED=no; fi
else
  FINISHED=no
fi

echo ""
if [ "$FINISHED" = "no" ]; then
  echo "（已脱离会话，任务仍在后台跑；回来后重跑 bash start.sh 接回现场）"
elif [ "$PHASE" = "cpu" ]; then
  echo "==== CPU 阶段会话结束 ===="
  # 完成判定按 marker（而非单个 json 文件）：--skip-baselines 时期望 4 个，否则 5 个
  EXPECT="download_all prep_and_stats decide_dataset prefetch_models"
  if [ "$EXTRA" != "--skip-baselines" ]; then EXPECT="$EXPECT recbole_baselines"; fi
  MISSING=""
  for s in $EXPECT; do
    if [ ! -f "results/stages/$s.done" ]; then MISSING="$MISSING $s"; fi
  done
  if [ -z "$MISSING" ] && [ -f results/decide_dataset.json ]; then
    echo "数据集决策："; head -c 400 results/decide_dataset.json; echo ""
  else
    echo "× 未完成的阶段：$MISSING；$LOG 末 40 行："
    echo "--------------------------------------------------"
    tail -40 "$LOG" || true
    echo "--------------------------------------------------"
    echo "修复后重跑：bash start.sh（已完成阶段自动跳过）"
  fi
  echo "下一步：租用机切 GPU 模式后运行 bash start.sh gpu"
else
  echo "==== GPU 阶段会话结束 ===="
  if [ -f results/master_table.md ]; then
    echo "主表："; head -20 results/master_table.md
  else
    echo "× 主表未生成（流水线中途失败）；$LOG 末 40 行："
    echo "--------------------------------------------------"
    tail -40 "$LOG" || true
    echo "--------------------------------------------------"
    echo "修复后重跑：bash start.sh gpu（已完成阶段自动跳过）"
  fi
  echo "指标产物："; ls results/*.json 2>/dev/null | tail -10 || true
  echo "完整日志：$LOG"
fi
