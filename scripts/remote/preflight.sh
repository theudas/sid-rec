#!/usr/bin/env bash
# 远程会话前置自检（PLAN.md 第四节 SOP 第 ② 步）。
# 在 A100 机器上执行：bash scripts/remote/preflight.sh [--with-vllm]
# 检查通过才允许跑一键入口脚本（红线 6：远程只跑本地冒烟过的逻辑）。
set -uo pipefail

FAIL=0
ok()   { echo "  [OK]   $1"; }
bad()  { echo "  [FAIL] $1"; FAIL=1; }

echo "== 1. GPU =="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || bad "nvidia-smi 执行失败"
  ok "GPU 可见"
else
  bad "nvidia-smi 不可用（无 GPU 或驱动异常）"
fi

echo "== 2. 磁盘（数据+模型预计 >80G）=="
FREE_GB=$(df -BG . 2>/dev/null | awk 'NR==2 {print $4}' | tr -d 'G')
if [ -n "${FREE_GB:-}" ] && [ "$FREE_GB" -ge 80 ]; then
  ok "剩余空间 ${FREE_GB}G"
else
  bad "剩余空间 ${FREE_GB:-?}G（建议 >=80G，不足请清理或换盘）"
fi

echo "== 3. 网络（HF 镜像 / GitHub）=="
hf_models_cached() {
  [ -x .venv/bin/python ] || return 1
  .venv/bin/python - <<'PY'
import sys
try:
    from huggingface_hub import snapshot_download
except Exception:
    sys.exit(1)
need = ["Qwen/Qwen3-Embedding-0.6B", "sentence-transformers/sentence-t5-base",
        "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-0.5B", "edobotta/rqvae-amazon-beauty"]
for m in need:
    try:
        snapshot_download(repo_id=m, local_files_only=True)
    except Exception:
        sys.exit(1)
sys.exit(0)
PY
}
if curl -sf --max-time 10 https://hf-mirror.com/api/models/Qwen/Qwen2.5-1.5B >/dev/null 2>&1; then
  ok "hf-mirror 可达"
elif hf_models_cached; then
  # 模型已在 CPU 阶段 prefetch 到本地缓存：GPU 阶段不需要联网（run_gpu_all.sh 会置 HF_HUB_OFFLINE=1）
  ok "hf-mirror 不可达，但 5 个模型均已本地缓存 → 离线可跑"
else
  bad "hf-mirror 不可达且模型未完整缓存（检查网络或换镜像）"
fi

echo "== 4. 代码版本 =="
if git rev-parse --short HEAD >/dev/null 2>&1; then
  ok "commit: $(git rev-parse --short HEAD) @ $(git branch --show-current)"
else
  bad "不是 git 仓库（代码未正确同步）"
fi

echo "== 5. Python 环境 =="
if command -v uv >/dev/null 2>&1; then
  ok "uv $(uv --version 2>/dev/null | head -1)"
else
  bad "uv 未安装：curl -LsSf https://astral.sh/uv/install.sh | sh"
fi

if [ "${1:-}" = "--with-vllm" ]; then
  echo "== 6. vLLM（GPU 阶段需要）=="
  if .venv/bin/python -c "import vllm" >/dev/null 2>&1; then
    ok "vllm 可导入：$(.venv/bin/python -c 'import vllm; print(vllm.__version__)')"
  else
    bad "vllm 不可导入（应执行：uv sync --group remote）"
  fi
fi

echo ""
if [ "$FAIL" -eq 0 ]; then
  echo "preflight 通过。建议在 tmux 中启动一键脚本，例如："
  echo "  tmux new -s gpu -d 'bash scripts/remote/run_gpu_all.sh --fast 2>&1 | tee logs_gpu.txt'"
else
  echo "preflight 未通过，修复后重试（不要带病开跑——省卡时红线）。"
  exit 1
fi
