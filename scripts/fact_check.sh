#!/usr/bin/env bash
# 事实核查：把规划期（2026-12-08）无法在线核实的断言补上。
# 输出 reports/fact_check.md。全部只读 GET，无副作用。
# 用法：bash scripts/fact_check.sh
set -uo pipefail

OUT="reports/fact_check.md"
mkdir -p reports
TS=$(date '+%Y-%m-%d %H:%M:%S')
{
  echo "# 事实核查报告"
  echo ""
  echo "生成时间：${TS}（自动生成，scripts/fact_check.sh）"
  echo ""
  echo "说明：核查蓝图第 13 节资源索引的承重断言。fail = 需要人工跟进并更新 PLAN.md 风险看板。"
  echo ""
} > "$OUT"

GITHUB_API="https://api.github.com"
HF_API="https://hf-mirror.com/api"   # huggingface.co 直连被 DNS 污染，走镜像
TIMEOUT=15

check_repo() {  # $1=owner/repo $2=期望描述
  local repo="$1" desc="$2"
  local body
  body=$(curl -sf --max-time "$TIMEOUT" "$GITHUB_API/repos/$repo") || body=""
  if [ -z "$body" ]; then
    echo "| \`$repo\` | $desc | **FAIL**（API 不可达或仓库不存在） | - |" >> "$OUT"
    return
  fi
  local stars pushed license archived
  stars=$(echo "$body" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['stargazers_count'])" 2>/dev/null || echo "?")
  pushed=$(echo "$body" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['pushed_at'])" 2>/dev/null || echo "?")
  license=$(echo "$body" | python3 -c "import json,sys; d=json.load(sys.stdin); print((d.get('license') or {}).get('spdx_id','?'))" 2>/dev/null || echo "?")
  archived=$(echo "$body" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['archived'])" 2>/dev/null || echo "?")
  echo "| \`$repo\` | $desc | OK | ★$stars / push $pushed / $license / archived=$archived |" >> "$OUT"
}

check_hf_model() {  # $1=model id $2=期望描述
  local mid="$1" desc="$2"
  local body
  body=$(curl -sf --max-time "$TIMEOUT" "$HF_API/models/$1") || body=""
  if [ -z "$body" ]; then
    echo "| HF \`$1\` | $desc | **FAIL**（镜像不可达或模型不存在） | - |" >> "$OUT"
  else
    local downloads
    downloads=$(echo "$body" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('downloads','?'))" 2>/dev/null || echo "?")
    echo "| HF \`$1\` | $desc | OK | downloads=$downloads |" >> "$OUT"
  fi
}

echo "## GitHub 仓库" >> "$OUT"
echo "| 仓库 | 角色 | 状态 | 快照（star/最后 push/license） |" >> "$OUT"
echo "|---|---|---|---|" >> "$OUT"
check_repo "EdoardoBotta/RQ-VAE-Recommender" "W1 协议锚点（TIGER 系复现 + Beauty checkpoint）"
check_repo "AkaliKong/MiniOneRec" "SFT/GRPO 配方参考（Qwen2.5 单卡路线）"
check_repo "Kuaishou-OneRec/OpenOneRec" "官方开源参照系"
check_repo "snap-research/GRID" "LLM embedding→量化→生成式推荐全流程参考"
check_repo "RUCAIBox/RecBole" "SASRec/BERT4Rec 基线"
check_repo "westlake-repl/MicroLens" "主数据集候选 A"
check_repo "chongminggao/KuaiRand" "主数据集候选 B"
echo "" >> "$OUT"

echo "## HuggingFace checkpoint（经 hf-mirror）" >> "$OUT"
echo "| 模型 | 角色 | 状态 | 备注 |" >> "$OUT"
echo "|---|---|---|---|" >> "$OUT"
check_hf_model "edobotta/rqvae-amazon-beauty" "Beauty 锚点 RQ-VAE checkpoint"
check_hf_model "Qwen/Qwen3-Embedding-0.6B" "主线内容编码器"
check_hf_model "Qwen/Qwen2.5-1.5B" "SFT 主力骨干"
check_hf_model "Qwen/Qwen2.5-0.5B" "scaling 消融骨干"
echo "" >> "$OUT"

# README 关键细节抽查（raw.githubusercontent 走 WebFetch 之外的第二通道）
echo "## README 细节抽查" >> "$OUT"
probe_raw() {  # $1=repo $2=path $3=关键词 $4=描述
  local content
  content=$(curl -sfL --max-time "$TIMEOUT" "https://raw.githubusercontent.com/$1/main/$2" 2>/dev/null || \
            curl -sfL --max-time "$TIMEOUT" "https://raw.githubusercontent.com/$1/master/$2" 2>/dev/null || echo "")
  if [ -z "$content" ]; then
    echo "- **FAIL**：$4（README 抓取失败）" >> "$OUT"
  else
    local hits
    hits=$(echo "$content" | grep -i -c "$3" || true)
    echo "- OK：$4（关键词 '$3' 出现 $hits 次）" >> "$OUT"
  fi
}
probe_raw "EdoardoBotta/RQ-VAE-Recommender" "README.md" "GPU" "EdoardoBotta 硬件需求描述存在"
probe_raw "EdoardoBotta/RQ-VAE-Recommender" "README.md" "collis" "EdoardoBotta 冲突/dedup 处理描述存在"
probe_raw "AkaliKong/MiniOneRec" "README.md" "GRPO" "MiniOneRec GRPO 章节存在"
probe_raw "AkaliKong/MiniOneRec" "README.md" "A100" "MiniOneRec 硬件口径存在"
echo "" >> "$OUT"
echo "## 数据集规模（README 表格抽查）" >> "$OUT"
probe_raw "westlake-repl/MicroLens" "README.md" "MicroLens-100K" "MicroLens-100K 子集说明存在"
probe_raw "chongminggao/KuaiRand" "README.md" "27K" "KuaiRand-27K 说明存在"
echo "" >> "$OUT"
echo "> 注意：README 中的规模数字最终以 W1 下载实测统计为准（PLAN.md D03）。" >> "$OUT"

echo ""
echo "核查完成 → $OUT"
