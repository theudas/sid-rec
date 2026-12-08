# 事实核查报告

生成时间：2026-12-08 23:10:32（自动生成，scripts/fact_check.sh）

说明：核查蓝图第 13 节资源索引的承重断言。fail = 需要人工跟进并更新 PLAN.md 风险看板。

## GitHub 仓库
| 仓库 | 角色 | 状态 | 快照（star/最后 push/license） |
|---|---|---|---|
| `EdoardoBotta/RQ-VAE-Recommender` | W1 协议锚点（TIGER 系复现 + Beauty checkpoint） | OK | ★861 / push 2026-11-29T23:29:19Z / MIT / archived=False |
| `AkaliKong/MiniOneRec` | SFT/GRPO 配方参考（Qwen2.5 单卡路线） | OK | ★2005 / push 2026-11-06T10:51:07Z / Apache-2.0 / archived=False |
| `Kuaishou-OneRec/OpenOneRec` | 官方开源参照系 | OK | ★993 / push 2026-05-18T06:23:44Z / ? / archived=False |
| `snap-research/GRID` | LLM embedding→量化→生成式推荐全流程参考 | OK | ★775 / push 2025-10-15T21:37:23Z / NOASSERTION / archived=False |
| `RUCAIBox/RecBole` | SASRec/BERT4Rec 基线 | OK | ★4635 / push 2026-11-23T12:51:41Z / MIT / archived=False |
| `westlake-repl/MicroLens` | 主数据集候选 A | OK | ★317 / push 2026-03-19T13:25:17Z / ? / archived=False |
| `chongminggao/KuaiRand` | 主数据集候选 B | OK | ★191 / push 2026-01-06T17:41:04Z / CC-BY-SA-4.0 / archived=False |

## HuggingFace checkpoint（经 hf-mirror）
| 模型 | 角色 | 状态 | 备注 |
|---|---|---|---|
| HF `edobotta/rqvae-amazon-beauty` | Beauty 锚点 RQ-VAE checkpoint | OK | downloads=50 |
| HF `Qwen/Qwen3-Embedding-0.6B` | 主线内容编码器 | OK | downloads=4953372 |
| HF `Qwen/Qwen2.5-1.5B` | SFT 主力骨干 | OK | downloads=465400 |
| HF `Qwen/Qwen2.5-0.5B` | scaling 消融骨干 | OK | downloads=1337187 |

## README 细节抽查
- OK：EdoardoBotta 硬件需求描述存在（关键词 'GPU' 出现 1 次）
- OK：EdoardoBotta 冲突/dedup 处理描述存在（关键词 'collis' 出现 3 次）
- OK：MiniOneRec GRPO 章节存在（关键词 'GRPO' 出现 2 次）
- OK：MiniOneRec 硬件口径存在（关键词 'A100' 出现 2 次）

## 数据集规模（README 表格抽查）
- OK：MicroLens-100K 子集说明存在（关键词 'MicroLens-100K' 出现 6 次）
- OK：KuaiRand-27K 说明存在（关键词 '27K' 出现 20 次）

> 注意：README 中的规模数字最终以 W1 下载实测统计为准（PLAN.md D03）。
