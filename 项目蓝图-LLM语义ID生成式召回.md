# 项目蓝图：基于 LLM 语义 ID 的生成式召回系统（sid-rec）

**定位**：单卡 A100 · 独立完成 · 开源
**版本**：v1.2（2026-12-10）
**用途**：本文件是项目的唯一事实来源（single source of truth），执行中的所有决策与变更记录在末尾「变更日志」，执行进度与决策细节见 `PLAN.md`。

---

## 0. 一句话定位

以 Qwen3-Embedding 编码短视频内容 → RQ-VAE 量化为层级语义 ID（推荐大模型的 tokenizer）→ Qwen2.5-1.5B SFT 自回归生成下一个 item 的语义 ID（生成式召回）→ trie 约束 beam 解码 → GRPO 偏好对齐；以「冷启动分桶 + 全量排序协议 + 五组消融」为核心评测。

这是快手 OneRec / 抖音 GEAR 技术路线的单卡微缩全流程（tokenizer → 生成 → 对齐），直接支撑「召回/检索背景 → 推荐大模型」的求职叙事，对口字节抖音 Data 团队（推荐系统 + LLM + 内容理解三个 JD 关键词全覆盖）。

---

## 1. 立项依据

### 1.1 技术脉络（工业界已验证的路线）

| 工作 | 出处 | 与本项目的关系 |
|---|---|---|
| DSI（生成式检索开山） | arXiv:2202.06991，Google，NeurIPS 2022 | 「query→docid 生成」范式源头 |
| **TIGER**（生成式推荐开山） | arXiv:2305.05065，Google，NeurIPS 2023 | 本项目主架构：RQ-VAE 语义 ID + seq2seq 生成；冷启动是其核心卖点 |
| HSTU（Meta 生成式推荐器） | arXiv:2402.17152，ICML 2024 | 「推荐=序列转导」+ scaling law 依据；官方 repo 可作对照 |
| OneRec V1/V2（快手，已上线） | arXiv:2502.18965 / 2506.13695 / 2508.20900 | 工业标杆：V1 watch-time +1.6%；V2 8B、计算 -94%；含 GRPO/DPO 对齐 |
| OpenOneRec（快手开源） | arXiv:2512.24762 | 2026-01 官方开源 1.7B/8B 基础模型 + 数据 + RecIF-Bench，可作参照系（刚开源，稀缺） |
| **GEAR（抖音，已上线）** | arXiv:2609.39327 | **目标团队自己的生成式端到端广告检索**（BasisVQ 解决码本坍塌/物品冲突）——最直接的对口立项证据 |
| DME（抖音多模态 embedding） | arXiv:2608.02148 | 目标团队内容 embedding 技术报告，支撑十亿级索引 |
| MiniOneRec（开源简化 OneRec） | arXiv:2510.24431 | 本项目 SFT + GRPO 阶段的直接参考实现（社区已验证单卡可行） |
| LLM2Rec（LLM-as-embedding-for-Rec） | arXiv:2506.21579，KDD 2025 | LLM embedding 融合语义与协同信号的代表作（扩展阅读） |

### 1.2 检索技能 → 推荐大模型的逐组件映射（面试叙事核心）

| 检索/召回侧技能 | 本项目对应组件 | 推荐大模型术语 |
|---|---|---|
| 内容 embedding | Qwen3-Embedding 编码标题/封面文本 | tokenizer 前置 |
| 向量量化 / 索引 | RQ-VAE 残差量化 → 层级语义 ID | tokenizer（词表） |
| beam search 检索 | trie 约束 beam 解码生成合法 item | 解码器 |
| 召回评测（Recall@k） | all-rank 协议 + 冷启动分桶 | 离线评测 |
| 对齐 / 蒸馏思想 | GRPO rank-aware 奖励 | 后训练 |

### 1.3 为什么是这个形态（各方案取长补短）

- 纯 TIGER 复现：无 LLM 训练成分，覆盖不了 JD 的「LLM」关键词
- 纯 LLM embedding 双塔召回：判别式，缺「生成式」主线，回应不了 HR 连接点
- 纯 MiniOneRec 复现：复现味重，缺内容理解与冷启动分析深度
- **本项目 = 第二项的前端（LLM 内容编码）+ 第三项的中端（Qwen SFT + GRPO）+ 第一项的评测纪律（协议 + 消融）**

---

## 2. 系统架构

```
┌───────────────────────────────────────────────┐
│ ① 内容编码层                                   │
│   短视频 item（标题 + 封面 OCR/可用文本）        │
│   → Qwen3-Embedding-0.6B（vLLM 批量推理）       │
│   → 连续向量（MRL 可截断维度）                   │
└───────────────────────┬───────────────────────┘
                        ▼
┌───────────────────────────────────────────────┐
│ ② 语义 ID 层（推荐大模型的 tokenizer）           │
│   RQ-VAE 残差量化（L 层 × K 码字）               │
│   + 冲突诊断（码本利用率 / 冲突率 / 前缀扇出）     │
│   + dedup token 保证 item 唯一                  │
└───────────────────────┬───────────────────────┘
                        ▼
┌───────────────────────────────────────────────┐
│ ③ 生成式召回层                                  │
│   用户行为序列（语义 ID 化）+ 指令模板            │
│   → Qwen2.5-1.5B 全参 SFT                      │
│   → 自回归生成下一个 item 的语义 ID               │
└───────────────────────┬───────────────────────┘
                        ▼
┌───────────────────────────────────────────────┐
│ ④ 约束解码层                                   │
│   trie / 前缀树 + beam search                  │
│   → 仅生成合法 item（合法率必须 100%）            │
└───────────────────────┬───────────────────────┘
                        ▼
┌───────────────────────────────────────────────┐
│ ⑤ 对齐层（W6）                                 │
│   GRPO：beam-50 取 top-16 为一个 group           │
│   奖励 = binary 正确性 + rank-aware 惩罚 + 格式   │
│   监控 reward / KL / entropy / length 四条曲线    │
└───────────────────────┬───────────────────────┘
                        ▼
┌───────────────────────────────────────────────┐
│ ⑥ 评测层（区分度核心）                            │
│   all-rank 全量排序 · SASRec/BERT4Rec 基线       │
│   冷启动分桶（0 / 1-9 / 10-99 / ≥100 交互）       │
│   五组消融（A1-A5，见第 6 节）                    │
└───────────────────────────────────────────────┘
```

---

## 3. 算力与模型方案（单卡 A100 80G）

| 组件 | 模型 | 显存估算 | 说明 |
|---|---|---|---|
| 内容编码 | Qwen3-Embedding-0.6B | <5G | vLLM 批量推理；支持 MRL 截断维度 |
| 语义 ID | RQ-VAE（自实现，参考开源实现） | <2G | 输入维度 = embedding 维度 |
| 生成骨干（主力） | **Qwen2.5-1.5B 全参 SFT** | ~25-35G | bf16 + AdamW + 激活；80G 富余 |
| 生成骨干（scaling 消融） | Qwen2.5-0.5B | ~12G | 与 1.5B 对照，撑起 A5 消融 |
| GRPO | 0.5B / 1.5B | 30-50G | policy + ref model + 生成开销 |
| 可选（不承诺） | Qwen2.5-7B LoRA | ~40G | 仅当前面全部顺利 |

说明：
- trie 常驻 CPU 内存（数十万 item 规模毫无压力），不占显存
- 相比 4090 方案的两处升级：主力骨干 0.5B→1.5B；GRPO 从「可选」升级为正式模块（W6）
- 机型适配（2026-12-11，PLAN.md D17）：三卡（A800/A100 sm_80、L40 sm_89）均原生支持 bf16/vLLM/SDPA，代码零改动，按卡选机型入口脚本（A800-80G 基准 / A100-40G 降 batch 保有效 batch / L40-48G GRPO 预防性 checkpointing）。SFT 主线 25-35G：48/80G 可容，40G 卡降 batch；GRPO 30-50G 为 <80G 卡唯一贴脸点，配置级降档（`gradient_checkpointing` 开关，默认关=行为不变）

---

## 4. 数据方案

### 4.1 主数据集（决策已由 CPU 阶段脚本按以下标准自动执行，实测记录入 PLAN.md D12）

| 优先级 | 候选 | 规模（2026-12-09 实测） | 特点 | 风险 |
|---|---|---|---|---|
| A：MicroLens-1M | 交互 ~100 万 + 中文标题（pairs.csv 240MB + title.csv 8MB，西湖门户直连） | 短视频域、中文原文标题 | 分发服务器偶发限速 |
| B：MicroLens-100K | 交互 ~10 万 + 英文标题（18MB + 1MB） | 同域小子集 | 英文标题为翻译版 |
| C：KuaiRand-Pure | 随机曝光日志 + caption（zenodo 45MB） | 快手域 | caption 覆盖率低，须实测 |

**选择标准**（`src/data/stats.py` 自动判定）：用户数 ≥1 万 · item 池 1 万–50 万 · 滤波后平均每用户交互 ≥5（密度）· 文本平均长度 ≥10。全部下载实测后按优先级取首个全过的候选；无全过者取违规最少并人工复核（记录进决策日志）。

### 4.2 协议锚点（必做，不二选）

**Amazon Beauty**：用 EdoardoBotta/RQ-VAE-Recommender（含现成 RQ-VAE checkpoint `edobotta/rqvae-amazon-beauty`）在 W1 完整跑一遍 embedding→RQ-VAE→生成召回→评测，**对齐社区公开指标**。作用：验证自家评测协议没有 bug，为短视频数据上的数字建立可信度。这也是面试可讲的方法论动作。

### 4.3 切分与冷启动定义

- 切分：按时间 leave-one-out（每用户最后 1 次交互为测试、倒数第 2 为验证）；**严禁随机切分（时间泄漏）**
- 冷启动分桶（按 item 在训练集的交互数）：
  - `0`：纯冷启动（只出现在测试集）
  - `1-9`：长尾
  - `10-99`：中频
  - `≥100`：头部
  - 每桶报告 Recall@10 与桶内样本量；「语义 ID 缓解冷启动」的核心证据就在 `0` 桶和 `1-9` 桶
- 文本语言以中文为主 → Qwen3-Embedding 多语言能力覆盖；清洗规则与 tokenizer 版本记录在 config

---

## 5. 执行计划（W0–W6 里程碑，含验收标准）

**执行形态**（v1.2 起）：本地开发全程 CPU 冒烟验证（红线：远程只跑本地验证过的逻辑）；远程交付为两个一键脚本——`scripts/remote/run_cpu_prep.sh`（CPU 模式：数据下载/预处理/自动决策/模型预下载/RecBole 基线）+ `scripts/remote/run_gpu_all.sh`（GPU 模式：锚点→编码→SID→SFT→消融→GRPO→主表）。阶段间 marker 断点续跑；双预算档：完整档 `configs/pipeline.yaml` 与快速档 `--fast`（约 4-5 GPU 小时，见 PLAN.md D14）。里程碑 W0-W6 是开发阶段划分，不含时间承诺。

### W0：环境与地基
- 环境：Python 3.10+、PyTorch、transformers、flash-attn、vLLM、RecBole（独立 env，版本固定）
- 下载：Qwen3-Embedding-0.6B、Qwen2.5-0.5B/1.5B、Amazon Beauty 处理脚本、候选数据集
- 跑通 EdoardoBotta 仓库 README 示例
- **验收**：依赖全部 import 通过；示例端到端跑通

### W1：协议锚点 + 主数据集决策
- (a) Amazon Beauty 全流水线（embedding→RQ-VAE→生成召回→评测），对齐社区数字
- (b) MicroLens-100K / KuaiRand 统计（用户数、item 数、交互数、文本长度分布），定主数据集
- **验收**：Beauty 指标与社区公开值同数量级且差距可解释（±20% 内）；主数据集决策入变更日志

### W2：语义 ID 层（主数据集）
- 清洗 → Qwen3-Embedding 全量编码（vLLM）→ RQ-VAE 训练（初扫 L∈{2,3,4}、K∈{256,1024}）→ 语义 ID 表 + dedup → 冲突诊断（码本利用率、full-code 冲突率、前缀扇出，参考 SIDInspector 指标体系）
- **验收**：冲突率→0；码本利用率报告；诊断一页纸（这一页是面试素材）

### W3：生成式召回层
- 序列构造（用户历史语义 ID + 指令模板）→ Qwen2.5-1.5B 全参 SFT → trie 约束 beam 解码（beam ∈ {5,10,20}）
- **验收**：生成合法率 100%；loss 曲线正常收敛；验证集 Recall@10 出初值

### W4：基线 + 主实验
- RecBole 跑 SASRec / BERT4Rec（与本项目同一份数据切分，all-rank 协议）；Qwen2.5-0.5B 对照（scaling）
- **验收**：主表完整（Recall@{5,10,20}、NDCG@{5,10,20}、合法率、ILD），主实验 ≥3 seed 报均值±std 或 bootstrap 95% CI

### W5：冷启动分桶 + 五组消融
- 分桶评测 + 消融 A1–A5（见第 6 节）
- **验收**：消融表完整，每组一个结论句（能写成「X 带来 +Y%，机制是 Z」的形式）

### W6：GRPO + 开源
- GRPO（见第 7 节）；技术报告；README（一键复现主表）；结果表与训练曲线整理
- **验收**：GRPO 相对 SFT 的 Δ 如实报告（正负都要分析）；仓库可复现

---

## 6. 评测协议（区分度的核心）

- **all-rank 全量排序**：对全库 item 排序计算指标，不用随机采样负例（采样指标系统性偏差，依据 KDD 2020《On Sampled Metrics for Item Recommendation》arXiv:1912.02263）——这是评测协议的面试红线
- 基线：SASRec、BERT4Rec（RecBole 实现，公认）；时间允许加 GRU4Rec / ID 双塔
- 指标：Recall@{5,10,20}、NDCG@{5,10,20}、生成合法率、ILD（列表内多样性）
- 延迟：约束解码单次生成 P50/P99（成本视角，面试常问）
- **五组消融**：
  - A1 语义 ID vs 随机 ID（核心：语义 ID 的价值证明）
  - A2 Qwen3-Embedding vs SentenceT5（LLM 编码增益）
  - A3 码本 (L,K) 扫描：收益 vs 冲突率曲线
  - A4 beam 宽度：召回 vs 多样性 vs 延迟 trade-off
  - A5 0.5B vs 1.5B：scaling 方向性（有富余可加 7B-LoRA 一个点）
- 统计规范：主实验 ≥3 seed 或 bootstrap CI；所有数字可从「config + git commit + 数据版本」复现

## 7. GRPO 对齐设计（W6）

- 框架：TRL GRPOTrainer（单卡友好、自定义奖励，见 PLAN.md D07/D13）；超参参考 MiniOneRec 配方
- 奖励：`r = 1[completion==目标SID] + 0.2·合法格式 − 0.5·非法SID − 0.01·超长`（rollout 不加 trie 约束——trl 对约束透传无稳定保证，SFT 后合法形态已近 100%，奖励项可纠偏；约束解码保留在评测侧，合法率仍 100%）
- KL 系数 0.01 起步；记录 reward / KL / entropy / response length 四条曲线（正好呼应后训练方向面试考点：熵坍塌、reward hacking 的识别与处置）
- 失败预案：GRPO 不稳（KL 爆、reward 崩）→ 降 lr / 回滚 checkpoint / 缩小 group；**主线成果已完整，GRPO 失败不影响项目交付**

## 8. 实验记录规范

- 每个 run 记录：config + git commit hash + 数据版本 + 结果 CSV
- 一张主表贯穿始终，新实验只增行不改史
- 失败实验也记录（「我踩过什么坑、怎么定位的」是面试最值钱的素材）

---

## 9. 简历最终写法（数字以实测替换，不可编造）

> **基于 LLM 语义 ID 的生成式召回系统**（独立完成，单卡 A100）：以 Qwen3-Embedding 编码短视频内容，经 RQ-VAE 量化为层级语义 ID（冲突率降至 0，码本利用率 X%）；Qwen2.5-1.5B 全参 SFT + trie 约束 beam 解码实现生成式召回，〔主数据集〕全量排序协议下 Recall@10 较 SASRec 基线 +X%；**冷启动 item（训练期交互<10）切片提升 X×**（语义 ID 内容共享 codeword 效应）；消融：LLM embedding vs SentenceT5 +X%、语义 ID vs 随机 ID +Y%、码本规模与 beam-多样性的 trade-off 曲线；GRPO rank-aware 奖励相对 SFT 再 +Z%；代码与训练报告开源（附链接）。

---

## 10. 面试 Q&A 映射（做项目前先看，围绕这些设计实验）

| 真题（来源） | 本项目中的答案位置 |
|---|---|
| 「做生成式召回应该对模型结构怎么修改」（字节） | 整个 ③④ 层：序列化 + 自回归 + 约束解码 |
| 「讲一下最近很火的 OneRec」（美团） | 做过其开源简化路线，能讲 tokenizer/SFT/GRPO 每层取舍 |
| 「语义 ID 为什么缓解冷启动」（字节/美团） | 冷启动分桶实验结论 |
| 「码本坍塌 / ID 冲突怎么办」（字节系） | ②层诊断流水线 + 抖音 GEAR BasisVQ（主动提及是亮点） |
| 「怎么判断学到的 embedding 好不好」（小红书） | A2 消融 + 分桶评测 |
| 「全量 vs 采样评测差异」（通用） | 评测协议章节 + KDD 2020 论文 |
| 「负采样 / 假负样本」（美团/字节） | 生成式范式天然规避负采样（这本身是可讲的对比点） |
| 「生成式召回 vs 双塔 ANN 的 trade-off」（通用） | A4 消融 + 延迟数据 |

## 11. 风险与降级路径

| 风险 | 信号 | 降级动作 |
|---|---|---|
| SFT 效果差 | 验证集 Recall 远低于基线 | ① 检查语义 ID 质量（t-SNE 可视化聚类）② 换 T5 骨干对照 ③ 转双塔 LLM embedding 召回（前端全部保留，冷启动故事不变） |
| RQ-VAE 码本坍塌 | 码本利用率 <20% | warm restart、EMA、降 K；讲得出 GEAR BasisVQ 的解法即可 |
| 约束解码拖慢评测 | all-rank 评测过慢 | trie 换 marisa-trie/FST；beam 分批 |
| GRPO 不稳 | KL 爆 / reward 崩 | 只报 SFT 主线，GRPO 写进「尝试与分析」 |
| 数据集文本太稀 | 平均文本 <10 词 | 拼接标题 + 封面 OCR；或切换 KuaiRand |

## 12. 红线（不可触碰）

1. 评测必须 all-rank，禁随机采样负例
2. 禁随机切分（时间泄漏）
3. 简历数字必须实测可复现（config + commit + seed）
4. 评测集与训练数据不得重叠（去重检查入 W2 管线）
5. GRPO 失败不硬吹（如实报告 + 分析）

## 13. 资源索引（调研于 2026-12-08，使用前复核最新状态）

**仓库**
- EdoardoBotta/RQ-VAE-Recommender（TIGER 系最完整可复现实现；Beauty 标准配置 8G 显存；HF 有现成 checkpoint）— https://github.com/EdoardoBotta/RQ-VAE-Recommender
- AkaliKong/MiniOneRec（OneRec 开源简化：RQ-VAE → Qwen SFT → GRPO；社区已验证单卡 0.5B/1.5B）— https://github.com/AkaliKong/MiniOneRec
- Kuaishou-OneRec/OpenOneRec（官方开源 1.7B/8B + 数据 + RecIF-Bench）— https://github.com/Kuaishou-OneRec/OpenOneRec
- meta-recsys/generative-recommenders（HSTU 官方；公开实验 24G+ 显存可跑）— https://github.com/meta-recsys/generative-recommenders
- snap-research/GRID（LLM embedding → RQ 量化 → 生成式推荐全流程参考）— https://github.com/snap-research/GRID
- RUCAIBox/RecBole（SASRec/BERT4Rec 基线公认实现）— https://github.com/RUCAIBox/RecBole
- QwenLM/Qwen3-Embedding — https://github.com/QwenLM/Qwen3-Embedding

**数据集**
- MicroLens（短视频，全量约 1760 万交互/3.5 万用户/100 万视频【2026-12-10 修正，原调研快照的"10 亿交互"系误录】；主线用 1M 子集，下载门户 https://recsys.westlake.edu.cn/ ）— https://github.com/westlake-repl/MicroLens
- KuaiRand（Pure 版 45MB，zenodo）— https://github.com/chongminggao/KuaiRand ；KuaiRec — https://github.com/chongminggao/KuaiRec
- Amazon Reviews 2023（Beauty/Sports/Toys 处理脚本；锚点用 EdoardoBotta 自带 5-core Beauty）— https://github.com/hyp1231/AmazonReviews2023

**论文**
- TIGER arXiv:2305.05065 ｜ DSI arXiv:2202.06991 ｜ HSTU arXiv:2402.17152
- OneRec：arXiv:2502.18965（V1）/ 2506.13695（技术报告）/ 2508.20900（V2）；OpenOneRec arXiv:2512.24762
- GEAR（抖音）arXiv:2609.39327 ｜ DME（抖音）arXiv:2608.02148 ｜ MiniOneRec arXiv:2510.24431
- Qwen3-Embedding arXiv:2506.05176 ｜ LLM2Rec arXiv:2506.21579 ｜ ActionPiece arXiv:2502.13581
- Sampled Metrics（评测协议依据）arXiv:1912.02263 ｜ SIDInspector（语义 ID 诊断指标体系）arXiv:2606.10375
- MicroLens arXiv:2309.15379 ｜ KuaiRand arXiv:2208.08696 ｜ KuaiRec arXiv:2202.10842

**面经（Q&A 映射来源）**
- 字节（生成式召回结构题）：https://www.nowcoder.com/feed/main/detail/922309475971629056
- 美团（OneRec / 大模型×推荐）：https://www.nowcoder.com/feed/main/detail/928257290623254528
- 小红书（embedding 质量 / 假负样本）：https://www.nowcoder.com/feed/main/detail/939318662068961280

## 14. 建议代码结构（建项目后 scaffold）

```
sid-rec/
  configs/            # 每个实验一个 config（数据/模型/训练/评测全参数化）
  data/
    raw/              # 原始数据（gitignore）
    processed/        # 语义 ID 表、切分、分桶定义
  src/
    encoding/         # Qwen3-Embedding 批量编码（vLLM）
    sid/              # RQ-VAE 训练、量化、冲突诊断、dedup
    model/            # Qwen 骨干适配（序列构造、指令模板）
    decoding/         # trie 构建、约束 beam search
    train/            # SFT、GRPO
    eval/             # all-rank 评测、冷启动分桶、消融脚本、延迟测量
  scripts/            # W0-W6 各阶段的入口脚本
  reports/            # 诊断一页纸、主表、训练曲线
  README.md           # 一键复现主表
```

## 15. 求职叙事（对 HR / 面试官）

> 我的召回/检索背景和推荐大模型是同一条技术主线：推荐大模型的核心是把召回从「向量检索 + 多路漏斗」升级成「语义 ID 上的生成式检索」——item embedding 经 RQ-VAE 量化成语义 ID，召回变成自回归生成（Google TIGER、Meta HSTU、快手 OneRec 这条线），抖音广告侧的 GEAR 也是这个路线。我在 sid-rec 项目里做过语义 ID、LLM embedding 召回、约束解码，这些正是推荐大模型的 tokenizer 和解码器问题。

**注意事项**：面试中不要断言「抖音主 feed 已切换 OneRec 式端到端架构」（无公开证据）。可引用的公开事实：抖音广告检索有 GEAR 落地（服务数亿 DAU，arXiv:2609.39327）、多模态 embedding 有 DME 技术报告（arXiv:2608.02148）、快手 OneRec 上线后观看时长 +1.6%（arXiv:2502.18965）。

配套调研资料见 `调研报告/` 目录（README.md 有索引）。

## 变更日志

- v1.3（2026-12-11）：§3 增补三机型适配说明（A800-80G 基准 / A100-40G / L40-48G，sm_80/sm_89 零代码适配，按卡选入口脚本）；代码新增 `gradient_checkpointing` 配置开关（SFT/GRPO，默认关、行为不变），显存贴脸时纯 YAML 降档。对应 PLAN.md D17。
- v1.2（2026-12-10）：移除全部时间排期表述（定位/简历模板/W0 时长）；主数据集候选更新为实测三优先级（MicroLens-1M/100K、KuaiRand-Pure，替换原 100K/KuaiRand-27K/KuaiRec 方案）；执行计划改为「两脚本 + 双预算档」形态（CPU/GPU 各一个一键脚本、marker 断点续跑、完整档/快速档）；GRPO 设计与实现对齐（TRL、合法性感知奖励）。对应 PLAN.md D11-D14。
- v1.1（2026-12-08）：补充第 15 节求职叙事；调研资料打包至 `调研报告/`（01/02 主领域全文、03 面试通用、04 其他方向摘要）。
- v1.0（2026-12-08）：初版。算力基线单卡 A100 80G；主力骨干 Qwen2.5-1.5B；GRPO 为正式模块（W6）；主数据集待 W1 决策（MicroLens-100K vs KuaiRand）。
