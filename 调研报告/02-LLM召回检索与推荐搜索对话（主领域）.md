# LLM × 召回/检索 × 推荐/搜索/对话 调研报告（子 agent 全文）

> 调研日期：2026-12-08。信息来源：arXiv API、GitHub、HuggingFace、牛客搜索 API（已抓取 2025-2026 真实面经正文）、CSDN。关键结论均附来源 URL。

---

## 〇、总体判断（先说结论）

HR 说「召回和检索与推荐大模型方向相关」不是客套——2025-2026 年「推荐大模型」的三大主线（生成式推荐/Semantic ID、LLM embedding 内容召回、对话式/Agent 化推荐）**全部以检索为第一性原理**，且抖音团队 2026 年自己发了两篇直接对口的论文（多模态 embedding 技术报告、生成式广告检索）。四个候选方向的优先级：

| 优先级 | 方向 | 对口业务 | 差异化程度 | 单人时间成本 |
|---|---|---|---|---|
| ★★★ | LLM embedding × 召回冷启动（短视频多模态） | 推荐+内容理解（JD 前两项+多模态） | 高（多数候选人停在 MovieLens） | 4-6 周 |
| ★★★ | LLM listwise 重排+蒸馏控成本 | 排序链路+LLM 应用，叙事最完整 | 高（成本叙事少见） | 3-4 周 |
| ★★ | Query 改写/意图理解 × 搜索召回 | 搜索线（JD「搜索引擎」项） | 中高 | 3-4 周 |
| ★★ | 对话式推荐 CRS（多轮澄清+检索） | 智能对话/AI 工具（JD「LLM」项） | 中（LLM 味浓但评测易被挑战） | 3-5 周 |

---

## 一、背景对齐：抖音「推荐大模型」在 2025-2026 年意味着什么（团队自己发的论文）

- **《Douyin Multimodal Embedding Model Technical Report》（2026-08，arXiv 2608.02148）**：抖音官方多模态 embedding 模型 DME，两阶段训练——大规模对比预训练建立统一多模态 embedding 空间 + 生成式（CoT）精调获得细粒度判别力，服务于十亿级索引下的工业搜索推荐。https://arxiv.org/abs/2608.02148
- **《Generative End-to-end Ad Retrieval at Douyin》（2026-09，arXiv 2609.39327）**：抖音广告的生成式端到端检索框架 GEAR，联合优化 tokenizer、生成器与重排器，用 BasisVQ 解决表示坍缩与 item 碰撞。https://arxiv.org/abs/2609.39327
- 行业大盘：快手 OneRec 系列（2502.18965 → V2 2508.20900 → OneRec-Think 2510.11639；V2 用 Lazy Decoder-Only 砍掉 94% 计算量、90% 训练资源，扩到 8B）；Meta HSTU（2402.17152）；Google TIGER 语义 ID 生成式检索（NeurIPS 2023，2305.05065）。2026 年 arXiv 上 semantic ID / 生成式推荐仍是月更级别的热点。
- 含义：**简历上任何「embedding/召回/检索」经历，都可以直接升维到这条主线上**，关键是补上「内容侧语义 embedding」和「LLM/生成式」两层。

---

## 二、方向一：LLM Embedding × 推荐召回（首推主项目）

### 2.1 学术脉络（LLM-as-embedding-for-Rec）
- **LLM2Rec（KDD 2025，arXiv 2506.21579）**：当前该方向最有代表性的工作。两阶段：①协同监督微调（CSFT，把用户交互序列当训练语料让 LLM 学会 CF 信号）②Item 级 Embedding 建模（IEM，把 LLM 转成 item embedding 生成器）；证明 LLM embedding 融合语义与 CF 后超过 ID embedding 和纯文本方案。代码：https://github.com/HappyPointer/LLM2Rec（含数据与一键评测脚本）
- 前置经典：Recformer「Text Is All You Need」（KDD 2023，2305.13731，item=句子）、UniSRec（KDD 2022，2206.05941）、MoRec「ID vs. Modality」（2303.13835，回答「内容编码器能否替代 ID」）、BinLLM/LC-Rec 线（2406.03210）。
- 2026 最新：**Autodesk LSER《From Sessions to Serving》（2611.26096）**——生产环境把 LLM 会话/历史 embedding 作为召回阶段 user 塔辅助特征；**PACERec（2611.03068）**——ID-free 渐进式 LLM item embedding 适配，用高频 item 学到的「速度场」迁移给长尾 item；《From Head to Tail》（2611.31052）LLM 增强长尾序列推荐。
- 通用 embedding 侧：Qwen3-Embedding 系列（2506.05176，0.6B/4B/8B，MTEB 多语言第一 70.58@2025-06，32K 上下文，MRL 可变维度，instruct-aware 带 1-5% 增益，last-token pooling；https://github.com/QwenLM/Qwen3-Embedding ）；BGE-M3（2402.03216，稠密+稀疏+多向量三合一，100+语言，8192 长文本）；ELM《Repurposing LMs into Embedding Models》（2406.04165，decoder-only LM 转 embedding 的 compute-optimal 配方：低预算全参微调、高预算 LoRA）。

### 2.2 数据集（对接短视频内容理解业务）
- **MicroLens**（NeurIPS 2023 D&B，2309.15379）：短视频推荐最大公开数据集——**10 亿交互、3400 万用户、100 万条视频，含原始视频/封面图/音频/标题文本**，天然支持内容驱动召回与冷启动；MicroLens-100K 子集含交互+封面+音频+文本，另有官方抽取好的多模态特征。仓库：https://github.com/westlake-repl/MicroLens
- **KuaiRand**（2208.08696，快手随机曝光的无偏序列数据集，12 种反馈信号）：https://github.com/chongminggao/KuaiRand ；**KuaiRec**（2202.10842，几乎全观测的 1411 用户×3327 视频）：https://github.com/chongminggao/KuaiRec
- 基线工具：RecBole（https://github.com/RUCAIBox/RecBole ，SASRec/双塔基线开箱即用）。

### 2.3 项目 Idea A（主项目）：LLM 内容 Embedding 冷启动召回（短视频）
- **做什么**：在 MicroLens-100K（或 KuaiRand）上，用 Qwen3-Embedding-0.6B/BGE-M3 编码视频标题+封面 OCR/ASR 文本 → InfoNCE 对比学习微调（user 塔为历史行为序列的 mean/attention pooling）→ ANN 检索召回；重点评测**冷启动切片**：按 item 交互数分桶（0/低频/中频/高频）+ 时间切分，对比 ID 双塔（SASRec）与 Recformer。
- **技术栈**：PyTorch + FlagEmbedding/llm2vec + LoRA 微调 + FAISS(HNSW) + RecBole 基线。算力：单卡 4090/A100 可完成 0.6B LoRA。
- **时间**：数据管线 1 周，基线 1 周，微调+消融 1.5 周，冷启动分析与写作 1 周，共 **4-5 周**。
- **简历量化写法示例**：
  - 「基于 Qwen3-Embedding-0.6B 构建短视频内容向量召回，LoRA+InfoNCE 对比微调，在 MicroLens-100K 上全库 Recall@50 较 ID 双塔基线提升 X%，其中**冷启动 item（交互<10）切片提升 X×**，线上语义召回路径延迟（1K candidate, HNSW）<10ms P99」
  - 「针对长尾 item 无行为信号问题，用 LLM 生成内容摘要/标签增强 item 文本侧，长尾桶 Recall@20 相对提升 X%；embedding 采用 MRL 截断到 512 维，检索召回率损失 <1%、索引内存降低 50%」
  - 「设计三组消融（in-batch 负例/全库随机负例/曝光未点击困难负例 80/10/10 配比），验证困难负例对 Recall@20 贡献 X%」
- **面试官会追问**（有面经实证，见第六节）：负采样为什么这么配、随机丢负样本 AUC 怎么变、怎么判断「学到的 embedding 好不好」、embedding 空间塌缩怎么发现、和精排共享 embedding 行不行、线上线下不一致（Train-Serving bias）、item 侧向量更新频率与增量索引、QPS/P99 预算、为什么不用生成式召回（TIGER/OneRec 路线）、CF 信号怎么注入纯语义 embedding（LLM2Rec 的 CSFT）。
- **红线**：只用 MovieLens-1M 做文本召回；只调 embedding API 不做微调；只报整体 Recall 不切冷启动桶；随机切分造成时间泄漏；没有和 ID 基线的严格对齐。

### 2.4 项目 Idea B（对接内容理解&多模态）：MLLM 视频内容理解 → tag 生成 → 召回增益
- **做什么**：用开源 MLLM（Qwen3-VL 级）给 MicroLens 视频封面/抽帧生成结构化标签（主题/风格/情绪/场景），量化「内容理解质量 → 召回增益」：tag 拼入文本侧 vs 纯标题 vs 无文本。参考《Describe What You See with MLLMs to Enhance Video Recommendations》（2508.09779）与抖音 DME（2608.02148）的动机。
- **时间**：3-4 周。**量化写法**：「以 MLLM 生成的多层内容标签增强 item 表征，冷启动 Recall@20 相对纯标题 +X%，人工抽检 200 条标签准确率 X%（三级人工评估：bad/fair/good）」。

---

## 三、方向二：Query 理解/改写 × 搜索召回

### 3.1 代表工作
- 经典三件套：**query2doc**（ACL 2023，2303.07678，伪文档扩展，BM25 +3~15%）、**HyDE**（2212.10496）、**RAG-Fusion**（多查询生成+RRF 融合，https://github.com/Raudaschl/rag-fusion ）；会话式改写 **CONVERSER**（2309.06748）。
- 工业界 2025-2026（均有论文，面试可直接引用）：
  - **京东**《Relevance Matters》（2603.02555）：多任务 SFT（改写生成+相关性判别）多阶段 LLM 改写。
  - **微信短视频搜索 WeFair**（2610.16927）：紧凑 LLM 改写器，从真实搜索会话挖掘 query 与 reformulation，用「演示→偏好→验证」保真度分级做对齐，解决「过度迎合消费行为导致意图漂移」。
  - **Roblox 游戏搜索**（2609.30177）：单一 LLM 统一输出意图分类+属性抽取+改写，distill-then-RL，奖励来自搜索引擎反馈而非静态标签。
  - **小红书 MMIntentFlow**（2611.20448）：十亿级索引上的图文 query 意图驱动多模态搜索。
  - **Search-R1**（NeurIPS 2025 热门，2503.09516，https://github.com/PeterGriffinJin/Search-R1 ）：RL 训练 LLM 自主生成多轮搜索 query，7 个 QA 数据集 +41%（Qwen2.5-7B），基于 veRL。
- 字节搜索 JD 长期口径（牛客招聘帖原文）：「纠错、分词、改写、Term Weighting、意图识别」。

### 3.2 项目 Idea：生成式 Query 改写/扩展 + 意图识别落库检索
- **做什么**：用开源 LLM（Qwen2.5-7B/Qwen3-4B）做 query 归一化+同义/关联扩展+意图分类（细分类目可自建 30-50 类）；三种监督来源对比：无监督 few-shot / 合成数据 SFT（参考 CONVERSER）/ 线索蒸馏（用「改写后检索到的正例」当奖励，参考 Roblox 的 search-aware RL 思路做轻量 DPO）。数据：MS MARCO + 中文拼 KuaiRand 视频标题做 item 库。
- **评测协议**（面试必问）：改写前/后 Recall@10/50（分头部/长尾 query 桶）、BM25 vs 稠密双通道、RRF 混合、延迟预算；人工评估 100-200 条改写质量（忠实度/意图保持）。
- **时间**：**3-4 周**。**量化写法**：「LLM query 扩展+混合检索：长尾 query（月频<10）Recall@50 较原始 query +X%，头部不劣化；蒸馏 7B→1.5B 改写器，质量人工评估持平、P99 延迟从 Xs 降至 Xms」。
- **追问**：过度改写导致意图漂移怎么控、改写失败回退策略、LLM-as-judge 校准、改写 query 与原 query 召回结果怎么融合（RRF 权重）、线上 A/B 的指标（CSTR/无结果率）。

---

## 四、方向三：对话式推荐（对接「智能对话」业务）

### 4.1 数据集与代表工作
- 经典数据集：**ReDial**（2018）、**INSPIRED**（ACL 2020）；中文补充：TG-ReDial（https://github.com/Lancelot39/TG-ReDial ）。
- 评测方法论必引：**iEvaLM**（TOIS 2024，2305.13112，https://github.com/txy77/iEvaLM-CRS ）——LLM 用户模拟器做交互式评测，ReDial 上 recall@50 从 0.218 → 0.739，证明传统静态评测严重失真。
- 2025-2026 关键进展：
  - **CARE**（2508.13889）：外部推荐器产出候选 + LLM 做上下文自适应重排（解决 LLM 幻觉出库外 item）。
  - **《Retrieval, Scoring, and Decoding Shape Performance and Stability in LLM-based CRS》**（2609.00086）：ReDial 上固定 top-250 候选池后，最好 LLM reranker NDCG@10=0.1497 vs 最强非 LLM 基线 0.0939；但不控候选池的零样本生成可达 0.2925——**评测协议不规范会虚高 2 倍**。
  - **Ask to Be Sure**（2608.15949）：以「推荐分布熵减」作为澄清提问的奖励（无需 ground-truth）。
  - **SimRec**（2611.15426）：GRPO 端到端训练「搜索+提问+推荐」全交互策略；**Spotify**（2609.30297）：合成多轮数据+自改进环冷启动 CRS Agent。
  - 新基准：**RecBench**（2503.09382）。

### 4.2 项目 Idea：多轮澄清 + 检索召回的短视频对话推荐
- **做什么**：ReDial/INSPIRED 上做「澄清式对话推荐」：LLM 对话层（澄清问题生成，熵减/信息增益选择问题）+ 双通道检索层（BGE-M3 item 库 + CF 候选）+ 候选池约束生成（学 CARE）；用 iEvaLM 风格 LLM 用户模拟器评测，同时报告固定候选池 NDCG@10。
- **时间**：**3-5 周**。**量化写法**：「多轮澄清式对话推荐系统，LLM 用户模拟器评测下 Recall@50 较单轮 +X%，平均澄清轮数 2.1；候选池约束将库外幻觉率从 X% 降至 0；消融显示熵减选题策略较随机提问收敛快 X 轮」。
- **红线**：只做 prompt 工程的「ChatGPT 聊天推荐」demo；只报不控候选池的指标；把 LLM 打分当唯一评测。

---

## 五、方向四：LLM Listwise 重排 + 蒸馏控成本（「RAG→推荐」迁移叙事最完整）

### 5.1 代表工作
- **RankGPT**（EMNLP 2023 杰出论文，2304.09542，https://github.com/sunnweiwei/RankGPT ）：指令式排列生成（permutation generation）+ 滑窗策略超长列表重排；**InstructDistill**：把复杂排序指令蒸馏进开源小模型。
- 2025-2026 工业与前沿：
  - **腾讯 Yuanbao-Reranker**（2611.10405）：0.6B/4B/8B 通用重排器（Qwen3 底座），文档接地的合成监督+三段过滤漏斗+教师分数边际筛假负例，275 万组 1:3 排序组。
  - **《On-Policy Distillation Meets Off-Policy GRPO》**（2609.01947）：4B 教师重排器 GRPO 强化（LLM-judge 反馈）→ 1B 学生 on-policy 蒸馏——**「大模型重排→小模型线上服务」的标准叙事**。
  - 淘宝**拍立淘 Pailitao-VL**（2602.13704）：多模态工业搜索的统一 embedding+listwise 生成式重排；**DeGRe**（2605.25749）；**《Unified Ranking Across Retrieval Channels》**（2602.23530）多路召回通道融合为统一 LTR。
  - Qwen3-Reranker 系列（0.6B/4B/8B）。

### 5.2 项目 Idea：LLM listwise 重排 → 蒸馏小模型，离线 NDCG + 成本双叙事
- **做什么**：在推荐/检索场景（MicroLens item 池或 MS MARCO）复现 RankGPT 式 listwise 重排（滑窗 permutation）做教师 → 蒸馏到 cross-encoder 小模型（MiniLM/Qwen3-0.6B，pointwise+pairwise 混合损失）→ 报告：NDCG@10 增益、教师/学生延迟与成本对比、蒸馏保留率。
- **时间**：**3-4 周**。**量化写法**：「LLM listwise 重排（滑窗，窗口=20）使离线 NDCG@10 +X%（Recall@100 候选上）；蒸馏至 0.6B cross-encoder 保留 X% 增益，P99 延迟 80ms、单千次查询成本下降 96%」。
- **RAG→推荐的迁移叙事（面试口述用）**：RAG 栈=多路召回（稠密+稀疏 BM25+多向量）→混合融合（RRF）→重排（ColBERT/cross-encoder/LLM listwise）→成本控制（蒸馏、缓存、MRL）；推荐栈=多路召回（向量内容召回+CF 召回+标签倒排）→融合→粗排/精排。差异点：推荐有「用户侧实时性、多目标（时长/互动）、item 侧批量预计算」。

---

## 六、面经佐证（牛客 2025-2026 真题原文摘录，均为已验证可访问链接）

1. **字节跳动·算法岗（2026-03/04 面）**：「推荐系统的经典召回策略有哪些？双塔模型的负采样策略有哪些？」「**如果是做生成式召回应该对模型结构怎么修改**」「多目标双塔粗排模型的理解？粗排样本怎么构造？是否考虑直接使用精排部分 embedding？」「召回和排序的负样本构造，来源，配比」「用户/物品冷启策略各能想到哪些」「从样本里随机去掉一些负样本，AUC 怎么变」。https://www.nowcoder.com/feed/main/detail/922309475971629056
2. **字节跳动·大模型算法岗（2026-09/10 面）**：「你如何理解 Semantic ID/SID 在直播内容表示或推荐中的作用？」「如果已经检索到相关文档，为什么不直接把整篇文档输入模型？」「是否统计线上有效会话？真实用户的表现与离线评测结果有什么差异？」https://www.nowcoder.com/feed/main/detail/940390216378888192
3. **字节·搜广推引擎架构（2026-09 面）**：候选人项目即「语义模糊搜索引擎」，被问「了解 HNSW 算法吗？」。https://www.nowcoder.com/feed/main/detail/935858952644939776
4. **字节·Agent 岗一面/一二面汇总（2026-09/10）**：「什么情况下给 Agent 接入 RAG，什么情况下把知识整理成 Skill？」「从用户提问开始完整走一遍检索流程」「文档切块大小怎么定？多种检索方式同时用最终怎么选？」。https://www.nowcoder.com/feed/main/detail/942760487782043648 、https://www.nowcoder.com/feed/main/detail/941992971027636224
5. **美团·到店推荐算法三面（2026-11）**：「讲一个你做得最深的召回项目，目标是啥，指标涨了多少」「双塔召回，用户塔和物品塔分别喂了什么特征，序列长度多少怎么截断」「曝光未点击算负样本吗？没看见的怎么区分？」；手撕：K 个已排序召回列表合并去重取 TopN（堆）。https://www.nowcoder.com/feed/main/detail/948585871480025088
6. **美团·算法岗（2025-10/11 面）**：「了解 DAT 双塔吗？谈谈大模型召回的理解？召回损失函数设计介绍一下？」「**讲一下最近很火的 OneRec 吧？**」「负样本下采样后 CTR 预测分值偏高还是偏低，怎么纠偏」。https://www.nowcoder.com/feed/main/detail/928257290623254528
7. **小红书·算法岗（2025-10~2026-03 面）**：「召回在整个推荐链路中的作用和必要性？多路召回融合的动态权重设计，手动还是自适应调整？」「知道哪些 Embedding 模型」「召回和排序的样本分布分别是什么样的」「**怎么判断学到的 embedding 好不好**」。https://www.nowcoder.com/feed/main/detail/939318662068961280 、https://www.nowcoder.com/feed/main/detail/939318499967619072
8. **小红书·大模型算法（2026-07 面，含答案帖）**：「InfoNCE 改善 Embedding 空间分离、召回排序和长尾语义匹配」「假负样本会把真实相关内容推远，破坏 embedding 空间，伤害多兴趣、长尾、多正样本和 Recall@K」「Item 数量决定索引分片更新；Query 长尾决定纠错改写和语义召回的重要性；QPS/P99 决定缓存、批量编码、量化和多级召回」。https://www.nowcoder.com/feed/main/detail/914631997148958720
9. **双塔专项面经（2026-09）**：工业负采样配比「In-Batch(80%) + 随机全库(10%) + 曝光未点击/同类目困难负例(10%)」、双塔离线在线不一致的三层治理。https://www.nowcoder.com/feed/main/detail/924260320183320576
10. CSDN 补充：《字节跳动抖音推荐算法实习生一面凉经》https://blog.csdn.net/weixin_43010441/article/details/128886580 ；《京东电商搜索：大模型生成式检索优化实践》https://blog.csdn.net/zheli1969917/article/details/144425103 。面试备战题库：WeThinkIn/AIGC-Interview-Book（5382★）https://github.com/WeThinkIn/AIGC-Interview-Book

---

## 七、简历量化写法总表与写作原则

| 方向 | 一句话模板（填实测数） |
|---|---|
| 冷启动召回 | 「Qwen3-Embedding+LoRA 对比微调短视频内容召回，MicroLens-100K 全库 Recall@50 +X%（冷启动桶 +X×，SASRec 双塔为基线）」 |
| 负采样/消融 | 「80/10/10 混合负采样使 Recall@20 较纯 in-batch +X%；MRL 512 维截断召回损失 <1%、索引内存 -50%」 |
| Query 改写 | 「LLM 多查询扩展+RRF 混合检索，长尾 query Recall@50 +X% 且头部不劣化；蒸馏 7B→1.5B，人工评估质量持平、P99 从 Xs→Xms」 |
| CRS | 「多轮澄清+检索候选池约束，iEvaLM 交互评测 Recall@50 +X%、库外幻觉率 X%→≈0；熵减选题较随机收敛快 X 轮」 |
| LLM 重排 | 「listwise 滑窗重排 NDCG@10 +X%（Recall@100 上）；蒸馏 0.6B 学生保留 X% 增益，成本 -9X%，P99 80ms」 |

**原则**：① 每个数字都能被追问到复现细节（数据集版本/切分/基线/随机种子）；② 离线指标必配成本指标（延迟/内存/成本保留率）——2026 年字节面经已在考「离线评测与线上观测差异」；③ 冷启动/长尾切片单独成句，这是「内容 embedding 召回」区别于 ID 召回的核心卖点；④ 红线三不写：不可复现的线上 A/B 数字、纯 API 调用无训练、无对照基线的百分比。

**关键来源汇总**：arXiv：LLM2Rec 2506.21579、Douyin DME 2608.02148、Douyin GEAR 2609.39327、OneRec 2502.18965/2508.20900、TIGER 2305.05065、HSTU 2402.17152、Qwen3-Embedding 2506.05176、BGE-M3 2402.03216、ELM 2406.04165、Recformer 2305.13731、UniSRec 2206.05941、MoRec 2303.13835、BinLLM 2406.03210、LSER 2611.26096、PACERec 2611.03068、MLLM 视频推荐 2508.09789、MicroLens 2309.15379、KuaiRand 2208.08696、KuaiRec 2202.10842、query2doc 2303.07678、HyDE 2212.10496、CONVERSER 2309.06748、京东改写 2603.02555、WeFair 2610.16927、Roblox 2609.30177、MMIntentFlow 2611.20448、Search-R1 2503.09516、RankGPT 2304.09542、Yuanbao-Reranker 2611.10405、On-Policy Distill 2609.01947、Pailitao-VL 2602.13704、DeGRe 2605.25749、统一多通道排序 2602.23530、iEvaLM 2305.13112、CARE 2508.13889、Ask to Be Sure 2608.15949、SimRec 2611.15426、Spotify 2609.30297、RecBench 2503.09382、CRS 协议研究 2609.00086。GitHub：QwenLM/Qwen3-Embedding、HappyPointer/LLM2Rec、westlake-repl/MicroLens、chongminggao/KuaiRand、chongminggao/KuaiRec、RUCAIBox/RecBole、sunnweiwei/RankGPT、PeterGriffinJin/Search-R1、Raudaschl/rag-fusion、txy77/iEvaLM-CRS、Lancelot39/TG-ReDial、WeThinkIn/AIGC-Interview-Book。
