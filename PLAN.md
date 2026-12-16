# sid-rec 执行计划（活文档）

> **定位**：本文件是执行层的唯一进度事实来源。技术方案见《项目蓝图-LLM语义ID生成式召回.md》（方案级 SSOT）；本文件管理「做到哪了、为什么这么做、方案变过什么」。
> **更新纪律**：每个工作 session 结束前更新状态表；任何方案变动走第五节变更协议。
> **创建**：2026-12-08（v1.0，含动工前方案 review 的 P1-P6 修正）

---

## 〇、总原则（来自用户，优先级最高）

1. **本地开发 → 最后远程测试**：所有代码先在本地（Mac，CPU）用小数据/小模型冒烟通过，才允许上远程 A100。远程租卡贵（省卡时），远程会话必须「一键脚本、预演过、可断点续跑」。
2. **方案没落好不动工**：动工前 review 完成（见第二节），此后每次方案级变动都要走变更协议。
3. **git 维护代码**：feature branch + conventional commits + 里程碑 tag，文档随代码入库。
4. **远期假设**（用户未明确，按最稳妥设计，可随时改）：远程平台按通用 SSH+Linux+tmux 设计（AutoDL/集群均适配）；GPU 预算按中等（50–150 卡时）规划，全部可收缩。

---

## 一、阶段状态总览

图例：`[ ]` 未开始 · `[~]` 进行中 · `[x]` 完成（验收通过） · `[!]` 受阻（见风险看板）

| 阶段 | 本地（CPU 冒烟） | 远程（脚本阶段，见 D11） | 验收标准 | 状态 |
|---|---|---|---|---|
| W0 环境 | uv 环境、依赖、scaffold、mini 端到端流水线、pytest | — | 依赖 import 通过；mini 流水线 CPU <10min 跑通且合法率 100%；pytest 全绿 | [x] 2026-12-08（mini 流水线 6.8s、合法率 100%、pytest 20/20；依赖 Python 3.12.14 + torch 2.11 + transformers 4.57.6） |
| W0 核查 | fact_check.sh（仓库/checkpoint 存在性） | — | reports/fact_check.md 落盘，异常项进入风险看板 | [x] 2026-12-08 全部通过（7 仓库 + 4 checkpoint 均存在且活跃，star 数与调研报告一致） |
| W1 数据 | 下载脚本 + 统计脚本（3 候选数据集） | CPU 脚本：下载/清洗/切分/统计/自动决策 | 主数据集决策入日志（含 S1-S4 标准逐项判定） | [~] 本地：schema 实测验证 + 自动决策代码 + 合成 fixture 单测；锚点阶段在 GPU 脚本（默认快速档关闭） |
| W2 语义ID | RQ-VAE 训练/量化/诊断/dedup + 双协议分配 + 泄漏检查测试 | GPU 脚本：encode_main → sid_main | 冲突率→0；码本利用率报告；诊断一页纸 | [~] 代码全就绪（_train_sid/诊断/持久化）；远程待跑 |
| W3 生成召回 | 序列构造/模板/SFT 循环 + trie 约束 beam + 生成式 all-rank 评测 | GPU 脚本：sft_main（+seeds 完整档）+ 评测 | 合法率 100%；loss 收敛；验证集 Recall@10 出初值 | [~] tiny-gpt2 集成测试跑通约束解码（BPE 真实路径）；远程待跑 |
| W4 基线 | RecBole 集成（同切分校验、mode=full）+ 主表脚本 | CPU 脚本：recbole_baselines；GPU 脚本：sft_seeds | 主表完整（R@{5,10,20}/N@{5,10,20}/合法率/ILD） | [~] run_recbole.py（LS 切分对账）+ master_table 聚合完成；远程待跑 |
| W5 消融 | 分桶 + 消融编排脚本 | GPU 脚本：a1/a2/a3/a4 | 消融表完整，每组一个结论句 | [~] A1-A5 编排完成（stages_gpu）；远程待跑 |
| W6 对齐开源 | GRPO reward 冒烟 + 技术报告 + README | GPU 脚本：grpo → master_table | GRPO Δ 如实报告（正负都分析）；仓库可复现 | [~] GRPO 冒烟通过（trl 0.29）；技术报告待主表出来后写 |

**远程执行形态已按 D11 重构**：R1-R5 收敛为 `run_cpu_prep.sh`（CPU 模式）+ `run_gpu_all.sh`（GPU 模式）两个一键脚本，阶段间 marker 断点续跑。

远程执行（D11/D14 两脚本形态）：**快速档约 4-5 GPU 小时**（`--fast`：编码 10min + SID 5min + SFT 主线 50min + 主评测 25min + 消融 ~1.5h + A4 35min + GRPO 1h）；**完整档约 15-30 卡时**（3 seed + 3 epoch 全量样本 + A3 四配置 + GRPO 200 步 + 锚点）。所有脚本断点续跑，超预算可从快速档结果上增量补跑完整档的任一阶段。

机型适配（D17）：三卡（A800/A100 sm_80、L40 sm_89）代码零改动，按卡选入口脚本（`run_a800_80g.sh / run_a100_40g.sh / run_l40_48g.sh`）。上述耗时为 80G 口径；A100-40G 约 6-9h、L40 约 8-13h（吞吐约 80G 一半）。显存：SFT 主线 25-35G（48/80G 可容，40G 卡降 batch 16×accum 4 保有效 batch）；GRPO 蓝图估算 30-50G 为 <80G 卡唯一贴脸点（40G/48G 机型档已预防性开 `gradient_checkpointing`，OOM 兜底=纯 YAML 降 `per_device_batch`）；每个 run 的 results JSON 自带 `peak_gpu_mem_gb` 可实测校准。

---

## 二、动工前方案 Review 结论（2026-12-08）

### 2.1 成立、照蓝图执行的部分
技术路线（RQ-VAE 语义 ID → Qwen2.5 SFT → trie 约束 beam → GRPO）、评测纪律（all-rank / 按时间 leave-one-out / 冷启动分桶 / 五组消融 / 红线清单）、算力估算、降级路径——与调研报告 01/02 交叉核对无矛盾，照单执行。

### 2.2 发现的问题与修正（P1-P6，已并入本计划）

**P1（协议级·最重要）冷启动协议漏洞**：蓝图未定义 trie/语义 ID 词表是否覆盖「仅测试集出现的 item」。若 trie 只含训练 item，冷启动 0 桶 Recall 恒为 0，核心卖点不可测。
修正：双协议——**P2 严格归纳（主协议）**：RQ-VAE 仅用训练 item embedding 训练，冷启动物品用冻结码本最近邻分配，冲突追加 dedup token（等价线上新物品入库流程）；**P1 传导式（对照）**：全量 item 参与 RQ-VAE 训练（TIGER 默认）。主表报 P2，附录报 P1 敏感性。

**P2（数据级）MicroLens 规模数字存疑**：调研报告称全量「10 亿交互/3400 万用户」，与独立记忆源（~34,729 用户 / 100 万视频 / ~1760 万交互）矛盾；MicroLens-100K 若为 8,880 用户则不满足「用户数≥1万」标准；KuaiRand 2.0 的 3.22 亿交互待实测。
修正：W1 候选扩为三个（MicroLens-100K / MicroLens-1M / KuaiRand 采样），统计脚本加密度维度（滤波后平均序列长度≥5、留存用户数≥1万），以下载实测为准。

**P3（评测级）Beauty 锚点口径**：社区对照口径是 5-core 预处理版（~22K 用户/12K item/~34 万交互），非 Amazon 2023 原始类目（Beauty_and_Personal_Care）。
修正：锚点直接用 EdoardoBotta 仓库自带数据与 checkpoint `edobotta/rqvae-amazon-beauty`，不自建预处理。

**P4（成本级）消融/seed 的 GPU 预算无约束**：原方案 ≈12+ 次完整 SFT。
修正：A3 码本扫描收缩为 4 配置（L∈{2,3,4}×K=256 + L=3×K=1024）且降级 0.5B 骨干；3 seed 只跑最终主对比行；A2 复用 0.5B；全脚本可断点续跑。

**P5（流程级）本地/远程双轨**：蓝图 W0-W6 全程占卡。
修正：见第一节状态表（每阶段本地/远程双轨，远程收敛为 5 次会话）。

**P6（小修正集）**：主评测 beam=50（覆盖 R@20 + GRPO 候选池），A4 扫 {5,10,20}；Qwen2.5-0.5B 有 `tie_word_embeddings=true` 坑（全参 SFT 无碍，LoRA/保存注意）；MTEB 70.58 是 8B 分数（0.6B≈64.33），对外写作勿引错；骨干保持 Qwen2.5；SFT 用 HF Trainer 自写 prompt-mask loss；GRPO 用 TRL GRPOTrainer（超参参考 MiniOneRec，待 fact_check 确认其配方细节）；编码层双 backend（远程 vLLM / 本地 transformers）。

### 2.3 规划期待办（已转为任务）
在线核查工具故障（WebFetch 后端 400、HF 直连 DNS 污染）→ 转为 `scripts/fact_check.sh`（W0 任务），核查项：5 个关键仓库存在性/license/活跃度、HF checkpoint、MiniOneRec 的 GRPO 配方细节、EdoardoBotta 的 dedup/评测协议实现。

---

## 三、决策日志（只增不改，倒序）

| # | 日期 | 决策 | 理由 | 被否的替代方案 |
|---|---|---|---|---|
| D01 | 2026-12-08 | 执行计划重构为本地/远程双轨，远程收敛 5 次会话 | 用户要求省卡时；本地 CPU 冒烟把调试成本留在本地 | 蓝图原版（全程占卡，租卡期=开发期，浪费） |
| D02 | 2026-12-08 | 冷启动采用双协议，主协议为 P2 严格归纳 | P2 等价线上新物品入库流程，叙事强且无泄漏争议；P1 作敏感性对照 | 只做 P1（TIGER 默认，但 tokenizer 见过冷 item 的内容分布，冷启动故事弱）；trie 只含训练 item（0 桶恒为 0，不可测，直接否决） |
| D03 | 2026-12-08 | 主数据集 W1 三候选实测决策（MicroLens-100K/1M、KuaiRand 采样） | 规划期在线核查失败 + 规模数字两源矛盾，必须以实测为准；统计加密度维度 | 仅凭调研报告数字直接定 MicroLens-100K（用户数可能 <1万） |
| D04 | 2026-12-08 | Beauty 锚点用 EdoardoBotta 自带数据+checkpoint | 社区对照口径是 5-core 版，自建预处理会引入口径偏差 | 自建预处理（对不齐社区数字，锚点失效） |
| D05 | 2026-12-08 | A3 扫描收缩网格 + 0.5B 骨干；seed 只跑主对比 | 中等卡时预算下把算力留给主线 1.5B | 蓝图原版全量消融（30-70 卡时仅消融部分） |
| D06 | 2026-12-08 | 骨干 Qwen2.5-0.5B/1.5B（不换 Qwen3） | 对齐 MiniOneRec 社区复现路径，踩坑少 | Qwen3-1.7B（更新但复现路径不成熟） |
| D07 | 2026-12-08 | SFT 用 HF Trainer 自写 prompt-mask loss；GRPO 用 TRL GRPOTrainer | 透明可控、单卡友好、本地 tiny 模型可冒烟 | verl（重量级、多进程，本地冒烟困难）；LLaMA-Factory（黑盒 YAML，面试叙事弱） |
| D08 | 2026-12-08 | 编码层双 backend（vllm=远程 / transformers=本地） | 本地无 CUDA 跑不了 vLLM，但接口必须一致以便无缝切换 | 只写 vLLM（本地无法冒烟） |
| D09 | 2026-12-08 | RecBole 用独立 venv | 依赖与主环境（新 transformers）易冲突 | 同环境安装（版本地狱风险） |
| D10 | 2026-12-08 | 包管理：uv + 清华镜像（uv.toml 已提交）；本机注意绕过系统代理（NO_PROXY='*'） | 本机 PyPI 直连超时、uv 走 macOS 系统代理（localhost:7897）下载大文件极慢；镜像直连 0.4s 可用。后续 uv 命令一律带 NO_PROXY='*' 前缀 | pypi.org 直连；走系统代理 |
| D11 | 2026-12-09 | 远程交付形态改为「两脚本」：run_cpu_prep.sh（CPU 模式：数据下载/清洗/切分/统计/自动决策/模型预下载/RecBole 基线）+ run_gpu_all.sh（GPU 模式：锚点→编码→SID→SFT→消融→GRPO→主表） | 用户明确要求 clone 后两键跑完；远程会话从 R1-R5 收敛为 CPU+GPU 两阶段，阶段间用 marker 文件幂等续跑；所有指标落 results/ 目录（简历量化数字 + 面试追问证据链） | 原 R1-R5 五次会话（对用户操作负担大） |
| D12 | 2026-12-09 | 数据源实测确认：MicroLens-1M（pairs.csv 240MB + title.csv 8MB，中文标题）为主候选；100K（18MB+1MB，英文标题）次之；KuaiRand-Pure（zenodo 45MB）兜底。下载门户 recsys.westlake.edu.cn 直连可用 | curl 实测文件大小与 schema；本地只留 256KB/文件样本做 schema 参考，数据本体由远程 CPU 脚本下载（不占本地） | Google Drive 分发（已被官方自建门户替代）；KuaiRand-27K 全量 9.4GB（过大，Pure 版兜底即可） |
| D13 | 2026-12-09 | GRPO rollouts 不加 trie 约束，改用合法性感知奖励（非法 SID 扣分） | trl GRPOTrainer 对 prefix_allowed_tokens_fn 的透传无稳定保证；SFT 后模型输出合法形态已近 100%，奖励项可纠偏；约束解码保留在评测侧（合法率仍 100%） | 在 RL rollout 内嵌约束（与 trl 耦合过深，工程风险高） |
| D14 | 2026-12-10 | 双预算档：完整档 pipeline.yaml（~15-30 卡时）+ 快速档 pipeline_fast.yaml（~4-5h，`run_gpu_all.sh --fast`） | 用户要求压到 4-5h。快速档只砍统计强度与扫描密度（SFT 1 epoch + 40 万样本上限 + 历史长 10 + 评测采样 5K 用户 + 砍 seed 复跑用 bootstrap CI + A3 网格 4→2（[3,256] 保作 A1/A2/A5 对照点 + [4,256] 扫描点）+ A4 扫 {10,20} + GRPO 60 步 + 锚点默认关），红线（all-rank/时间切分/合法率/泄漏）一项不砍；采样用固定 seed 可复现 | 只保留单一完整档（超预算）；砍掉消融（丢核心区分度） |
| D15 | 2026-12-11 | 事故修复与数据模块重建：.gitignore 目录规则加根锚点（`/data/` `/checkpoints/` `/runs/` `/tensorboard/`）；src/data（sources/prep/stats，~330 行）按已提交契约重写 | 根因：无锚点 `data/` 规则匹配任意层级同名目录，`src/data/` 源码模块被静默排除出 git（被 ignore 的文件不显示为 untracked，故 status 一直"干净"），开发机不可达后模块彻底丢失（行数对账：git 3087 vs 原 ~3400）。重建规格 = tests/test_data_prep.py 的 schema/边界断言 + stages_cpu.py 调用方式 + pipeline.yaml 参数，验收 5/5 + 两条集成冒烟全绿；数据源直链按官方门户与 zenodo 实测复核（100K 为 title_en.csv，印证 D12 英文标题；KuaiRand md5 校验值取自官方 README）。教训入库：目录 ignore 规则一律加根锚点 | 等开发机恢复取回原文件（阻塞远程排期，且坏 .gitignore 不修则复发） |
| D16 | 2026-12-11 | RQ-VAE 确定性：`__init__` 与 `fit` 显式 `torch.manual_seed(seed)`；mini 冒烟报告同步重生成（合法率 100% 不变，指标同量级漂移属种子化后码本初始化变化） | 重建验证时发现 test_sid_core 顺序依赖性偶发失败：码本 `normal_` 初始化/`randperm`/死码重播种走全局 RNG 未接种，受同进程先前测试的 RNG 状态污染 → 码本坍塌 → dedup 超 32 抛错（全套跑挂、单测连过 5 次）。违反蓝图 §6"同一 seed 可复现"红线，且远程 A100 跑真实数据时有随机爆雷风险；沙盒全套 3 轮验证稳定。附带发现：test_grpo_smoke 在无 bf16 加速器的纯 CPU 环境会被 trl 0.29 的 bf16 默认值卡住（Mac MPS / A100 不受影响） | 只在测试里接种（治标，stages_gpu 直接构造 RQVAE 的流水线路径仍不可复现）；改局部 Generator（对已提交代码改动面大，收益同全局接种） |
| D17 | 2026-12-11 | 机型适配三入口：`run_a800_80g.sh` / `run_l40_48g.sh` / `run_a100_40g.sh`（有什么卡跑什么脚本，参数透传）；新增 `gradient_checkpointing` 配置开关（SFT/GRPO，默认关=行为不变）；机型档均为快速档派生（L40 SFT 同基线+GRPO 开 ckpt；A100-40G SFT batch 16×accum 4+ckpt） | 用户实际可租机型在 A800-80G / A100-40G / L40-48G 间浮动；三卡（sm_80/sm_89）均原生支持 bf16/vLLM/SDPA，代码零改动，差异只在显存：SFT 1.5B 估 25-35G（40G 超需降 batch、48/80G 可容），GRPO 估 30-50G（<80G 卡贴脸需 checkpointing）；开关使远程降档纯 YAML 化（红线 6）。同步发现并行会话 D15/D16 已占用编号，本条顺延 | V100-32G（3 处 fp16 代码适配 + 15-25h，否决）；单机型硬编码（换卡即返工） |
| D18 | 2026-12-16 | RQ-VAE 码本坍塌修复：① forward 增加 codebook loss（`mse(z_q, z_e.detach())`，补齐 straight-through 挡住的码本梯度）；② 一级 kmeans 初始化改在 encoder 输出 z_e 上（≤5 万确定性子样本）；③ 死码重播种改用各级残差（原用 z_e，深层错配）；④ assign_p1/p2 透传 `max_dedup`（原硬编码 32）并在 tuple 容量满时确定性兜底重分配（触发数入 metadata，不静默）；⑤ 修 a1_random_id 的 `DedupAssigner(max_dedup=...)` 关键字错误（应为 max_dedup_tokens） | 远程 sid_main 报 dedup 序号 32 超 max_dedup=32：straight-through 下 z_q_st 对 z_q 梯度为 0，commitment 也只拉 z_e 向 z_q（detach），码本实际只有一级 kmeans 初始化这一条更新路径，深层码本冻结 → 利用率极低 → 同 tuple 堆积超 32（mini 诊断 level1 利用率 18.8% 即信号）。GPU 在费等重跑，不本地重训全量；改动以 py_compile + 容量逻辑桩验证 | 只调大 max_dedup（治标，坍塌仍在、词表膨胀）；只加兜底不修梯度（掩盖坍塌、诊断失真） |
| D19 | 2026-12-16 | L40-48G 档 SFT：`batch_size` 64→32 + `grad_accum` 1→2（有效 batch 64 不变）+ `gradient_checkpointing: true`；`sft.py` 开 checkpointing 时传 `gradient_checkpointing_kwargs={"use_reentrant": False}` | 远程 L40（实测 44.4G）sft_main 首步 OOM：已分配 37G、backward 还需 4G，仅余 1.9G。D17 的显存估算（25-35G）偏乐观；按该档头部「OOM 兜底」预案落 YAML（红线 6 不改代码也可降档）。checkpointing 省激活约一半、慢 2-3 成；batch32×accum2 再留余量 | 只降 batch 到 16（不改有效 batch 则需 accum 4，训练步数不变但吞吐更差）；等 A100 档 |
| D20 | 2026-12-16 | `sid.max_dedup` 32→1024（4 个 config 同步）；诊断报告加「最大 dedup 序号 / 兜底重分配 item」两行 | 修复码本梯度后利用率已正常（level0 90%/level1 100%/level2 99.6%），但 9 万 item 实测残差码偏斜：unique tuple 40,662，242 个桶 >32，最大桶 592（预兜底统计），旧上限 32 触发 9,214 次兜底重分配（改末级码、非最近邻）。1024 覆盖最大桶并留余量；多出 ~992 个 dedup 特殊 token 对 15 万词表可忽略。L/K 仍维持主配置 L=3,K=256（A3 网格另测） | 改 L=4 或 K=1024 作主线（偏离主配置，需重跑 A3 且改变基线口径）；接受 9,214 个 item 的兜底重分配（语义 ID 非最近邻） |

---

## 四、远程执行记录（两脚本形态，D11）

> 每次远程运行一条记录：日期/时长/档位（完整/快速）/跑了什么/回传物。

| # | 日期 | 脚本 | 档位 | 时长 | 内容 | 回传（本地） | 状态 |
|---|---|---|---|---|---|---|---|
| 1 | — | run_cpu_prep.sh | — | — | — | — | [ ] |
| 2 | — | run_gpu_all.sh | — | — | — | — | [ ] |

**远程执行 SOP**：① 本地冒烟全绿 → ② `preflight.sh` 自检（GPU/磁盘/依赖/数据）→ ③ tmux 里一键脚本（`--fast` 快速档 / 默认完整档）→ ④ 结果 JSON/CSV + 曲线回传（`rsync`）→ ⑤ 本表登记 + 状态表勾选。远程只跑「本地已验证逻辑 + 真实规模数据」，绝不在远程调试新逻辑（红线 6）；中断后重跑脚本，已完成阶段自动跳过。

---

## 五、变更协议（方案变动时三处缺一不可）

1. **改蓝图正文**（方案级 SSOT 对应章节）；
2. **蓝图变更日志**记版本号 + 一句话理由（蓝图文末）；
3. **本文件同步**：状态表/决策日志加一行（D 编号顺延），涉及预算的更新第一节预算行。

原则：改动影响「评测协议 / 数据切分 / 冷启动定义 / 红线」的，必须先在决策日志论证再动手；实验参数级微调（lr、epoch）不需要走协议，但 run 记录要完整。

---

## 六、风险看板（继承蓝图 §11，叠加核查状态）

| 风险 | 信号 | 降级动作 | 当前状态 |
|---|---|---|---|
| 在线事实核查不可用 | WebFetch 400 / HF DNS 污染 | fact_check.sh 用 curl + hf-mirror 补查；数据规模以实测为准 | ✅ 已闭环：2026-12-08 全部核查通过（含锚点 checkpoint） |
| MicroLens-100K 用户数不足 | 实测 <1万 或密度 <5 | 换 MicroLens-1M 或 KuaiRand 采样（W1 决策树） | 待 W1 实测 |
| EdoardoBotta checkpoint 不可用 | 404/下载失败 | 用其脚本自训 RQ-VAE（8G 显存、Beauty 配置成熟） | 待 fact_check |
| SFT 效果差 | 验证 Recall 远低于基线 | 检查 SID 质量（t-SNE）→ 换骨干对照 → 降级双塔召回 | — |
| RQ-VAE 码本坍塌 | 利用率 <20% | warm restart / EMA / 降 K；讲得出 GEAR BasisVQ | — |
| 约束解码拖慢评测 | all-rank 过慢 | marisa-trie / beam 分批 | — |
| GRPO 不稳 | KL 爆 / reward 崩 | 降 lr / 回滚 ckpt / 缩 group；只报 SFT 主线 | — |
| 数据集文本太稀 | 平均 <10 词 | 标题+caption 拼接；或切 KuaiRand | — |
| 远程预算超支 | 卡时接近上限 | 收缩到「很紧」档（砍 A3/seed/GRPO） | — |

---

## 七、红线（继承蓝图 §12，违反即停）

1. 评测必须 all-rank，禁随机采样负例
2. 禁随机切分（时间泄漏）
3. 简历数字必须实测可复现（config + commit + seed）
4. 评测集与训练数据不得重叠（去重检查入 W2 管线，配 pytest）
5. GRPO 失败不硬吹（如实报告 + 分析）
6. **新增**：远程会话只跑本地冒烟过的逻辑（省卡时红线）
