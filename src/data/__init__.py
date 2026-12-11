"""数据模块：候选下载（sources）+ 清洗切分（prep）+ 统计与自动决策（stats）。

2026-12-11 重建说明（PLAN.md D15）：原实现因 .gitignore 无锚点规则（旧 `data/`
匹配任意层级目录）从未进入版本库且已丢失。本模块按已提交契约重建，行为规格以
测试为准：tests/test_data_prep.py、tests/test_pipeline_integration.py，
以及 src/pipeline/stages_cpu.py 的调用方式（download → prep_and_stats → decide）。
"""
