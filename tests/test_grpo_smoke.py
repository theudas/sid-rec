"""GRPO 冒烟测试（tiny-gpt2 + CPU 2 步）：验证 trl 0.29 GRPOTrainer 与我们的奖励函数集成。

验证点：
- GRPOTrainer 接受纯文本 prompt 数据集 + 自定义 reward（target 列透传）
- reward 函数能从 completion 文本解析 SID token 并给出合法/命中/格式分
- 训练循环能跑通并产出 reward 曲线 log_history
（不验证效果，只验证机制；真实 GRPO 在远程 GPU 阶段 stage_grpo 跑）
"""

import re

import pytest

pytestmark = pytest.mark.integration


def test_grpo_smoke(tmp_path):
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    tok = AutoTokenizer.from_pretrained("sshleifer/tiny-gpt2")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained("sshleifer/tiny-gpt2")

    sid_re = re.compile(r"<sid_(?:c\d+_\d+|d\d+)>")
    tok.add_special_tokens({"additional_special_tokens": ["<sid_c0_1>", "<sid_c0_2>", "<sid_c1_1>", "<sid_start>"]})
    model.resize_token_embeddings(len(tok))

    rows = [
        {"prompt": "history <sid_c0_1> <sid_start>", "target": "<sid_c0_2> <sid_c1_1>"},
        {"prompt": "history <sid_c0_2> <sid_start>", "target": "<sid_c0_1> <sid_c1_1>"},
    ] * 4
    ds = Dataset.from_list(rows)

    def reward(completions, target=None, **kwargs):
        out = []
        for comp, tgt in zip(completions, target or []):
            toks = sid_re.findall(comp)
            if not toks:
                out.append(-0.5)
                continue
            r = 0.2
            if tgt:
                r += 1.0 if " ".join(toks) == tgt else 0.0
            out.append(r)
        return out

    cfg = GRPOConfig(
        output_dir=str(tmp_path / "grpo"),
        num_generations=2,
        per_device_train_batch_size=2,
        max_completion_length=6,
        max_steps=2,
        learning_rate=1e-5,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        use_vllm=False,
    )
    trainer = GRPOTrainer(model=model, reward_funcs=[reward], args=cfg, train_dataset=ds, processing_class=tok)
    trainer.train()
    logs = [h for h in trainer.state.log_history if "reward" in h]
    assert len(logs) >= 1, "GRPO 未产出 reward 日志"
    assert any("reward" in h for h in trainer.state.log_history)
