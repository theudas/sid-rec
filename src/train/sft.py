"""SFT：Qwen2.5 骨干 + 语义 ID 序列的全参微调（PLAN.md D07：HF Trainer + 自写 prompt-mask loss）。

训练样本（src/model/sequence.build_sft_examples）：
  input = [BOS] + 模板词 + 历史 SID + <sid_start> + 目标 SID + [EOS]
  label = prompt 部分 -100（不参与 loss），目标部分保留 + EOS

远程 A100 主线：bf16 + flash-attn（可选）+ AdamW，1.5B 全参 ~25-35G。
本地冒烟：同代码在 CPU/小模型上跑（fp32），逻辑一致性由 mini_e2e 验证。
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset


class SFTSidDataset(Dataset):
    def __init__(self, examples: list[dict], tokenizer, max_len: int = 512):
        """examples: build_sft_examples 的输出（prompt/target 为 token 字符串列表）。

        编码走 tokens_to_ids_via_text（与评测侧生成路径一致），input = [BOS] + prompt
        + target + [EOS]，label 只保留 target + EOS（prompt-mask）。
        """
        from ..model.vocab import tokens_to_ids_via_text

        self.data = []
        for ex in examples:
            prompt_ids = tokens_to_ids_via_text(tokenizer, ex["prompt"])
            target_ids = tokens_to_ids_via_text(tokenizer, ex["target"])
            input_ids = [tokenizer.bos_token_id] + prompt_ids + target_ids + [tokenizer.eos_token_id]
            labels = [-100] * (1 + len(prompt_ids)) + target_ids + [tokenizer.eos_token_id]
            input_ids, labels = input_ids[:max_len], labels[:max_len]
            self.data.append({"input_ids": input_ids, "labels": labels})

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class PadCollator:
    """右侧 padding；labels 补 -100。"""

    def __init__(self, pad_token_id: int):
        self.pad = pad_token_id

    def __call__(self, batch: list[dict]) -> dict:
        maxlen = max(len(b["input_ids"]) for b in batch)
        input_ids, labels, attn = [], [], []
        for b in batch:
            n = len(b["input_ids"])
            pad_n = maxlen - n
            input_ids.append(b["input_ids"] + [self.pad] * pad_n)
            labels.append(b["labels"] + [-100] * pad_n)
            attn.append([1] * n + [0] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }


def train_sft(model, tokenizer, examples: list[dict], cfg: dict) -> None:
    """薄封装：HF Trainer。cfg 见 configs/*.yaml 的 train 段。"""
    from transformers import Trainer, TrainingArguments

    ds = SFTSidDataset(examples, tokenizer, max_len=cfg.get("max_len", 512))
    args = TrainingArguments(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg.get("epochs", 3),
        per_device_train_batch_size=cfg.get("batch_size", 32),
        gradient_accumulation_steps=cfg.get("grad_accum", 1),
        learning_rate=cfg.get("lr", 1e-4),
        warmup_ratio=cfg.get("warmup_ratio", 0.03),
        lr_scheduler_type="cosine",
        logging_steps=cfg.get("logging_steps", 10),
        # 按步存盘 ≈ 30 分钟一份（当前档 26-35 步/分钟 × save_steps=1000）。不用 epoch 策略：
        # epochs=1 时唯一存盘点在训练结束，中途挂掉无 ckpt 可续（省卡时红线）。
        save_strategy="steps",
        save_steps=cfg.get("save_steps", 1000),
        bf16=cfg.get("bf16", torch.cuda.is_available()),
        # 防 OOM 配置开关（L40-48G 等显存贴脸场景，PLAN.md D15）：true 省激活显存、训练慢约 2-3 成。
        # 默认 false = 与 A100 设计档行为完全一致；远程只改 YAML 不改代码（红线 6）
        gradient_checkpointing=cfg.get("gradient_checkpointing", False),
        # use_reentrant=False：transformers 4.57 默认 reentrant 版本会告警并在部分
        # 架构上与输入 requires_grad 钩子耦合；非重入版更稳、显存收益相同。
        gradient_checkpointing_kwargs={"use_reentrant": False} if cfg.get("gradient_checkpointing", False) else None,
        report_to=[],
        dataloader_num_workers=0,
        # 断点续跑（省卡时红线）：pipeline 检测 runs/<tag>/checkpoint-* 自动续（_run_sft_variant）
        save_total_limit=cfg.get("save_total_limit", 2),
        seed=cfg.get("seed", 42),
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=PadCollator(tokenizer.pad_token_id))
    resume = cfg.get("resume_from_checkpoint")
    trainer.train(resume_from_checkpoint=resume if resume else None)
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    # loss/lr 曲线落盘（主表与训练曲线图的数据源）
    import json as _json
    from pathlib import Path as _P

    _P(cfg["output_dir"]).mkdir(parents=True, exist_ok=True)
    (_P(cfg["output_dir"]) / "trainer_log.json").write_text(_json.dumps(trainer.state.log_history))
