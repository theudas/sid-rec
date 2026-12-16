"""GPU 阶段（run_gpu_all.sh 调用）：锚点 → 编码 → SID → SFT → 消融 → GRPO → 主表。

所有阶段幂等（marker 断点续跑）。每个 SFT 变体统一走 _run_variant：
  encode（或复用）→ SID（或复用/变体）→ Qwen SFT → generate_and_eval → results/<tag>.json
主表聚合全部变体 → results/master_table.{json,csv,md}（简历量化数字的唯一来源）。
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..decoding.trie import build_trie  # noqa: F401 （保留 import 供脚本级使用）
from ..eval.generate import generate_and_eval
from ..model.sequence import Split, build_sft_examples, leave_one_out_split, check_leakage
from ..model.vocab import adapt_tokenizer
from ..sid.assign import assign_p2, SIDTable
from ..sid.diagnostics import diagnose, format_report
from ..sid.io import load_sid_table, save_sid_table
from ..sid.rqvae import RQVAE
from ..train.sft import train_sft


# ---------- 公共工具 ----------

def _load_main(ctx: dict) -> tuple[pd.DataFrame, Split]:
    main = Path(ctx["main_dir"])
    items = pd.read_parquet(main / "items.parquet")
    split = Split(
        train=pd.read_parquet(main / "inter_train.parquet"),
        valid=pd.read_parquet(main / "inter_valid.parquet"),
        test=pd.read_parquet(main / "inter_test.parquet"),
    )
    check_leakage(split)
    return items, split


def _load_embeddings(path: Path) -> np.ndarray:
    return np.load(path)


def _embed_lut(items: pd.DataFrame, emb: np.ndarray) -> dict[str, np.ndarray]:
    return {iid: emb[i] for i, iid in enumerate(items["item"].tolist())}


def _train_sid(ctx: dict, embeddings: np.ndarray, items: pd.DataFrame, split: Split,
               num_levels: int, codebook_size: int, protocol: str, tag: str) -> tuple[SIDTable, dict]:
    """训练 RQ-VAE 并分配语义 ID（P2：仅训练期 item 参与训练；冷启动物品冻结分配）。"""
    cfg = ctx["cfg"]["sid"]
    train_items = set(split.train["item"].unique())
    mask = items["item"].isin(train_items).to_numpy()
    x_train = torch.tensor(embeddings[mask], dtype=torch.float32)
    x_cold = torch.tensor(embeddings[~mask], dtype=torch.float32)
    rq = RQVAE(embeddings.shape[1], cfg.get("hidden_dim", 512), num_levels, codebook_size,
               commitment=cfg.get("commitment", 0.25), seed=cfg.get("seed", 42))
    t0 = time.time()
    hist = rq.fit(x_train, epochs=cfg.get("epochs", 60), batch_size=cfg.get("batch_size", 1024),
                  lr=cfg.get("lr", 1e-3), log_every=10,
                  device="cuda" if torch.cuda.is_available() else "cpu")
    sid_wall = time.time() - t0
    table = assign_p2(items["item"][mask].tolist(), x_train,
                      items["item"][~mask].tolist(), x_cold, rq,
                      max_dedup_tokens=int(cfg.get("max_dedup", 32)),
                      seed=int(cfg.get("seed", 42)))
    table.metadata.update({"codebook_sizes": [codebook_size] * num_levels, "num_levels": num_levels,
                           "protocol": protocol, "fit_wall_sec": round(sid_wall, 1)})
    diag = diagnose(table)
    # 训练曲线与坍塌监控
    metrics = {
        "num_levels": num_levels, "codebook_size": codebook_size,
        "recon_first": hist[0]["recon"] if hist else None, "recon_last": hist[-1]["recon"] if hist else None,
        "fit_wall_sec": round(sid_wall, 1),
        "diagnostics": diag,
    }
    save_sid_table(table, Path(ctx["runs_dir"]) / tag)
    torch.save(rq.state_dict(), Path(ctx["runs_dir"]) / tag / "rqvae.pt")
    results_dir = Path(ctx["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"sid_diagnosis_{tag}.md").write_text(format_report(diag))
    return table, metrics


def _run_sft_variant(ctx: dict, tag: str, backbone: str, sid_table: SIDTable, split: Split,
                     items: pd.DataFrame, embeddings: np.ndarray, epochs: int | None = None,
                     seed: int | None = None, eval_beam: int | None = None,
                     max_test_users: int | None = "cfg") -> dict:
    """统一 SFT+评测入口（主线 / seeds / 消融共用）。产物：runs/<tag> + results/<tag>.json（metrics）。"""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = ctx["cfg"]
    tcfg = dict(cfg["train_sft"])
    if epochs is not None:
        tcfg["epochs"] = epochs
    if seed is not None:
        tcfg["seed"] = seed
    num_levels = sid_table.metadata["num_levels"]
    codebook_size = sid_table.metadata["codebook_sizes"][0]

    out_dir = Path(ctx["runs_dir"]) / tag
    tcfg.update({"output_dir": str(out_dir)})
    log_path = out_dir / "trainer_log.json"
    if log_path.exists() and (out_dir / "config.json").exists():
        # 训练已完成（train_sft 收尾时 save_model + 写 trainer_log.json），上次可能中断在评测阶段：
        # 直接从 out_dir 加载已保存的模型/tokenizer 跳过训练，只重跑评测（不浪费整轮 SFT）。
        print(f"[{tag}] 训练已完成（trainer_log.json 存在）→ 跳过训练，仅重跑评测")
        tokenizer = AutoTokenizer.from_pretrained(out_dir, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            out_dir, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True, attn_implementation="sdpa",
        )
        _hist = json.loads(log_path.read_text())
        n_new = int(len(tokenizer.get_added_vocab()))
        sft_wall = float(_hist[-1].get("train_runtime", 0.0)) if _hist else 0.0
        mem_gb = 0.0
    else:
        tokenizer = AutoTokenizer.from_pretrained(backbone, trust_remote_code=True)
        n_new = adapt_tokenizer(tokenizer, num_levels, codebook_size, cfg["sid"].get("max_dedup", 32))
        model = AutoModelForCausalLM.from_pretrained(
            backbone, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True, attn_implementation="sdpa",
        )
        model.resize_token_embeddings(len(tokenizer))

        examples = build_sft_examples(split, sid_table, num_levels,
                                      max_history=cfg["data"]["max_history"])
        # 预算档：训练样本上限（时间序列全量位置中确定性采样）
        max_ex = tcfg.get("max_examples")
        if max_ex and len(examples) > max_ex:
            import random as _random

            n_full = len(examples)
            examples = _random.Random(tcfg["seed"]).sample(examples, int(max_ex))
            print(f"[{tag}] 训练样本采样：{max_ex}/{n_full}")
        # 断点续跑（省卡时红线）：上次中断留下的 checkpoint-* 自动续，最坏损失 save_steps 步。
        # trainer_log.json 由 train_sft 在训练完整结束后写入 = 上次已跑完，此时不续（走上面的跳过分支）。
        # 改 SID 表/骨干/数据后旧 ckpt 不兼容：重跑前删 runs/<tag>/checkpoint-*。
        _ckpts = [p for p in out_dir.glob("checkpoint-*") if p.name.rsplit("-", 1)[-1].isdigit()]
        if _ckpts:
            latest = max(_ckpts, key=lambda p: int(p.name.rsplit("-", 1)[-1]))
            tcfg["resume_from_checkpoint"] = str(latest)
            print(f"[{tag}] 断点续跑：{latest.name}")
        t0 = time.time()
        train_sft(model, tokenizer, examples, tcfg)
        sft_wall = time.time() - t0
        mem_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0

    # 评测（generate_and_eval 共用路径；max_test_users 为预算档采样）
    model.eval()
    beam = eval_beam or cfg["eval"]["main_beam"]
    if max_test_users == "cfg":
        max_test_users = cfg["eval"].get("max_test_users")
    res = generate_and_eval(
        model=model, tokenizer=tokenizer, split=split, sid_table=sid_table,
        embeddings=_embed_lut(items, embeddings), num_levels=num_levels,
        beam=beam, batch_size=max(1, 16 // (beam // 8 or 1)), k_list=tuple(cfg["eval"]["k_list"]),
        ild_k=cfg["eval"]["ild_k"], max_history=cfg["data"]["max_history"],
        max_test_users=max_test_users,
    )
    m = res["metrics"]
    m.update({
        "tag": tag, "backbone": backbone, "n_new_tokens": n_new, "seed": tcfg["seed"],
        "sft_wall_sec": round(sft_wall, 1), "peak_gpu_mem_gb": round(mem_gb, 2),
    })
    # loss 曲线（从 Trainer 的 checkpoint 读 log_history）
    log_path = out_dir / "trainer_log.json"
    if log_path.exists():
        m["loss_curve"] = json.loads(log_path.read_text())
    return m


# ---------- 各阶段 ----------

def stage_anchor_beauty(ctx: dict) -> dict:
    """协议锚点：EdoardoBotta/RQ-VAE-Recommender 在 Amazon Beauty 跑通并记录指标。

    与社区公开值 ±20% 内即通过（蓝图 W1 验收）。独立 venv（其依赖与主环境隔离）。
    """
    cfg = ctx["cfg"]["anchor"]
    if not cfg.get("enabled", True):
        return {"skipped": "anchor.enabled=false"}
    root = Path(ctx["runs_dir"]) / "anchor"
    root.mkdir(parents=True, exist_ok=True)
    repo = root / "RQ-VAE-Recommender"
    if not repo.exists():
        subprocess.run(["git", "clone", "--depth", "1", cfg["repo"], str(repo)], check=True)
    venv = root / "venv"
    if not (venv / "bin" / "python").exists():
        subprocess.run(["uv", "venv", str(venv)], check=True)
        subprocess.run(["uv", "pip", "install", "--python", str(venv / "bin" / "python"),
                        "-e", str(repo)], check=True)
    import os

    env = {**os.environ, "HF_ENDPOINT": os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")}
    log = root / "decoder_stdout.log"
    t0 = time.time()
    with open(log, "w") as f:
        r = subprocess.run(
            [str(venv / "bin" / "rqvae-train-decoder"), cfg["gin_config"]],
            cwd=repo, stdout=f, stderr=subprocess.STDOUT, env=env,
        )
    wall = time.time() - t0
    text = log.read_text(errors="ignore")
    # 通用指标解析：抓取所有 metric@k = value 形态
    hits = re.findall(r"([A-Za-z_]+@\d+)\s*[:=]\s*([0-9.]+)", text)
    metrics = {k: float(v) for k, v in hits}
    return {"wall_sec": round(wall, 1), "exit_code": r.returncode, "parsed_metrics": metrics,
            "log": str(log)}


def stage_encode_main(ctx: dict) -> dict:
    """主线内容编码：Qwen3-Embedding-0.6B（vLLM 批量，仅远程 GPU）。"""
    items, _ = _load_main(ctx)
    cfg = ctx["cfg"]["encoding"]
    from ..encoding.vllm_backend import VLLMEncoder

    enc = VLLMEncoder(model_name=cfg["main_model"], instruct=cfg["instruct"],
                      batch_size=cfg.get("batch_size", 256), mrl_dim=cfg.get("mrl_dim"))
    t0 = time.time()
    emb = enc.encode(items["text"].tolist())
    wall = time.time() - t0
    out = Path(ctx["runs_dir"]) / "encode_main"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", emb)
    return {
        "model": cfg["main_model"], "dim": int(emb.shape[1]), "n_items": int(emb.shape[0]),
        "wall_sec": round(wall, 1), "throughput_items_per_sec": round(emb.shape[0] / max(wall, 1e-9), 1),
    }


def stage_sid_main(ctx: dict) -> dict:
    items, split = _load_main(ctx)
    emb = _load_embeddings(Path(ctx["runs_dir"]) / "encode_main" / "embeddings.npy")
    cfg = ctx["cfg"]["sid"]
    table, metrics = _train_sid(ctx, emb, items, split, cfg["num_levels"], cfg["codebook_size"],
                                cfg.get("protocol", "p2"), "sid_main")
    ctx["sid_table"] = table
    return metrics


def stage_sft_main(ctx: dict) -> dict:
    items, split = _load_main(ctx)
    emb = _load_embeddings(Path(ctx["runs_dir"]) / "encode_main" / "embeddings.npy")
    table = load_sid_table(Path(ctx["runs_dir"]) / "sid_main")
    return _run_sft_variant(ctx, "sft_main", ctx["cfg"]["model"]["main_backbone"], table,
                            split, items, emb)


def stage_sft_seeds(ctx: dict) -> dict:
    """主对比行 3 seed：42 已含（sft_main），此处跑 43/44。"""
    items, split = _load_main(ctx)
    emb = _load_embeddings(Path(ctx["runs_dir"]) / "encode_main" / "embeddings.npy")
    table = load_sid_table(Path(ctx["runs_dir"]) / "sid_main")
    out = {}
    n_seeds = ctx["cfg"]["eval"].get("n_seeds", 3)
    for seed in range(43, 43 + max(0, n_seeds - 1)):
        tag = f"sft_seed{seed}"
        out[tag] = _run_sft_variant(ctx, tag, ctx["cfg"]["model"]["main_backbone"], table,
                                    split, items, emb, seed=seed)
    return {"seeds": out}


def stage_a1_random_id(ctx: dict) -> dict:
    """A1：随机 ID 对照（同长度分布、同 0.5B 骨干；与 a3 的 [3,256] 语义 ID 对照）。"""
    import random as _random

    items, split = _load_main(ctx)
    emb = _load_embeddings(Path(ctx["runs_dir"]) / "encode_main" / "embeddings.npy")
    n_items = len(items)
    L, K = 3, 256
    rng = _random.Random(123)
    codes = [tuple(rng.randrange(K) for _ in range(L)) for _ in range(n_items)]
    from ..sid.assign import DedupAssigner, _allocate

    assigner = DedupAssigner(max_dedup_tokens=ctx["cfg"]["sid"].get("max_dedup", 32))
    stats = {"overflow_reassigned": 0}
    alloc_rng = _random.Random(456)
    finals, full = [], []
    for c in codes:
        fc_c, fc = _allocate(c, assigner, K, stats, alloc_rng)
        finals.append(fc_c)
        full.append(fc)
    codes = finals
    table = SIDTable(
        item_ids=items["item"].tolist(), codes=codes, full_codes=full,
        train_item_mask=np.ones(n_items, dtype=bool),
        metadata={"num_levels": L, "codebook_sizes": [K] * L, "protocol": "random_id_a1", **stats},
    )
    save_sid_table(table, Path(ctx["runs_dir"]) / "sid_random_a1")
    m = _run_sft_variant(ctx, "a1_random_id", ctx["cfg"]["model"]["small_backbone"], table,
                         split, items, emb,
                         max_test_users=ctx["cfg"]["ablations"].get("a3_max_test_users", "cfg"))
    m["note"] = "随机 ID：code 均匀采样，与语义结构无关；对照 = a3_semantic_3_256（同骨干同 (L,K)）"
    return m


def _encode_with_st(ctx: dict) -> np.ndarray:
    """A2 消融编码：SentenceT5（CPU/GPU 均可，走 sentence-transformers backend）。"""
    items, _ = _load_main(ctx)
    from ..encoding.backend import SentenceTransformerEncoder

    enc = SentenceTransformerEncoder(ctx["cfg"]["encoding"]["ablation_encoder"])
    t0 = time.time()
    emb = enc.encode(items["text"].tolist())
    out = Path(ctx["runs_dir"]) / "encode_st"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", emb)
    print(f"[A2] SentenceT5 编码 {emb.shape}（{time.time() - t0:.1f}s）")
    return emb


def stage_a2_encoder(ctx: dict) -> dict:
    items, split = _load_main(ctx)
    emb = _encode_with_st(ctx)
    cfg = ctx["cfg"]["sid"]
    table, sid_m = _train_sid(ctx, emb, items, split, cfg["num_levels"], cfg["codebook_size"],
                              cfg.get("protocol", "p2"), "sid_st_a2")
    m = _run_sft_variant(ctx, "a2_st_encoder", ctx["cfg"]["model"]["small_backbone"], table,
                         split, items, emb,
                         max_test_users=ctx["cfg"]["ablations"].get("a3_max_test_users", "cfg"))
    m["sid"] = sid_m
    m["note"] = "A2：SentenceT5 vs Qwen3-Embedding（对照 = a3_semantic_3_256）"
    return m


def stage_a3_codebook(ctx: dict) -> dict:
    """A3：(L,K) 扫描（0.5B 骨干，P4 收缩网格）。[3,256] 兼作语义 ID 基线。"""
    items, split = _load_main(ctx)
    emb = _load_embeddings(Path(ctx["runs_dir"]) / "encode_main" / "embeddings.npy")
    out = {}
    for L, K in ctx["cfg"]["ablations"]["a3_codebook_grid"]:
        sid_tag = f"sid_a3_{L}_{K}"
        table, sid_m = _train_sid(ctx, emb, items, split, L, K, "p2", sid_tag)
        m = _run_sft_variant(ctx, f"a3_semantic_{L}_{K}", ctx["cfg"]["model"]["small_backbone"],
                             table, split, items, emb,
                             max_test_users=ctx["cfg"]["ablations"].get("a3_max_test_users", "cfg"))
        m["sid"] = sid_m
        out[f"L{L}_K{K}"] = m
    return {"grid": out}


def stage_a4_beam(ctx: dict) -> dict:
    """A4：beam 宽度扫描（复用主线 checkpoint，只重评测）。"""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    items, split = _load_main(ctx)
    emb = _load_embeddings(Path(ctx["runs_dir"]) / "encode_main" / "embeddings.npy")
    table = load_sid_table(Path(ctx["runs_dir"]) / "sid_main")
    ckpt = Path(ctx["runs_dir"]) / "sft_main"
    cfg = ctx["cfg"]
    tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True, attn_implementation="sdpa",
    )
    L = table.metadata["num_levels"]
    out = {}
    for beam in cfg["eval"]["beam_sweep"] + [cfg["eval"]["main_beam"]]:
        res = generate_and_eval(
            model=model, tokenizer=tokenizer, split=split, sid_table=table,
            embeddings=_embed_lut(items, emb), num_levels=L, beam=beam,
            batch_size=max(1, 64 // beam), k_list=tuple(cfg["eval"]["k_list"]),
            ild_k=cfg["eval"]["ild_k"], max_history=cfg["data"]["max_history"],
            max_test_users=cfg["eval"].get("max_test_users"),
        )
        out[f"beam{beam}"] = res["metrics"]
    return {"sweep": out}


def stage_grpo(ctx: dict) -> dict:
    """GRPO 对齐（trl）。奖励 = 1[hit] + 0.2·合法 − 0.5·非法 − 0.01·超长（D13：rollout 不加 trie 约束）。"""
    cfg = ctx["cfg"]
    if not cfg["train_grpo"].get("enabled", True):
        return {"skipped": "train_grpo.enabled=false"}
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    items, split = _load_main(ctx)
    emb = _load_embeddings(Path(ctx["runs_dir"]) / "encode_main" / "embeddings.npy")
    table = load_sid_table(Path(ctx["runs_dir"]) / "sid_main")
    L = table.metadata["num_levels"]
    # 训练样本：train+valid 的每个 (历史→目标) 位置
    examples = build_sft_examples(split, table, L, max_history=cfg["data"]["max_history"])
    from ..model.vocab import SID_START

    rows = []
    for ex in examples:
        toks = ["<bos>"] + ex["prompt"] + [SID_START]
        rows.append({"prompt": " ".join(toks), "target": " ".join(ex["target"])})
    ds = Dataset.from_list(rows)
    # completion 文本 → full_code：切词后取 <sid_c*>/<sid_d*> token
    sid_token_re = re.compile(r"<sid_(?:c\d+_\d+|d\d+)>")

    ckpt = Path(ctx["runs_dir"]) / "sft_main"
    tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt, torch_dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa",
    )

    def reward_hit(completions, target=None, **kwargs):
        """r = 1[completion==target SID] + 0.2·合法格式 − 0.5·非法 − 0.01·超长。"""
        rewards = []
        for comp, tgt in zip(completions, target or [None] * len(completions)):
            toks = sid_token_re.findall(comp)
            if not toks:
                rewards.append(-0.5)
                continue
            r = 0.2  # 合法格式基分
            if tgt is not None:
                r += 1.0 if " ".join(toks) == tgt else 0.0
            if len(toks) > L + 1:
                r -= 0.01 * (len(toks) - L - 1)
            rewards.append(r)
        return rewards

    g = cfg["train_grpo"]
    gcfg = GRPOConfig(
        output_dir=str(Path(ctx["runs_dir"]) / "grpo"),
        num_generations=g["num_generations"], per_device_train_batch_size=g["per_device_batch"],
        max_completion_length=g["max_completion_length"],
        beta=g["beta"], learning_rate=g["lr"], logging_steps=5, save_strategy="epoch",
        report_to=[], bf16=torch.cuda.is_available(),
        gradient_checkpointing=g.get("gradient_checkpointing", False),  # 48G 卡防 OOM 开关（默认关，D15）
        temperature=1.0, top_p=1.0, num_train_epochs=1,
        max_steps=g["steps"],
    )
    trainer = GRPOTrainer(
        model=model, reward_funcs=[reward_hit], args=gcfg,
        train_dataset=ds.remove_columns([c for c in ds.column_names if c not in ("prompt", "target")]),
        processing_class=tokenizer,
    )
    t0 = time.time()
    trainer.train()
    trainer.save_model(str(Path(ctx["runs_dir"]) / "grpo_final"))
    curves = [h for h in trainer.state.log_history if any(k.startswith(("reward", "kl", "entropy", "completions")) for k in h)]

    # GRPO 后评测（同一协议）
    del model, trainer
    import gc, torch as _t

    gc.collect()
    _t.cuda.empty_cache()
    model2 = AutoModelForCausalLM.from_pretrained(
        Path(ctx["runs_dir"]) / "grpo_final", torch_dtype=torch.bfloat16,
        trust_remote_code=True, attn_implementation="sdpa",
    )
    res = generate_and_eval(
        model=model2, tokenizer=tokenizer, split=split, sid_table=table,
        embeddings=_embed_lut(items, emb), num_levels=L,
        beam=cfg["eval"]["main_beam"], batch_size=8, k_list=tuple(cfg["eval"]["k_list"]),
        ild_k=cfg["eval"]["ild_k"], max_history=cfg["data"]["max_history"],
        max_test_users=cfg["eval"].get("max_test_users"),
    )
    return {"curves": curves, "post_eval": res["metrics"], "wall_sec": round(time.time() - t0, 1)}


def stage_master_table(ctx: dict) -> dict:
    """聚合 results/*.json → master_table.{json,csv,md}。简历量化数字的唯一来源。"""
    from ..eval.report import build_master_table

    return build_master_table(ctx["results_dir"])


GPU_STAGES = [
    ("anchor_beauty", stage_anchor_beauty),
    ("encode_main", stage_encode_main),
    ("sid_main", stage_sid_main),
    ("sft_main", stage_sft_main),
    ("sft_seeds", stage_sft_seeds),
    ("a1_random_id", stage_a1_random_id),
    ("a2_encoder", stage_a2_encoder),
    ("a3_codebook", stage_a3_codebook),
    ("a4_beam", stage_a4_beam),
    ("grpo", stage_grpo),
    ("master_table", stage_master_table),
]


def main() -> None:
    import argparse

    from .runner import StageRunner

    ap = argparse.ArgumentParser(description="sid-rec GPU 阶段（run_gpu_all.sh 调用）")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--skip", nargs="*", help="跳过指定阶段（如 --skip anchor_beauty grpo）")
    args = ap.parse_args()

    import yaml

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    root = Path.cwd()
    ctx = {
        "root": str(root), "cfg": cfg,
        "raw_dir": str(root / "data/raw"),
        "processed_dir": str(root / "data/processed"),
        "main_dir": str(root / "data/processed/main"),
        "results_dir": str(root / "results"),
        "runs_dir": str(root / "runs"),
    }
    Path(ctx["runs_dir"]).mkdir(parents=True, exist_ok=True)
    skip = set(args.skip or [])
    dv_path = Path(ctx["results_dir"]) / "data_version.json"
    data_version = dv_path.read_text() if dv_path.exists() else "missing-run-cpu-prep-first"
    runner = StageRunner(results_dir=ctx["results_dir"], data_version=data_version)
    for name, fn in GPU_STAGES:
        if args.only and name not in args.only:
            continue
        if name in skip:
            print(f"[stage:{name}] 被跳过（--skip）")
            continue
        runner.run(name, fn, ctx, force=args.force)
    print(json.dumps([s for s in runner.summary], ensure_ascii=False))


if __name__ == "__main__":
    main()
