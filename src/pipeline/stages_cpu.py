"""CPU 阶段（run_cpu_prep.sh 调用）：一切不需要 GPU 的工作。

阶段：download_all → prep_and_stats → decide_dataset → prefetch_models → recbole_baselines
每阶段幂等（marker），指标落 results/<stage>.json。上下文 ctx 由 shell 脚本注入（yaml config）。
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from ..data import sources
from ..data.prep import prepare_dataset
from ..data.stats import decide, evaluate_criteria, text_stats


def stage_download_all(ctx: dict) -> dict:
    cfg = ctx["cfg"]["data"]
    manifest = {}
    for name in cfg["candidates"]:
        try:
            manifest[name] = sources.download_candidate(name, ctx["raw_dir"])
        except Exception as e:  # 兜底候选下载失败不阻塞（决策时该候选标记不可用）
            manifest[name] = {"error": str(e)}
            print(f"[download] {name} 失败（继续其余候选）：{e}")
    ok = [n for n, m in manifest.items() if "error" not in m]
    if not ok:
        raise RuntimeError("所有候选数据集下载失败")
    return {"downloaded": manifest, "ok_candidates": ok}


def stage_prep_and_stats(ctx: dict) -> dict:
    cfg = ctx["cfg"]["data"]
    out: dict = {}
    for name in [n for n in cfg["candidates"] if (Path(ctx["raw_dir"]) / n).exists()]:
        spec = sources.CANDIDATES[name]
        raw = Path(ctx["raw_dir"]) / name
        print(f"[prep] === 候选 {name}（{spec['kind']}）===")
        if name == "kuairand_pure" and not list(raw.rglob("*.csv")):
            out[name] = {"error": "解压后未找到 csv"}
            continue
        try:
            stats = prepare_dataset(
                raw, Path(ctx["processed_dir"]) / name, kind=spec["kind"],
                title_header=spec.get("title_header"),
                min_user_len=cfg["min_user_len"], min_item_inter=cfg["min_item_inter"],
            )
            stats["text"] = text_stats(pd.read_parquet(Path(ctx["processed_dir"]) / name / "items.parquet"))
            stats["checks"] = evaluate_criteria(stats, spec.get("title_lang", "zh"))
            out[name] = stats
        except Exception as e:
            out[name] = {"error": str(e)}
    return {"candidates": out}


def stage_decide_dataset(ctx: dict) -> dict:
    prep = json.loads((Path(ctx["results_dir"]) / "prep_and_stats.json").read_text())["metrics"]["candidates"]
    prepared = {n: v for n, v in prep.items() if "error" not in v}
    decision = decide(prepared)
    choice = decision["choice"]
    # 主数据集软链到 data/processed/main（后续所有阶段只认 main）
    main = Path(ctx["processed_dir"]) / "main"
    if main.is_symlink() or main.exists():
        if main.is_symlink():
            main.unlink()
        else:
            shutil.rmtree(main)
    main.symlink_to(Path(ctx["processed_dir"]) / decision["choice"])
    ctx["main_dir"] = str(main)
    # 数据版本 = 候选 + 原始文件 md5（runner 的 data_version 用）
    dv = {"dataset": decision["choice"], "raw_md5": prep[decision["choice"]].get("raw_md5", {})}
    (Path(ctx["results_dir"]) / "data_version.json").write_text(json.dumps(dv, indent=2))
    return {"decision": decision, "data_version": dv}


def stage_prefetch_models(ctx: dict) -> dict:
    cfg = ctx["cfg"]
    models = list({
        cfg["encoding"]["main_model"],
        cfg["encoding"]["ablation_encoder"],
        cfg["model"]["main_backbone"],
        cfg["model"]["small_backbone"],
        "edobotta/rqvae-amazon-beauty",   # 锚点 checkpoint
    })
    return {"models": sources.download_hf_models(models)}


def stage_recbole_baselines(ctx: dict) -> dict:
    """SASRec / BERT4Rec（独立 venv）。同切分红线：原子文件 + LS valid_and_test = 我们的 leave-one-out，
    运行器内部做 test 用户数对账，不一致即 fail。"""
    cfg = ctx["cfg"]["baselines"]
    runner = Path(__file__).resolve().parents[2] / "scripts" / "remote" / "run_recbole.py"
    venv_py = Path(ctx["root"]) / cfg["recbole_venv"] / "bin" / "python"
    if not venv_py.exists():
        raise RuntimeError(f"RecBole venv 不存在：{venv_py}（shell 脚本负责创建）")
    out = {}
    for model in cfg["models"]:
        print(f"[baseline] {model} ...")
        r = subprocess.run(
            [str(venv_py), str(runner), "--model", model,
             "--data", str(Path(ctx["main_dir"]) / "recbole_data"),
             "--out", str(Path(ctx["results_dir"]) / f"baseline_{model.lower()}.json")],
            capture_output=True, text=True, cwd=ctx["root"],
        )
        if r.returncode != 0:
            stderr_tail = (r.stderr or "")[-1500:]
            stdout_tail = (r.stdout or "")[-1500:]
            (Path(ctx["results_dir"]) / f"baseline_{model.lower()}.stderr.txt").write_text(r.stderr[-20000:])
            (Path(ctx["results_dir"]) / f"baseline_{model.lower()}.stdout.txt").write_text(r.stdout[-50000:])
            # 无 stderr 输出 + 非零退出码 ≈ SIGKILL（OOM）：stdout 里能看到死前进度
            raise RuntimeError(
                f"{model} 基线失败（退出码 {r.returncode}）；子进程 stdout 末尾：\n{stdout_tail}\n"
                f"stderr 末尾：\n{stderr_tail}\n"
                f"（完整输出：results/baseline_{model.lower()}.std{{out,err}}.txt；退出码 -9/137 = OOM 击杀）"
            )
        metrics = json.loads((Path(ctx["results_dir"]) / f"baseline_{model.lower()}.json").read_text())
        out[model] = metrics
    return {"baselines": out}


CPU_STAGES = [
    ("download_all", stage_download_all),
    ("prep_and_stats", stage_prep_and_stats),
    ("decide_dataset", stage_decide_dataset),
    ("prefetch_models", stage_prefetch_models),
    ("recbole_baselines", stage_recbole_baselines),
]


def main() -> None:
    import argparse

    from .runner import StageRunner, fmt_jsonable

    ap = argparse.ArgumentParser(description="sid-rec CPU 阶段（run_cpu_prep.sh 调用）")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--force", action="store_true", help="重跑所有阶段（忽略 marker）")
    ap.add_argument("--only", nargs="*", help="只跑指定阶段")
    args = ap.parse_args()

    import yaml

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    root = Path.cwd()
    ctx = {
        "root": str(root), "cfg": cfg,
        "raw_dir": str(root / "data/raw"),
        "processed_dir": str(root / "data/processed"),
        "results_dir": str(root / "results"),
    }
    # main 软链由 decide_dataset 阶段创建；独立调用（如 --only recbole_baselines）时从磁盘恢复
    if (root / "data/processed/main").exists():
        ctx["main_dir"] = str(root / "data/processed/main")
    runner = StageRunner(results_dir=ctx["results_dir"], data_version="pending")
    for name, fn in CPU_STAGES:
        if args.only and name not in args.only:
            continue
        if name == "decide_dataset":
            # 决策后回填 data_version（后续 manifest 用）
            m = runner.run(name, fn, ctx, force=args.force)
            if m:
                runner.data_version = json.dumps(m["metrics"]["data_version"])
        else:
            runner.run(name, fn, ctx, force=args.force)
    print(json.dumps([s for s in runner.summary], ensure_ascii=False))


if __name__ == "__main__":
    main()
