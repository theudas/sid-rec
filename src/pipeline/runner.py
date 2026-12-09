"""阶段运行器：两脚本体系的发动机。

设计（PLAN.md D11）：
- 每个阶段是一个函数 run_<name>(ctx) -> dict（返回 metrics dict）
- 完成标记：results/stages/<name>.done（含 manifest），已完成的阶段自动跳过（省卡时红线：
  GPU 脚本中断后重跑只补缺失阶段）
- 每阶段产物：results/<name>.json = manifest（时间/git commit/config/数据版本）+ metrics
- 失败即停（raise），不清除已完成阶段的 marker

指标体系的约定：metrics 全部 JSON 可序列化；数字一律 Python 原生 float/int（不留 numpy 类型）。
"""

from __future__ import annotations

import datetime as _dt
import json
import subprocess
import time
import traceback
from pathlib import Path
from typing import Callable


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()[:12]
    except Exception:
        return "unknown"


class StageRunner:
    def __init__(self, results_dir: str | Path = "results", data_version: str = "unknown", extra_meta: dict | None = None):
        self.results = Path(results_dir)
        self.stage_dir = self.results / "stages"
        self.results.mkdir(parents=True, exist_ok=True)
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        self.data_version = data_version
        self.extra_meta = extra_meta or {}
        self.summary: list[dict] = []

    def is_done(self, name: str) -> bool:
        return (self.stage_dir / f"{name}.done").exists()

    def mark_done(self, name: str, manifest: dict) -> None:
        (self.stage_dir / f"{name}.done").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str))

    def run(self, name: str, fn: Callable[[dict], dict], ctx: dict, force: bool = False) -> dict | None:
        """执行一个阶段；已完成则跳过。返回 manifest（跳过时返回 None）。"""
        if not force and self.is_done(name):
            print(f"[stage:{name}] 已完成，跳过（--force 可重跑）")
            return None
        print(f"[stage:{name}] 开始 ...")
        t0 = time.time()
        started = _dt.datetime.now().isoformat(timespec="seconds")
        try:
            metrics = fn(ctx) or {}
        except Exception:
            tb = traceback.format_exc()
            print(f"[stage:{name}] 失败：\n{tb}")
            (self.results / f"{name}.failed.txt").write_text(tb)
            raise
        elapsed = time.time() - t0
        manifest = {
            "stage": name,
            "status": "ok",
            "started": started,
            "finished": _dt.datetime.now().isoformat(timespec="seconds"),
            "elapsed_sec": round(elapsed, 1),
            "git_commit": _git_commit(),
            "data_version": self.data_version,
            **self.extra_meta,
            "metrics": fmt_jsonable(metrics),
        }
        out = self.results / f"{name}.json"
        out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str))
        self.mark_done(name, manifest)
        print(f"[stage:{name}] 完成（{elapsed:.1f}s）→ {out}")
        self.summary.append({"stage": name, "elapsed_sec": round(elapsed, 1), "result": out.name})
        return manifest


def load_metrics(results_dir: str | Path, name: str) -> dict | None:
    """读回某阶段的 metrics（跨阶段引用，如消融对比主结果）。"""
    p = Path(results_dir) / f"{name}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text()).get("metrics", {})


def fmt_jsonable(x):
    """numpy → 原生类型（metrics 落盘前的清洗）。"""
    import numpy as np

    if isinstance(x, dict):
        return {k: fmt_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [fmt_jsonable(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.ndarray):
        return fmt_jsonable(x.tolist())
    return x
