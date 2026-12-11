"""候选数据集下载与 HF 模型预取（W1，stages_cpu.stage_download_all / stage_prefetch_models 调用）。

数据源（2026-12-11 按官方门户/仓库实测复核，对应 PLAN.md D12）：
- MicroLens 官方下载门户 https://recsys.westlake.edu.cn/ （西湖大学，直连可用）
  - 1M：pairs.csv（~240MB，表头 user,item,timestamp 毫秒）+ title.csv（~8MB，无表头，中文）
  - 100K：pairs.csv（~18MB）+ title_en.csv（~1MB，英文翻译版）
- KuaiRand-Pure：zenodo record 10439422（tar.gz，md5 官方公布）；
  视频文本用补充文件 kuairand_video_captions.csv（zenodo record 18159199）。

失败语义：单候选下载失败 raise，由 stage_download_all 逐候选兜底（标记不可用，不阻塞）。
断点续跑：文件已存在即跳过；tar.gz 解压有 marker。不做 HTTP Range 断点续传
（远程一次性脚本场景，整体重传成本可接受，换取实现简单）。
"""

from __future__ import annotations

import hashlib
import os
import tarfile
import urllib.request
from pathlib import Path

_PORTAL = "https://recsys.westlake.edu.cn"

# 候选规格：kind 决定 prep 的加载器；title_lang 供 S4 判定与决策记录；
# files 为「落盘文件名 → 直链」（落盘名统一为 loader 期望的规范名）。
CANDIDATES: dict[str, dict] = {
    "microlens_1m": {
        "kind": "microlens",
        "title_lang": "zh",
        "files": {
            "pairs.csv": f"{_PORTAL}/MicroLens-1M-Dataset/MicroLens-1M_pairs.csv",
            "title.csv": f"{_PORTAL}/MicroLens-1M-Dataset/MicroLens-1M_title.csv",
        },
        "approx_bytes": {"pairs.csv": 240_000_000, "title.csv": 8_000_000},
    },
    "microlens_100k": {
        "kind": "microlens",
        "title_lang": "en",  # D12：100K 子集标题为英文翻译版
        "files": {
            "pairs.csv": f"{_PORTAL}/MicroLens-100k-Dataset/MicroLens-100k_pairs.csv",
            "title.csv": f"{_PORTAL}/MicroLens-100k-Dataset/MicroLens-100k_title_en.csv",
        },
        "approx_bytes": {"pairs.csv": 18_000_000, "title.csv": 1_000_000},
    },
    "kuairand_pure": {
        "kind": "kuairand",
        "title_lang": "zh",
        "files": {
            "KuaiRand-Pure.tar.gz": "https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz",
            "kuairand_video_captions.csv": "https://zenodo.org/records/18159199/files/kuairand_video_captions.csv",
        },
        "md5": {  # 官方 README 公布值（2026-12-11 抓取）
            "KuaiRand-Pure.tar.gz": "0820331067a3784d9691136f772b35a7",
            "kuairand_video_captions.csv": "9fd4e7587ffd0c8dc289d013858fb229",
        },
    },
}


def md5_of_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """流式 md5（240MB 级文件也可用）。"""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _download_file(url: str, dest: Path, expected_md5: str | None = None,
                   chunk: int = 1 << 20, timeout: int = 60) -> None:
    """下载到 .part 后原子改名；有官方 md5 则校验（失败即删，不留脏文件）。"""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    print(f"[download] {url}")
    # UA 必带：西湖门户反爬拦截 Python-urllib 默认 UA（实测 403，浏览器 UA 放行，2026-12-11）
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:120.0) Gecko/20100101 Firefox/120.0"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, next_report = 0, 0
        while True:
            block = r.read(chunk)
            if not block:
                break
            f.write(block)
            done += len(block)
            if done >= next_report:
                size = f"{done / total:.0%}" if total else f"{done >> 20}MB"
                print(f"[download]   {dest.name}: {size}", flush=True)
                next_report = done + (chunk << 5)  # 约每 32MB 一行
    if expected_md5:
        got = md5_of_file(tmp)
        if got != expected_md5:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"md5 校验失败 {dest.name}：期望 {expected_md5}，实得 {got}")
    tmp.replace(dest)
    print(f"[download] 完成 {dest.name}（{dest.stat().st_size >> 20}MB）")


def _extract_if_needed(dest: Path, target_dir: Path) -> bool:
    """tar.gz 解压（幂等：marker 文件控制）。返回是否执行了解压。"""
    marker = dest.with_name(dest.name + ".extracted")
    if marker.exists():
        return False
    print(f"[extract] {dest.name} ...")
    with tarfile.open(dest) as tar:
        try:
            tar.extractall(target_dir, filter="data")  # py>=3.12 安全过滤
        except TypeError:  # 旧版 tarfile 无 filter 参数
            tar.extractall(target_dir)
    marker.write_text("ok")
    return True


def download_candidate(name: str, raw_dir: str | Path) -> dict:
    """下载一个候选到 raw_dir/<name>/。成功返回 manifest（不含 error 键），失败 raise。"""
    if name not in CANDIDATES:
        raise KeyError(f"未知候选 {name}（CANDIDATES: {list(CANDIDATES)}）")
    spec = CANDIDATES[name]
    target = Path(raw_dir) / name
    target.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"files": {}}
    for fname, url in spec["files"].items():
        dest = target / fname
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[download] {fname} 已存在，跳过")
        else:
            _download_file(url, dest, expected_md5=spec.get("md5", {}).get(fname))
        manifest["files"][fname] = {
            "url": url,
            "bytes": dest.stat().st_size,
            "md5": md5_of_file(dest),
        }
        # 体积 sanity（仅告警：门户侧文件会更新，允许漂移）
        approx = spec.get("approx_bytes", {}).get(fname)
        if approx and dest.stat().st_size < approx * 0.5:
            print(f"[download] 警告：{fname} 体积远小于预期（{dest.stat().st_size} < ~{approx}）")
    extracted = []
    for dest in sorted(target.glob("*.tar.gz")):
        if _extract_if_needed(dest, target):
            extracted.append(dest.name)
    if extracted:
        manifest["extracted"] = extracted
    manifest["dir"] = str(target)
    return manifest


def download_hf_models(models: list[str]) -> dict:
    """HF 模型预取（snapshot_download，尊重 HF_ENDPOINT 镜像环境变量）。

    失败即 raise（fail-fast）：CPU 阶段幂等可重跑，把网络问题拦在 GPU 计费之前。
    """
    from huggingface_hub import snapshot_download

    out: dict = {}
    failures: list[str] = []
    for model in models:
        if model in ("mock",):  # 本地冒烟编码器，无权重可取
            out[model] = {"status": "skipped"}
            continue
        try:
            path = snapshot_download(repo_id=model)
            out[model] = {"status": "ok", "path": str(path)}
            print(f"[prefetch] {model} ✓")
        except Exception as e:  # noqa: BLE001 —— 逐模型收集后统一 fail-fast
            out[model] = {"status": "error", "error": str(e)}
            failures.append(model)
            print(f"[prefetch] {model} 失败：{e}")
    if failures:
        raise RuntimeError(
            f"模型预取失败（HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '未设置')}）：{failures}"
        )
    return out
