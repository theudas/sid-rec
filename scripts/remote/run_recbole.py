#!/usr/bin/env python
"""RecBole 基线运行器（在 .venv-recbole 独立环境执行，不依赖主环境）。

同切分红线（蓝图 §12 / PLAN.md）：atomic 文件 + eval_args.split=LS(valid_and_test) +
group_by=user + order=time 等价于我们的时间 leave-one-out（test=最后一条，valid=倒数第二）。
运行器会做 test 交互数对账：与我们的 inter_test.parquet 行数不一致直接 fail。

输出（--out 指定的 JSON）：{model, test_inter_check, metrics:{Recall@k, NDCG@k}, ...}
用法：python run_recbole.py --model SASRec --data data/processed/main/recbole --out results/baseline_sasrec.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["SASRec", "BERT4Rec"])
    ap.add_argument("--data", required=True, help="RecBole 数据目录（含 sidrec.inter）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--topk", default="[5, 10, 20, 50]")
    args = ap.parse_args()

    import torch
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import init_logger, get_trainer

    dataset_dir = Path(args.data)  # {data_path}，其下为 sidrec/sidrec.inter（RecBole 约定）
    our_test = None
    # 对账：我们切分的 test 行数（inter_test.parquet 在 processed 主目录）
    test_parquet = dataset_dir.parent / "inter_test.parquet"
    if test_parquet.exists():
        import pandas as pd

        our_test = len(pd.read_parquet(test_parquet))

    topk = json.loads(args.topk)
    config = Config(
        model=args.model,
        dataset="sidrec",
        config_file_list=[],
        config_dict={
            "data_path": str(dataset_dir) + "/",
            "load_col": {"inter": ["user_id", "item_id", "timestamp"]},
            "eval_args": {
                "split": {"LS": "valid_and_test"},
                "group_by": "user",
                "order": "time",
                "mode": {"type": "full"},   # all-rank 红线：全量排序，不采样负例
            },
            "metrics": ["Recall", "NDCG", "MRR"],
            "topk": topk,
            "valid_metric": f"Recall@{topk[1] if len(topk) > 1 else topk[0]}",
            "epochs": args.epochs,
            "train_neg_sample_args": None,   # sequential 模型默认负采样关闭（全 softmax 交叉熵）
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "seed": 42,
            "show_progress": False,
            "eval_step": 20,
        },
    )
    init_logger(config)
    init_time = time.time()
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    # 同切分对账：RecBole test 集用户数必须等于我们的 test 行数
    n_rb_test = len(test_data.inter_feat.interaction)
    result = {"model": args.model, "recbole_test_inter": int(n_rb_test), "our_test_inter": our_test}
    if our_test is not None and n_rb_test != our_test:
        result["status"] = "SPLIT_MISMATCH"
        Path(args.out).write_text(json.dumps(result, indent=2))
        raise SystemExit(f"切分不一致：RecBole test={n_rb_test} vs ours={our_test}")

    trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, train_data.dataset)
    best_valid, best_test = trainer.fit(train_data, valid_data, test_data, show_progress=False)
    # best_test: dict like {'Recall@10': 0.05, 'NDCG@10': ...}
    metrics = {k: round(float(v), 6) for k, v in best_test.items() if isinstance(v, (int, float))}
    result.update({
        "status": "ok",
        "metrics": metrics,
        "best_valid": {k: round(float(v), 6) for k, v in best_valid.items() if isinstance(v, (int, float))},
        "wall_sec": round(time.time() - init_time, 1),
        "device": config["device"],
    })
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
