"""SID 表的持久化（runs/<sid_run>/ 下的 parquet + json）。"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .assign import SIDTable


def save_sid_table(table: SIDTable, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({
        "item": table.item_ids,
        "codes": [",".join(map(str, c)) for c in table.codes],
        "full_codes": [",".join(map(str, c)) for c in table.full_codes],
        "is_train": table.train_item_mask,
    })
    df.to_parquet(out / "sid_table.parquet")
    (out / "metadata.json").write_text(json.dumps(table.metadata, ensure_ascii=False, indent=2, default=str))
    return out / "sid_table.parquet"


def load_sid_table(out_dir: str | Path) -> SIDTable:
    out = Path(out_dir)
    df = pd.read_parquet(out / "sid_table.parquet")
    metadata = json.loads((out / "metadata.json").read_text())
    return SIDTable(
        item_ids=df["item"].tolist(),
        codes=[tuple(int(x) for x in s.split(",")) for s in df["codes"]],
        full_codes=[tuple(int(x) for x in s.split(",")) for s in df["full_codes"]],
        train_item_mask=df["is_train"].to_numpy(),
        metadata=metadata,
    )
