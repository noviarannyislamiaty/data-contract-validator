"""Split each table into clean rows and quarantined rows (row-level error checks)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, Union

import pandas as pd

from .validator import ValidationRun


def split_table(run: ValidationRun, table: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = run.tables[table].reset_index(drop=True)
    bad = run.bad_row_positions(table)
    mask = df.index.isin(list(bad))
    clean = df[~mask].copy()
    quarantined = df[mask].copy()
    quarantined["_dcv_failed_checks"] = [";".join(sorted(set(bad[i]))) for i in quarantined.index]
    quarantined["_dcv_batch"] = run.batch_id
    return clean, quarantined


def write_quarantine(run: ValidationRun, out_dir: Union[str, Path],
                     write_clean: bool = True) -> Dict[str, Dict[str, int]]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: Dict[str, Dict[str, int]] = {}
    for t in run.tables:
        if t not in run.row_counts:
            continue
        clean, q = split_table(run, t)
        if write_clean:
            clean.to_csv(out_dir / f"{t}.clean.csv", index=False)
        q.to_csv(out_dir / f"{t}.quarantine.csv", index=False)
        stats[t] = {"clean": int(len(clean)), "quarantined": int(len(q))}
    return stats
