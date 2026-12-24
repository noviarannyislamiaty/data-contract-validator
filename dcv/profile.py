"""Reference profiles (for distribution checks) and the row-count history store."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

import numpy as np
import pandas as pd

from .checks import coerce
from .contract import Contract


def profile_column(values: pd.Series, col_type: str, bins: int = 10, sample_size: int = 2000,
                   seed: int = 0) -> Dict[str, Any]:
    coerced, _ = coerce(values, col_type)
    v = coerced.dropna()
    if col_type in ("integer", "float"):
        arr = v.to_numpy(dtype=float)
        if len(arr) == 0:
            raise ValueError("cannot profile an empty numeric column")
        qs = np.unique(np.quantile(arr, np.linspace(0, 1, bins + 1)))
        if len(qs) < 2:
            qs = np.array([arr.min() - 0.5, arr.max() + 0.5])
        edges = qs.copy()
        edges[0], edges[-1] = -np.inf, np.inf
        idx = np.searchsorted(edges[1:-1], arr, side="right")
        counts = np.bincount(idx, minlength=len(edges) - 1).astype(float)
        rng = np.random.default_rng(seed)
        sample = arr if len(arr) <= sample_size else rng.choice(arr, sample_size, replace=False)
        return {
            "kind": "numeric",
            "edges": [float(x) for x in edges],
            "proportions": (counts / counts.sum()).round(6).tolist(),
            "sample": [float(x) for x in sample],
            "n": int(len(arr)),
        }
    props = v.astype(str).value_counts(normalize=True)
    return {"kind": "categorical", "proportions": {k: round(float(p), 6) for k, p in props.items()},
            "n": int(len(v))}


def build_profile(contract: Contract, tables: Mapping[str, pd.DataFrame]) -> Dict[str, Dict[str, Any]]:
    """Profile every column that has a distribution check, from reference data."""
    out: Dict[str, Dict[str, Any]] = {}
    for tname, tspec in contract.tables.items():
        if tname not in tables:
            continue
        for d in tspec.distributions:
            ctype = tspec.columns[d.column].type
            if ctype == "datetime":
                continue
            out.setdefault(tname, {})[d.column] = profile_column(tables[tname][d.column], ctype, bins=d.bins)
    return out


def save_profile(profile: Dict[str, Any], path: Union[str, Path]) -> None:
    def fix(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: fix(v) for k, v in x.items()}
        if isinstance(x, list):
            return [fix(v) for v in x]
        if isinstance(x, float) and not np.isfinite(x):
            return "inf" if x > 0 else "-inf"
        return x
    Path(path).write_text(json.dumps(fix(profile), indent=1), encoding="utf-8")


def load_profile(path: Union[str, Path]) -> Dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    def fix(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: fix(v) for k, v in x.items()}
        if isinstance(x, list):
            return [fix(v) for v in x]
        if x == "inf":
            return float("inf")
        if x == "-inf":
            return float("-inf")
        return x
    return fix(data)


class HistoryStore:
    """Row-count history per table. Anomalous batches are recorded but excluded
    from the baseline so an incident does not poison future thresholds."""

    def __init__(self, path: Optional[Union[str, Path]] = None):
        self.path = Path(path) if path else None
        self.data: Dict[str, List[Dict[str, Any]]] = {}
        if self.path and self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8")).get("row_counts", {})

    def baseline(self, table: str) -> List[float]:
        return [float(r["count"]) for r in self.data.get(table, []) if not r.get("anomalous")]

    def record(self, table: str, batch_id: str, count: int, anomalous: bool) -> None:
        rows = [r for r in self.data.get(table, []) if r["batch"] != batch_id]
        rows.append({"batch": batch_id, "count": int(count), "anomalous": bool(anomalous)})
        self.data[table] = rows

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"row_counts": self.data}, indent=1), encoding="utf-8")
