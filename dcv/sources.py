"""Load tables from CSV folders or SQLite databases (no Parquet dependency)."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Union

import pandas as pd


def load_csv_dir(folder: Union[str, Path], tables: Iterable[str]) -> Dict[str, pd.DataFrame]:
    """Read <folder>/<table>.csv as strings so the contract, not pandas, decides types."""
    folder = Path(folder)
    out: Dict[str, pd.DataFrame] = {}
    for t in tables:
        p = folder / f"{t}.csv"
        if p.exists():
            out[t] = pd.read_csv(p, dtype=str, keep_default_na=False, na_values=[""])
    return out


def load_sqlite(db_path: Union[str, Path], tables: Iterable[str]) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    with sqlite3.connect(str(db_path)) as con:
        existing = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for t in tables:
            if t in existing:
                out[t] = pd.read_sql_query(f'SELECT * FROM "{t}"', con)
    return out


def write_sqlite(db_path: Union[str, Path], tables: Mapping[str, pd.DataFrame]) -> None:
    with sqlite3.connect(str(db_path)) as con:
        for name, df in tables.items():
            df.to_sql(name, con, if_exists="replace", index=False)
