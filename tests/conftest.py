import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dcv import parse_contract  # noqa: E402

MINI = {
    "contract": "mini",
    "tables": {
        "customers": {
            "primary_key": "id",
            "columns": {
                "id": {"type": "string", "nullable": False, "unique": True, "regex": r"^C\d+$"},
                "email": {"type": "string", "max_null_fraction": 0.25},
                "tier": {"type": "string", "allowed": ["a", "b"]},
            },
        },
        "orders": {
            "primary_key": "oid",
            "columns": {
                "oid": {"type": "integer", "nullable": False},
                "cid": {"type": "string", "nullable": False, "references": "customers.id"},
                "qty": {"type": "integer", "min": 1, "max": 10},
                "price": {"type": "float", "min": 0},
                "ts": {"type": "datetime", "nullable": False},
                "paid": {"type": "boolean"},
            },
            "freshness": {"column": "ts", "max_age_hours": 24},
            "row_count": {"method": "zscore", "threshold": 3, "min_history": 3},
        },
    },
}


@pytest.fixture
def mini_contract():
    return parse_contract(MINI)


@pytest.fixture
def mini_tables():
    customers = pd.DataFrame({"id": ["C1", "C2", "C3", "C4"],
                              "email": ["a@x.io", None, "c@x.io", "d@x.io"],
                              "tier": ["a", "b", None, "a"]})
    orders = pd.DataFrame({"oid": [1, 2, 3], "cid": ["C1", "C2", "C3"], "qty": [1, 5, 10],
                           "price": [9.5, 0.0, 120.0],
                           "ts": ["2026-11-01T10:00:00Z", "2026-11-01T12:00:00Z", "2026-11-01T20:00:00Z"],
                           "paid": ["true", "false", "1"]})
    return {"customers": customers, "orders": orders}


@pytest.fixture
def contract_path():
    return ROOT / "contracts" / "ecommerce.yaml"
