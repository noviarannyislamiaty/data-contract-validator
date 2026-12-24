"""Seeded generator: 30 daily e-commerce batches for the fictional retailer
"Kestrel Goods", with known injected incidents (the ground truth for evaluation)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

START = pd.Timestamp("2026-11-01", tz="UTC")
N_DAYS = 30
CATEGORIES = ["electronics", "home", "beauty", "toys", "grocery", "sports"]
COUNTRIES = ["ID", "SG", "MY", "TH", "VN", "PH"]
STATUSES = ["placed", "shipped", "delivered", "cancelled", "returned"]
STATUS_P = [0.15, 0.25, 0.52, 0.05, 0.03]
PAYMENTS = ["card", "ewallet", "bank_transfer", "cod"]
DOMAINS = ["mailbox.example", "post.example", "inbox.example"]


@dataclass
class Incident:
    day: int
    table: str
    kind: str
    expected_checks: List[str]
    description: str
    bad_positions: List[int] = field(default_factory=list)  # row positions expected in quarantine


# day -> (table, kind, expected check names, description)
INCIDENT_PLAN: Dict[int, Tuple[str, str, List[str], str]] = {
    3: ("customers", "invalid_format", ["customers.email.regex"], "40 customer emails malformed"),
    6: ("orders", "schema_drift", ["orders.schema"], "column unit_price renamed to price"),
    9: ("customers", "null_spike", ["customers.email.null_rate"], "35% of customer emails null"),
    12: ("orders", "duplicate_keys", ["orders.order_id.unique", "orders.order_id.primary_key"],
         "60 orders re-sent (duplicate order_id)"),
    15: ("orders", "orphan_fk", ["orders.product_id.foreign_key"], "30 orders reference unknown products"),
    18: ("orders", "late_data", ["orders.order_ts.freshness"], "batch contains 3-day-old orders only"),
    21: ("orders", "type_drift", ["orders.quantity.type"], "25% of quantity values sent as text like '2 pcs'"),
    24: ("orders", "partial_load", ["orders.row_count"], "only ~30% of orders loaded"),
    27: ("orders", "distribution_shift", ["orders.status.distribution"], "cancelled share jumps to ~40%"),
}


def batch_id(day: int) -> str:
    return (START + pd.Timedelta(days=day - 1)).strftime("%Y-%m-%d")


def as_of(day: int) -> pd.Timestamp:
    """Batches land at 02:00 UTC the morning after the business day."""
    return START + pd.Timedelta(days=day, hours=2)


def make_products(rng: np.random.Generator, n: int = 120) -> pd.DataFrame:
    cats = rng.choice(CATEGORIES, n)
    price = np.round(np.exp(rng.normal(3.3, 1.0, n)).clip(1, 1500), 2)
    return pd.DataFrame({
        "product_id": [f"P-{i:04d}" for i in range(1, n + 1)],
        "name": [f"{c.title()} item {i}" for i, c in enumerate(cats, 1)],
        "category": cats,
        "list_price": price,
        "active": rng.random(n) > 0.05,
    })


def make_customers(rng: np.random.Generator, n0: int = 1500) -> pd.DataFrame:
    total = n0 + 25 * N_DAYS
    signup = [START - pd.Timedelta(days=int(d)) for d in rng.integers(1, 900, n0)]
    for day in range(1, N_DAYS + 1):
        k = 25
        signup += [START + pd.Timedelta(days=day - 1, hours=int(h)) for h in rng.integers(0, 23, k)]
    ids = [f"C-{i:05d}" for i in range(1, total + 1)]
    emails = [f"user{i}.{rng.integers(10, 99)}@{rng.choice(DOMAINS)}" for i in range(1, total + 1)]
    emails = [e if rng.random() > 0.01 else None for e in emails]  # ~1% legitimately missing
    tier = rng.choice(["bronze", "silver", "gold", None], total, p=[0.5, 0.25, 0.1, 0.15])
    return pd.DataFrame({
        "customer_id": ids,
        "email": emails,
        "country": rng.choice(COUNTRIES, total, p=[0.45, 0.12, 0.13, 0.12, 0.1, 0.08]),
        "signup_date": [s.strftime("%Y-%m-%dT%H:%M:%SZ") for s in signup],
        "loyalty_tier": tier,
    })


def make_orders(rng: np.random.Generator, day: int, customers: pd.DataFrame,
                products: pd.DataFrame) -> pd.DataFrame:
    date = START + pd.Timedelta(days=day - 1)
    weekend = date.dayofweek >= 5
    n = int(rng.poisson(420 * (1.25 if weekend else 1.0)))
    prod_idx = rng.integers(0, len(products), n)
    disc = np.round(rng.choice([0, 0, 0, 0.05, 0.1, 0.15, 0.2, 0.3], n), 2)
    price = np.round(products["list_price"].to_numpy()[prod_idx] * (1 - disc), 2).clip(0.1)
    secs = np.sort(rng.integers(0, 86400, n))
    return pd.DataFrame({
        "order_id": [f"ORD-{date.strftime('%Y%m%d')}-{i:05d}" for i in range(1, n + 1)],
        "customer_id": rng.choice(customers["customer_id"].to_numpy(), n),
        "product_id": products["product_id"].to_numpy()[prod_idx],
        "quantity": np.minimum(rng.geometric(0.55, n), 12),
        "unit_price": price,
        "discount": disc,
        "status": rng.choice(STATUSES, n, p=STATUS_P),
        "payment_method": rng.choice(PAYMENTS, n, p=[0.4, 0.35, 0.15, 0.1]),
        "order_ts": [(date + pd.Timedelta(seconds=int(s))).strftime("%Y-%m-%dT%H:%M:%SZ") for s in secs],
    })


DEFAULT_MAGNITUDE = {
    "invalid_format": 40, "null_spike": 0.35, "duplicate_keys": 60, "orphan_fk": 30,
    "late_data": 72.0, "type_drift": 0.25, "partial_load": 0.30, "distribution_shift": 0.37,
}

TABLE_OF_KIND = {v[1]: v[0] for v in INCIDENT_PLAN.values()}


def apply_incident(kind: str, df: pd.DataFrame, rng: np.random.Generator,
                   magnitude: Optional[float] = None) -> Tuple[pd.DataFrame, List[int]]:
    """Return a corrupted copy of ``df`` and the row positions that are bad.

    magnitude meaning per kind: invalid_format/duplicate_keys/orphan_fk = number of rows;
    null_spike/type_drift = fraction of rows; late_data = hours shifted back;
    partial_load = fraction of rows KEPT; distribution_shift = probability a row flips to 'cancelled'.
    """
    m = DEFAULT_MAGNITUDE.get(kind) if magnitude is None else magnitude
    df = df.copy()
    bad: List[int] = []
    if kind == "invalid_format":
        cand = np.flatnonzero(df["email"].notna().to_numpy())
        bad = sorted(rng.choice(cand, int(m), replace=False).tolist())
        df.loc[bad, "email"] = [e.replace("@", " at ").upper() for e in df.loc[bad, "email"]]
    elif kind == "schema_drift":
        df = df.rename(columns={"unit_price": "price"})
    elif kind == "null_spike":
        cand = np.flatnonzero(df["email"].notna().to_numpy())
        idx = rng.choice(cand, int(m * len(df)), replace=False)
        df.loc[idx, "email"] = None
    elif kind == "duplicate_keys":
        dup = df.sample(int(m), random_state=int(rng.integers(1e9)))
        start = len(df)
        df = pd.concat([df, dup], ignore_index=True)
        bad = list(range(start, start + int(m)))
    elif kind == "orphan_fk":
        bad = sorted(rng.choice(len(df), int(m), replace=False).tolist())
        df.loc[bad, "product_id"] = [f"P-9{rng.integers(100, 999)}" for _ in bad]
    elif kind == "late_data":
        ts = pd.to_datetime(df["order_ts"], utc=True) - pd.Timedelta(hours=float(m))
        df["order_ts"] = ts.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    elif kind == "type_drift":
        bad = sorted(rng.choice(len(df), int(m * len(df)), replace=False).tolist())
        df["quantity"] = df["quantity"].astype(object)
        df.loc[bad, "quantity"] = [f"{q} pcs" for q in df.loc[bad, "quantity"]]
    elif kind == "partial_load":
        df = df.iloc[: int(m * len(df))].reset_index(drop=True)
    elif kind == "distribution_shift":
        flip = rng.random(len(df)) < m
        df.loc[flip, "status"] = "cancelled"
    else:
        raise ValueError(f"unknown incident kind {kind}")
    return df, [int(b) for b in bad]


def _inject(day: int, tables: Dict[str, pd.DataFrame], rng: np.random.Generator) -> Optional[Incident]:
    if day not in INCIDENT_PLAN:
        return None
    table, kind, expected, desc = INCIDENT_PLAN[day]
    tables[table], bad = apply_incident(kind, tables[table], rng)
    return Incident(day=day, table=table, kind=kind, expected_checks=expected,
                    description=desc, bad_positions=bad)


def generate(seed: int = 42, inject: bool = True) -> Tuple[Dict[int, Dict[str, pd.DataFrame]], List[Incident]]:
    rng = np.random.default_rng(seed)
    products = make_products(rng)
    all_customers = make_customers(rng)
    batches: Dict[int, Dict[str, pd.DataFrame]] = {}
    incidents: List[Incident] = []
    for day in range(1, N_DAYS + 1):
        cutoff = as_of(day)
        signup = pd.to_datetime(all_customers["signup_date"], utc=True)
        customers = all_customers[signup < cutoff - pd.Timedelta(hours=2)].reset_index(drop=True)
        orders = make_orders(rng, day, customers, products)
        tables = {"products": products.copy(), "customers": customers.copy(), "orders": orders}
        inc = _inject(day, tables, rng) if inject else None
        if inc:
            incidents.append(inc)
        batches[day] = tables
    return batches, incidents


def write_batches(root: Union[str, Path], seed: int = 42) -> Tuple[Dict[int, Dict[str, pd.DataFrame]], List[Incident]]:
    root = Path(root)
    batches, incidents = generate(seed)
    manifest = []
    for day, tables in batches.items():
        d = root / f"day_{day:02d}"
        d.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            df.to_csv(d / f"{name}.csv", index=False)
        manifest.append({"day": day, "batch_id": batch_id(day), "as_of": as_of(day).isoformat(),
                         "folder": d.name, "rows": {k: int(len(v)) for k, v in tables.items()}})
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (root / "incidents.json").write_text(json.dumps([asdict(i) for i in incidents], indent=1), encoding="utf-8")
    return batches, incidents


if __name__ == "__main__":  # pragma: no cover
    write_batches(Path(__file__).resolve().parent.parent / "data" / "batches")
