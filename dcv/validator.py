"""Run a contract against a set of tables."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

import pandas as pd

from . import checks as C
from .contract import Contract
from .profile import HistoryStore
from .results import CheckResult

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_USAGE = 2

SEVERITY_WEIGHT = {"error": 1.0, "warn": 0.5}


@dataclass
class ValidationRun:
    contract: str
    batch_id: str
    as_of: str
    results: List[CheckResult]
    row_counts: Dict[str, int]
    tables: Dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)

    # ---- aggregates
    def for_table(self, table: str) -> List[CheckResult]:
        return [r for r in self.results if r.table == table]

    @property
    def failures(self) -> List[CheckResult]:
        return [r for r in self.results if not r.passed and not r.skipped]

    @property
    def errors(self) -> List[CheckResult]:
        return [r for r in self.failures if r.severity == "error"]

    @property
    def warnings(self) -> List[CheckResult]:
        return [r for r in self.failures if r.severity == "warn"]

    def table_score(self, table: str) -> float:
        rs = [r for r in self.for_table(table) if not r.skipped]
        if not rs:
            return 100.0
        tot = sum(SEVERITY_WEIGHT[r.severity] for r in rs)
        ok = sum(SEVERITY_WEIGHT[r.severity] for r in rs if r.passed)
        return round(100.0 * ok / tot, 2)

    @property
    def score(self) -> float:
        names = list(self.row_counts)
        if not names:
            return 100.0
        return round(sum(self.table_score(t) for t in names) / len(names), 2)

    def exit_code(self, fail_on: str = "error") -> int:
        if self.errors:
            return EXIT_FAIL
        if fail_on == "warn" and self.warnings:
            return EXIT_FAIL
        return EXIT_PASS

    @property
    def status(self) -> str:
        if self.errors:
            return "FAIL"
        if self.warnings:
            return "WARN"
        return "PASS"

    def bad_row_positions(self, table: str) -> Dict[int, List[str]]:
        out: Dict[int, List[str]] = {}
        for r in self.for_table(table):
            if r.row_level and not r.passed and not r.skipped and r.severity == "error":
                for i in r.failing_rows:
                    out.setdefault(int(i), []).append(r.name)
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract": self.contract,
            "batch_id": self.batch_id,
            "as_of": self.as_of,
            "status": self.status,
            "exit_code": self.exit_code(),
            "score": self.score,
            "table_scores": {t: self.table_score(t) for t in self.row_counts},
            "row_counts": self.row_counts,
            "summary": {
                "checks": len(self.results),
                "passed": sum(1 for r in self.results if r.passed and not r.skipped),
                "skipped": sum(1 for r in self.results if r.skipped),
                "errors": len(self.errors),
                "warnings": len(self.warnings),
            },
            "results": [r.to_dict() for r in self.results],
        }

    def write_json(self, path: Union[str, Path]) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def _validate_table(tname: str, df: pd.DataFrame, contract: Contract,
                    tables: Mapping[str, pd.DataFrame], as_of: Optional[pd.Timestamp],
                    history: Optional[HistoryStore], profile: Optional[Dict[str, Any]]) -> List[CheckResult]:
    spec = contract.tables[tname]
    out: List[CheckResult] = []
    df = df.reset_index(drop=True)
    out.append(C.check_schema(tname, df, list(spec.columns), spec.strict_schema))

    coerced: Dict[str, pd.Series] = {}
    for cname, cspec in spec.columns.items():
        if cname not in df.columns:
            continue  # reported by the schema check
        raw = df[cname]
        values, bad = C.coerce(raw, cspec.type)
        coerced[cname] = values
        out.append(C.check_type(tname, cname, bad, cspec))
        if not cspec.nullable:
            out.append(C.check_not_null(tname, cname, raw, cspec))
        if cspec.max_null_fraction is not None:
            out.append(C.check_null_rate(tname, cname, raw, cspec))
        if cspec.unique:
            out.append(C.check_unique(tname, [cname], df, cspec.severity))
        if cspec.min is not None or cspec.max is not None:
            if cspec.type in ("integer", "float"):
                out.append(C.check_range(tname, cname, values, cspec))
        if cspec.regex:
            out.append(C.check_regex(tname, cname, raw, cspec))
        if cspec.allowed is not None:
            out.append(C.check_allowed(tname, cname, values, cspec))
        if cspec.references:
            rt, rc = cspec.references.split(".")
            ref = tables.get(rt)
            ref_values = ref[rc] if (ref is not None and rc in ref.columns) else None
            out.append(C.check_foreign_key(tname, cname, raw, rt, rc, ref_values, cspec))

    pk = spec.pk_columns
    if pk:
        if all(c in df.columns for c in pk):
            out.append(C.check_unique(tname, pk, df, "error", check="primary_key"))
        else:
            out.append(CheckResult(tname, "primary_key", "+".join(pk), False,
                                   message="primary key column(s) missing"))

    if spec.freshness is not None:
        f = spec.freshness
        if as_of is None:
            out.append(CheckResult(tname, "freshness", f.column, True, f.severity,
                                   "skipped: no as_of timestamp supplied", skipped=True))
        elif f.column not in coerced:
            out.append(CheckResult(tname, "freshness", f.column, False, f.severity,
                                   f"freshness column '{f.column}' missing"))
        else:
            out.append(C.check_freshness(tname, coerced[f.column], f, as_of))

    if spec.row_count is not None:
        base = history.baseline(tname) if history is not None else []
        out.append(C.check_row_count(tname, len(df), base, spec.row_count))

    for d in spec.distributions:
        ref = (profile or {}).get(tname, {}).get(d.column)
        if d.column not in coerced:
            out.append(CheckResult(tname, "distribution", d.column, False, d.severity,
                                   f"column '{d.column}' missing"))
        else:
            out.append(C.check_distribution(tname, coerced[d.column], d, ref))
    return out


def validate(contract: Contract, tables: Mapping[str, pd.DataFrame], *,
             as_of: Optional[Union[str, pd.Timestamp]] = None,
             history: Optional[HistoryStore] = None,
             profile: Optional[Dict[str, Any]] = None,
             batch_id: str = "batch",
             update_history: bool = True) -> ValidationRun:
    """Validate every table declared in the contract.

    A declared table that is absent from ``tables`` yields a failing ``presence`` check.
    """
    ts = pd.Timestamp(as_of) if as_of is not None else None
    results: List[CheckResult] = []
    counts: Dict[str, int] = {}
    for tname in contract.tables:
        if tname not in tables:
            results.append(CheckResult(tname, "presence", None, False, "error", "table not provided"))
            counts[tname] = 0
            continue
        counts[tname] = int(len(tables[tname]))
        results.extend(_validate_table(tname, tables[tname], contract, tables, ts, history, profile))

    if history is not None and update_history:
        for tname, n in counts.items():
            rc = [r for r in results if r.table == tname and r.check == "row_count"]
            anomalous = any(not r.passed for r in rc) or tname not in tables
            history.record(tname, batch_id, n, anomalous)
    return ValidationRun(contract=contract.contract, batch_id=batch_id,
                         as_of=str(ts) if ts is not None else "", results=results,
                         row_counts=counts, tables={k: v for k, v in tables.items()})
