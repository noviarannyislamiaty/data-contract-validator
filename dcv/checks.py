"""Individual check implementations. Each returns one CheckResult."""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .contract import ColumnSpec, DistributionSpec, FreshnessSpec, RowCountSpec
from .results import CheckResult

_TRUE = {"true", "t", "1", "yes", "y"}
_FALSE = {"false", "f", "0", "no", "n"}


# --------------------------------------------------------------------------- helpers
def null_mask(s: pd.Series) -> pd.Series:
    """True where the value is missing (NaN/None/empty or whitespace-only string)."""
    m = s.isna()
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        m = m | s.astype(str).str.strip().eq("")
    return m


def _positions(mask: pd.Series) -> List[int]:
    return [int(i) for i in np.flatnonzero(np.asarray(mask, dtype=bool))]


def coerce(s: pd.Series, col_type: str) -> Tuple[pd.Series, pd.Series]:
    """Coerce a series to the contract type.

    Returns (coerced, bad_mask) where bad_mask marks non-null values that could not
    be converted. Nulls stay null and are never counted as type failures.
    """
    s = s.reset_index(drop=True)
    nulls = null_mask(s)
    if col_type == "string":
        out = pd.Series([None if n else str(x) for x, n in zip(s.tolist(), nulls.tolist())],
                        index=s.index, dtype=object)
        return out, pd.Series(False, index=s.index)
    if col_type in ("integer", "float"):
        out = pd.to_numeric(s.where(~nulls, np.nan), errors="coerce").astype(float)
        bad = out.isna() & ~nulls
        if col_type == "integer":
            frac = out.notna() & (np.abs(out - np.round(out)) > 1e-9)
            bad = bad | frac
            out = out.where(~frac, np.nan)
        return out, bad
    if col_type == "boolean":
        def conv(v: Any) -> Any:
            if isinstance(v, (bool, np.bool_)):
                return bool(v)
            t = str(v).strip().lower()
            if t in _TRUE:
                return True
            if t in _FALSE:
                return False
            return np.nan
        out = pd.Series([np.nan if n else conv(x) for x, n in zip(s.tolist(), nulls.tolist())],
                        index=s.index, dtype=object)
        bad = out.isna() & ~nulls
        return out, bad
    if col_type == "datetime":
        if pd.api.types.is_datetime64_any_dtype(s):
            out = pd.to_datetime(s, utc=True)
        else:
            out = pd.to_datetime(s.where(~nulls, None), errors="coerce", utc=True, format="mixed")
        bad = out.isna() & ~nulls
        return out, bad
    raise ValueError(f"unknown type {col_type}")


# --------------------------------------------------------------------------- schema
def check_schema(table: str, df: pd.DataFrame, expected: Sequence[str], strict: bool) -> CheckResult:
    actual = list(df.columns)
    missing = [c for c in expected if c not in actual]
    extra = [c for c in actual if c not in expected]
    problems = []
    if missing:
        problems.append(f"missing columns {missing}")
    if strict and extra:
        problems.append(f"unexpected columns {extra}")
    passed = not problems
    return CheckResult(
        table=table, check="schema", column=None, passed=passed,
        message="schema matches contract" if passed else "; ".join(problems),
        observed={"missing": missing, "extra": extra}, expected=list(expected),
    )


# --------------------------------------------------------------------------- column-level
def check_type(table: str, col: str, bad: pd.Series, spec: ColumnSpec) -> CheckResult:
    rows = _positions(bad)
    return CheckResult(
        table=table, check="type", column=col, passed=not rows, severity=spec.severity,
        message=f"{len(rows)} value(s) not parseable as {spec.type}" if rows else f"all values parse as {spec.type}",
        failing_rows=rows, expected=spec.type, row_level=True,
    )


def check_not_null(table: str, col: str, raw: pd.Series, spec: ColumnSpec) -> CheckResult:
    rows = _positions(null_mask(raw.reset_index(drop=True)))
    return CheckResult(
        table=table, check="not_null", column=col, passed=not rows, severity=spec.severity,
        message=f"{len(rows)} null value(s) in non-nullable column" if rows else "no nulls",
        failing_rows=rows, row_level=True,
    )


def check_null_rate(table: str, col: str, raw: pd.Series, spec: ColumnSpec) -> CheckResult:
    n = len(raw)
    frac = float(null_mask(raw).mean()) if n else 0.0
    limit = float(spec.max_null_fraction)
    passed = frac <= limit
    return CheckResult(
        table=table, check="null_rate", column=col, passed=passed, severity=spec.severity,
        message=f"null fraction {frac:.3f} {'<=' if passed else '>'} limit {limit:.3f}",
        observed=round(frac, 4), expected=limit,
    )


def check_unique(table: str, cols: List[str], df: pd.DataFrame, severity: str = "error",
                 check: str = "unique") -> CheckResult:
    sub = df[cols].reset_index(drop=True)
    sub = sub.astype(str).where(~sub.isna(), None)
    dup = sub.duplicated(keep="first")
    rows = _positions(dup)
    label = cols[0] if len(cols) == 1 else "+".join(cols)
    return CheckResult(
        table=table, check=check, column=label, passed=not rows, severity=severity,
        message=f"{len(rows)} duplicate key row(s)" if rows else "all keys unique",
        failing_rows=rows, row_level=True,
    )


def check_range(table: str, col: str, values: pd.Series, spec: ColumnSpec) -> CheckResult:
    v = values.reset_index(drop=True)
    mask = pd.Series(False, index=v.index)
    if spec.min is not None:
        mask |= v.notna() & (v < spec.min)
    if spec.max is not None:
        mask |= v.notna() & (v > spec.max)
    rows = _positions(mask)
    obs = None
    if v.notna().any():
        obs = {"min": float(v.min()), "max": float(v.max())}
    return CheckResult(
        table=table, check="range", column=col, passed=not rows, severity=spec.severity,
        message=f"{len(rows)} value(s) outside [{spec.min}, {spec.max}]" if rows else "all values in range",
        failing_rows=rows, observed=obs, expected={"min": spec.min, "max": spec.max}, row_level=True,
    )


def check_regex(table: str, col: str, raw: pd.Series, spec: ColumnSpec) -> CheckResult:
    s = raw.reset_index(drop=True)
    nn = ~null_mask(s)
    pat = re.compile(spec.regex)
    ok = s[nn].astype(str).map(lambda x: bool(pat.fullmatch(x)))
    mask = pd.Series(False, index=s.index)
    mask.loc[ok.index] = ~ok
    rows = _positions(mask)
    return CheckResult(
        table=table, check="regex", column=col, passed=not rows, severity=spec.severity,
        message=f"{len(rows)} value(s) do not match /{spec.regex}/" if rows else "all values match pattern",
        failing_rows=rows, expected=spec.regex, row_level=True,
    )


def check_allowed(table: str, col: str, values: pd.Series, spec: ColumnSpec) -> CheckResult:
    v = values.reset_index(drop=True)
    if spec.type in ("integer", "float"):
        allowed = {float(a) for a in spec.allowed}
        bad = v.notna() & ~v.isin(allowed)
    else:
        allowed = {str(a) for a in spec.allowed}
        bad = v.notna() & ~v.astype(str).isin(allowed)
    rows = _positions(bad)
    seen = sorted({str(x) for x in v[bad].tolist()})[:10]
    return CheckResult(
        table=table, check="allowed_values", column=col, passed=not rows, severity=spec.severity,
        message=f"{len(rows)} value(s) not in allowed set, e.g. {seen}" if rows else "all values allowed",
        failing_rows=rows, observed=seen, expected=list(spec.allowed), row_level=True,
    )


def _key_str(s: pd.Series) -> pd.Series:
    def norm(x: Any) -> Any:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return None
        if isinstance(x, float) and x.is_integer():
            return str(int(x))
        return str(x).strip()
    return s.map(norm)


def check_foreign_key(table: str, col: str, raw: pd.Series, ref_table: str, ref_col: str,
                      ref_values: Optional[pd.Series], spec: ColumnSpec) -> CheckResult:
    if ref_values is None:
        return CheckResult(
            table=table, check="foreign_key", column=col, passed=True, severity=spec.severity,
            message=f"skipped: referenced table {ref_table}.{ref_col} not loaded", skipped=True,
        )
    keys = _key_str(raw.reset_index(drop=True))
    ref = set(_key_str(ref_values).dropna().tolist())
    bad = keys.notna() & ~keys.isin(ref)
    rows = _positions(bad)
    return CheckResult(
        table=table, check="foreign_key", column=col, passed=not rows, severity=spec.severity,
        message=(f"{len(rows)} orphan value(s) not found in {ref_table}.{ref_col}" if rows
                 else f"all values exist in {ref_table}.{ref_col}"),
        failing_rows=rows, expected=f"{ref_table}.{ref_col}", row_level=True,
    )


# --------------------------------------------------------------------------- table-level
def check_freshness(table: str, ts: pd.Series, spec: FreshnessSpec, as_of: pd.Timestamp) -> CheckResult:
    as_of = pd.Timestamp(as_of)
    as_of = as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of.tz_convert("UTC")
    if ts.notna().sum() == 0:
        return CheckResult(table=table, check="freshness", column=spec.column, passed=False,
                           severity=spec.severity, message="no timestamps to evaluate freshness",
                           expected=spec.max_age_hours)
    newest = ts.max()
    age_h = (as_of - newest).total_seconds() / 3600.0
    passed = age_h <= spec.max_age_hours
    return CheckResult(
        table=table, check="freshness", column=spec.column, passed=passed, severity=spec.severity,
        message=f"newest record is {age_h:.1f}h old (limit {spec.max_age_hours}h)",
        observed=round(age_h, 2), expected=spec.max_age_hours,
    )


def row_count_bounds(history: Sequence[float], spec: RowCountSpec) -> Tuple[float, float]:
    h = np.asarray(list(history)[-spec.window:], dtype=float)
    if spec.method == "zscore":
        mu = h.mean()
        sd = max(h.std(ddof=1) if len(h) > 1 else 0.0, 1.0)
        return mu - spec.threshold * sd, mu + spec.threshold * sd
    q1, q3 = np.percentile(h, [25, 75])
    iqr = max(q3 - q1, 1.0)
    return q1 - spec.threshold * iqr, q3 + spec.threshold * iqr


def check_row_count(table: str, n: int, history: Sequence[float], spec: RowCountSpec) -> CheckResult:
    if spec.min_rows is not None and n < spec.min_rows:
        return CheckResult(table=table, check="row_count", column=None, passed=False, severity=spec.severity,
                           message=f"{n} rows < min_rows {spec.min_rows}", observed=n, expected=spec.min_rows)
    if len(history) < spec.min_history:
        return CheckResult(table=table, check="row_count", column=None, passed=True, severity=spec.severity,
                           message=f"skipped: {len(history)} history point(s) < min_history {spec.min_history}",
                           observed=n, skipped=True)
    lo, hi = row_count_bounds(history, spec)
    passed = lo <= n <= hi
    return CheckResult(
        table=table, check="row_count", column=None, passed=passed, severity=spec.severity,
        message=f"{n} rows; expected [{lo:.0f}, {hi:.0f}] by {spec.method}",
        observed=n, expected={"low": round(lo, 1), "high": round(hi, 1), "method": spec.method},
    )


def psi(expected_props: Sequence[float], actual_props: Sequence[float], eps: float = 1e-4) -> float:
    e = np.clip(np.asarray(expected_props, dtype=float), eps, None)
    a = np.clip(np.asarray(actual_props, dtype=float), eps, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def check_distribution(table: str, values: pd.Series, spec: DistributionSpec,
                       ref: Optional[Dict[str, Any]]) -> CheckResult:
    col = spec.column
    if ref is None:
        return CheckResult(table=table, check="distribution", column=col, passed=True, severity=spec.severity,
                           message="skipped: no reference profile", skipped=True)
    v = values.dropna()
    if len(v) == 0:
        return CheckResult(table=table, check="distribution", column=col, passed=False, severity=spec.severity,
                           message="no non-null values to compare")
    if ref["kind"] == "categorical":
        cats = list(ref["proportions"].keys())
        counts = v.astype(str).value_counts()
        other = float(counts[~counts.index.isin(cats)].sum())
        actual = [float(counts.get(c, 0)) for c in cats] + [other]
        expected = [ref["proportions"][c] for c in cats] + [0.0]
        tot = sum(actual)
        score = psi(expected, [x / tot for x in actual])
        passed = score <= spec.threshold
        return CheckResult(table=table, check="distribution", column=col, passed=passed, severity=spec.severity,
                           message=f"PSI {score:.3f} vs threshold {spec.threshold}",
                           observed=round(score, 4), expected=spec.threshold)
    # numeric
    vv = pd.to_numeric(v, errors="coerce").dropna().to_numpy(dtype=float)
    if spec.method == "ks":
        stat, p = stats.ks_2samp(vv, np.asarray(ref["sample"], dtype=float))
        passed = p >= spec.threshold
        return CheckResult(table=table, check="distribution", column=col, passed=passed, severity=spec.severity,
                           message=f"KS stat {stat:.3f}, p={p:.4f} (fail if p < {spec.threshold})",
                           observed=round(float(p), 6), expected=spec.threshold)
    edges = np.asarray(ref["edges"], dtype=float)
    inner = edges[1:-1]
    idx = np.searchsorted(inner, vv, side="right")
    counts = np.bincount(idx, minlength=len(edges) - 1).astype(float)
    score = psi(ref["proportions"], counts / counts.sum())
    passed = score <= spec.threshold
    return CheckResult(table=table, check="distribution", column=col, passed=passed, severity=spec.severity,
                       message=f"PSI {score:.3f} vs threshold {spec.threshold}",
                       observed=round(score, 4), expected=spec.threshold)
