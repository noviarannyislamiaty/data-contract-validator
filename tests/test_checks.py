import numpy as np
import pandas as pd
import pytest

from dcv import checks as C
from dcv.contract import ColumnSpec, DistributionSpec, FreshnessSpec, RowCountSpec


def test_null_mask_treats_blank_as_null():
    s = pd.Series(["a", "", "  ", None, np.nan, "b"])
    assert C.null_mask(s).tolist() == [False, True, True, True, True, False]


def test_coerce_integer_flags_text_and_fractions():
    vals, bad = C.coerce(pd.Series(["1", "2 pcs", "3.5", None, "4"]), "integer")
    assert bad.tolist() == [False, True, True, False, False]
    assert vals[4] == 4


def test_coerce_float_accepts_numbers():
    vals, bad = C.coerce(pd.Series([1, "2.5", "x"]), "float")
    assert bad.tolist() == [False, False, True]
    assert vals[1] == 2.5


def test_coerce_boolean_variants():
    vals, bad = C.coerce(pd.Series(["true", "No", "1", "maybe", None, True]), "boolean")
    assert bad.tolist() == [False, False, False, True, False, False]
    assert vals[0] is True and vals[1] is False


def test_coerce_datetime_mixed_formats():
    vals, bad = C.coerce(pd.Series(["2026-11-01T10:00:00Z", "2026-11-01 11:00", "not a date"]), "datetime")
    assert bad.tolist() == [False, False, True]
    assert str(vals[0].tz) == "UTC"


def test_coerce_string_keeps_nulls_as_none():
    vals, bad = C.coerce(pd.Series(["a", None, np.nan]), "string")
    assert vals.tolist() == ["a", None, None] and not bad.any()


def test_schema_missing_and_extra():
    df = pd.DataFrame({"a": [1], "z": [2]})
    r = C.check_schema("t", df, ["a", "b"], strict=True)
    assert not r.passed and r.observed == {"missing": ["b"], "extra": ["z"]}
    assert not C.check_schema("t", df, ["a", "b"], strict=False).passed
    assert C.check_schema("t", df, ["a"], strict=False).passed


def test_unique_flags_only_later_duplicates():
    df = pd.DataFrame({"k": ["a", "b", "a", "a"]})
    r = C.check_unique("t", ["k"], df)
    assert r.failing_rows == [2, 3]


def test_composite_key_uniqueness():
    df = pd.DataFrame({"a": [1, 1, 1], "b": [1, 2, 1]})
    assert C.check_unique("t", ["a", "b"], df, check="primary_key").failing_rows == [2]


def test_range_check_bounds():
    spec = ColumnSpec(type="float", min=0, max=10)
    r = C.check_range("t", "x", pd.Series([-1.0, 0.0, 10.0, 11.0, np.nan]), spec)
    assert r.failing_rows == [0, 3]


def test_regex_full_match_and_ignores_nulls():
    spec = ColumnSpec(regex=r"C\d+")
    r = C.check_regex("t", "x", pd.Series(["C1", "C1x", None, "c2"]), spec)
    assert r.failing_rows == [1, 3]


def test_allowed_values_numeric_and_string():
    r = C.check_allowed("t", "x", pd.Series([1.0, 2.0, 3.0]), ColumnSpec(type="integer", allowed=[1, 2]))
    assert r.failing_rows == [2]
    r2 = C.check_allowed("t", "y", pd.Series(["a", None, "z"], dtype=object), ColumnSpec(allowed=["a"]))
    assert r2.failing_rows == [2]


def test_foreign_key_orphans_and_int_like_keys():
    spec = ColumnSpec(references="p.id")
    r = C.check_foreign_key("t", "pid", pd.Series(["1", "2", "9", None]), "p", "id",
                            pd.Series([1.0, 2.0]), spec)
    assert r.failing_rows == [2]


def test_foreign_key_skipped_without_reference():
    r = C.check_foreign_key("t", "pid", pd.Series(["1"]), "p", "id", None, ColumnSpec(references="p.id"))
    assert r.skipped and r.status == "skipped"


def test_null_rate():
    spec = ColumnSpec(max_null_fraction=0.2)
    assert C.check_null_rate("t", "x", pd.Series(["a", None, "b", "c", "d"]), spec).passed
    assert not C.check_null_rate("t", "x", pd.Series(["a", None, None, "c"]), spec).passed


def test_freshness_pass_and_fail():
    ts = pd.to_datetime(pd.Series(["2026-11-01T22:00:00Z"]), utc=True)
    spec = FreshnessSpec(column="ts", max_age_hours=6)
    assert C.check_freshness("t", ts, spec, pd.Timestamp("2026-11-02T02:00:00Z")).passed
    r = C.check_freshness("t", ts, spec, "2026-11-02T10:00:00")  # naive -> UTC
    assert not r.passed and r.observed == 12.0


def test_freshness_no_timestamps_fails():
    r = C.check_freshness("t", pd.Series([pd.NaT]), FreshnessSpec(column="ts", max_age_hours=1),
                          pd.Timestamp("2026-11-02", tz="UTC"))
    assert not r.passed


def test_row_count_zscore_and_warmup():
    spec = RowCountSpec(method="zscore", threshold=3, min_history=3)
    assert C.check_row_count("t", 10, [100, 101], spec).skipped
    hist = [100, 104, 96, 102, 98]
    assert C.check_row_count("t", 101, hist, spec).passed
    assert not C.check_row_count("t", 40, hist, spec).passed


def test_row_count_iqr_and_min_rows():
    spec = RowCountSpec(method="iqr", threshold=1.5, min_history=3)
    hist = [100, 110, 90, 105, 95]
    assert C.check_row_count("t", 100, hist, spec).passed
    assert not C.check_row_count("t", 200, hist, spec).passed
    spec2 = RowCountSpec(min_rows=5, min_history=3)
    assert not C.check_row_count("t", 2, [], spec2).passed


def test_row_count_constant_history_uses_std_floor():
    lo, hi = C.row_count_bounds([50] * 10, RowCountSpec(threshold=3, min_history=2))
    assert lo == 47 and hi == 53


def test_psi_zero_for_identical_and_positive_for_shift():
    assert C.psi([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)
    assert C.psi([0.9, 0.1], [0.5, 0.5]) > 0.25


def test_distribution_categorical_shift_detected():
    ref = {"kind": "categorical", "proportions": {"a": 0.9, "b": 0.1}}
    spec = DistributionSpec(column="x", threshold=0.2)
    same = pd.Series(["a"] * 90 + ["b"] * 10)
    shifted = pd.Series(["a"] * 40 + ["b"] * 40 + ["c"] * 20)
    assert C.check_distribution("t", same, spec, ref).passed
    assert not C.check_distribution("t", shifted, spec, ref).passed


def test_distribution_numeric_ks_and_skip():
    rng = np.random.default_rng(0)
    ref = {"kind": "numeric", "sample": rng.normal(0, 1, 1000).tolist(),
           "edges": [-np.inf, 0, np.inf], "proportions": [0.5, 0.5]}
    spec = DistributionSpec(column="x", method="ks", threshold=0.01)
    assert C.check_distribution("t", pd.Series(rng.normal(0, 1, 500)), spec, ref).passed
    assert not C.check_distribution("t", pd.Series(rng.normal(2, 1, 500)), spec, ref).passed
    assert C.check_distribution("t", pd.Series([1.0]), spec, None).skipped
