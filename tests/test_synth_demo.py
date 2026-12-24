import json

import numpy as np
import pytest

from dcv import load_contract
from dcv.evaluation import clean_false_alarms, magnitude_sweep
from dcv.synth import INCIDENT_PLAN, N_DAYS, apply_incident, generate


def test_generate_is_deterministic():
    a, ia = generate(5)
    b, ib = generate(5)
    assert a[10]["orders"].equals(b[10]["orders"])
    assert [i.day for i in ia] == [i.day for i in ib] == sorted(INCIDENT_PLAN)


def test_clean_generation_has_no_incidents():
    batches, inc = generate(5, inject=False)
    assert inc == [] and len(batches) == N_DAYS
    o = batches[6]["orders"]
    assert "unit_price" in o.columns and o["order_id"].is_unique


def test_orders_reference_existing_keys():
    batches, _ = generate(3, inject=False)
    t = batches[20]
    assert set(t["orders"]["customer_id"]) <= set(t["customers"]["customer_id"])
    assert set(t["orders"]["product_id"]) <= set(t["products"]["product_id"])


def test_apply_incident_unknown_kind():
    batches, _ = generate(3, inject=False)
    with pytest.raises(ValueError):
        apply_incident("meteor", batches[1]["orders"], np.random.default_rng(0))


def test_apply_incident_partial_load_magnitude():
    batches, _ = generate(3, inject=False)
    df = batches[1]["orders"]
    out, _ = apply_incident("partial_load", df, np.random.default_rng(0), magnitude=0.5)
    assert len(out) == int(0.5 * len(df))


def test_evaluation_helpers_small(contract_path):
    c = load_contract(contract_path)
    fa = clean_false_alarms(c, [100])
    assert fa["clean_batches"] == N_DAYS and 0 <= fa["false_alarm_rate"] <= 1
    rows = magnitude_sweep(c, [100], sweep={"late_data": [6.0, 72.0]})
    assert [r["detected"] for r in rows] == [0, 1]


@pytest.fixture(scope="module")
def demo_metrics(tmp_path_factory):
    from dcv.demo import run_demo
    out = tmp_path_factory.mktemp("out")
    data = tmp_path_factory.mktemp("data")
    m = run_demo(out_dir=out, data_dir=data, verbose=False, robustness=False)
    return m, out


def test_demo_detects_all_injected_incidents(demo_metrics):
    m, _ = demo_metrics
    assert m["incidents_detected_by_expected_check"] == m["incident_days"] == 9
    assert m["false_alarm_days_any_severity"] == []


def test_demo_quarantine_matches_injected_rows(demo_metrics):
    m, _ = demo_metrics
    assert m["quarantine_rows_true_positive"] == m["quarantine_rows_injected"] == m["quarantine_rows_flagged"]
    assert m["rows_quarantined_on_clean_days"] == 0


def test_demo_ci_gate_and_sqlite_parity(demo_metrics):
    m, _ = demo_metrics
    assert m["ci_gate"]["day_02"]["exit_code"] == 0
    assert m["ci_gate"]["day_15"]["exit_code"] == 1
    assert m["sqlite_parity_day15"]["identical"]


def test_demo_writes_artifacts(demo_metrics):
    _, out = demo_metrics
    for f in ["quality_score_trend.png", "failing_checks_heatmap.png", "orders_row_count_band.png",
              "metrics.json", "history.json", "runs/day_12/report.html", "runs/day_12/results.json",
              "runs/day_12/quarantine/orders.quarantine.csv"]:
        assert (out / f).exists(), f
    res = json.loads((out / "runs/day_12/results.json").read_text())
    assert res["exit_code"] == 1
