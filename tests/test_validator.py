import json

import pandas as pd

from dcv import validate
from dcv.profile import HistoryStore, build_profile, load_profile, profile_column, save_profile
from dcv.quarantine import split_table, write_quarantine
from dcv.report import render_html, write_html
from dcv.validator import EXIT_FAIL, EXIT_PASS

AS_OF = "2026-11-02T02:00:00Z"


def test_clean_mini_batch_passes(mini_contract, mini_tables):
    run = validate(mini_contract, mini_tables, as_of=AS_OF)
    assert run.status == "PASS", [r.message for r in run.failures]
    assert run.exit_code() == EXIT_PASS and run.score == 100.0


def test_row_level_failures_quarantined(mini_contract, mini_tables):
    o = mini_tables["orders"].copy()
    o.loc[1, "qty"] = 99           # range
    o.loc[2, "cid"] = "C999"       # orphan FK
    o.loc[len(o)] = [1, "C1", 2, 3.0, "2026-11-01T21:00:00Z", "true"]  # duplicate pk
    tables = dict(mini_tables, orders=o)
    run = validate(mini_contract, tables, as_of=AS_OF)
    assert run.exit_code() == EXIT_FAIL
    assert set(run.bad_row_positions("orders")) == {1, 2, 3}
    clean, q = split_table(run, "orders")
    assert len(clean) == 1 and len(q) == 3
    assert "orders.qty.range" in q.loc[1, "_dcv_failed_checks"]


def test_warn_severity_does_not_fail_by_default(mini_contract, mini_tables):
    mini_contract.tables["customers"].columns["tier"].severity = "warn"
    c = mini_tables["customers"].copy()
    c.loc[0, "tier"] = "zzz"
    run = validate(mini_contract, dict(mini_tables, customers=c), as_of=AS_OF)
    assert run.status == "WARN" and run.exit_code() == EXIT_PASS
    assert run.exit_code(fail_on="warn") == EXIT_FAIL
    assert not run.bad_row_positions("customers")  # warnings never quarantine


def test_missing_table_reported(mini_contract, mini_tables):
    run = validate(mini_contract, {"orders": mini_tables["orders"]}, as_of=AS_OF)
    names = {r.name for r in run.failures}
    assert "customers.presence" in names
    fk = [r for r in run.results if r.check == "foreign_key"][0]
    assert fk.skipped


def test_schema_drift_skips_missing_column_checks(mini_contract, mini_tables):
    o = mini_tables["orders"].rename(columns={"qty": "quantity"})
    run = validate(mini_contract, dict(mini_tables, orders=o), as_of=AS_OF)
    names = {r.name for r in run.failures}
    assert names == {"orders.schema"}
    assert not any(r.column == "qty" for r in run.results)


def test_freshness_skipped_without_as_of(mini_contract, mini_tables):
    run = validate(mini_contract, mini_tables)
    f = [r for r in run.results if r.check == "freshness"][0]
    assert f.skipped


def test_history_excludes_anomalies(mini_contract, mini_tables, tmp_path):
    h = HistoryStore(tmp_path / "h.json")
    for i, n in enumerate([3, 3, 3, 3]):
        validate(mini_contract, mini_tables, as_of=AS_OF, history=h, batch_id=f"b{i}")
    big = pd.concat([mini_tables["orders"]] * 20, ignore_index=True)
    big["oid"] = range(len(big))
    run = validate(mini_contract, dict(mini_tables, orders=big), as_of=AS_OF, history=h, batch_id="big")
    assert any(r.name == "orders.row_count" for r in run.failures)
    assert h.baseline("orders") == [3.0] * 4  # anomalous batch excluded from baseline
    h.save()
    assert len(HistoryStore(tmp_path / "h.json").data["orders"]) == 5


def test_history_record_replaces_same_batch():
    h = HistoryStore()
    h.record("t", "b1", 10, False)
    h.record("t", "b1", 12, False)
    assert h.baseline("t") == [12.0]


def test_score_weights_warn_half(mini_contract, mini_tables):
    mini_contract.tables["customers"].columns["tier"].severity = "warn"
    c = mini_tables["customers"].copy()
    c.loc[0, "tier"] = "zzz"
    run = validate(mini_contract, dict(mini_tables, customers=c), as_of=AS_OF)
    assert 90 < run.table_score("customers") < 100
    assert run.table_score("orders") == 100.0


def test_json_output_roundtrip(mini_contract, mini_tables, tmp_path):
    run = validate(mini_contract, mini_tables, as_of=AS_OF, batch_id="b-1")
    run.write_json(tmp_path / "r.json")
    data = json.loads((tmp_path / "r.json").read_text())
    assert data["status"] == "PASS" and data["batch_id"] == "b-1"
    assert data["summary"]["checks"] == len(run.results)


def test_html_report_escapes_and_lists_checks(mini_contract, mini_tables, tmp_path):
    c = mini_tables["customers"].copy()
    c.loc[0, "tier"] = "<script>"
    run = validate(mini_contract, dict(mini_tables, customers=c), as_of=AS_OF)
    html = render_html(run)
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "customers.tier.allowed_values" in html
    write_html(run, tmp_path / "r.html", write_quarantine(run, tmp_path / "q"))
    assert (tmp_path / "r.html").exists()
    assert (tmp_path / "q" / "customers.quarantine.csv").exists()


def test_profile_roundtrip_with_infinite_edges(tmp_path):
    prof = {"t": {"x": profile_column(pd.Series([1.0, 2, 3, 4, 5, 6, 7, 8]), "float", bins=4)}}
    save_profile(prof, tmp_path / "p.json")
    back = load_profile(tmp_path / "p.json")
    assert back["t"]["x"]["edges"][0] == float("-inf") and back["t"]["x"]["edges"][-1] == float("inf")
    assert abs(sum(back["t"]["x"]["proportions"]) - 1) < 1e-6


def test_build_profile_on_shipped_contract(contract_path):
    from dcv import load_contract
    from dcv.synth import generate
    c = load_contract(contract_path)
    batches, _ = generate(1, inject=False)
    prof = build_profile(c, batches[1])
    assert prof["orders"]["status"]["kind"] == "categorical"
    assert prof["orders"]["unit_price"]["kind"] == "numeric"
