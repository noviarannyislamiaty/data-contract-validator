import json

import pandas as pd

from dcv import cli, load_contract, validate
from dcv.sources import load_csv_dir, load_sqlite, write_sqlite
from dcv.synth import as_of, generate


def _write_day(tmp_path, day, seed=7, inject=True):
    batches, _ = generate(seed, inject=inject)
    d = tmp_path / f"day{day}"
    d.mkdir()
    for k, v in batches[day].items():
        v.to_csv(d / f"{k}.csv", index=False)
    return d


def test_csv_loader_reads_strings(tmp_path):
    pd.DataFrame({"a": [1, 2], "b": ["x", None]}).to_csv(tmp_path / "t.csv", index=False)
    out = load_csv_dir(tmp_path, ["t", "missing"])
    assert list(out) == ["t"]
    assert out["t"]["a"].tolist() == ["1", "2"] and pd.isna(out["t"]["b"][1])


def test_sqlite_roundtrip_matches_csv_results(tmp_path, contract_path):
    c = load_contract(contract_path)
    d = _write_day(tmp_path, 15)
    csv_tables = load_csv_dir(d, c.tables)
    db = tmp_path / "b.sqlite"
    write_sqlite(db, csv_tables)
    sq = load_sqlite(db, list(c.tables) + ["nope"])
    assert set(sq) == set(c.tables)
    r1 = validate(c, csv_tables, as_of=as_of(15))
    r2 = validate(c, sq, as_of=as_of(15))
    assert sorted(r.name for r in r1.failures) == sorted(r.name for r in r2.failures) == \
        ["orders.product_id.foreign_key"]


def test_cli_exit_codes(tmp_path, contract_path, capsys):
    clean = _write_day(tmp_path, 2)
    assert cli.main(["validate", "--contract", str(contract_path), "--data-dir", str(clean),
                     "--as-of", as_of(2).isoformat(), "--out", str(tmp_path / "o")]) == 0
    res = json.loads((tmp_path / "o" / "results.json").read_text())
    assert res["status"] == "PASS"
    assert (tmp_path / "o" / "report.html").exists()
    bad = _write_day(tmp_path, 12)
    assert cli.main(["validate", "--contract", str(contract_path), "--data-dir", str(bad),
                     "--as-of", as_of(12).isoformat()]) == 1
    assert "orders.order_id.unique" in capsys.readouterr().out


def test_cli_usage_errors(tmp_path, contract_path):
    assert cli.main(["validate", "--contract", str(tmp_path / "nope.yaml"), "--data-dir", str(tmp_path)]) == 2
    assert cli.main(["validate", "--contract", str(contract_path), "--data-dir", str(tmp_path / "x")]) == 2
    assert cli.main(["validate", "--contract", str(contract_path), "--sqlite", str(tmp_path / "x.db")]) == 2


def test_cli_profile_and_history(tmp_path, contract_path):
    d = _write_day(tmp_path, 1)
    prof = tmp_path / "p.json"
    assert cli.main(["profile", "--contract", str(contract_path), "--data-dir", str(d), "--output", str(prof)]) == 0
    hist = tmp_path / "h.json"
    code = cli.main(["validate", "--contract", str(contract_path), "--data-dir", str(d),
                     "--as-of", as_of(1).isoformat(), "--profile", str(prof), "--history", str(hist),
                     "--batch-id", "d1"])
    assert code == 0
    assert json.loads(hist.read_text())["row_counts"]["orders"][0]["batch"] == "d1"


def test_cli_fail_on_warn(tmp_path, contract_path):
    import yaml
    data = yaml.safe_load(contract_path.read_text())
    data["tables"]["customers"]["columns"]["country"]["severity"] = "warn"
    cp = tmp_path / "c.yaml"
    cp.write_text(yaml.safe_dump(data))
    d = _write_day(tmp_path, 2)
    cust = pd.read_csv(d / "customers.csv", dtype=str)
    cust.loc[0, "country"] = "XX"
    cust.to_csv(d / "customers.csv", index=False)
    base = ["validate", "--contract", str(cp), "--data-dir", str(d), "--as-of", as_of(2).isoformat()]
    assert cli.main(base) == 0
    assert cli.main(base + ["--fail-on", "warn"]) == 1
