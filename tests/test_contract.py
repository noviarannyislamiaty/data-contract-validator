import copy

import pytest

from dcv import load_contract, parse_contract
from dcv.contract import ContractError
from conftest import MINI


def test_load_shipped_contract(contract_path):
    c = load_contract(contract_path)
    assert set(c.tables) == {"products", "customers", "orders"}
    assert c.tables["orders"].pk_columns == ["order_id"]


def test_defaults_applied(mini_contract):
    col = mini_contract.tables["customers"].columns["tier"]
    assert col.nullable is True and col.severity == "error" and col.unique is False


def test_unknown_key_rejected():
    bad = copy.deepcopy(MINI)
    bad["tables"]["orders"]["columns"]["qty"]["minimum"] = 1
    with pytest.raises(ContractError):
        parse_contract(bad)


def test_bad_reference_rejected():
    bad = copy.deepcopy(MINI)
    bad["tables"]["orders"]["columns"]["cid"]["references"] = "customers.nope"
    with pytest.raises(ContractError):
        parse_contract(bad)


def test_reference_format_rejected():
    bad = copy.deepcopy(MINI)
    bad["tables"]["orders"]["columns"]["cid"]["references"] = "customers"
    with pytest.raises(ContractError):
        parse_contract(bad)


def test_min_greater_than_max_rejected():
    bad = copy.deepcopy(MINI)
    bad["tables"]["orders"]["columns"]["qty"].update(min=5, max=1)
    with pytest.raises(ContractError):
        parse_contract(bad)


def test_invalid_regex_rejected():
    bad = copy.deepcopy(MINI)
    bad["tables"]["customers"]["columns"]["id"]["regex"] = "([a-z"
    with pytest.raises(ContractError):
        parse_contract(bad)


def test_pk_must_be_declared():
    bad = copy.deepcopy(MINI)
    bad["tables"]["orders"]["primary_key"] = "missing_col"
    with pytest.raises(ContractError):
        parse_contract(bad)


def test_freshness_column_must_be_declared():
    bad = copy.deepcopy(MINI)
    bad["tables"]["orders"]["freshness"]["column"] = "nope"
    with pytest.raises(ContractError):
        parse_contract(bad)


def test_non_mapping_root_rejected():
    with pytest.raises(ContractError):
        parse_contract(["not", "a", "mapping"])


def test_invalid_yaml_file(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("contract: [unclosed\n")
    with pytest.raises(ContractError):
        load_contract(p)
