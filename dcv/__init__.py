"""dcv - a lightweight data-contract validator (YAML contracts, pandas + SQLite)."""
from .contract import Contract, load_contract, parse_contract
from .validator import validate, ValidationRun
from .results import CheckResult

__all__ = ["Contract", "load_contract", "parse_contract", "validate", "ValidationRun", "CheckResult"]
__version__ = "0.1.0"
