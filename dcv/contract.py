"""Data contract model: YAML -> validated pydantic objects."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Severity = Literal["error", "warn"]
ColumnType = Literal["string", "integer", "float", "boolean", "datetime"]


class ContractError(ValueError):
    """Raised when a contract file is malformed."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ColumnSpec(_Strict):
    type: ColumnType = "string"
    nullable: bool = True
    max_null_fraction: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    unique: bool = False
    min: Optional[float] = None
    max: Optional[float] = None
    regex: Optional[str] = None
    allowed: Optional[List[Any]] = None
    references: Optional[str] = None  # "table.column"
    severity: Severity = "error"

    @field_validator("references")
    @classmethod
    def _ref_format(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and (v.count(".") != 1 or v.startswith(".") or v.endswith(".")):
            raise ValueError("references must look like 'table.column'")
        return v

    @model_validator(mode="after")
    def _range_order(self) -> "ColumnSpec":
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("min must be <= max")
        if self.regex is not None:
            import re

            try:
                re.compile(self.regex)
            except re.error as exc:  # pragma: no cover - message path
                raise ValueError(f"invalid regex: {exc}") from exc
        return self


class FreshnessSpec(_Strict):
    column: str
    max_age_hours: float = Field(gt=0)
    severity: Severity = "error"


class RowCountSpec(_Strict):
    method: Literal["zscore", "iqr"] = "zscore"
    threshold: float = Field(default=3.0, gt=0)
    min_history: int = Field(default=7, ge=2)
    window: int = Field(default=30, ge=2)
    min_rows: Optional[int] = Field(default=None, ge=0)
    severity: Severity = "error"


class DistributionSpec(_Strict):
    column: str
    method: Literal["psi", "ks"] = "psi"
    threshold: float = Field(default=0.2, gt=0)  # PSI value, or KS p-value floor
    bins: int = Field(default=10, ge=2)
    severity: Severity = "warn"


class TableSpec(_Strict):
    columns: Dict[str, ColumnSpec]
    primary_key: Optional[Union[str, List[str]]] = None
    strict_schema: bool = True  # unexpected extra columns fail
    freshness: Optional[FreshnessSpec] = None
    row_count: Optional[RowCountSpec] = None
    distributions: List[DistributionSpec] = Field(default_factory=list)

    @property
    def pk_columns(self) -> List[str]:
        if self.primary_key is None:
            return []
        return [self.primary_key] if isinstance(self.primary_key, str) else list(self.primary_key)

    @model_validator(mode="after")
    def _known_columns(self) -> "TableSpec":
        names = set(self.columns)
        for c in self.pk_columns:
            if c not in names:
                raise ValueError(f"primary_key column '{c}' not declared in columns")
        if self.freshness and self.freshness.column not in names:
            raise ValueError(f"freshness column '{self.freshness.column}' not declared")
        for d in self.distributions:
            if d.column not in names:
                raise ValueError(f"distribution column '{d.column}' not declared")
        return self


class Contract(_Strict):
    contract: str
    version: Union[int, str] = 1
    owner: Optional[str] = None
    description: Optional[str] = None
    tables: Dict[str, TableSpec]

    @model_validator(mode="after")
    def _refs_resolve(self) -> "Contract":
        for tname, t in self.tables.items():
            for cname, c in t.columns.items():
                if c.references:
                    rt, rc = c.references.split(".")
                    if rt not in self.tables or rc not in self.tables[rt].columns:
                        raise ValueError(
                            f"{tname}.{cname} references unknown column '{c.references}'"
                        )
        return self


def parse_contract(data: Any) -> Contract:
    """Validate a dict (already loaded from YAML) into a Contract."""
    if not isinstance(data, dict):
        raise ContractError("contract root must be a mapping")
    try:
        return Contract.model_validate(data)
    except Exception as exc:  # pydantic.ValidationError
        raise ContractError(str(exc)) from exc


def load_contract(path: Union[str, Path]) -> Contract:
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ContractError(f"invalid YAML in {path}: {exc}") from exc
    return parse_contract(data)
