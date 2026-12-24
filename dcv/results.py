"""Result objects shared by checks, validator and reporters."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class CheckResult:
    table: str
    check: str  # category, e.g. "not_null"
    column: Optional[str]
    passed: bool
    severity: str = "error"
    message: str = ""
    failing_rows: List[int] = field(default_factory=list)  # positional row indices
    observed: Any = None
    expected: Any = None
    row_level: bool = False
    skipped: bool = False

    @property
    def name(self) -> str:
        return f"{self.table}.{self.column}.{self.check}" if self.column else f"{self.table}.{self.check}"

    @property
    def status(self) -> str:
        if self.skipped:
            return "skipped"
        if self.passed:
            return "pass"
        return "fail" if self.severity == "error" else "warn"

    @property
    def n_failing(self) -> int:
        return len(self.failing_rows)

    def to_dict(self) -> Dict[str, Any]:
        def _clean(v: Any) -> Any:
            if hasattr(v, "item"):
                try:
                    return v.item()
                except Exception:
                    return str(v)
            if isinstance(v, (list, tuple)):
                return [_clean(x) for x in v]
            if isinstance(v, dict):
                return {str(k): _clean(x) for k, x in v.items()}
            if isinstance(v, float) and v != v:  # NaN
                return None
            return v

        return {
            "name": self.name,
            "table": self.table,
            "check": self.check,
            "column": self.column,
            "passed": bool(self.passed),
            "status": self.status,
            "severity": self.severity,
            "message": self.message,
            "n_failing_rows": self.n_failing,
            "failing_rows_sample": [int(i) for i in self.failing_rows[:20]],
            "observed": _clean(self.observed),
            "expected": _clean(self.expected),
            "row_level": self.row_level,
            "skipped": self.skipped,
        }
