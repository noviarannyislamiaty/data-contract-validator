"""Command line interface - designed for CI gating.

Exit codes: 0 = contract satisfied, 1 = contract violated (error checks, or warnings
with --fail-on warn), 2 = usage / contract / input problem.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from .contract import ContractError, load_contract
from .profile import HistoryStore, build_profile, load_profile, save_profile
from .quarantine import write_quarantine
from .report import write_html
from .sources import load_csv_dir, load_sqlite
from .validator import EXIT_USAGE, validate


def _load(args, contract):
    names = list(contract.tables)
    if args.sqlite:
        return load_sqlite(args.sqlite, names)
    return load_csv_dir(args.data_dir, names)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="dcv", description="Validate data against a YAML data contract.")
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="validate a batch")
    v.add_argument("--contract", required=True)
    src = v.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-dir", help="folder with <table>.csv files")
    src.add_argument("--sqlite", help="SQLite database file")
    v.add_argument("--as-of", help="timestamp used for freshness checks (ISO 8601)")
    v.add_argument("--history", help="JSON row-count history file (read + updated)")
    v.add_argument("--profile", help="JSON reference profile for distribution checks")
    v.add_argument("--batch-id", default="batch")
    v.add_argument("--out", help="output folder for results.json, report.html, quarantine/")
    v.add_argument("--fail-on", choices=["error", "warn"], default="error")

    pr = sub.add_parser("profile", help="build a reference profile from known-good data")
    pr.add_argument("--contract", required=True)
    src2 = pr.add_mutually_exclusive_group(required=True)
    src2.add_argument("--data-dir")
    src2.add_argument("--sqlite")
    pr.add_argument("--output", required=True)

    args = p.parse_args(argv)
    try:
        contract = load_contract(args.contract)
    except (ContractError, OSError) as exc:
        print(f"contract error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if args.data_dir and not Path(args.data_dir).is_dir():
        print(f"data dir not found: {args.data_dir}", file=sys.stderr)
        return EXIT_USAGE
    if args.sqlite and not Path(args.sqlite).is_file():
        print(f"sqlite file not found: {args.sqlite}", file=sys.stderr)
        return EXIT_USAGE
    tables = _load(args, contract)

    if args.cmd == "profile":
        save_profile(build_profile(contract, tables), args.output)
        print(f"profile written to {args.output}")
        return 0

    history = HistoryStore(args.history) if args.history else None
    profile = load_profile(args.profile) if args.profile else None
    run = validate(contract, tables, as_of=args.as_of, history=history, profile=profile,
                   batch_id=args.batch_id)
    if history is not None:
        history.save()
    if args.out:
        out = Path(args.out)
        q = write_quarantine(run, out / "quarantine")
        run.write_json(out / "results.json")
        write_html(run, out / "report.html", q)
    code = run.exit_code(args.fail_on)
    print(f"[{run.status}] {run.contract} batch={run.batch_id} score={run.score:.1f} "
          f"errors={len(run.errors)} warnings={len(run.warnings)} exit={code}")
    for r in run.failures:
        print(f"  - {r.status.upper():4s} {r.name}: {r.message}")
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
