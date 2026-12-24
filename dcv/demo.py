"""End-to-end demo: generate 30 daily batches, validate each against the YAML
contract, quarantine bad rows, score incident detection and draw charts.

Run:  python -m dcv.demo
"""
from __future__ import annotations

import io
import json
import time
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from . import cli  # noqa: E402
from .contract import load_contract  # noqa: E402
from .evaluation import SWEEP, clean_false_alarms, magnitude_sweep  # noqa: E402
from .profile import HistoryStore, build_profile, save_profile  # noqa: E402
from .quarantine import write_quarantine  # noqa: E402
from .report import write_html  # noqa: E402
from .sources import load_csv_dir, load_sqlite, write_sqlite  # noqa: E402
from .synth import N_DAYS, as_of, batch_id, write_batches  # noqa: E402
from .validator import ValidationRun, validate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"orders": "#257de0", "customers": "#f47230", "products": "#00b894"}
STATUS_COLORS = {"pass": "#efefef", "skipped": "#ffffff", "warn": "#fbb315", "fail": "#dc3c3d"}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def evaluate(runs: Dict[int, ValidationRun], incidents) -> Dict[str, Any]:
    inc_by_day = {i.day: i for i in incidents}
    per_incident = []
    for inc in incidents:
        run = runs[inc.day]
        failed = {r.name for r in run.failures}
        caught = sorted(failed & set(inc.expected_checks))
        entry = {
            "day": inc.day, "batch": batch_id(inc.day), "kind": inc.kind, "table": inc.table,
            "detected_by_expected_check": bool(caught), "caught_by": caught,
            "blocked_ci": run.exit_code() == 1,
            "other_failing_checks": sorted(failed - set(inc.expected_checks)),
        }
        if inc.bad_positions:
            q = set(run.bad_row_positions(inc.table))
            b = set(inc.bad_positions)
            tp = len(q & b)
            entry["quarantine"] = {
                "injected_bad_rows": len(b), "quarantined_rows": len(q), "true_positive_rows": tp,
                "precision": round(tp / len(q), 4) if q else 0.0,
                "recall": round(tp / len(b), 4),
            }
        per_incident.append(entry)
    clean_days = [d for d in runs if d not in inc_by_day]
    fa_any = [d for d in clean_days if runs[d].failures]
    fa_err = [d for d in clean_days if runs[d].errors]
    clean_quarantined = sum(len(runs[d].bad_row_positions(t)) for d in clean_days for t in runs[d].row_counts)
    n_inc = len(incidents)
    detected = sum(e["detected_by_expected_check"] for e in per_incident)
    q_entries = [e["quarantine"] for e in per_incident if "quarantine" in e]
    return {
        "days": len(runs),
        "incident_days": n_inc,
        "clean_days": len(clean_days),
        "incidents_detected_by_expected_check": detected,
        "incident_detection_rate": round(detected / n_inc, 4) if n_inc else None,
        "incidents_blocking_ci": sum(e["blocked_ci"] for e in per_incident),
        "false_alarm_days_any_severity": fa_any,
        "false_alarm_days_error": fa_err,
        "false_alarm_rate_any_severity": round(len(fa_any) / len(clean_days), 4) if clean_days else None,
        "rows_quarantined_on_clean_days": clean_quarantined,
        "quarantine_rows_injected": sum(q["injected_bad_rows"] for q in q_entries),
        "quarantine_rows_true_positive": sum(q["true_positive_rows"] for q in q_entries),
        "quarantine_rows_flagged": sum(q["quarantined_rows"] for q in q_entries),
        "per_incident": per_incident,
    }


def plot_score_trend(runs: Dict[int, ValidationRun], incidents, path: Path) -> None:
    days = sorted(runs)
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=130)
    for d in (i.day for i in incidents):
        ax.axvline(d, color="#cccccc", linewidth=1, linestyle=(0, (3, 3)), zorder=0)
    for t, color in SERIES.items():
        ys = [runs[d].table_score(t) for d in days]
        ax.plot(days, ys, color=color, linewidth=2, marker="o", markersize=4, label=t)
    for inc in incidents:
        ax.text(inc.day, 101.2, inc.kind.replace("_", " "), rotation=90, fontsize=7, color=INK2,
                ha="center", va="bottom")
    ax.set_ylim(min(runs[d].table_score(t) for d in days for t in SERIES) - 2, 100.8)
    ax.set_xlim(0.5, N_DAYS + 0.5)
    ax.set_xlabel("Batch day (Nov 2026)", color=INK2, fontsize=9)
    ax.set_ylabel("Quality score (0-100)", color=INK2, fontsize=9)
    ax.set_title("Data quality score per table, 30 daily batches (dashed = injected incident)",
                 color=INK, fontsize=11, loc="left", pad=62)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="lower left", ncol=3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_heatmap(runs: Dict[int, ValidationRun], path: Path) -> List[str]:
    days = sorted(runs)
    status: Dict[str, Dict[int, str]] = {}
    for d in days:
        for r in runs[d].results:
            status.setdefault(r.name, {})[d] = r.status
    names = sorted(n for n, s in status.items() if any(v in ("fail", "warn") for v in s.values()))
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(names) + 1.6), dpi=130)
    for yi, n in enumerate(names):
        for d in days:
            st = status[n].get(d, "skipped")
            ax.add_patch(plt.Rectangle((d - 0.5 + 0.06, yi - 0.5 + 0.08), 0.88, 0.84,
                                       facecolor=STATUS_COLORS[st], edgecolor="none"))
    ax.set_xlim(0.5, N_DAYS + 0.5)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8, color=INK)
    ax.set_xticks(days)
    ax.set_xticklabels([str(d) for d in days], fontsize=7, color=INK2)
    ax.set_xlabel("Batch day (Nov 2026)", color=INK2, fontsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Checks that failed at least once (rows) by batch day", color=INK, fontsize=11, loc="left")
    ax.legend(handles=[Patch(facecolor=STATUS_COLORS["pass"], label="pass"),
                       Patch(facecolor=STATUS_COLORS["warn"], label="warn"),
                       Patch(facecolor=STATUS_COLORS["fail"], label="fail (error)"),
                       Patch(facecolor="#ffffff", edgecolor="#bbbbbb", label="not run")],
              frameon=False, fontsize=8, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.10))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return names


def plot_row_counts(runs: Dict[int, ValidationRun], path: Path) -> None:
    days = sorted(runs)
    counts = [runs[d].row_counts["orders"] for d in days]
    lo, hi, bd = [], [], []
    for d in days:
        r = next(x for x in runs[d].for_table("orders") if x.check == "row_count")
        if isinstance(r.expected, dict):
            bd.append(d)
            lo.append(r.expected["low"])
            hi.append(r.expected["high"])
    fig, ax = plt.subplots(figsize=(10, 4), dpi=130)
    ax.fill_between(bd, lo, hi, color="#cce3fd", label="expected band (z-score, |z| <= 3)", step="mid")
    ax.plot(days, counts, color=SERIES["orders"], linewidth=2, marker="o", markersize=4, label="orders rows")
    bad = [d for d in days if any(x.check == "row_count" and x.status == "fail" for x in runs[d].results)]
    ax.scatter(bad, [runs[d].row_counts["orders"] for d in bad], s=90, facecolor="none",
               edgecolor="#dc3c3d", linewidth=2, zorder=5, label="row_count check failed")
    ax.set_xlim(0.5, N_DAYS + 0.5)
    ax.set_ylim(0, max(counts + hi) * 1.1)
    ax.set_xlabel("Batch day (Nov 2026)", color=INK2, fontsize=9)
    ax.set_ylabel("Rows in batch", color=INK2, fontsize=9)
    ax.set_title("Orders volume vs learned row-count band (first 7 days = warm-up)", color=INK,
                 fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_sweep(rows: List[Dict[str, Any]], path: Path) -> None:
    units = {"null_spike": ("share of emails nulled", lambda m: f"{m:.0%}"),
             "partial_load": ("share of rows kept", lambda m: f"{m:.0%}"),
             "distribution_shift": ("P(row flipped to cancelled)", lambda m: f"{m:.0%}"),
             "late_data": ("hours shifted back (limit 30h)", lambda m: f"{m:g}h")}
    kinds = list(SWEEP)
    fig, axes = plt.subplots(1, len(kinds), figsize=(12, 3.4), dpi=130, sharey=True)
    for ax, kind in zip(axes, kinds):
        rs = [r for r in rows if r["kind"] == kind]
        xs = list(range(len(rs)))
        ax.bar(xs, [r["detection_rate"] * 100 for r in rs], color=SERIES["orders"], width=0.6)
        for x, r in zip(xs, rs):
            ax.text(x, r["detection_rate"] * 100 + 2, f"{r['detected']}/{r['trials']}", ha="center",
                    fontsize=7, color=INK2)
        ax.set_xticks(xs)
        ax.set_xticklabels([units[kind][1](r["magnitude"]) for r in rs], fontsize=8)
        ax.set_xlabel(units[kind][0], fontsize=8, color=INK2)
        ax.set_title(kind.replace("_", " "), fontsize=10, color=INK, loc="left")
        ax.set_ylim(0, 112)
        _style(ax)
    axes[0].set_ylabel("Detected (%)", fontsize=9, color=INK2)
    fig.suptitle("Where detection breaks: incident magnitude sweep (10 clean simulations each)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_demo(out_dir: Optional[Union[str, Path]] = None, data_dir: Optional[Union[str, Path]] = None,
             seed: int = 42, verbose: bool = True, robustness: bool = True,
             robustness_seeds: int = 10) -> Dict[str, Any]:
    out = Path(out_dir) if out_dir else ROOT / "outputs"
    data = Path(data_dir) if data_dir else ROOT / "data"
    out.mkdir(parents=True, exist_ok=True)
    contract_path = ROOT / "contracts" / "ecommerce.yaml"
    contract = load_contract(contract_path)
    names = list(contract.tables)

    batches_dir = data / "batches"
    _, incidents = write_batches(batches_dir, seed=seed)

    # reference profile from the first (known clean) batch
    profile = build_profile(contract, load_csv_dir(batches_dir / "day_01", names))
    profile_path = data / "reference_profile.json"
    save_profile(profile, profile_path)

    history_path = out / "history.json"
    if history_path.exists():
        history_path.unlink()
    history = HistoryStore(history_path)

    runs: Dict[int, ValidationRun] = {}
    timings = []
    for day in range(1, N_DAYS + 1):
        tables = load_csv_dir(batches_dir / f"day_{day:02d}", names)
        t0 = time.perf_counter()
        run = validate(contract, tables, as_of=as_of(day), history=history, profile=profile,
                       batch_id=batch_id(day))
        timings.append((time.perf_counter() - t0) * 1000)
        runs[day] = run
        rd = out / "runs" / f"day_{day:02d}"
        q = write_quarantine(run, rd / "quarantine", write_clean=False)
        run.write_json(rd / "results.json")
        write_html(run, rd / "report.html", q)
        if verbose:
            print(f"day {day:02d} {run.batch_id} {run.status:4s} score={run.score:6.2f} "
                  f"fails={[r.name for r in run.failures]}")
    history.save()

    metrics = evaluate(runs, incidents)
    metrics["checks_per_batch"] = len(runs[1].results)
    metrics["mean_validation_ms_per_batch"] = round(sum(timings) / len(timings), 1)
    metrics["mean_quality_score_clean_days"] = round(
        sum(runs[d].score for d in runs if d not in {i.day for i in incidents}) / metrics["clean_days"], 2)
    metrics["mean_quality_score_incident_days"] = round(
        sum(runs[i.day].score for i in incidents) / len(incidents), 2)

    # SQLite source parity on an incident day (orphan FK, day 15)
    db = data / "ecommerce_day15.sqlite"
    if db.exists():
        db.unlink()
    write_sqlite(db, load_csv_dir(batches_dir / "day_15", names))
    sq = validate(contract, load_sqlite(db, names), as_of=as_of(15), profile=profile, batch_id="day15-sqlite")
    csv_run = validate(contract, load_csv_dir(batches_dir / "day_15", names), as_of=as_of(15),
                       profile=profile, batch_id="day15-csv")
    metrics["sqlite_parity_day15"] = {
        "csv_failing": sorted(r.name for r in csv_run.failures),
        "sqlite_failing": sorted(r.name for r in sq.failures),
        "identical": sorted(r.name for r in csv_run.failures) == sorted(r.name for r in sq.failures),
    }

    # CI gating through the real CLI
    ci = {}
    for day in (2, 15):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(["validate", "--contract", str(contract_path),
                             "--data-dir", str(batches_dir / f"day_{day:02d}"),
                             "--as-of", as_of(day).isoformat(), "--profile", str(profile_path),
                             "--batch-id", batch_id(day), "--out", str(out / "ci" / f"day_{day:02d}")])
        ci[f"day_{day:02d}"] = {"exit_code": code, "stdout": buf.getvalue().strip().splitlines()}
    metrics["ci_gate"] = ci

    plot_score_trend(runs, incidents, out / "quality_score_trend.png")
    metrics["heatmap_rows"] = plot_heatmap(runs, out / "failing_checks_heatmap.png")
    plot_row_counts(runs, out / "orders_row_count_band.png")

    if robustness:
        seeds = list(range(100, 100 + robustness_seeds))
        metrics["robustness_clean_runs"] = clean_false_alarms(contract, seeds)
        metrics["robustness_sweep"] = magnitude_sweep(contract, seeds)
        plot_sweep(metrics["robustness_sweep"], out / "detection_sweep.png")

    daily = [{"day": d, "batch": runs[d].batch_id, "status": runs[d].status, "score": runs[d].score,
              "errors": len(runs[d].errors), "warnings": len(runs[d].warnings),
              "orders_rows": runs[d].row_counts["orders"]} for d in sorted(runs)]
    metrics["daily"] = daily
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if verbose:
        print(f"\nincident detection rate: {metrics['incidents_detected_by_expected_check']}/"
              f"{metrics['incident_days']} | false-alarm clean days: {len(metrics['false_alarm_days_any_severity'])}/"
              f"{metrics['clean_days']} | quarantine TP rows {metrics['quarantine_rows_true_positive']}/"
              f"{metrics['quarantine_rows_injected']} (flagged {metrics['quarantine_rows_flagged']})")
        print(f"CI exit codes: day02={ci['day_02']['exit_code']} day15={ci['day_15']['exit_code']} | "
              f"SQLite parity: {metrics['sqlite_parity_day15']['identical']} | "
              f"mean {metrics['mean_validation_ms_per_batch']} ms/batch")
        if robustness:
            rc = metrics["robustness_clean_runs"]
            print(f"robustness: {rc['batches_with_alarm']}/{rc['clean_batches']} clean batches raised an alarm "
                  f"{rc['alarms_by_check']}")
            for r in metrics["robustness_sweep"]:
                print(f"  sweep {r['kind']:18s} magnitude={r['magnitude']:<6g} detected {r['detected']}/{r['trials']}")
        print(f"outputs written to {out}")
    return metrics


if __name__ == "__main__":  # pragma: no cover
    run_demo()
