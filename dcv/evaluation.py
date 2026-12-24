"""Robustness evaluation beyond the headline demo:

* false alarms over many clean 30-day simulations (different seeds), and
* a magnitude sweep showing where each statistical check stops detecting.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from .contract import Contract
from .profile import HistoryStore, build_profile
from .synth import INCIDENT_PLAN, N_DAYS, TABLE_OF_KIND, apply_incident, as_of, batch_id, generate
from .validator import validate

EXPECTED_OF_KIND = {v[1]: v[2] for v in INCIDENT_PLAN.values()}


def _warm(contract: Contract, batches, upto: int):
    profile = build_profile(contract, batches[1])
    hist = HistoryStore()
    for d in range(1, upto):
        validate(contract, batches[d], as_of=as_of(d), history=hist, profile=profile, batch_id=batch_id(d))
    return profile, hist


def clean_false_alarms(contract: Contract, seeds: Sequence[int]) -> Dict[str, Any]:
    """Validate clean (no injected incident) batches; every failure is a false alarm."""
    batches_total, alarm_batches = 0, 0
    by_check: Dict[str, int] = {}
    for seed in seeds:
        batches, _ = generate(seed, inject=False)
        profile = build_profile(contract, batches[1])
        hist = HistoryStore()
        for d in range(1, N_DAYS + 1):
            run = validate(contract, batches[d], as_of=as_of(d), history=hist, profile=profile,
                           batch_id=batch_id(d))
            batches_total += 1
            if run.failures:
                alarm_batches += 1
            for r in run.failures:
                by_check[r.name] = by_check.get(r.name, 0) + 1
    return {"seeds": list(seeds), "clean_batches": batches_total, "batches_with_alarm": alarm_batches,
            "false_alarm_rate": round(alarm_batches / batches_total, 4), "alarms_by_check": by_check}


SWEEP = {
    "null_spike": [0.02, 0.04, 0.06, 0.10, 0.35],
    "partial_load": [0.95, 0.85, 0.75, 0.60, 0.30],
    "distribution_shift": [0.02, 0.05, 0.10, 0.20, 0.37],
    "late_data": [6.0, 24.0, 30.0, 36.0, 72.0],
}


def magnitude_sweep(contract: Contract, seeds: Sequence[int], target_day: int = 24,
                    sweep: Dict[str, List[float]] = None) -> List[Dict[str, Any]]:
    """For each incident kind and magnitude, inject into the clean target day of each
    seed and record how often the expected check fires."""
    sweep = sweep or SWEEP
    rows: List[Dict[str, Any]] = []
    prepared = []
    for seed in seeds:
        batches, _ = generate(seed, inject=False)
        profile, hist = _warm(contract, batches, target_day)
        prepared.append((seed, batches, profile, hist))
    for kind, mags in sweep.items():
        table = TABLE_OF_KIND[kind]
        for m in mags:
            hits = 0
            for seed, batches, profile, hist in prepared:
                rng = np.random.default_rng(seed * 1000 + int(m * 100))
                tables = dict(batches[target_day])
                tables[table], _ = apply_incident(kind, tables[table], rng, magnitude=m)
                run = validate(contract, tables, as_of=as_of(target_day), history=hist, profile=profile,
                               batch_id="sweep", update_history=False)
                if {r.name for r in run.failures} & set(EXPECTED_OF_KIND[kind]):
                    hits += 1
            rows.append({"kind": kind, "magnitude": m, "trials": len(prepared), "detected": hits,
                         "detection_rate": round(hits / len(prepared), 3)})
    return rows
