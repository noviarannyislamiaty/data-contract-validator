# data-contract-validator (`dcv`)

A small, dependency-light data quality framework in the spirit of Great Expectations,
written from scratch (no GE dependency). Data contracts live in YAML, batches are
validated as pandas DataFrames loaded from CSV folders or SQLite, and every run
produces an HTML report, a JSON result file, a quarantine file of bad rows and a
CI-friendly exit code.

## Client problem

*Kestrel Goods* (a fictional online retailer) loads three feeds every night:
orders, customers and products. Upstream teams change things without notice: a
column gets renamed, a re-sent file duplicates orders, a partial load lands, or
yesterday's file is shipped again. These problems used to be found days later
in dashboards. The team wanted:

1. one readable file per dataset that states what "good data" means (the contract),
2. a gate in CI/orchestration that stops a bad batch before it is published,
3. bad rows set aside, not silently dropped, so they can be fixed and replayed,
4. a report that a non-engineer can read.

## Solution

```
                contracts/ecommerce.yaml  (schema, types, nulls, keys, ranges,
                          |               regex, allowed values, FKs, freshness,
                          v               row-count anomaly, distributions)
 CSV folder  --+   +-------------+    +--------------------------------------+
               +-->|  sources.py |--->| validator.py                         |
 SQLite db   --+   +-------------+    |  per column : type, not_null,        |
                                      |               null_rate, unique,     |
 reference_profile.json ------------->|               range, regex, allowed, |
 (built from a known-good batch)      |               foreign_key            |
                                      |  per table  : schema, primary_key,   |
 history.json  <--------------------->|               freshness, row_count   |
 (row counts; anomalies excluded)     |               (z-score / IQR),       |
                                      |               distribution (PSI/KS)  |
                                      +------------------+-------------------+
                                                         |
                  +-------------------+------------------+-----------------+
                  v                   v                  v                 v
            results.json        report.html     quarantine/<t>.csv    exit code
                                                (failed check names)  0 pass / 1 fail / 2 usage
```

Design choices

* **The contract decides types, not pandas.** CSVs are read as strings and coerced per
  contract, so `"2 pcs"` in an integer column is a type failure, not a silent `NaN`.
* **Severity per check** (`error` or `warn`). Errors fail the gate and quarantine rows;
  warnings show in the report and fail the gate only with `--fail-on warn`.
* **Row-level vs table-level checks.** Row-level error checks (type, not_null, unique,
  primary_key, range, regex, allowed values, foreign key) say which rows failed, and those
  rows go to quarantine with the failed check names. Table-level checks (schema, null
  rate, freshness, row count, distribution) fail the batch.
* **History that does not poison itself.** A batch whose row count is anomalous is stored,
  but left out of the baseline used for later batches.
* **Missing columns are reported once** by the schema check instead of causing a cascade
  of follow-up failures.

Package layout: `dcv/contract.py` (pydantic models), `checks.py`, `validator.py`,
`profile.py` (reference profiles + history), `sources.py` (CSV/SQLite),
`quarantine.py`, `report.py` (HTML), `cli.py`, `synth.py` (demo data), `evaluation.py`
(false-alarm study and magnitude sweep), `demo.py`.

## Contract example (excerpt)

```yaml
orders:
  primary_key: order_id
  columns:
    order_id:    {type: string, nullable: false, unique: true, regex: '^ORD-\d{8}-\d{5}$'}
    product_id:  {type: string, nullable: false, references: products.product_id}
    quantity:    {type: integer, nullable: false, min: 1, max: 50}
    status:      {type: string, nullable: false, allowed: [placed, shipped, delivered, cancelled, returned]}
    order_ts:    {type: datetime, nullable: false}
  freshness: {column: order_ts, max_age_hours: 30}
  row_count: {method: zscore, threshold: 3.0, min_history: 7, window: 30}
  distributions:
    - {column: status, method: psi, threshold: 0.25, severity: error}
    - {column: unit_price, method: psi, threshold: 0.25, severity: warn}
```

Full contract: `contracts/ecommerce.yaml` (3 tables, 67 checks per batch).

## How to run

```bash
python -m pip install -r requirements.txt
python -m dcv.demo                         # full demo, about 35-40 s on a laptop CPU
```

The demo regenerates 30 daily batches (seeded), builds the reference profile from day 1,
validates every day, writes `outputs/runs/day_XX/{report.html,results.json,quarantine/}`,
the charts, `outputs/metrics.json`, and runs the robustness study.

Use the CLI on your own data (exit code is what CI reads):

```bash
python -m dcv profile  --contract contracts/ecommerce.yaml --data-dir data/batches/day_01 --output ref.json
python -m dcv validate --contract contracts/ecommerce.yaml --data-dir data/batches/day_15 \
       --as-of 2026-11-16T02:00:00Z --profile ref.json --history history.json \
       --batch-id 2026-11-15 --out out/day15           # exit 1: orphan product_id rows
python -m dcv validate --contract contracts/ecommerce.yaml --sqlite data/ecommerce_day15.sqlite \
       --as-of 2026-11-16T02:00:00Z
```

## How to test

```bash
python -m pytest -q
```

63 tests: contract parsing and rejection of bad contracts, every check type including
edge cases (blank strings as nulls, mixed date formats, int-like FK keys, constant
history), validator behaviour (warn vs error, schema drift, missing tables, history
exclusion, scoring), JSON/HTML output (including HTML escaping), quarantine, CSV and
SQLite loaders, CLI exit codes 0/1/2 and `--fail-on warn`, deterministic data generation,
and the end-to-end demo. Everything runs offline.

## Measured results (from `python -m dcv.demo`, seed 42)

Demo data: 30 daily batches (2026-11-01 to 2026-11-30) of a fictional shop with 120
products, 1,525 to 2,250 customers and 395 to 537 orders per normal day. Nine batches have one injected
incident each; 21 are clean.

| Day | Injected incident | Caught by | Quarantine (precision / recall) |
|---|---|---|---|
| 3 | 40 malformed customer emails | `customers.email.regex` | 40 of 40 rows (1.00 / 1.00) |
| 6 | `unit_price` renamed to `price` | `orders.schema` (+ `unit_price.distribution` warn) | n/a |
| 9 | 35% of emails null | `customers.email.null_rate` (0.359 > 0.05) | n/a |
| 12 | 60 re-sent orders | `orders.order_id.unique`, `primary_key` | 60 of 60 rows (1.00 / 1.00) |
| 15 | 30 orders with unknown products | `orders.product_id.foreign_key` | 30 of 30 rows (1.00 / 1.00) |
| 18 | whole batch 3 days old | `orders.order_ts.freshness` (74.2 h > 30 h) | n/a |
| 21 | 25% of quantities as text (`"2 pcs"`) | `orders.quantity.type` | 121 of 121 rows (1.00 / 1.00) |
| 24 | partial load (125 rows vs band 317 to 585) | `orders.row_count` | n/a |
| 27 | cancelled share pushed to ~40% | `orders.status.distribution` (PSI 0.917) | n/a |

* **Incident detection: 9 of 9** caught by the intended check; all 9 batches returned exit code 1.
* **False alarms in the demo: 0 of 21 clean batches**; 0 rows quarantined on clean days.
* **Robustness on 10 more clean simulations (300 batches): 1 batch (0.33%) raised an alarm**
  (an `orders.row_count` z-score outlier on natural volume).
* CLI gate: clean day 2 exited 0, day 15 exited 1. The SQLite copy of day 15 produced the
  same failing checks as the CSV copy.
* 67 checks per batch; mean validation time 44.4 ms per batch (3 tables, about 2,600 rows), measured in this run.

Magnitude sweep: the same incident at smaller sizes, injected into day 24 of 10 clean simulations:

| Incident | Not detected | Partly | Always detected |
|---|---|---|---|
| email null spike (limit 5%) | 2% (0/10) | 4% (4/10) | 6% and up (10/10) |
| partial load (share of rows kept) | 95%, 85% (0/10) | 75% (1/10) | 60% and below (10/10) |
| status shift (P flipped to cancelled) | 2%, 5%, 10% (0/10) | - | 20% and up (10/10) |
| late data (hours shifted back, limit 30 h) | 6 h, 24 h (0/10) | - | 30 h and up (10/10) |

So the statistical checks catch large problems reliably but **miss subtle ones**: a load that
is 15 to 25% short, or a status mix that moves by 10 points, passes with these thresholds.
Tighter thresholds would catch more and raise more false alarms; that trade-off has to be
tuned per feed.

Charts (made by the demo):

* `outputs/quality_score_trend.png`: quality score per table per day, incident days marked
* `outputs/failing_checks_heatmap.png`: every check that failed at least once, by day
* `outputs/orders_row_count_band.png`: orders volume against the learned z-score band
* `outputs/detection_sweep.png`: detection rate against incident magnitude

Example report: `outputs/runs/day_15/report.html`; quarantine file:
`outputs/runs/day_15/quarantine/orders.quarantine.csv`.

## What is tested / what is not

Tested (automated, offline): all check types and their edge cases, contract validation,
scoring, history handling, JSON/HTML/quarantine outputs, CSV and SQLite loading, CLI exit
codes, deterministic data generation, the end-to-end demo numbers (9/9 detection, zero
clean-day alarms, quarantine exactly equal to injected rows) and a reduced robustness run.

Not tested / limits, stated honestly:

* Only synthetic data. The incidents are injected on purpose and most are clear-cut, so
  9/9 on the demo says the checks are wired correctly, not that they will catch every
  real-world problem. The magnitude sweep shows where they stop working.
* The quality score is a weighted share of passed checks (warn = 0.5). One failing check
  moves it only a few points (incident days average 98.56 vs 100.0 on clean days); use it
  for trends and the exit code for gating.
* Parquet, Spark, cloud warehouses and streaming are not supported. SQLite is read through
  pandas, so very large tables must fit in memory.
* Row-count anomaly detection ignores weekly seasonality (weekends are about 25% busier in
  the demo data). It works here because the band is wide; a seasonal baseline would be needed
  for tighter thresholds.
* The HTML report was checked by tests for content and escaping, not reviewed in every browser.
* No scheduler or orchestration integration (Airflow, Dagster, GitHub Actions) is
  included; the CLI exit code is the integration point.
