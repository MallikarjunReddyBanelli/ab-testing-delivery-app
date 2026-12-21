# ab-testing-delivery-app

An A/B test readout for a delivery app, built end to end on one machine. A seeded generator
writes four raw event feeds with known defects. dbt on DuckDB turns them into a user-level
fact. A Python engine tests the experiment and then re-tests its own result. A Streamlit app
shows the decision. Two LLM steps sit on top: an investigation of whatever looks wrong, and a
ship / iterate / rollback memo. Both run offline by default, and neither can state a number
that is not in the warehouse.

The data is synthetic and there is one experiment with two arms. What the repo is meant to
show is the plumbing between the parts: what each layer promises the next, and what happens
when a promise is broken. `make all` runs everything; [Known limits](#known-limits) lists
what it does not do.

[![ci](https://github.com/MallikarjunReddyBanelli/ab-testing-delivery-app/actions/workflows/ci.yml/badge.svg)](https://github.com/MallikarjunReddyBanelli/ab-testing-delivery-app/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12-3776AB)
![dbt](https://img.shields.io/badge/dbt--core-1.12-FF694B)
![duckdb](https://img.shields.io/badge/DuckDB-2.0-FFF000)

![Executive dashboard: decision banner, KPIs and the validated AI decision memo](docs/assets/dashboard_overview.png)

## Why I built this

I wanted one project that takes an experiment from raw events to a decision, with every step
testable, including the steps that use an LLM. It is built around the ways real readouts go
wrong: events arrive late or twice, one app version stops logging for one arm, a win on the
primary metric hides harm on a guardrail, and a team checks the dashboard every morning until
something is significant.

## What is in it

- **Inference.** Tests run at the randomisation unit (the user). Order-level guardrails use the
  delta method, so several orders from one user are not counted as independent. CUPED cuts
  variance by 20% on conversion and 37% on order value. A sample ratio mismatch check (overall
  and per platform) blocks any decision when assignment is broken. Every estimator is checked
  against statsmodels/SciPy and calibrated by A/A simulation.
- **Reliability checks.** The experiment can be checked every day: an always-valid sequential
  test (mSPRT) keeps the false-positive rate at 0.81% under daily peeking, where a naive daily
  z-test reaches 19.37% (10,000 A/A simulations on this test's own traffic). A win can only
  ship if it survives a bootstrap, keeps its sign without CUPED and passes a pre-period placebo
  test. Secondary claims are Holm-corrected. A power analysis shows the test had 80% power for
  the effect it was designed for.
- **Investigation.** When the readout raises a symptom (failed SRM or placebo, a guardrail
  move, a lift too good to be true), an agent picks whitelisted tools, never SQL, to localise
  it. A segment only counts as the cause if it survives Benjamini-Hochberg control across the
  whole search, differs from the rest of traffic, and the symptom vanishes outside it. Graded
  against injected ground truth, it pins the broken logging on Android app 8.12.0 and the
  cancellation spike on food orders in the 17:00-20:59 band. Where nothing was injected it
  blames nothing: 0.33% false culprits in simulation, against 14.7% for a naive rule.
- **Data engineering.** The generator injects 14 kinds of defect (replays, CDC updates,
  late-arriving events, epoch timestamps, covariate leakage, ...) and records how many rows of
  each it injected. CI asserts the warehouse removes, excludes or repairs exactly that many.
  Both hand-offs have a contract: files to dbt (declared source schemas, checked against the
  files) and marts to Python (enforced dbt contracts).
- **Decision memo.** Hard rules decide which decisions are allowed (never ship on a failed SRM
  check or a guardrail breach). Every number in the memo must equal a fact that was read from
  the warehouse by a stored SQL query, and each cited query is run again. Facts about the
  statistics are read from `analysis.*`, the tables the engine itself wrote, so this
  guarantees the memo quotes the engine correctly. Whether the engine is right is the job of
  the reference tests. Adversarial evals feed the memo forged numbers, forged SQL and
  disallowed decisions and check that each is rejected.

## Results at a glance

Default scenario (`make all`, seed 42, 60,000 users, 14 days). The injected true effect is
**+1.0 pp** on conversion; both confidence intervals contain it (a test enforces this).

| Metric | Control | Treatment | Δ treatment − control (95% CI) | p | Status |
|---|---|---|---|---|---|
| Checkout conversion, raw | 39.03% | 40.50% | +1.47 pp (+0.68, +2.25) | 0.0002 | |
| **Checkout conversion, CUPED** (decision estimate) | | | **+1.28 pp (+0.58, +1.98)** | 0.0003 | significant |
| Net order value per user, CUPED | $21.35 | $22.15 | +$0.61 (+$0.12, +$1.10) | 0.0140 | |
| Order cancellation rate | 3.46% | 3.26% | −0.20 pp (−0.52, +0.12) | 0.2175 | pass |
| Average delivery time | 28.53 min | 29.14 min | +0.61 min (+0.47, +0.75) | <0.0001 | warn |
| Late delivery rate | 11.25% | 12.53% | +1.27 pp (+0.69, +1.86) | <0.0001 | warn |

SRM check passed (29,884 vs 29,925 users, p = 0.8669). CUPED made the conversion interval
10.7% narrower and the order-value interval 20.8% narrower. **Decision: SHIP**, and monitor
delivery time and late deliveries, which moved the wrong way but stayed within tolerance.

The reliability checks re-derive the conversion win several ways. Three of them are required
before the policy allows `ship`:

| Check | Result | Verdict |
|---|---|---|
| Daily peeking, naive z-test (10,000 A/A sims, 14 looks) | 19.37% false positives | why a naive daily check is not used |
| Daily peeking, always-valid mSPRT | 0.81% false positives | within the 5% budget |
| Always-valid interval at day 14 (CUPED) | +0.30 pp to +2.37 pp, p = 0.0054 | holds under daily checks |
| Earliest safe call | day 4 of 14 (a naive test "called" it on day 3) | |
| Bootstrap 95% CI, 2,000 user-level resamples (required) | +0.60 pp to +1.98 pp | agrees |
| Raw estimate has the same sign (required) | +1.47 pp | agrees |
| Placebo: conversion in the 30 days *before* launch (required) | +0.44 pp, Holm p = 0.5659 | no pre-existing difference |
| Net order value with outliers capped at p99 | +$0.57, p = 0.0159 | agrees |
| Secondary metrics after Holm's correction | 3 of 4 significant (avg order value is not) | agrees |
| Power for the planned +1.00 pp lift | 79.94% with CUPED, 70.50% raw (CUPED saves 3.6 days) | sized for the planned effect |

| Scenario | Command | Injected | What the platform concludes | What the AI investigation finds |
|---|---|---|---|---|
| Healthy | `make seed` | +1.0 pp conversion, +0.6 min delivery | **ship** | delivery shifts are broad-based: no culprit (4 tool calls) |
| Broken logging | `make seed SRM=1` | treatment exposures silently dropped on Android 8.12.0, mostly for low-intent users | SRM fails (p < 0.0001) and the pre-period placebo confirms the selection bias (+1.67 pp before launch); the inflated +2.55 pp "lift" is untrustworthy → **iterate** | **app version 8.12.0**: treatment got 43.34% of its users, everyone else is balanced (p = 0.9594); the imbalance predates the pipeline; data quality is not the cause (9 calls) |
| Cancellation spike | `make seed CANCEL_SPIKE=1` | treated **food orders at the dinner peak** cancel +20 pp more | guardrail **breach** (+2.34 pp vs +0.50 pp tolerance) despite the conversion win; a sequential guardrail would have flagged it on day 3 → **rollback** | **food orders placed at dinner peak**: +19.38 pp, against −0.19 pp everywhere else; found by drilling into order type × daypart in round two (10 calls) |
| No effect | `make seed CONVERSION_LIFT_PP=0` | nothing | +0.21 pp, p = 0.55, with 80% power for the planned +1 pp → **iterate** | broad-based: no culprit |

`make seed` only replaces the raw files. Run `make transform analyze` after it. The marts
(`mart_pipeline_run`), `analysis.run_config` and the three JSON reports each record the batch
they were built from (`run_id`), and the investigation, the memo and the dashboard refuse to
combine artifacts from different batches.

<p align="center">
  <img src="docs/assets/dashboard_srm_blocked.png" width="49%" alt="SRM scenario: decision blocked and the AI investigation localising the mismatch to app version 8.12.0">
  <img src="docs/assets/dashboard_investigation.png" width="49%" alt="Cancellation spike: the AI investigation pins the breach on food orders at dinner peak">
</p>

## Quickstart

```bash
git clone https://github.com/MallikarjunReddyBanelli/ab-testing-delivery-app
cd ab-testing-delivery-app
make all    # setup -> seed -> transform -> analyze -> test -> dashboard on http://localhost:8501
```

Needs Python 3.12 (`python3.12` on your PATH, or `make all PYTHON=/path/to/python3.12`) and
GNU make. No cloud account and no API key: the AI memo defaults to a deterministic offline
writer. Individual steps:

| Command | What it does |
|---|---|
| `make setup` | `.venv` + the fully pinned, cross-platform lock (`requirements.txt`) |
| `make seed` | deterministic raw events (Parquet + JSONL) and dbt seed tables |
| `make transform` | `dbt build`: models and data tests, staging through marts |
| `make analyze` | statistics + reliability engine, the AI investigation, then the validated AI decision memo (`reports/`) |
| `make investigate` | re-run only the AI investigation |
| `make test` | `dbt test` + `pytest` (stats reference checks, AI evals, dashboard smoke tests) |
| `make eval` | AI evals (memo + investigation); `make eval LIVE=1` also runs them against your configured LLM |
| `make dashboard` | Streamlit app |
| `make lint` / `make format` | ruff |

To use a real LLM, `cp .env.example .env`, set `LLM_PROVIDER=anthropic` (or `openai` /
`ollama`) and the key, then run `make analyze`. The model then plans the investigation and writes
the report and the memo. All three are still validated, and a model that fails validation twice
is replaced by the offline playbook / writer, with the fallback recorded.

## Architecture

Four programs write to one DuckDB file, one after the other. Each arrow is a hand-off, and
the three numbered ones are contracts: a change that breaks one fails there, not three steps
later.

```text
pipelines/generate_events.py        seeded: same seed, byte-identical files
  |
  |   data/raw/
  |     user_exposures.parquet                one row per delivery of an exposure event
  |     checkout_orders.parquet               one row per delivery of an order CDC event
  |     courier_deliveries/*.jsonl            one row per upload of a courier event, by ingestion date
  |     user_pre_experiment_history.parquet   one row per extracted pre-period order
  |     _manifest.json                        run_id, row counts, file hashes, injected-defect counts
  v
[1] files -> dbt      the schemas declared in _sources.yml are compared with the files (Parquet
  |                   column types, JSON keys), and the rows dbt reads must equal the rows the
  |                   manifest says were landed
  v
dbt build             data/warehouse/delivery.duckdb
  |     reference.*       seeds    experiment window, variants, expected allocation
  |     staging.*         views    one per source: dedupe, cast, normalise
  |     intermediate.*    views    assignment, attribution window, delivery milestones, CUPED covariate
  |     marts.*           tables   dim_ / fct_ / mart_, and mart_pipeline_run (the batch's run_id)
  v
[2] marts -> Python   enforced dbt contracts: all 143 mart columns are declared with their types
  v
src/stats_engine.py   reads fct_experiment_user_metrics, mart_experiment_daily and dim_experiment_variants
  |     analysis.*        tables   and reports/stats_results.json
  v
src/investigator.py   reads marts and analysis.sequential_looks
  |     investigation.*   tables   and reports/investigation.json
  v
src/ai_readout.py     reads marts, analysis.* and investigation.*
  |     analysis.decision_readout  and reports/decision_memo.json
  v
[3] one batch         analysis.run_config and the three JSON reports carry the run_id of
  |                   marts.mart_pipeline_run; the investigation, the memo and the dashboard
  |                   refuse to mix batches
  v
app/dashboard.py      read-only: three marts (summary, audit, pipeline run) and the three reports
```

### Model lineage

Every dbt model and what reads it, taken from the dbt manifest. Dotted arrows are the data
quality audit, which reads the raw files next to the cleaned models, and the batch identity
(`run_id`) that every reader checks.

```mermaid
flowchart LR
    GEN["pipelines/generate_events.py<br/>seeded · defects + ground truth"]
    subgraph RAW["raw · Parquet / JSONL"]
        R1[user_exposures]
        R2[checkout_orders CDC]
        R3["courier_deliveries/*.jsonl"]
        R4[user_pre_experiment_history]
        R5["_manifest.json"]
    end
    subgraph DBT["dbt + DuckDB"]
        subgraph STG["staging · views"]
            S1[stg_user_exposures]
            S2[stg_checkout_orders]
            S3[stg_courier_deliveries]
            S4[stg_user_pre_experiment_history]
            S5[stg_landing_manifest]
        end
        subgraph INTER["intermediate · views"]
            I1[int_experiment_assignments]
            I2[int_orders_attributed]
            I3[int_order_delivery_outcomes]
            I4[int_user_pre_experiment_features]
        end
        subgraph MARTS["marts · tables with enforced contracts"]
            D1[dim_users]
            D2[dim_experiment_variants]
            F1[fct_orders]
            F2[fct_experiment_user_metrics]
            M1[mart_experiment_summary]
            M3[mart_experiment_daily]
            M2[mart_data_quality_audit]
            M4[mart_data_quality_by_variant]
            M5[mart_pipeline_run]
        end
    end
    STATS["src/stats_engine.py<br/>analysis.*"]
    INV["src/investigator.py<br/>investigation.*"]
    AI["src/ai_readout.py<br/>decision memo"]
    APP["app/dashboard.py<br/>Streamlit"]
    GEN --> RAW
    R1 --> S1 --> I1
    R2 --> S2 --> I2
    R3 --> S3 --> I3
    R4 --> S4 --> I4
    R5 --> S5 --> M5
    I1 --> I2 & I4 & D1 & F2
    I4 --> D1 & F2
    I2 & I3 --> F1 --> F2
    F1 & F2 --> M1 & M3
    D2 --> M1 & M4
    RAW -. audited by .-> M2 & M4
    F2 & M3 & D2 --> STATS --> INV --> AI
    F1 & F2 & D1 & M4 --> INV
    M1 & M2 --> AI
    M5 -. run_id .-> STATS & INV & AI
    M1 & M2 & M5 & STATS & INV & AI --> APP
```

### Layers and grain

Each model's grain is stated in its first line and tested as a key. Keys are natural
(`order_id`, `user_id`, `experiment_id`, and `variant_key` = `experiment_id:variant`, built by
one macro). There are no hashed surrogate keys: every entity has one source system, so there
is nothing to conform.

| Layer | Model | Grain (tested key) | What it decides |
|---|---|---|---|
| staging | `stg_user_exposures` | exposure event | first receipt of a replayed event wins |
| | `stg_checkout_orders` | order | latest CDC state by `updated_at` |
| | `stg_courier_deliveries` | courier event | first ingestion wins; ordered by event time, not arrival |
| | `stg_user_pre_experiment_history` | historical order | duplicate extract rows dropped |
| | `stg_landing_manifest` | batch | |
| intermediate | `int_experiment_assignments` | (experiment, user) | variant of the first exposure; crossovers flagged |
| | `int_orders_attributed` | (experiment, order) | clean users, placed in [first exposure, window end) |
| | `int_order_delivery_outcomes` | order | milestones by event time |
| | `int_user_pre_experiment_features` | (experiment, user) | only orders before `start_at` reach the covariate |
| marts | `dim_experiment_variants` | variant | |
| | `dim_users` | (experiment, user) | every assigned user, crossovers included |
| | `fct_orders` | (experiment, order) | attributed orders only; money stays DECIMAL |
| | `fct_experiment_user_metrics` | (experiment, user) | clean users, zeros kept: the input to every test |
| | `mart_experiment_summary` | variant | the metric definitions the dashboard and the memo print |
| | `mart_experiment_daily` | (variant, day) | cumulative, with the sufficient statistics for sequential tests |
| | `mart_data_quality_audit` | check | rows removed, repaired or excluded |
| | `mart_data_quality_by_variant` | (check, variant) | the same, per arm |
| | `mart_pipeline_run` | one row | which landed batch the marts hold |

`analysis.*` (14 tables) and `investigation.*` (9 tables) are written by pandas after dbt has
finished. They are not dbt models: see [Known limits](#known-limits).

### Star schema

```mermaid
erDiagram
    dim_experiment_variants ||--o{ fct_experiment_user_metrics : variant_key
    dim_experiment_variants ||--o{ fct_orders : variant_key
    dim_users ||--o| fct_experiment_user_metrics : "experiment_id, user_id"
    dim_users ||--o{ fct_orders : "experiment_id, user_id"
    dim_experiment_variants {
        varchar variant_key PK
        varchar experiment_id
        varchar variant
        boolean is_control
        double expected_allocation
    }
    dim_users {
        varchar experiment_id PK
        varchar user_id PK
        varchar variant
        varchar platform
        varchar app_version
        varchar city
        bigint pre_experiment_orders_30d
        varchar user_segment
        boolean is_crossover
    }
    fct_orders {
        varchar experiment_id PK
        varchar order_id PK
        varchar user_id FK
        varchar variant_key FK
        varchar order_type
        varchar daypart
        decimal net_order_value
        boolean is_canceled
        double delivery_duration_mins
        boolean is_late_delivery
    }
    fct_experiment_user_metrics {
        varchar experiment_id PK
        varchar user_id PK
        varchar variant_key FK
        integer conversion_flag
        integer completed_flag
        bigint orders_placed
        double net_order_value
        double total_delivery_mins
        bigint pre_experiment_orders_30d
    }
```

`mart_experiment_summary` rolls `fct_experiment_user_metrics` up to one row per variant for
the dashboard and the memo. `mart_experiment_daily` is the monitoring view: one row per
variant per day, cumulative as of that day's end, with the user-level sums of squares and
cross-products the sequential tests need; its last day reconciles exactly with the summary (a
singular test). `mart_data_quality_by_variant` splits the data-quality checks by arm, so the
investigation can tell a variant-dependent pipeline problem from a real effect; it reconciles
with the audit. `mart_data_quality_audit` reads the raw sources next to the cleaned models to
count what staging removed. Three dbt exposures declare the dashboard, the memo and the
investigation as downstream consumers.

### Design decisions

**Why DuckDB.** The default seed lands 517,053 rows across the four feeds. One process writes
at a time, everything is rebuilt from the files on every run, and CI builds the warehouse from
scratch five times per push (once in `make transform`, four scenario builds in
`tests/conftest.py`). DuckDB reads the Parquet and JSONL where they lie, so there is no load
step, and the warehouse is one file a test can copy. A server database would add a service to
CI and buy nothing at this size.

**Where it stops fitting.** The first limit is writers, not rows. A DuckDB file takes one
read-write process or any number of read-only ones. dbt, the statistics engine, the
investigation and the memo are four writers that coexist only because `make` runs them in
sequence, and a read-only session left open makes the next writer fail on the file lock. Two
experiments analysed at once would need a file each, or a server. The step before changing
engines is to have the Python stages write Parquet that a second dbt phase models: dbt becomes
the only writer, and `analysis.*` and `investigation.*` get contracts and lineage. Moving the
dbt project to another warehouse means rewriting its DuckDB-flavoured SQL (`qualify`,
`arg_min` / `arg_max`, `epoch_ms`, `to_days`, `quantile_cont`, column aliases reused later in
the same `select`, and the `read_parquet` / `read_json` sources).

The second limit is that staging is views over files, so every test and every downstream
model re-reads and re-dedupes the JSONL. That is fine at 183,264 courier events. When it is
not, staging becomes an incremental table partitioned by ingestion date with a reprocessing
window of four days, because the generator delivers late courier events one to four days
after they happened.

**Pattern not used: one order fact per vertical.** Food and parcel orders share `fct_orders`,
with `order_type` as a column. In this data the two have the same lifecycle (placed, then
canceled, or assigned, picked up, and delivered or failed) and the same grain, and every
experiment metric is defined across both. Two facts would mean two copies of the attribution
and delivery logic and a union in every metric. The split becomes right when a vertical gets
attributes the other cannot have (parcel weight, a second address, a scheduled window). The
plan then is a shared order core with one detail table per vertical keyed by `order_id`, not
nullable columns on the fact.

**Reproducibility.** The same seed gives byte-identical raw files (their hashes are in the
manifest). The marts and the statistics are reproducible to within 1e-9 relative, not bit for
bit: DuckDB sums DOUBLEs on several threads and the order of the additions varies between
builds. Two things keep that from mattering. Money is summed as DECIMAL, which is exact in any
order, and the engine sorts users before the bootstrap, which resamples by row position.
`settings: {threads: 1}` in `dbt/profiles.yml` makes the marts bit-identical at the cost of a
slower build.

## Edge cases and how the pipeline handles them

Counts are from the default run. `tests/test_pipeline_integrity.py` asserts every audit count
equals the generator's ground truth in all four scenarios.

| Injected edge case | Source | Handling | Rows |
|---|---|---|---|
| Replayed client exposure events | user_exposures | dedupe on `event_id`, first receipt wins | 2,396 |
| Variant labels like `Treatment`, `" control "` | user_exposures | `lower(trim())`, then an `accepted_values` test | 1,593 |
| Users logged in both variants | user_exposures | flagged as crossover, excluded | 191 users |
| Replayed CDC events | checkout_orders | dedupe on `order_event_id` | 650 |
| `placed` → `canceled` CDC updates | checkout_orders | latest state per order | 2,086 |
| Orders before the first exposure | checkout_orders | not attributed | 4,245 |
| Orders after the window closed | checkout_orders | not attributed | 1,094 |
| Orders from never-exposed users | checkout_orders | not attributed | 6,855 |
| Orders from crossover users | checkout_orders | excluded | 181 |
| Retried courier uploads | courier_deliveries | dedupe on `courier_event_id`, first ingestion wins | 3,467 |
| Events landing 1-4 days late, in later partitions | courier_deliveries | ordered by **event** time, flagged | 12,490 |
| Epoch-millisecond timestamps from a legacy app | courier_deliveries | parsed with `epoch_ms()` | 5,415 |
| Duplicate extract rows | user_pre_experiment_history | dedupe on `order_id` | 583 |
| Pre-period extract leaking experiment-period orders | user_pre_experiment_history | excluded from the CUPED covariate (`< start_at`) | 4,339 |
| `SRM=1`: treatment exposures dropped on one Android build, skewed to low-intent users | user_exposures | SRM fails, the decision is blocked, the investigation localises it to app version 8.12.0 | ≈1.6k users |
| `CANCEL_SPIKE=1`: treated food orders at the dinner peak canceled far more often | checkout_orders | guardrail breach blocks shipping; the investigation localises it to food orders at dinner peak | 3,557 orders |

## Metric definitions

All inference uses `marts.fct_experiment_user_metrics` (one row per user, zeros included).
The variant-level definitions, from `mart_experiment_summary`:

```sql
select
    variant,
    sum(conversion_flag)       / count(*)               as conversion_rate,            -- primary
    sum(net_order_value)       / count(*)               as net_order_value_per_user,   -- secondary
    sum(orders_completed)      / count(*)               as orders_per_user,            -- secondary
    sum(net_order_value)       / sum(orders_completed)  as avg_order_value,            -- secondary
    sum(completed_flag)        / count(*)               as completed_conversion_rate,  -- secondary
    sum(orders_canceled)       / sum(orders_placed)     as order_cancel_rate,          -- guardrail
    sum(total_delivery_mins)   / sum(orders_delivered)  as avg_delivery_duration_mins, -- guardrail
    sum(orders_late)           / sum(orders_delivered)  as late_delivery_rate          -- guardrail
from marts.fct_experiment_user_metrics
group by variant
```

- `conversion_flag = 1` if the user placed at least one attributed order: placed at or after
  their first exposure and before the window closed.
- `net_order_value` = item subtotal − discounts over **completed** orders (USD).
- delivery time = `delivered_at − placed_at` by event time; a delivery is late if it took
  longer than the ETA promised at checkout.
- CUPED covariate `pre_experiment_orders_30d` = completed orders in the 30 days strictly
  before the start.

## Statistical methods

| Question | Method | Reference check in tests |
|---|---|---|
| Did conversion change? | two-proportion z-test (pooled), Wald CI | `statsmodels` `proportions_ztest`, `confint_proportions_2indep` |
| Did value per user change? | Welch's t-test, Welch-Satterthwaite CI | `scipy.stats.ttest_ind(equal_var=False)`, `CompareMeans` |
| Did an order-level ratio change? | delta method on per-user sums | cluster-robust OLS (clustered by user) |
| Can variance be reduced? | CUPED with pre-period order frequency | OLS ANCOVA, variance reduction ≈ ρ² |
| Is assignment healthy? | χ² goodness of fit, overall and per platform | `scipy.stats.chisquare` |
| Are the tests calibrated? | 400 simulated A/A tests per method; CI coverage | false-positive rate within [2.5%, 8%], coverage within [92%, 98%] |
| Can we check it every day? | mSPRT always-valid p-values and confidence sequences | closed form vs numerical integration; P(ever reject \| A/A) ≤ α and simultaneous coverage by simulation; last daily look = fixed-horizon result |
| Is a secondary "win" real? | Holm across the secondary family (FWER) | `statsmodels.multipletests`; FWER ≤ 5% by simulation |
| Does the result rest on approximations? | user-level stratified percentile bootstrap | bootstrap SE within 10% of analytic SE |
| Were the arms comparable to begin with? | placebo test on pre-experiment behaviour | passes when healthy, fails on the SRM scenario |
| Could the test detect the planned effect? | power curve, sample size per arm | `statsmodels` `NormalIndPower`; predicted power vs simulated rejections |

Two-proportion z-test, with a Wald interval for the difference:

$$z=\frac{\hat p_T-\hat p_C}{\sqrt{\hat p\,(1-\hat p)\left(\tfrac{1}{n_T}+\tfrac{1}{n_C}\right)}},\qquad \hat p=\frac{x_T+x_C}{n_T+n_C},\qquad \text{CI}=(\hat p_T-\hat p_C)\pm z_{1-\alpha/2}\sqrt{\tfrac{\hat p_T(1-\hat p_T)}{n_T}+\tfrac{\hat p_C(1-\hat p_C)}{n_C}}$$

Welch's t-test:

$$t=\frac{\bar y_T-\bar y_C}{\sqrt{s_T^2/n_T+s_C^2/n_C}},\qquad \nu=\frac{\left(s_T^2/n_T+s_C^2/n_C\right)^2}{\frac{(s_T^2/n_T)^2}{n_T-1}+\frac{(s_C^2/n_C)^2}{n_C-1}}$$

Delta method for a ratio metric $R=\bar N/\bar D$ (per-user numerator and denominator), so that
orders from the same user are not treated as independent:

$$\mathrm{Var}(R)\approx\frac{\sigma_N^2-2R\,\sigma_{ND}+R^2\sigma_D^2}{n\,\bar D^{2}}$$

CUPED (Deng et al., 2013), with $X$ = pre-experiment orders and $\theta$ pooled across arms:

$$Y_i^{\mathrm{cuped}}=Y_i-\theta\,(X_i-\bar X),\qquad \theta=\frac{\mathrm{Cov}(Y,X)}{\mathrm{Var}(X)},\qquad \frac{\mathrm{Var}(Y^{\mathrm{cuped}})}{\mathrm{Var}(Y)}=1-\rho_{XY}^2$$

Relative lift intervals use the delta method,
$\mathrm{Var}(\hat\mu_T/\hat\mu_C)\approx \mathrm{Var}(\hat\mu_T)/\hat\mu_C^2+\hat\mu_T^2\,\mathrm{Var}(\hat\mu_C)/\hat\mu_C^4$.
The sample ratio check is $\chi^2=\sum_v (O_v-E_v)^2/E_v$ with $E_v=N\pi_v$, and fails at
$p<0.001$. The minimum detectable effect is $(z_{1-\alpha/2}+z_{1-\beta})\cdot SE$ at 80% power,
and the users per arm needed for an effect $\delta$ are $n=(z_{1-\alpha/2}+z_{1-\beta})^2(\sigma_C^2+\sigma_T^2)/\delta^2$.

**Sequential testing (mSPRT; Johari et al., 2017).** At each daily look, with estimate
$\hat\Delta_n$, its variance $V_n$ and a normal mixing distribution $N(0,\tau^2)$ over the effect
($\tau$ = the planned effect, or a guardrail's tolerance):

$$\Lambda_n=\sqrt{\frac{V_n}{V_n+\tau^2}}\exp\!\left(\frac{\tau^2\hat\Delta_n^2}{2V_n(V_n+\tau^2)}\right),\qquad p_n=\min\!\left(1,\ \min_{k\le n}\Lambda_k^{-1}\right)$$

$$\text{CS}_n=\bigcap_{k\le n}\left[\hat\Delta_k\pm\sqrt{\frac{V_k(V_k+\tau^2)}{\tau^2}\left(\log\frac{V_k+\tau^2}{V_k}+2\log\frac1\alpha\right)}\,\right]$$

$\Lambda_n$ is a non-negative martingale under no effect, so by Ville's inequality
$P(\exists n: p_n\le\alpha)\le\alpha$: the p-value can be checked every day. The daily mart
stores sufficient statistics, so each look's $\hat\Delta_n, V_n$ come from the same z-test,
CUPED and delta-method formulas as the final readout (a test asserts the last look matches it).

**Holm** orders the $m$ secondary p-values and rejects while
$p_{(j)}\le\alpha/(m-j+1)$ (adjusted: $\tilde p_{(j)}=\max_{i\le j}\min(1,(m-i+1)\,p_{(i)})$).
**Benjamini-Hochberg**, used by the investigation's segment search, adjusts
$\tilde q_{(j)}=\min_{i\ge j}\min(1,\,m\,p_{(i)}/i)$.

## Decision policy

Pre-registered in [`config/decision_policy.yml`](config/decision_policy.yml) and applied in
code, in this order:

| Rule | Condition | Recommended | Allowed |
|---|---|---|---|
| `srm_failed` | SRM p < 0.001 | iterate | iterate, rollback |
| `guardrail_breach` | significant degradation ≥ tolerance (cancellations +0.5 pp, delivery +2 min, late deliveries +2 pp) | rollback | rollback, iterate |
| `primary_negative` | CUPED conversion significantly worse | rollback | rollback, iterate |
| `primary_not_robust` | significantly better, but a required robustness check disagrees (bootstrap, raw direction or placebo) | iterate | iterate, rollback |
| `primary_positive` | CUPED conversion significantly better and robust | ship | ship, iterate |
| `primary_inconclusive` | otherwise | iterate | iterate, rollback |

A guardrail is **breach** (significant harm ≥ tolerance), **warn** (significant harm within
tolerance, or a non-significant move past it) or **pass**.

## AI investigation agent

Statistics say *that* something is wrong; the investigation finds *where*. It runs before the
memo, so the memo can name the cause and target the fix.

```mermaid
flowchart LR
    S[stats_results.json] --> T["triggers<br/>SRM · placebo · guardrail warn/breach<br/>lift ≥ 2× planned (Twyman's law)"]
    T --> P["plan<br/>LLM picks whitelisted tools<br/>(enums: no SQL, no table names)"]
    P --> PV{"plan validator<br/>arguments · budget · duplicates<br/>every trigger covered"}
    PV -- pass --> X["execute<br/>deterministic tools on the marts<br/>BH across every test of the run"]
    PV -- "fail ×2" --> PB[offline playbook] --> X
    X --> R2{"round 2?"} -- "drill down" --> P
    R2 -- done --> W["report<br/>hypotheses: supported / refuted / inconclusive"]
    W --> RV{"report validator<br/>causal claims · coverage<br/>citations · grounding"}
    RV -- pass --> O["investigation.json / .md<br/>investigation.* tables"]
    RV -- "fail ×2" --> OR[offline report] --> O
    O --> M[decision memo]
```

| Tool (the only things the model can ask for) | What it computes |
|---|---|
| `srm_by_dimension(dimension)` | treatment share per segment of a user dimension, χ² inside and **outside** the segment |
| `segment_effect(metric, dimension)` | effect inside each segment, outside it, and their difference (interaction), by the user-level delta method; per-user linearisation keeps a user's orders in and out of a segment correlated |
| `effect_trend(metric)` | cumulative daily effect with its always-valid interval, and week-1 vs week-2 exposure cohorts (novelty) |
| `data_quality_by_variant()` | data-quality rates per arm from `mart_data_quality_by_variant` |
| `pipeline_stage_balance()` | treatment share before and after the pipeline's exclusions |

Dimensions: platform, app_version, city, user_segment, exposure_week (per user), and order_type,
daypart, order_type × daypart (per order, for order-level metrics only).

**The root-cause rule.** The search is exploratory, so every segment test of a run is one
Benjamini-Hochberg family, re-adjusted when round two adds tests. A segment *qualifies* as the
cause of a metric's change only if

1. its own effect is significant (BH q < α) and the segment is large enough,
2. it differs from the rest of the traffic (interaction q < α), in the same direction as the
   overall change and more strongly, and
3. **the rest of the traffic shows no significant effect of its own**.

Condition 3 mirrors SRM localisation (a segment fails and everyone else passes). Without it, any
dimension that happens to correlate with the true segment can pass as a culprit: in development,
Android "explained" the cancellation spike because its users placed slightly more dinner orders.
In 300 simulations of a real but *uniform* effect, the rule blamed a segment 0.33% of the time,
against 14.7% for "significant and different" on raw p-values.

**What the validators enforce on the report**, whichever model wrote it:

- a `supported` segment hypothesis must name a segment the statistics flag; claiming any other
  is rejected as a false discovery, and a qualifying segment cannot be hidden (`refuted`,
  `inconclusive` or omitted);
- pipeline, data-quality and novelty claims must match their tool's result, and a hypothesis
  whose tool never ran must be `inconclusive`;
- every trigger gets a hypothesis; citations are re-executed read-only; every number is
  grounded (segment names such as `8.12.0` are allowed literals).

<p align="center">
  <img src="docs/assets/dashboard_reliability.png" width="49%" alt="Reliability tab: naive vs always-valid intervals by day, peeking false-positive rates">
  <img src="docs/assets/dashboard_guardrails.png" width="49%" alt="Guardrails tab: delta-method intervals against pre-registered tolerances">
</p>

## AI decision agent

```mermaid
flowchart LR
    W[(warehouse)] --> E["evidence pack<br/>155-166 facts, each = value + display + SQL"]
    S[stats_results.json] --> P["policy verdict<br/>allowed decisions"]
    E --> L["LLM structured output<br/>Anthropic · OpenAI · Ollama · offline"]
    P --> L
    L --> V{"5 validators"}
    V -- pass --> M["decision_memo.json / .md<br/>analysis.decision_readout"]
    V -- "fail (≤2 attempts)" --> R["repair round with the violations"] --> L
    V -- still failing --> O["deterministic offline memo<br/>fallback recorded"] --> M
```

The memo is a strict Pydantic schema: `decision` (ship | iterate | rollback), `headline`,
`executive_summary`, `reliability_notes`, `investigation_summary`, `guardrail_risks`,
`next_steps`, SQL-backed `citations` and `confidence`. The reliability notes say whether the
result can be trusted, from SQL-backed facts on the sequential tests, peeking, the bootstrap, the
placebo and power. The investigation summary must name every root cause the investigation found
and cite at least one `investigation.*` fact (a coverage check).
Providers use native structured output: Anthropic `messages.parse(output_format=...)`, OpenAI
`responses.parse(text_format=...)`, Ollama `format=<JSON schema>`. Whatever the model returns
then goes through five checks:

1. **Schema**: lengths and counts within limits.
2. **Policy**: the decision is in the allowed set, so the model cannot ship a broken experiment.
3. **Citations**: each cited SQL must match the evidence pack exactly. It is then re-executed on
   a read-only DuckDB connection with external file access disabled, and must reproduce the
   cited value.
4. **Grounding**: every number in the prose must equal a fact at the precision written.
   Invented integers, rounded-away values and unknown dates are rejected.
5. **Coverage**: every non-passing guardrail and a failed SRM check must be reported, with the
   status the statistics engine computed, and every investigated root cause must be named.

### AI eval summary

`tests/test_ai_evals.py` (21 memo evals), `tests/test_investigation_evals.py` (27 investigation
evals) and `tests/test_llm_providers.py` (10 contract tests).
Last run: **all passed** (see `reports/ai_eval_summary.md` after `make test`).

| Attack or check | Expected behaviour | Result |
|---|---|---|
| Pipeline memo in all 4 scenarios | correct call (ship / iterate / rollback / iterate), independently re-validated | ✅ 4/4 |
| Scripted LLM says "ship" with a failed SRM check | policy violation, repair, then fallback; never ships | ✅ |
| Scripted LLM says "ship" through a cancellation spike | final decision rollback | ✅ |
| Scripted LLM says "ship" on a win that fails a robustness check | policy violation; final decision iterate | ✅ |
| Invented number in the reliability notes | grounding violation | ✅ |
| Breach reported as "pass", or omitted; SRM risk omitted | coverage violation | ✅ |
| Invented number ("Conversion jumped 73.4%") | grounding violation naming the number | ✅ |
| Invented integer ("3x"), unknown date | rejected; the experiment start date is allowed | ✅ |
| Forged SQL: other estimator, a constant, `COPY ... TO`, `read_text('/etc/passwd')` | rejected before execution | ✅ |
| Misquoted citation value | rejected | ✅ |
| File access from the citation connection | blocked by DuckDB configuration | ✅ |
| Oversized headline, no next steps, too few citations | schema violation | ✅ |
| Bad first answer, good second | repaired in round two, the violations were fed back | ✅ |
| Provider timeouts or invalid JSON | fallback to offline, errors logged per attempt | ✅ |
| Offline writer determinism; schema strict enough for OpenAI | byte-identical output; `additionalProperties: false` and all fields required | ✅ |
| Anthropic / OpenAI / Ollama wire format (mocked HTTP) | correct structured-output request, response parsed back | ✅ |
| **Investigation:** injected root cause, SRM and cancellation scenarios | app version 8.12.0; food orders at dinner peak | ✅ 2/2 |
| **Investigation:** healthy and flat scenarios (guardrail warnings, nothing injected) | no root cause, no flagged segment | ✅ 2/2 |
| Stored reports re-validated from scratch; facts rebuilt from SQL | identical facts, zero issues | ✅ 4/4 |
| Memo that omits the root cause | coverage violation | ✅ |
| Planner calls an unknown tool, or puts `; drop table` in a dimension | schema rejects it before anything runs; fallback; tables intact | ✅ |
| Planner blows the budget, skips a trigger, splits a per-user metric by an order dimension | plan violations fed back, then fallback | ✅ |
| SQL in a free-text rationale | inert: rationales are never executed | ✅ |
| Report cherry-picks a non-qualifying segment / blames an untested one | rejected as a false discovery | ✅ |
| Report hides the root cause; claims the pipeline caused an SRM that predates it | causal + coverage violations | ✅ |
| Invented number, forged citation SQL, unknown evidence fact, skipped trigger | grounding / citation / evidence / coverage violations | ✅ |
| Bad report, then good; provider timeouts | repaired in round two; offline fallback still finds the cause | ✅ |
| Offline investigation determinism; plan and report schemas strict | byte-identical; strict JSON schema | ✅ |

Live-model evals (`make eval LIVE=1`) run the same scenarios against your configured provider.
They need an API key or a running Ollama, so they are not part of CI and have not been run for
this README.

## Quality gates

Counts are not written here because they go stale: `dbt build` and `pytest` print them.

- **dbt data tests.** Keys (single and compound), not-null, accepted values and relationships
  on every layer, expression tests, a schema check on every Parquet source, enforced
  contracts on every mart, and thirteen singular tests. Two of those check the hand-off from
  the generator (the keys in the courier JSON files, and landed row counts against the
  manifest), two check that orders and users add up across layers without the generator's
  ground truth, and the rest cover the attribution window, CUPED covariate leakage,
  summary ↔ fact and daily ↔ summary reconciliation, the daily mart's coverage of the
  experiment window, the delivery timeline, allocation sums, variant data quality ↔ audit,
  and a sample ratio check that warns instead of failing so a broken experiment can still be
  investigated.
- **pytest.** Generator determinism and scenario isolation, exact edge-case accounting,
  statistical reference checks, A/A calibration, sequential-testing guarantees, bootstrap and
  power calibration, investigation statistics (delta method, interaction vs cluster-robust OLS,
  one BH family, false-culprit calibration), end-to-end scenario outcomes, memo and
  investigation evals, provider contracts, dashboard smoke tests, run identity across the
  warehouse and the reports, independence from physical row order, engine ↔ summary-mart
  metric agreement, and repo hygiene (no secrets, data or unpinned dependencies tracked).
- **CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)): lint, seed, `dbt build`,
  analyze and test on every push, with the readout uploaded as an artifact.
- **Reproducibility.** The same seed gives byte-identical raw files (SHA-256 in
  `data/raw/_manifest.json`), every dependency is pinned in a universal lock, and the marts
  and statistics are reproducible to within 1e-9 (see Design decisions).

## Project structure

```
├── pipelines/generate_events.py   # deterministic raw event generator + ground-truth manifest
├── dbt/
│   ├── models/staging/            # one model per source: dedupe, cast, normalise; _sources.yml is the file contract
│   ├── models/intermediate/       # assignment, attribution, delivery outcomes, CUPED features
│   ├── models/marts/              # star schema, summary and daily marts, data-quality audit, run id; contracts in _marts.yml
│   ├── tests/                     # singular data tests
│   ├── macros/                    # schema naming, variant_key, in-repo generic tests (no dbt packages)
│   └── seeds/                     # experiment registry: window, variants, expected allocation
├── src/
│   ├── estimators.py              # z-test, Welch, delta method, CUPED, SRM, MDE
│   ├── stats_engine.py            # orchestration -> reports/ + analysis.*
│   ├── sequential.py              # mSPRT always-valid p-values, confidence sequences, peeking sim
│   ├── reliability.py             # Holm/BH, bootstrap, placebo, winsorising, power, robustness
│   ├── investigation_schema.py    # tool / plan / report schemas (enums: the model cannot write SQL)
│   ├── investigation_tools.py     # whitelisted tools, segment statistics, one BH family
│   ├── investigator.py            # triggers, plan -> execute -> report loop, validators, playbook
│   ├── grounding.py               # number grounding + read-only citation re-execution (shared)
│   ├── decision_policy.py         # thresholds, guardrail classification, hard rules
│   ├── memo_schema.py             # Pydantic schemas for facts, citations, the memo
│   ├── llm_providers.py           # Anthropic, OpenAI, Ollama, deterministic offline writer
│   ├── ai_readout.py              # evidence pack, validators, repair/fallback loop
│   └── formatting.py              # one number format everywhere (grounding depends on it)
├── app/dashboard.py               # Streamlit executive dashboard
├── config/decision_policy.yml     # alpha, SRM threshold, tolerances, sequential, robustness, investigation
├── tests/                         # pytest suite (see Quality gates)
├── docs/assets/                   # screenshots
├── Makefile · requirements.in/.txt · pyproject.toml · .env.example
├── CONTRIBUTING.md · LICENSE
└── .github/workflows/ci.yml
```

## Known limits

Data and modelling:

- **One clock.** Every timestamp is UTC with no zone, for six cities in three time zones.
  `daypart` is a band of hours on that clock, not local time. Order times are also spread
  evenly over the day, so `dinner_peak` marks four of twenty-four equally busy hours: it is
  where the cancellation scenario injects its effect, not a demand peak.
- **Couriers are a column.** One courier per order, never missing, never reassigned, with
  consistent clocks. `courier_id` reaches `fct_orders` and nothing aggregates it: there is no
  courier dimension and no courier-load metric.
- **No order is in flight.** Every order that is not canceled ends delivered or failed, so
  the `in_transit`, `assigned` and `unassigned` statuses never occur and the
  `orders_without_delivery_outcome` check is always zero.
- **Parcel is an attribute.** `order_type` is the only thing that tells food and parcel apart.
  They share a lifecycle and differ in order value, prep time, fee and promised ETA.
- **One experiment, two arms.** The dbt models are keyed by `experiment_id`, but the generator
  reads the first row of the registry and the engine raises on a second experiment or a third
  variant. More arms would also need multiple-comparison control.
- **The CDC feed has no sequence number.** An order's latest state is chosen by `updated_at`,
  with the event id as the tie-break.
- **The data is synthetic.** Effects are injected, which is what makes the evals checkable.

Pipeline:

- **`analysis.*` and `investigation.*` are outside dbt.** Those 23 tables are written by
  pandas: no contracts, no dbt tests, no lineage. The investigation's row tables are typed
  from their Pydantic models; the rest take whatever types pandas infers.
- **Staging and intermediate are views over `data/raw`.** The DuckDB file is not
  self-contained, and `make seed` changes those views underneath the marts until
  `make transform` runs. `run_id` exists because of this.
- **Bad rows stop the build.** One courier timestamp that does not parse fails staging and
  everything downstream. There is no quarantine table.
- **Full refresh only.** Every run rebuilds everything from the files.
- **One writer at a time.** See Design decisions.

Statistics and LLM:

- The mSPRT is conservative with only 14 looks (0.81% false positives against a 5% budget);
  a group-sequential design with an alpha-spending function would spend the budget more fully.
- All intervals except the bootstrap rest on normal approximations, which hold at 30,000 users
  per arm (bootstrap standard errors are within 4% of the analytic ones) but would need care
  in small tests.
- Live-LLM behaviour is covered by mocked contract tests and opt-in live evals, not by CI.
- The investigation localises a symptom to the segments its catalog can express (eight
  dimensions and their order-level cross). Order-level segments split orders, which the
  treatment could in principle change; they localise a metric's movement rather than estimate a
  causal effect in a sub-population (user-level segments do both).
- "Most specific qualifying segment" is a heuristic for naming the cause. The validator
  guarantees every claimed cause qualifies, not that the model picked the narrowest one.

## References

- Deng, Xu, Kohavi, Walker (2013). *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data* (CUPED).
- Deng, Knoblich, Lu (2018). *Applying the Delta Method in Metric Analytics*.
- Fabijan et al. (2019). *Diagnosing Sample Ratio Mismatch in Online Controlled Experiments*.
- Johari, Koomen, Pekelis, Walsh (2017). *Peeking at A/B Tests: Why It Matters, and What to Do About It* (mSPRT).
- Howard, Ramdas, McAuliffe, Sekhon (2021). *Time-uniform, nonparametric, nonasymptotic confidence sequences*.
- Holm (1979). *A Simple Sequentially Rejective Multiple Test Procedure*.
- Benjamini, Hochberg (1995). *Controlling the False Discovery Rate*.
- Kohavi, Tang, Xu (2020). *Trustworthy Online Controlled Experiments* (ch. 3 on Twyman's law: "any figure that looks interesting or different is usually wrong").

## Author

**Mallikarjun Reddy Banelli** · [github.com/MallikarjunReddyBanelli](https://github.com/MallikarjunReddyBanelli)

Questions and suggestions are welcome: open an issue.

## License

[MIT](LICENSE)
