# ab-testing-delivery-app

**An end-to-end experimentation platform for a food & parcel delivery app.** Realistic,
messy event logs flow into a tested **dbt + DuckDB** warehouse, a **statistics engine**
(CUPED, SRM, delta method) evaluates the A/B test and then tries to break its own result
(always-valid sequential tests, bootstrap, placebo, multiple-testing control), an **AI decision
agent** writes a ship / iterate / rollback memo in which every number is re-verified against
SQL, and a **Streamlit** dashboard puts it in front of executives. Fully local, deterministic,
zero paid dependencies, one command.

[![ci](https://github.com/MallikarjunReddyBanelli/ab-testing-delivery-app/actions/workflows/ci.yml/badge.svg)](https://github.com/MallikarjunReddyBanelli/ab-testing-delivery-app/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12-3776AB)
![dbt](https://img.shields.io/badge/dbt--core-1.12-FF694B)
![duckdb](https://img.shields.io/badge/DuckDB-2.0-FFF000)
![tests](https://img.shields.io/badge/tests-121%20dbt%20%2B%20100%20pytest-0F766E)

![Executive dashboard: decision banner, KPIs and the validated AI decision memo](docs/assets/dashboard_overview.png)

## What makes it different

- **Trustworthy experimentation, not just a t-test.** Inference runs at the randomisation
  unit (the user). Order-level guardrails use the delta method so clustered orders don't fake
  significance. CUPED cuts variance by 20% on conversion and 37% on order value. A sample ratio
  mismatch check (overall and per platform) blocks any decision when assignment is broken.
  Every estimator is checked against statsmodels/SciPy and calibrated by A/A simulation.
- **Statistically reliable, not just significant.** The experiment can be checked every day:
  an always-valid sequential test (mSPRT) keeps the false-positive rate at 0.81% under daily
  peeking, where a naive daily z-test reaches 19.37% (10,000 A/A simulations on this test's own
  traffic). A win is only shippable if it survives a bootstrap, keeps its sign without CUPED and
  passes a pre-period placebo test; secondary claims are Holm-corrected; a power analysis shows
  the test had 80% power for the effect it was designed for.
- **Data engineering with ground truth.** The generator injects 14 kinds of real-world mess
  (replays, CDC updates, late-arriving events, epoch timestamps, covariate leakage, ...) and
  records exactly how many rows of each it injected. CI asserts the warehouse removes,
  excludes or repairs **exactly** that many: no more, no fewer.
- **An AI agent that cannot make things up.** Hard rules decide which decisions are allowed
  (never ship on a failed SRM check or a guardrail breach). Every number in the memo must match a
  SQL-backed fact, and every citation is re-executed against the warehouse. Adversarial evals
  try to make it lie and must be caught.

## Results at a glance

Default scenario (`make all`, seed 42, 60,000 users, 14 days). The injected true effect is
**+1.0 pp** on conversion; both confidence intervals contain it (a test enforces this).

| Metric | Control | Treatment | Δ treatment − control (95% CI) | p | Status |
|---|---|---|---|---|---|
| Checkout conversion, raw | 39.03% | 40.50% | +1.47 pp (+0.68, +2.25) | 0.0002 | |
| **Checkout conversion, CUPED** (decision estimate) | | | **+1.28 pp (+0.58, +1.98)** | 0.0003 | ✅ significant |
| Net order value per user, CUPED | $21.35 | $22.15 | +$0.61 (+$0.12, +$1.10) | 0.0140 | |
| Order cancellation rate | 3.46% | 3.26% | −0.20 pp (−0.52, +0.12) | 0.2175 | 🟢 pass |
| Average delivery time | 28.53 min | 29.14 min | +0.61 min (+0.47, +0.75) | <0.0001 | 🟠 warn |
| Late delivery rate | 11.25% | 12.53% | +1.27 pp (+0.69, +1.86) | <0.0001 | 🟠 warn |

SRM check passed (29,884 vs 29,925 users, p = 0.8669). CUPED made the conversion interval
10.7% narrower and the order-value interval 20.8% narrower. **Decision: SHIP**, and monitor
delivery time and late deliveries, which moved the wrong way but stayed within tolerance.

**Can the win be trusted?** The reliability checks re-derive it several ways:

| Check | Result | |
|---|---|---|
| Daily peeking, naive z-test (10,000 A/A sims, 14 looks) | 19.37% false positives | the problem |
| Daily peeking, always-valid mSPRT | 0.81% false positives | the fix |
| Always-valid interval at day 14 (CUPED) | +0.30 pp to +2.37 pp, p = 0.0054 | ✅ holds under daily checks |
| Earliest safe call | day 4 of 14 (a naive test "called" it on day 3) | |
| Bootstrap 95% CI, 2,000 user-level resamples (required) | +0.60 pp to +1.95 pp | ✅ |
| Raw estimate has the same sign (required) | +1.47 pp | ✅ |
| Placebo: conversion in the 30 days *before* launch (required) | +0.44 pp, Holm p = 0.5659 | ✅ no pre-existing difference |
| Net order value with outliers capped at p99 | +$0.57, p = 0.0159 | ✅ |
| Secondary metrics after Holm's correction | 3 of 4 significant (avg order value is not) | ✅ |
| Power for the planned +1.00 pp lift | 79.94% with CUPED, 70.50% raw (CUPED saves 3.6 days) | ✅ sized correctly |

| Scenario | Command | Injected | What the platform concludes |
|---|---|---|---|
| Healthy | `make seed` | +1.0 pp conversion, +0.6 min delivery | **ship** |
| Broken logging | `make seed SRM=1` | treatment exposures silently dropped on Android 8.12.0, mostly for low-intent users | SRM fails (p < 0.0001), localised to android; the inflated +2.55 pp "lift" is untrustworthy → **iterate** |
| Cancellation spike | `make seed CANCEL_SPIKE=1` | treatment adds +3.5 pp cancellations | guardrail **breach** (+3.56 pp vs +0.50 pp tolerance) despite the conversion win → **rollback** |
| No effect | `make seed CONVERSION_LIFT_PP=0` | nothing | +0.21 pp, p = 0.55; detectable effect ≈ 1.00 pp → **iterate** |

<p align="center">
  <img src="docs/assets/dashboard_srm_blocked.png" width="49%" alt="SRM scenario: decision blocked, imbalance localised to Android">
  <img src="docs/assets/dashboard_cuped.png" width="49%" alt="Raw vs CUPED confidence intervals">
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
| `make transform` | `dbt build`: 15 models + 121 data tests |
| `make analyze` | statistics + reliability engine, then the validated AI decision memo (`reports/`) |
| `make test` | `dbt test` + `pytest` (stats reference checks, AI evals, dashboard smoke tests) |
| `make eval` | AI evals only; `make eval LIVE=1` also runs them against your configured LLM |
| `make dashboard` | Streamlit app |
| `make lint` / `make format` | ruff |

To use a real LLM, `cp .env.example .env`, set `LLM_PROVIDER=anthropic` (or `openai` /
`ollama`) and the key, then run `make analyze`. The memo is still validated, and a model that
fails validation twice is replaced by the offline writer, with the fallback recorded.

## Architecture

```mermaid
flowchart LR
    GEN["pipelines/generate_events.py<br/>seeded · edge cases + ground truth"]
    subgraph RAW["raw · Parquet / JSONL"]
        R1[user_exposures]
        R2[checkout_orders CDC]
        R3["courier_deliveries/*.jsonl"]
        R4[user_pre_experiment_history]
    end
    subgraph DBT["dbt + DuckDB"]
        subgraph STG[staging]
            S1[stg_user_exposures]
            S2[stg_checkout_orders]
            S3[stg_courier_deliveries]
            S4[stg_user_pre_experiment_history]
        end
        subgraph INTER[intermediate]
            I1[int_experiment_assignments]
            I2[int_orders_attributed]
            I3[int_order_delivery_outcomes]
            I4[int_user_pre_experiment_features]
        end
        subgraph MARTS[marts]
            D1[dim_users]
            D2[dim_experiment_variants]
            F1[fct_orders]
            F2[fct_experiment_user_metrics]
            M1[mart_experiment_summary]
            M3[mart_experiment_daily]
            M2[mart_data_quality_audit]
        end
    end
    STATS["src/stats_engine.py<br/>z-test · Welch · delta method · CUPED · SRM<br/>+ reliability: mSPRT · bootstrap · placebo · Holm · power"]
    AI["src/ai_readout.py<br/>policy → LLM → 5 validators"]
    APP["app/dashboard.py<br/>Streamlit"]
    GEN --> RAW
    R1 --> S1 --> I1
    R2 --> S2 --> I2
    R3 --> S3 --> I3
    R4 --> S4 --> I4
    I1 --> I2 & D1 & F2
    I4 --> D1 & F2
    I2 & I3 --> F1 --> F2 --> M1
    F1 & F2 --> M3
    D2 --> M1
    RAW -. audited by .-> M2
    F2 & M3 --> STATS --> AI
    M1 --> AI
    M1 & M2 & STATS & AI --> APP
```

### Star schema

```mermaid
erDiagram
    dim_experiment_variants ||--o{ fct_experiment_user_metrics : variant_key
    dim_experiment_variants ||--o{ fct_orders : variant_key
    dim_users ||--o| fct_experiment_user_metrics : user_id
    dim_users ||--o{ fct_orders : user_id
    dim_experiment_variants {
        varchar variant_key PK
        varchar experiment_id
        varchar variant
        boolean is_control
        double expected_allocation
    }
    dim_users {
        varchar user_id PK
        varchar platform
        varchar city
        bigint pre_experiment_orders_30d
        varchar user_segment
        boolean is_crossover
    }
    fct_orders {
        varchar order_id PK
        varchar user_id FK
        varchar variant_key FK
        double net_order_value
        boolean is_canceled
        double delivery_duration_mins
        boolean is_late_delivery
    }
    fct_experiment_user_metrics {
        varchar user_id PK
        varchar variant_key FK
        integer conversion_flag
        double net_order_value
        double delivery_duration_mins
        boolean is_canceled
        bigint pre_experiment_orders_30d
    }
```

`mart_experiment_summary` rolls `fct_experiment_user_metrics` up to one row per variant for BI
and the memo. `mart_experiment_daily` is the monitoring view: one row per variant per day,
cumulative as of that day's end, with the user-level sums of squares and cross-products the
sequential tests need; its last day reconciles exactly with the summary (a singular test). `mart_data_quality_audit` reads the raw sources next to the cleaned models, so
every exclusion is traceable. Two dbt **exposures** declare the dashboard and the AI memo as
downstream consumers.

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
| `SRM=1`: treatment exposures dropped on one Android build, skewed to low-intent users | user_exposures | SRM fails and is localised to android, so the decision is blocked | ≈1.6k users |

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
    count(*) filter (where orders_completed > 0) / count(*) as completed_conversion_rate, -- secondary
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

## AI decision agent

```mermaid
flowchart LR
    W[(warehouse)] --> E["evidence pack<br/>157 facts, each = value + display + SQL"]
    S[stats_results.json] --> P["policy verdict<br/>allowed decisions"]
    E --> L["LLM structured output<br/>Anthropic · OpenAI · Ollama · offline"]
    P --> L
    L --> V{"5 validators"}
    V -- pass --> M["decision_memo.json / .md<br/>analysis.decision_readout"]
    V -- "fail (≤2 attempts)" --> R["repair round with the violations"] --> L
    V -- still failing --> O["deterministic offline memo<br/>fallback recorded"] --> M
```

The memo is a strict Pydantic schema: `decision` (ship | iterate | rollback), `headline`,
`executive_summary`, `reliability_notes`, `guardrail_risks`, `next_steps`, SQL-backed
`citations` and `confidence`. The reliability notes say whether the result can be trusted, from
SQL-backed facts on the sequential tests, peeking, the bootstrap, the placebo and power.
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
   status the statistics engine computed.

### AI eval summary

`tests/test_ai_evals.py` (21 evals) and `tests/test_llm_providers.py` (7 contract tests).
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

Live-model evals (`make eval LIVE=1`) run the same scenarios against your configured provider.
They need an API key or a running Ollama, so they are not part of CI and have not been run for
this README.

## Quality gates

- **121 dbt data tests**: uniqueness, not-null, accepted values and relationships on every
  layer, expression tests, and six singular tests (attribution window, CUPED covariate
  leakage, summary ↔ fact reconciliation, delivery timeline order, allocation sums, daily mart
  cumulative and reconciled).
- **100 pytest tests**: generator determinism and scenario isolation, exact edge-case accounting,
  statistical reference checks, A/A calibration, sequential-testing guarantees, bootstrap and
  power calibration, end-to-end scenario outcomes, AI evals, provider contracts, dashboard smoke
  tests and repo hygiene (no secrets, data or unpinned dependencies tracked).
- **CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)): lint, seed, `dbt build`,
  analyze and test on every push, with the readout uploaded as an artifact.
- **Determinism**: the same seed gives byte-identical raw files (SHA-256 in
  `data/raw/_manifest.json`), and every dependency is pinned in a universal lock.

## Project structure

```
├── pipelines/generate_events.py   # deterministic raw event generator + ground-truth manifest
├── dbt/
│   ├── models/staging/            # dedupe, cast, normalise (4 models)
│   ├── models/intermediate/       # assignment, attribution, delivery outcomes, CUPED features
│   ├── models/marts/              # star schema, summary mart, data-quality audit
│   ├── tests/                     # singular data tests
│   ├── macros/                    # schema naming + in-repo generic test (no dbt packages)
│   └── seeds/                     # experiment registry: the single source of truth
├── src/
│   ├── estimators.py              # z-test, Welch, delta method, CUPED, SRM, MDE
│   ├── stats_engine.py            # orchestration -> reports/ + analysis.*
│   ├── sequential.py              # mSPRT always-valid p-values, confidence sequences, peeking sim
│   ├── reliability.py             # Holm/BH, bootstrap, placebo, winsorising, power, robustness
│   ├── decision_policy.py         # thresholds, guardrail classification, hard rules
│   ├── memo_schema.py             # Pydantic schemas for facts, citations, the memo
│   ├── llm_providers.py           # Anthropic, OpenAI, Ollama, deterministic offline writer
│   ├── ai_readout.py              # evidence pack, validators, repair/fallback loop
│   └── formatting.py              # one number format everywhere (grounding depends on it)
├── app/dashboard.py               # Streamlit executive dashboard
├── config/decision_policy.yml     # alpha, SRM threshold, tolerances, sequential + robustness rules
├── tests/                         # pytest suite (see Quality gates)
├── docs/assets/                   # screenshots
├── Makefile · requirements.in/.txt · pyproject.toml · .env.example · AGENTS.md
└── .github/workflows/ci.yml
```

## Limitations and next steps

- One experiment with two arms (the engine asserts it). More arms need multiple-comparison
  control.
- The mSPRT is conservative with only 14 looks (0.81% false positives against a 5% budget);
  a group-sequential design with an alpha-spending function would spend the budget more fully.
- All intervals except the bootstrap rest on normal approximations, which hold comfortably at
  30,000 users per arm (the bootstrap agrees within 2%) but would need care in small tests.
- The data is synthetic. Effects are injected, which is what makes the evals checkable.
- dbt runs as full refreshes. Incremental models with a reprocessing window for late-arriving
  courier events would be the production step.
- Live-LLM behaviour is covered by mocked contract tests and opt-in live evals, not by CI.

## References

- Deng, Xu, Kohavi, Walker (2013). *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data* (CUPED).
- Deng, Knoblich, Lu (2018). *Applying the Delta Method in Metric Analytics*.
- Fabijan et al. (2019). *Diagnosing Sample Ratio Mismatch in Online Controlled Experiments*.
- Johari, Koomen, Pekelis, Walsh (2017). *Peeking at A/B Tests: Why It Matters, and What to Do About It* (mSPRT).
- Howard, Ramdas, McAuliffe, Sekhon (2021). *Time-uniform, nonparametric, nonasymptotic confidence sequences*.
- Holm (1979). *A Simple Sequentially Rejective Multiple Test Procedure*.
- Benjamini, Hochberg (1995). *Controlling the False Discovery Rate*.
- Kohavi, Tang, Xu (2020). *Trustworthy Online Controlled Experiments*.
