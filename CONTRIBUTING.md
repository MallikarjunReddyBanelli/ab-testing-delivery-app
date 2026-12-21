# Contributing

How to set up, run and change this project, and the conventions that keep it reproducible.

## Commands

| Task | Command |
|---|---|
| Install (Python 3.12, pinned lock) | `make setup` |
| Generate raw data + load seeds | `make seed` (knobs: `SRM=1`, `CANCEL_SPIKE=1`, `CONVERSION_LIFT_PP=0`, `SEED`, `USERS`) |
| Build the warehouse + data tests | `make transform` |
| Statistics, AI investigation, AI memo (writes `reports/`, `analysis.*`, `investigation.*`) | `make analyze` |
| Re-run only the investigation | `make investigate` |
| Data tests + full pytest suite | `make test` |
| AI evals (memo + investigation) / against a live LLM | `make eval` / `make eval LIVE=1` |
| Dashboard | `make dashboard` |
| Everything | `make all` |
| Lint / format | `make lint` / `make format` |
| Re-pin dependencies | edit `requirements.in`, then `make lock` |

Run dbt through `make`, or export `DUCKDB_PATH` and `RAW_DATA_DIR` and pass
`--project-dir dbt --profiles-dir dbt`.

## Project layout

- `pipelines/generate_events.py`: deterministic raw event generator. It also writes
  `_manifest.json`, the ground-truth count of every injected edge case.
- `dbt/`: `staging` (dedupe, cast, normalise) -> `intermediate` (assignment, attribution,
  delivery outcomes, CUPED covariates) -> `marts` (star schema, `mart_experiment_summary`,
  `mart_experiment_daily` for sequential monitoring, `mart_data_quality_audit`). Seeds in `dbt/seeds/` are the single source of truth for the
  experiment window and allocation.
- `src/estimators.py`: pure two-sample estimators (z-test, Welch, delta method, CUPED, SRM).
- `src/stats_engine.py`: the orchestrator. Reads `marts.fct_experiment_user_metrics` and
  `marts.mart_experiment_daily`, writes `reports/stats_results.json` and the `analysis` schema.
- `src/sequential.py` (mSPRT, confidence sequences, peeking simulation) and
  `src/reliability.py` (Holm/BH, bootstrap, placebo, winsorising, power, robustness table).
  `config/decision_policy.yml` holds alpha, the SRM threshold, the guardrail tolerances, the
  sequential mixing scales and the robustness checks a win must pass to ship.
- `src/decision_policy.py`: guardrail classification and the hard decision rules.
- `src/investigator.py`, `src/investigation_tools.py`, `src/investigation_schema.py`: the AI
  investigation (triggers, plan -> whitelisted tools -> report, validators, offline playbook).
  `src/grounding.py` holds the number-grounding and citation checks shared with the memo.
- `src/ai_readout.py`, `src/llm_providers.py` and `src/memo_schema.py`: the evidence pack,
  providers, validators and the repair/fallback loop.
- `app/dashboard.py`: Streamlit app. Read-only. Uses short-lived connections.
- `tests/`: `conftest.py` builds each scenario warehouse (healthy, srm, cancel_spike, flat)
  from scratch in a temp dir, so tests never depend on `data/`. Agent evals that run the
  investigation write `investigation.*`, so they work on a private copy of the warehouse.

## Conventions

1. **Never commit generated artifacts or secrets.** `data/`, `reports/`, `*.duckdb`,
   `*.parquet`, `*.jsonl`, `.env` and `dbt/target/` are gitignored, and
   `tests/test_repo_hygiene.py` fails if any of them become tracked.
2. **Keep the generator byte-identical for a given seed.** Draw randomness from the component's
   own stream and draw it unconditionally, so a scenario toggle changes only the component it
   targets (tests enforce this). Anything in Python that depends on row position must sort
   what it reads from DuckDB: a table has no order, and it changes between builds.
3. **Every injected edge case needs a ground-truth counter** in the manifest, a row in
   `mart_data_quality_audit`, and an equality test in `tests/test_pipeline_integrity.py`.
4. **dbt naming and contracts:** `stg_` (one source, cleaned), `int_` (business logic), `dim_` /
   `fct_` (star schema), `mart_` (reporting rollups). A model's first line states its grain and
   a test asserts it as a key (`unique`, or `unique_combination` for a compound one). A new
   source column is declared in `_sources.yml` first; a new mart column is declared with its
   type in `_marts.yml`, where contracts are enforced. Python reads `marts.*` only, never
   staging or intermediate. No dbt packages: generic tests live in `dbt/macros/`.
5. **Statistics:** every estimator needs a test against an independent reference
   (statsmodels / SciPy / cluster-robust OLS) and must stay calibrated in the A/A simulation
   tests. Inference happens at the randomisation unit (user); order-level ratios use the delta
   method. Confirmatory secondary claims are Holm-corrected, exploratory segment searches are
   BH-corrected, and guardrails are never corrected (that would hide harm). Anything checked
   repeatedly over time must use always-valid inference (`src/sequential.py`), never a naive
   p-value.
6. **LLM features:** never weaken a validator or a hard rule to make a model's output pass. Every number
   in a memo must come from `src/formatting.py` via a fact in the evidence pack. A new fact
   needs SQL that returns exactly one value. A new failure mode gets an adversarial eval in
   `tests/test_ai_evals.py`.
7. **Pin everything.** Add direct dependencies to `requirements.in` with `==`, then `make lock`.
8. **Investigation:** the model chooses tools; it never writes SQL. A new tool takes enum
   arguments only, runs fixed queries, and its tests go into the run's single BH family. A segment
   is a root cause only if it meets the rule in `apply_fdr` (FDR-significant, different from the
   rest, and the symptom vanishes outside it). Never loosen that rule to make a scenario pass:
   each scenario's true cause is recorded in the generator manifest (`root_causes`) and the evals
   check the investigation against it, including blaming nothing where nothing was injected.
9. **Definition of done.** A change is done when `make transform`, `make analyze`,
   `make test` and `make lint` all pass.
