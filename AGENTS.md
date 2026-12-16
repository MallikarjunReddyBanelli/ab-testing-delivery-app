# AGENTS.md

Instructions for AI coding agents (and humans) working in this repository.

## Commands

| Task | Command |
|---|---|
| Install (Python 3.12, pinned lock) | `make setup` |
| Generate raw data + load seeds | `make seed` (knobs: `SRM=1`, `CANCEL_SPIKE=1`, `CONVERSION_LIFT_PP=0`, `SEED`, `USERS`) |
| Build the warehouse + data tests | `make transform` |
| Data tests + unit/integration tests | `make test` |
| Lint / format | `make lint` / `make format` |
| Re-pin dependencies | edit `requirements.in`, then `make lock` |

Run dbt through `make`, or export `DUCKDB_PATH` and `RAW_DATA_DIR` and pass
`--project-dir dbt --profiles-dir dbt`.

## Layout

- `pipelines/generate_events.py`: deterministic raw event generator. It also writes
  `_manifest.json`, the ground-truth count of every injected edge case.
- `dbt/`: `staging` (dedupe, cast, normalise) feeds the rest of the warehouse. Seeds in
  `dbt/seeds/` are the single source of truth for the experiment window and allocation.
- `tests/`: pytest. `conftest.py` builds each scenario warehouse from scratch in a temp dir.

## Rules

1. **Never commit generated artifacts or secrets.** `data/`, `reports/`, `*.duckdb`,
   `*.parquet`, `*.jsonl`, `.env` and `dbt/target/` are gitignored, and
   `tests/test_repo_hygiene.py` fails if any of them become tracked.
2. **Determinism is a feature.** The generator must stay byte-identical for a given seed. Draw
   randomness from the component's own stream and draw it unconditionally, so a scenario toggle
   changes only the component it targets (tests enforce this).
3. **Every injected edge case needs a ground-truth counter** in the manifest and a test that the
   warehouse removes or flags exactly that many rows.
4. **dbt naming:** `stg_` (one source, cleaned), `int_` (business logic), `dim_` / `fct_`
   (star schema), `mart_` (reporting rollups). Every model gets a YAML entry with column tests.
   No dbt packages: generic tests live in `dbt/macros/`.
5. **Pin everything.** Add direct dependencies to `requirements.in` with `==`, then `make lock`.
6. **Verify before claiming.** A change is done when `make transform` and `make test` pass.
