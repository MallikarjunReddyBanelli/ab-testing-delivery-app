# ab-testing-delivery-app

End-to-end experimentation platform for a food & parcel delivery app: deterministic raw event
logs, a dbt + DuckDB warehouse, a statistical engine and an AI decision memo.

> Status: milestone 1 of 3, the event generator and the dbt staging layer.

## Quickstart

```bash
make setup      # Python 3.12 venv + pinned dependencies
make seed       # deterministic raw events (Parquet + JSONL) + dbt seed tables
make transform  # dbt build: staging models + data tests
make test       # dbt test + pytest
```

Scenario knobs: `make seed SRM=1`, `make seed CANCEL_SPIKE=1`, `make seed CONVERSION_LIFT_PP=0`.
