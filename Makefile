# ab-testing-delivery-app: run `make help` for the list of targets.
SHELL := /bin/bash
.DEFAULT_GOAL := help

PYTHON ?= python3.12
VENV   ?= .venv
BIN    := $(VENV)/bin

# Scenario knobs:  make seed SRM=1 | CANCEL_SPIKE=1 | CONVERSION_LIFT_PP=0 | SEED=7 USERS=100000
SEED               ?= 42
USERS              ?= 60000
SRM                ?= 0
CANCEL_SPIKE       ?= 0
CONVERSION_LIFT_PP ?= 1.0

export RAW_DATA_DIR ?= $(CURDIR)/data/raw
export DUCKDB_PATH  ?= $(CURDIR)/data/warehouse/delivery.duckdb
export REPORTS_DIR  ?= $(CURDIR)/reports
export DO_NOT_TRACK := 1

DBT       := $(BIN)/dbt
DBT_FLAGS := --project-dir dbt --profiles-dir dbt
GEN_FLAGS := --seed $(SEED) --users $(USERS) --conversion-lift-pp $(CONVERSION_LIFT_PP) \
             $(if $(filter 1 true,$(SRM)),--srm) $(if $(filter 1 true,$(CANCEL_SPIKE)),--cancel-spike)

.PHONY: help setup lock seed transform analyze investigate test eval lint format dashboard all clean

help: ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

setup: $(VENV)/.installed ## create .venv (Python 3.12) and install the pinned lock

$(VENV)/.installed: requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --quiet --upgrade pip
	$(BIN)/python -m pip install --quiet -r requirements.txt
	@touch $@

lock: ## re-resolve requirements.in into the fully pinned requirements.txt (needs uv)
	uv pip compile requirements.in --universal --python-version 3.12 \
		--output-file requirements.txt --custom-compile-command "make lock"

seed: setup ## generate deterministic raw event logs and load the dbt seed tables
	@mkdir -p "$(dir $(DUCKDB_PATH))"
	$(BIN)/python -m pipelines.generate_events $(GEN_FLAGS)
	$(DBT) seed $(DBT_FLAGS)

transform: setup ## dbt build: staging -> intermediate -> marts, with every data test
	@mkdir -p "$(dir $(DUCKDB_PATH))"
	$(DBT) build $(DBT_FLAGS)

analyze: setup ## statistics + reliability, AI investigation, grounded AI memo -> reports/
	$(BIN)/python -m src.stats_engine
	$(BIN)/python -m src.investigator
	$(BIN)/python -m src.ai_readout

investigate: setup ## re-run only the AI investigation (after `make analyze`)
	$(BIN)/python -m src.investigator

test: setup ## dbt data tests on the warehouse, then the pytest suite
	$(DBT) test $(DBT_FLAGS)
	$(BIN)/pytest

eval: setup ## AI agent evals (memo + investigation); LIVE=1 also runs them against $$LLM_PROVIDER
	$(BIN)/pytest tests/test_ai_evals.py tests/test_investigation_evals.py \
		$(if $(filter 1 true,$(LIVE)),-m "live or not live")

lint: setup ## ruff lint and format check
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format: setup ## auto-fix lint and formatting
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

dashboard: setup ## launch the Streamlit dashboard on http://localhost:8501
	$(BIN)/streamlit run app/dashboard.py

all: seed transform analyze test dashboard ## generate -> dbt build -> stats -> AI investigation + memo -> tests -> dashboard

clean: ## delete generated data, the warehouse, reports and dbt artifacts
	rm -rf data reports dbt/target dbt/logs
