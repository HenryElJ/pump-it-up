PYTHON ?= python3.13

.PHONY: test ingest
test:
	$(PYTHON) -m unittest discover -s tests

ingest:
	$(PYTHON) -m src.pump_it_up.ingest

# Use the selected Python's dbt Core executable even if Fusion is on PATH.
DBT ?= $(shell $(PYTHON) -c 'import sysconfig; print(sysconfig.get_path("scripts"))')/dbt
export PUMPS_DB ?= $(CURDIR)/data/derived/pumps.duckdb
export DBT_SEND_ANONYMOUS_USAGE_STATS = false

.PHONY: transform test-dbt
transform:
	cd dbt && "$(DBT)" build --profiles-dir .

test-dbt:
	cd dbt && "$(DBT)" test --profiles-dir .

.PHONY: train mlflow-ui
MLFLOW_PORT ?= 5050
MODELS ?=
export MLFLOW_ENABLE_TELEMETRY = false
train:
	$(PYTHON) -m src.pump_it_up.train $(if $(strip $(MODELS)),--models $(MODELS))

mlflow-ui:
	$(PYTHON) -m mlflow ui --host 127.0.0.1 --port $(MLFLOW_PORT) \
		--backend-store-uri "sqlite:///$(CURDIR)/data/derived/mlflow/tracking.db" \
		--no-serve-artifacts --default-artifact-root "file://$(CURDIR)/data/derived/mlflow/artifacts"

.PHONY: features
GROUPS ?=
COMBINE ?= 0
features:
	$(PYTHON) -m src.pump_it_up.train --features $(GROUPS) $(if $(filter 1,$(COMBINE)),--combine)

.PHONY: paired-features
paired-features:
	$(PYTHON) -m src.pump_it_up.train --comparison "$(TRIAL)" --reference-run "$(REFERENCE)"

.PHONY: geographic
geographic:
	$(PYTHON) -m src.pump_it_up.train --geographic --reference-run "$(REFERENCE)"

.PHONY: repair-check
repair-check:
	$(PYTHON) -m src.pump_it_up.train --repair-check --reference-run "$(GEOGRAPHIC)"
