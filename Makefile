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
