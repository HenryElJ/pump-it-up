PYTHON ?= python3.13

.PHONY: test ingest
test:
	$(PYTHON) -m unittest discover -s tests

ingest:
	$(PYTHON) -m src.pump_it_up.ingest
