.PHONY: all build-engine test status models bench serve clean

PYTHON ?= python3

all: build-engine test

build-engine:
	@bash scripts/build_engine.sh

test:
	@PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

status:
	@./betterollama status

models:
	@./betterollama models

serve:
	@./betterollama serve

bench:
	@./betterollama bench

clean:
	rm -rf build dist src/*.egg-info
	find . -name "__pycache__" -type d -exec rm -rf {} +
