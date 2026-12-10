.PHONY: install analysis report test lint all clean
install:
	pip install -r requirements-dev.txt && pip install -e .
analysis:
	python -m ethml.run_all
report: analysis
	cd report && latexmk -pdf -interaction=nonstopmode main.tex
test:
	pytest
lint:
	ruff check .
all: lint test report
clean:
	cd report && latexmk -C
