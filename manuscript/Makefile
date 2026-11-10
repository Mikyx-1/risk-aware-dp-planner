.PHONY: all figures regenerate package clean

PYTHON ?= python
LATEXMK ?= latexmk
LATEXMK_FLAGS ?= -pdf -interaction=nonstopmode -halt-on-error

COMMON_INPUTS = authors.tex references.bib IEEEtran.cls \
	generated/numbers.tex generated/revision_numbers.tex generated/extension_numbers.tex
MAIN_INPUTS = generated/released_numbers.tex \
	generated/released_main_table.tex generated/released_aggregate_table.tex \
	generated/revision_outcomes_table.tex generated/extension_summary_table.tex \
	figures/revision_maps.pdf
SUPPLEMENT_INPUTS = generated/main_table.tex generated/aggregate_table.tex \
	generated/scaled_table.tex generated/evaluator_audit_table.tex \
	generated/repair_audit_table.tex generated/revision_outcomes_table.tex \
	generated/revision_sweep_table.tex generated/revision_exact_table.tex \
	generated/revision_scaling_table.tex generated/extension_memory_table.tex \
	figures/density_results.pdf figures/revision_maps.pdf

all: main.pdf

main.pdf: main.tex $(COMMON_INPUTS) $(MAIN_INPUTS)
	$(LATEXMK) $(LATEXMK_FLAGS) main.tex

supplement.pdf: supplement.tex $(COMMON_INPUTS) $(SUPPLEMENT_INPUTS)
	$(LATEXMK) $(LATEXMK_FLAGS) supplement.tex

# Optional: requires the locally retained experiment data and pinned sources.
figures: regenerate

regenerate:
	$(PYTHON) generate_artifacts.py
	$(PYTHON) generate_revision_artifacts.py
	$(PYTHON) verify_released_comparison.py
	$(PYTHON) generate_extension_artifacts.py

package: main.pdf supplement.pdf
	$(PYTHON) package_artifacts.py

clean:
	$(LATEXMK) -c main.tex
	$(LATEXMK) -c supplement.tex
