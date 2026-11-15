.PHONY: all figures regenerate package clean

PYTHON ?= python
LATEXMK ?= latexmk
LATEXMK_FLAGS ?= -pdf -interaction=nonstopmode -halt-on-error

COMMON_INPUTS = authors.tex references.bib IEEEtran.cls \
	generated/numbers.tex generated/revision_numbers.tex generated/extension_numbers.tex
MAIN_INPUTS = tables/benchmark_summary.tex tables/coverage_ablation.tex \
	tables/adaptive_summary.tex figures/memory_comparison.pdf \
	figures/crowded_navigation.pdf figures/coverage_sensitivity.pdf
SUPPLEMENT_INPUTS = tables/main_table.tex tables/aggregate_table.tex \
	tables/scaled_table.tex tables/evaluator_audit_table.tex \
	tables/repair_audit_table.tex \
	tables/revision_outcomes_table.tex tables/revision_sweep_table.tex \
	generated/revision_exact_table.tex \
	generated/revision_scaling_table.tex generated/extension_memory_table.tex \
	figures/density_results_mprl.pdf figures/revision_maps_mprl.pdf
SETSM_INPUTS = authors.tex paper_setsm27_references.bib svproc.cls \
	aliascnt.sty remreset.sty spmpsci.bst \
	generated/numbers.tex generated/revision_numbers.tex generated/extension_numbers.tex \
	tables/setsm27_benchmark_summary.tex tables/setsm27_coverage_ablation.tex \
	tables/setsm27_adaptive_summary.tex figures/memory_comparison.pdf \
	figures/setsm27_crowded_navigation.pdf

all: main.pdf

main.pdf: main.tex $(COMMON_INPUTS) $(MAIN_INPUTS)
	$(LATEXMK) $(LATEXMK_FLAGS) main.tex

supplement.pdf: supplement.tex $(COMMON_INPUTS) $(SUPPLEMENT_INPUTS)
	$(LATEXMK) $(LATEXMK_FLAGS) supplement.tex

paper_setsm27_submission.pdf: paper_setsm27_submission.tex $(SETSM_INPUTS)
	$(LATEXMK) $(LATEXMK_FLAGS) paper_setsm27_submission.tex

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
