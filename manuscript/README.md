# IEEE manuscript

## Separate SETSM 2027 edition

`paper_setsm27_submission.tex` builds the separate
`paper_setsm27_submission.pdf` in the supplied Springer SVProc format. It keeps
the template's single column, 122 × 193 mm text area, and default font sizes on
an A4 carrier page. The condensed edition is limited to eight pages including
references and keeps the abstract within 150 words. The IEEE sources and
`main.pdf` are preserved.

Build this edition alone from `manuscript/`:

```sh
make paper_setsm27_submission.pdf
```

Alternatively, use `tectonic paper_setsm27_submission.tex`. The class,
`aliascnt.sty`, `remreset.sty`, and `spmpsci.bst` are unmodified copies from the
provided `LaTex+Package.zip`. The separate bibliography copy omits redundant
URLs where a DOI is retained and uses an article-identifier field for the PLOS
ONE article. The three `tables/setsm27_*.tex` files present retained values more
compactly. Figure 1 retains the existing memory figure; Figure 2 uses the same
frozen navigation series with labels sized for the Springer text width.
`tables/prepare_setsm27_navigation.py` reproduces only this new presentation
figure and runs no evaluations. Routine LaTeX builds use its retained PDF.

The edition follows the main paper's prose, with separate Discussion and
Conclusion sections. It consolidates background, proofs, and repeated result
descriptions; the existing supplement retains expanded confidence-band formulas, protocols,
secondary comparators, and additional studies. The shared `authors.tex` supplies
Lê Hoàng Việt's name, independent researcher affiliation, and contact email in
the appropriate Springer or IEEE format.

## Current work: paper refinement only

As of 10 November 2026, experimentation is closed at the user's request. Refine
the writing, structure, proofs, citations, and presentation using the retained
evidence. Keep empirical values and protocol distinctions intact. A plain
`make` compiles the frozen inputs; experiment reruns and result regeneration are
outside the current scope. Reproduction recipes below are historical reference.

`main.pdf` is the standalone, two-column IEEE submission; `main.tex` is the
editable source. The title is **Cutting the Grid Some Slack: Memory-Efficient
Exact Planning for Human-Aware Navigation**. The submission is
limited to **eight pages including references**, enforced during compilation.
Only `main.pdf` is needed for submission. `supplement.tex` provides expanded
proofs, protocols, and evidence. The contribution framing combines exact streamed
statistics and slack indexing, finite-check model-expected-cost certification,
and a slack-exact no-revisit comparator. Existing benchmark comparisons validate
the planning objective and route coverage.

The Results section presents the findings as comparative achievements, using rounded
headline numbers to highlight their magnitude. Supporting tables retain the
precise values; detailed settings and confidence intervals are in the supplement.
Symmetric intervals use an estimate with a plus/minus margin; asymmetric intervals
show separate upper and lower deviations. These displays preserve the retained
confidence limits exactly.
Benchmark performance, reset-study coverage, memory, adaptive sampling, and
revisits remain separate to preserve their protocol distinctions.

The paper uses one baseline name, **MPRL**, for the implementation retaining the
published Q-learning and marginal-product score with documented candidate-generation
and filtering corrections. Its existing repaired-implementation results supply all
MPRL benchmark comparisons. The reset study uses that implementation with a smaller
candidate budget and independently reset scenarios; it is a separate protocol,
not a second baseline version. Released-planner replay evidence remains retained
locally but is not presented as another comparator.

The main paper has three figures: the six-case memory-savings comparison (Fig. 1),
the crowded-navigation comparison, and reset-study prediction sensitivity. Three
compact tables summarize benchmark outcomes, candidate-pool coverage, and adaptive
forecast budgets. Per-configuration results, full reset-world outcomes, detailed
extension results, and predetermined map illustrations appear in the supplement.
It includes evaluation and scoring controls, 960 reset planning records with
candidate-pool and prediction-sensitivity ablations, and independent exact
verification. The 54-condition computational study, two archived 100-trial
warehouse extensions and detailed factor tables appear in the supplement.
Experiments with different protocols, source revisions, or timing scopes remain separate. Extension studies
report exact memory savings, adaptive budgets including small-budget overhead,
and paired revisit effects. The adaptive population certificate applies to
independently reset scenarios; it does not cover the original carryover
benchmark. Neither compression nor the certificate establishes a safety gain.

## Source checkout and paper build

Git contains the paper sources and the small set of table, numerical and figure
inputs needed to compile them. Raw experiment data, run outputs, analysis/review
reports, compiled paper PDFs, logs, checksums and ZIP archives remain local and
are excluded from the repository. Existing local evidence is preserved.

- `main.tex`, `supplement.tex`, `references.bib`, `IEEEtran.cls`: paper, supplement,
  verified bibliography, and the unmodified IEEEtran 1.8b class (license in file).
- `authors.tex`: the shared author block for Lê Hoàng Việt, an independent
  researcher.
- `generated/*.tex`: frozen numerical definitions and original tables, preserved
  with their historical labels and provenance.
- `tables/*.tex`: presentation copies of the frozen tables using the single MPRL
  baseline name; their comments identify the original inputs. Regeneration of the
  historical inputs does not overwrite these presentation copies.
- `figures/memory_comparison.pdf`, `figures/crowded_navigation.pdf`, and
  `figures/coverage_sensitivity.pdf`: main-paper figure inputs. The memory plot
  is the retained original Fig. 1; the other two use the frozen summaries and
  the single MPRL baseline name.
- `figures/density_results_mprl.pdf` and `figures/revision_maps_mprl.pdf`: supplement
  figure inputs, tracked as exceptions to the exclusion of generated PDFs. The original
  `figures/density_results.pdf` and `figures/revision_maps.pdf` remain preserved.

`python tables/prepare_presentation.py` reproduces the supplementary presentation
copies and legend-only figure edits from retained inputs.
`python tables/restore_result_figures.py` redraws the main navigation and
sensitivity plots from frozen TeX summaries using Matplotlib. Both leave the
frozen inputs unchanged and run no planners or simulations. A routine LaTeX
build uses the retained PDFs and needs neither script.

From `manuscript/`, build the submission using a LaTeX installation with latexmk,
AMS math, booktabs, hyperref, placeins, flafter and the IEEEtran bibliography style:

```sh
make
```

This compiles the checked-in inputs without regenerating them. No Python packages,
raw experiment data or downloaded baseline sources are needed for this build.
Alternatively, run `tectonic main.tex`; the first Tectonic run may download TeX
resources. The prepared PDF uses Tectonic 0.17.0 and the unmodified IEEE class.
To build the optional expanded material separately, run `make supplement.pdf`
or `tectonic supplement.tex`.

`make package` builds both PDFs and creates a local ZIP and checksums using
`package_artifacts.py`. Packaging does not require raw experiment data; local
evidence is included when present. These outputs are excluded from Git.

## Local experiment evidence (optional)

The data and reports below describe the retained local study workspace. They
are excluded from Git and unnecessary for compiling the papers. The accompanying
Python scripts are tracked tools for working with that optional evidence.

- `data/paper_repaired.csv`: fresh configuration summaries, 100 trials in each of
  eight published configurations, with the companion metric profile and ranking.
- `data/paper_repaired_trials.jsonl.gz`: all 800 paired records, including selected
  routes, physical/source outcomes, timing components, provenance and tape hashes.
- `data/paper_repaired_manifest.json`: budgets, exact seed ranges, source hashes,
  protocol and completion status. Absolute paths record the measured checkout.
  Original NPZ tapes are omitted, with hashes retained; the released-comparison
  records contain reconstructed execution arrays checked against those hashes.
- `released_comparison.py`: runs released MPRL on the original paired worlds or
  validates frozen replay evidence and generates the primary comparison tables.
- `verify_released_comparison.py`: checks replay source provenance and validates
  all retained outcomes before regenerating primary tables. The measured runner
  is frozen separately as `data/released_comparison_measured.py`.
- `data/released_comparison_{trials.jsonl.gz,manifest.json,summary.json}`: released
  routes, source/stable outcomes, execution arrays, original forecast/tape hashes,
  source/seed provenance, and separately measured replay timing components.
- `data/scaled_{50,100}_repaired*`: archived sequential scaling CSVs and profiles,
  each using 100 trials. These were measured at a different source revision.
- `generate_artifacts.py`: verifies coverage and raw-to-summary agreement, then
  produces original-study numbers, secondary tables, figures and paired intervals.
- `generate_revision_artifacts.py`: verifies retained revision records, complete
  design coverage, timing/outcome summaries, source provenance, and matched exact
  objectives; generates the revision tables, map illustration and analysis JSON.
- `generate_extension_artifacts.py`: validates nine frozen extension reports and
  generates `generated/extension_numbers.tex`, `extension_summary_table.tex`, and
  `extension_memory_table.tex`. It checks route/cost agreement, reset protocol and
  forecast prefixes, reported aggregate savings, retained held-out event arrays,
  and full-history reference agreement. TeX comments retain report SHA256 digests;
  these identify the measured evidence without asserting current-source parity.
- `package_artifacts.py`: refreshes `SHA256SUMS` and `ieee_paper_source.zip` after
  rebuilding both PDFs. The local archive contains the paper, supplement,
  first-party planner/workflow/test sources and any local evidence present.
  Pinned external author code is fetched separately; caches and the internal
  review are excluded. Neither this archive nor its optional evidence is tracked.
- `data/repair_audit_*`: 30 generator pairs with identical trained Q tables and
  initial generator RNG; fixed-pool source-versus-stable event scoring audit.
- `data/revision_study_*`: 960 planning records from 240 independent scene
  clusters, complete problem definitions, selected routes, 16 future outcomes per
  execution condition, replay seeds/hashes, summary, manifest and six memory probes.
  The measured runner archive preserves the exact original timing code. Its
  only subsequent code change corrects memory measurement from inherited
  `ru_maxrss` to the current address space's `VmHWM`; the manifest separately
  records the corrected memory-profiling source hash. Planning rows are unchanged.
- `data/revision_scaling.json` and `.csv`: 54 matched exact-solver computational
  conditions (108 fresh-process runs), paths, timings, input sizes, state counts,
  absolute peak RSS, seeds and source hashes.
- `generated/analysis.json` and `generated/trial_endpoints.csv`: accessible derived
  statistics and 4000 original-batch method/trial outcomes; the 800 released
  outcomes remain separate in `data/released_comparison_*`.
- `analysis/`: implementation and evidence audit notes, with local line references.
  Their `/tmp` paths describe the authoring session; use the frozen `data/` files
  for the manuscript's evidence.

## Regenerate tables and figures from local evidence

The extension inputs can be regenerated independently using the Python standard
library and the optional `../docs/{memory_benchmark,adaptive_benchmark*,revisit_*}.json`
reports (including `adaptive_certificate_audit.json`):

```sh
python generate_extension_artifacts.py
python generate_extension_artifacts.py --check
```

The second command verifies that the frozen evidence reproduces the checked-in
TeX exactly. It does not rerun simulations or rebuild historical benchmark data.
The complete planner proofs and experiment recipes remain in
`../docs/exact_memory.md`, `../docs/adaptive_forecasts.md`, and
`../docs/temporal_revisits.md`. Compiling either PDF requires only the checked-in
TeX/figure inputs, not these JSON reports.

Regeneration requires the retained `manuscript/data/` inputs described above,
NumPy, Matplotlib, and the pinned external baseline sources. These are separate
from the inputs needed for a paper build. If the baseline sources are absent,
run `python compare.py --fetch-baselines` from the repository root; the replay
provenance check verifies those files.

```sh
python -m pip install -r requirements.txt
make regenerate
make
```

Run these commands from `manuscript/`. `make figures` remains an alias for
`make regenerate`. The generators validate the retained records before replacing
the table and figure inputs. Without local evidence, use the checked-in inputs.

Original-study differences use a 10,000-replicate stratified paired percentile
bootstrap with NumPy RNG seed 20261107. Reset-world differences use 3000 paired
replicates resampling scene clusters within the fixed design strata. The main
experiment used Python 3.12.9 and NumPy 2.3.3; figures used Matplotlib 3.11.2.
Intervals are exploratory and conditional on the tested configurations/families,
with no multiple-comparison adjustment.

## Historical reproduction: primary experiment

From the repository root, prepare the pinned external author sources if absent:

```sh
python compare.py --fetch-baselines
```

The exact fresh study command used during manuscript preparation was:

```sh
python compare.py --suite paper --rounds 100 --workers 1 --offline --no-cache \
  --mprl-variant repaired --score-weights 0.50,0.15,0.25,0.09,0.01 \
  --output comparison_runs/ieee_paper_repaired_20261107.csv
```

Choose a new output filename to repeat it. That CLI normally removes raw trials
and tapes after export. To retain all records in a new directory, use the same
recorded configuration through the included runner instead. This runner requires
the local `data/paper_repaired_manifest.json`; the comparison CLI above can run
from a source checkout with fetched baselines.

```sh
python manuscript/rerun_study.py --output comparison_runs/ieee_retained_rerun
```

This does not promise matching wall-clock timings on another run or machine.
Verify the recorded source hashes when comparing revisions. Neither script
replaces missing DQN or silently repairs failed baseline routes.

For the two archived scaling recipes, use the same budgets/variant/weights,
`--seed 20261805`, and `--suite scaled --maps 50 --humans 10` or `--maps 100`.
The generic top-level horizon setting is overridden by each named configuration:
100 moves for side 50 and 200 for side 100. These reproduce the declared recipe
on the current checkout, rather than the archived runtime measurements.

## Rerun released MPRL on the shared worlds

This historical replay and its retained results are not part of the current
single-MPRL paper comparison. The recipes below do not reopen experimentation.

This replay requires the locally retained original trial records and manifest,
plus the pinned sources. From the repository root, use a new output prefix:

```sh
python manuscript/released_comparison.py run \
  --output comparison_runs/released_comparison_rerun
```

The replay preserves released training, generation, SIM, scoring, and tie behavior
under source-equivalent acceleration, using all 800 original seed/configuration
pairs and original budgets. Planner randomness uses the original trial seed;
forecast/execution streams use the original independently derived seeds. Every
reconstructed forecast and compressed tape must match its original SHA-256; all
five original methods' source/stable outcomes are rechecked on that tape. Source
exceptions and empty pools remain failures without route rescue.

Released timing adds newly measured learner setup, training, generation, SIM,
and scoring to the original shared forecast/setup/conversion allocation. The
planner stages come from a later sequential batch; the roughly sevenfold headline
uses the original contemporaneous DP/MPRL-R batch. Run timing studies sequentially.

`python manuscript/verify_released_comparison.py` checks the recorded sources and
validates the frozen replay before regenerating primary tables. For another
complete replay, use `python manuscript/released_comparison.py generate --output
PREFIX`; tables go to `manuscript/generated/`.

## Historical reproduction: supplementary experiments

From the repository root, use new output prefixes to preserve frozen evidence:

```sh
PYTHONPATH=src:. python -m comparison_workflow.repair_audit \
  --output comparison_runs/repair_audit_rerun
PYTHONPATH=src:. python -m comparison_workflow.revision_study \
  --rounds 20 --execution-scenarios 16 \
  --output comparison_runs/revision_study_rerun
PYTHONPATH=src:. python -m comparison_workflow.revision_scaling \
  --output comparison_runs/revision_scaling_rerun
```

The reset design is three map families × two sides × two density targets ×
20 independent scene seeds × two slacks × two forecast budgets. Each route faces
16 paired future trajectories under matched weights, misspecified weights, and
synthetic joint pauses. Larger computational cases use three separately generated
families, sides 24/48/72, slacks 2/8/24, forecasts 64/256, and humans proportional
to free area. These scripts require the pinned baseline sources and a C++ compiler.
Run timing suites sequentially. Exact risk/arrival objectives should reproduce;
wall times and process RSS depend on the machine and ambient load.

`comparison_workflow/exact_reference.py:plan` is also usable through the existing
comparison CLI's `--algorithm comparison_workflow.exact_reference:plan` contract.
Its optional exact no-spatial-revisit solver is intended for small mechanism
examples: visited-set labels can grow exponentially.

Validation commands (from the repository root):

```sh
PYTHONPATH=src:. python -m unittest discover -s tests
PYTHONPATH=src:. python -m unittest discover -s comparison_workflow/tests
python -m unittest discover -s manuscript -p 'test_released_comparison.py'
```

The manuscript replay tests need the optional retained original trial records
and pinned baseline sources. They are skipped when that local evidence is absent;
they are not required for compiling the checked-in papers.

## Interpretation

DP exactly minimizes finite-forecast expected event count; MPRL uses a different
marginal-product score. Only DP and TE-Dijkstra share the exact objective.
Expected event count is distinct from whole-route collision probability.

On the published configurations, DP ties MPRL at the three single-human settings,
trails by 1/2/4 percentage points at K=2/4/6, and leads by 9/22 points at K=8/10.
Aggregate success is 90.625% versus 87.625%; original-batch mean allocated planning
cost is 0.04888 versus 0.35468 seconds (7.26-fold ratio).

Main-study forecasts retain source backtracking/priority carryover, and execution
inherits forecast-conditioned hidden state with private random innovations. The
reset study uses a separate protocol. Fixed-pool rescoring gives a −0.04-point
success difference; full DP improves the pool's empirical optimum in 869/960 cases.
Small exact examples isolate a benefit from revisits without assigning their
share of the broader gain. The reset-world advantage contracts from 13.09 to
2.29 points under tested parameter mismatch, retained as a limitation.

Recovered static A*/RRT* differ from their article descriptions, MPRL uses the
documented implementation corrections, and DQN is unavailable. Studies remain retrospective and
exploratory, within the synthetic fixed-route benchmark. The contribution combines
exact route preservation, slack-dependent storage, scenario-level certification,
and controlled revisit comparisons. New risk objectives, waiting, and
online replanning remain outside the current paper-refinement scope.
