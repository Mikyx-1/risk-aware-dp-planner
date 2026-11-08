# IEEE manuscript

`main.pdf` is the two-column IEEE conference draft; `main.tex` is the editable
source. The title is **Exact Empirical-Risk Dynamic Programming for Fixed-Route
Navigation in Stochastic Human Environments**. `supplement.pdf` and
`supplement.tex` retain detailed protocols, secondary baselines, audits, and
robustness/resource studies. No venue-specific page limit has been imposed.

The main paper focuses on exact empirical optimization, success gains at the two
highest tested human counts, planning cost, and candidate coverage. Its primary
tables compare DP, repaired MPRL (MPRL-R), and released MPRL on the same eight
configurations and 800 common forecast/execution worlds. Released MPRL uses
verified reconstructions of those worlds; older results from a different world
protocol are not pooled. The supplement preserves independent exact verification,
30 paired generator/scoring audits, 960 fully reset planning records, 54 larger-map
computational conditions, and two archived 100-trial scaling studies.

## Source checkout and paper build

Git contains the paper sources and the small set of table, numerical and figure
inputs needed to compile them. Raw experiment data, run outputs, analysis/review
reports, compiled paper PDFs, logs, checksums and ZIP archives remain local and
are excluded from the repository. Existing local evidence is preserved.

- `main.tex`, `supplement.tex`, `references.bib`, `IEEEtran.cls`: paper, supplement,
  verified bibliography, and the unmodified IEEEtran 1.8b class (license in file).
- `authors.tex`: the shared author block, currently omitted.
- `generated/*.tex`: the numerical definitions and tables referenced by the papers.
- `figures/density_results.pdf` and `figures/revision_maps.pdf`: required figure
  inputs, tracked as exceptions to the exclusion of generated PDFs.

From `manuscript/`, build both papers using a LaTeX installation with latexmk,
AMS math, booktabs, hyperref and the IEEEtran bibliography style:

```sh
make
```

This compiles the checked-in inputs without regenerating them. No Python packages,
raw experiment data or downloaded baseline sources are needed for this build.
Alternatively, run `tectonic main.tex` and `tectonic supplement.tex`; the first
Tectonic run may download TeX resources. The prepared PDFs use Tectonic 0.17.0
and the unmodified IEEE class.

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

## Rerun the primary experiment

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

## Rerun the supplementary experiments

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

On the published configurations, DP ties MPRL-R at the three single-human settings,
trails by 1/2/4 percentage points at K=2/4/6, and leads by 9/22 points at K=8/10.
Aggregate success is 90.625% versus 87.625%; original-batch mean allocated planning
cost is 0.04888 versus 0.35468 seconds (7.26-fold ratio).
Released MPRL achieves 88.00% success and 0.170 events per trial, with 100%
completion. Its success is 73%/63% at K=8/10 versus DP's 80%/84%. Replay planning
cost averages 0.20448 seconds under the separately declared later-batch allocation.

Main-study forecasts retain source backtracking/priority carryover, and execution
inherits forecast-conditioned hidden state with private random innovations. The
reset study uses a separate protocol. Fixed-pool rescoring gives a −0.04-point
success difference; full DP improves the pool's empirical optimum in 869/960 cases.
Small exact examples isolate a benefit from revisits without assigning their
share of the broader gain. The reset-world advantage contracts from 13.09 to
2.29 points under tested parameter mismatch, retained as a limitation.

Recovered static A*/RRT* differ from their article descriptions, MPRL-R is a
declared modification, and DQN is unavailable. Studies remain retrospective and
exploratory, within the synthetic fixed-route benchmark. No new graph-search
novelty or real-world safety claim is made. New risk objectives, waiting, and
online replanning are optional extensions beyond this revision.
