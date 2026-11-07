"""Keep experiment working files temporary and retain one comparison CSV."""
import json
from pathlib import Path
import tempfile

from .csv_output import write_comparison_csv
from .engine import run_study


def run_csv_study(config, output, *, trial_runner=None, availability=None):
    """Run the checked comparison engine with a single persistent result file.

    Explicit baseline caches may persist separately. Raw trials, tapes, JSON
    and Markdown used by the engine exist only during this function call.
    Failed studies can retain an explicitly incomplete CSV when trials exist.
    """
    output = Path(output).expanduser().resolve()
    if output.suffix.lower() != '.csv':
        raise ValueError('--output must name a .csv file')
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite results: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='planner_comparison_') as directory:
        study = Path(directory)/'study'
        try:
            result = run_study(config, study, trial_runner=trial_runner,
                               availability=availability)
        except BaseException as error:
            manifest_file, trials_file = study/'manifest.json', study/'trials.jsonl'
            if manifest_file.is_file() and trials_file.is_file():
                manifest = json.loads(manifest_file.read_text())
                rows = [json.loads(line) for line in trials_file.read_text().splitlines()]
                if rows:
                    write_comparison_csv(output, rows, manifest)
                    if hasattr(error, 'add_note'):
                        error.add_note(f'Incomplete measurements saved to {output}')
            raise
        manifest = json.loads((study/'manifest.json').read_text())
        rows = [json.loads(line) for line in (study/'trials.jsonl').read_text().splitlines()]
        write_comparison_csv(output, rows, manifest)
    return {**result, 'csv': str(output)}
