"""Keep working files temporary and retain comparison scores and settings."""
import csv
import json
from pathlib import Path
import tempfile

from .csv_output import write_comparison_csv
from .engine import run_study
from .overall import ScoreSettings, summarize_methods


def run_csv_study(config, output, *, trial_runner=None, availability=None):
    """Run the checked engine and export measurements, summary and metric settings.

    Explicit baseline caches may persist separately. Raw trials, tapes, JSON
    and Markdown used by the engine exist only during this function call.
    Failed studies can retain an explicitly incomplete CSV when trials exist.
    """
    output = Path(output).expanduser().resolve()
    if output.suffix.lower() != '.csv':
        raise ValueError('--output must name a .csv file')
    overall_output = output.with_name(output.stem + '_overall.csv')
    metric_output = output.with_name(output.stem + '_metric.json')
    for target in (output, overall_output, metric_output):
        if target.exists():
            raise FileExistsError(f'Refusing to overwrite results: {target}')
    ScoreSettings.from_config(config)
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
        records = write_comparison_csv(output, rows, manifest)
        settings = ScoreSettings.from_config(manifest.get('config', {}))
        summaries = summarize_methods(records, settings)
        with overall_output.open('x', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
        metadata = {**settings.to_dict(),
            'aggregation': 'equal_configuration_mean',
            'configuration_ids': list(dict.fromkeys(row['configuration_id'] for row in records)),
            'configurations': manifest.get('configurations', []),
            'configuration_sources': manifest.get('configuration_sources', {}),
            'config': manifest.get('config', {}),
            'mprl': manifest.get('mprl', {}),
            'world_protocol': manifest.get('world_protocol'),
            'source_sha256': manifest.get('source_sha256', {}),
            'score_statuses': sorted({row['overall_score_status'] for row in records})}
        with metric_output.open('x', encoding='utf-8') as stream:
            json.dump(metadata, stream, indent=2, default=str)
            stream.write('\n')
    return {**result, 'csv': str(output), 'overall_csv': str(overall_output),
            'metric_json': str(metric_output)}
