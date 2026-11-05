"""Immutable quality caches with execution futures behind an explicit gate."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

BASELINES = ('astar', 'mdp', 'rrt', 'mprl')
SCHEMA = 1
_IGNORED = {'candidate', 'candidate_code', 'candidate_sha256', 'candidate_source',
    'algorithm', 'algorithm_spec', 'algorithm_sha256', 'algorithm_source',
    'workers', 'worker', 'rounds', 'round_count', 'output', 'baseline_cache',
    'baseline_source_dir', 'local_path', 'cache_root'}


class CacheIntegrityError(ValueError):
    pass


def _canonical(value, *, identity=False):
    if isinstance(value, dict):
        return {str(k): _canonical(v, identity=identity) for k, v in value.items()
                if str(k) not in _IGNORED and not (identity and str(k) == 'path')}
    if isinstance(value, (set, frozenset)):
        return sorted((_canonical(v, identity=identity) for v in value), key=lambda v: json.dumps(v, sort_keys=True))
    if isinstance(value, (tuple, list)):
        return [_canonical(v, identity=identity) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TrialCache:
    """Cache only frozen baselines; candidate code is never part of the key.

    ``identity_mapping`` must describe baseline/source implementations. Local
    paths and workflow scheduling/candidate identifiers are excluded. Cached
    planning times are historical measurements, not fresh timing evidence.
    """
    def __init__(self, root, problem_mapping, seed, identity_mapping):
        self.root = Path(root).expanduser().resolve()
        self.problem = _canonical(dict(problem_mapping))
        self.identity = _canonical(dict(identity_mapping), identity=True)
        self.seed = int(seed)
        self.payload = {'schema': SCHEMA, 'problem': self.problem,
                        'seed': self.seed, 'baseline_identity': self.identity}
        self.key = hashlib.sha256(_json(self.payload).encode()).hexdigest()
        self.path = self.root/self.key

    def _metadata(self):
        try:
            seal = json.loads((self.path/'complete.json').read_text())
            if seal['key'] != self.key or seal['metadata_sha256'] != _sha(self.path/'metadata.json'):
                raise CacheIntegrityError('Cache metadata seal does not match')
            metadata = json.loads((self.path/'metadata.json').read_text())
            if metadata['payload'] != self.payload or metadata['key'] != self.key:
                raise CacheIntegrityError('Cache belongs to a different problem/source identity')
            for name in ('forecasts.npz', 'plans.json', 'tape.npz'):
                if not (self.path/name).is_file() or name not in metadata['sha256']:
                    raise CacheIntegrityError(f'Incomplete cache: {name}')
            return metadata
        except CacheIntegrityError:
            raise
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise CacheIntegrityError(f'Malformed cache: {self.path}') from error

    def exists(self):
        if not self.path.exists():
            return False
        self._metadata()  # File existence/seals only; never read execution tape.
        return True

    def _forecasts(self, array):
        array = np.asarray(array)
        humans = len(self.problem['human_starts'])
        expected = (int(self.problem['scenarios']), humans, int(self.problem['horizon'])+1, 2)
        if array.shape != expected or array.dtype.kind not in 'iu':
            raise CacheIntegrityError('Cached forecast shape/type differs from declared problem')
        height, width = self.problem['shape']
        if np.any(array < 0) or np.any(array[..., 0] >= width) or np.any(array[..., 1] >= height):
            raise CacheIntegrityError('Cached forecast coordinates leave the grid')
        return array

    def _plans(self, plans):
        if set(plans) != set(BASELINES):
            raise CacheIntegrityError('Cache must contain all four baseline plans')
        allowed = {'path', 'status', 'planned_steps', 'path_steps', 'planning_wall_seconds',
                   'planning_cpu_seconds', 'provenance', 'reached_goal'}
        result = {}
        for method in BASELINES:
            value = plans[method]
            if set(value)-allowed or not {'path', 'status', 'planned_steps'} <= set(value):
                raise CacheIntegrityError('Baseline plan cache contains scores or invalid fields')
            if value['status'] not in ('planned', 'no_path', 'over_budget', 'incomplete_path'):
                raise CacheIntegrityError('Unknown cached planner status')
            copied = dict(value)
            copied['path'] = [tuple(point) for point in value['path']]
            result[method] = copied
        return result

    def save(self, forecasts, row, output_path, shared_forecast_wall, cpu):
        if self.path.exists():
            raise FileExistsError(f'Refusing to overwrite immutable cache: {self.path}')
        forecasts = self._forecasts(forecasts)
        if ('seed' in row and int(row['seed']) != self.seed) or (
                'humans' in row and int(row['humans']) != len(self.problem['human_starts'])):
            raise CacheIntegrityError('Completed trial does not match cache seed/human count')
        forecast_digest = hashlib.sha256(forecasts.tobytes()).hexdigest()
        if row.get('forecast_sha256') and row['forecast_sha256'] != forecast_digest:
            raise CacheIntegrityError('Completed trial forecasts differ from cached inputs')
        plans = {}
        fields = ('status', 'planned_steps', 'path_steps', 'planning_wall_seconds',
                  'planning_cpu_seconds', 'provenance', 'reached_goal')
        for method in BASELINES:
            value = row['results'][method]
            plans[method] = {key: value[key] for key in fields if key in value}
            plans[method]['path'] = row['paths'][method]
        plans = self._plans(plans)
        output_path = Path(output_path).resolve()
        tape = (output_path/row['tape']).resolve()
        if not tape.is_relative_to(output_path):
            raise CacheIntegrityError('Execution tape lies outside the completed run')
        if row.get('tape_sha256') and row['tape_sha256'] != _sha(tape):
            raise CacheIntegrityError('Completed execution tape changed before caching')
        for value in (shared_forecast_wall, cpu):
            if not math.isfinite(float(value)) or value < 0:
                raise CacheIntegrityError('Invalid shared forecast timing')
        self.root.mkdir(parents=True, exist_ok=True)
        lock = self.root/f'.{self.key}.lock'
        descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        temporary = None
        try:
            if self.path.exists():
                raise FileExistsError(f'Refusing to overwrite immutable cache: {self.path}')
            temporary = Path(tempfile.mkdtemp(prefix=f'.{self.key}.', dir=self.root))
            np.savez_compressed(temporary/'forecasts.npz', forecasts=forecasts)
            (temporary/'plans.json').write_text(_json(plans)+'\n')
            shutil.copyfile(tape, temporary/'tape.npz')
            if row.get('tape_sha256') and row['tape_sha256'] != _sha(temporary/'tape.npz'):
                raise CacheIntegrityError('Execution tape changed during cache creation')
            metadata = {'key': self.key, 'payload': self.payload,
                'created_utc': datetime.now(timezone.utc).isoformat(),
                'shared_forecast_wall_seconds': float(shared_forecast_wall),
                'shared_forecast_cpu_seconds': float(cpu),
                'source_evaluator_exact': bool(row.get('source_evaluator_exact', False)),
                'forecast_content_sha256': forecast_digest,
                'sha256': {name: _sha(temporary/name) for name in ('forecasts.npz', 'plans.json', 'tape.npz')},
                'baseline_timings_cached': True,
                'timing_note': 'Prior baseline measurements; not fresh planning timings.'}
            (temporary/'metadata.json').write_text(_json(metadata)+'\n')
            (temporary/'complete.json').write_text(_json({'key': self.key,
                'metadata_sha256': _sha(temporary/'metadata.json')})+'\n')
            os.rename(temporary, self.path)
            temporary = None
        finally:
            if temporary is not None:
                shutil.rmtree(temporary, ignore_errors=True)
            os.close(descriptor)
            lock.unlink()

    def load_inputs(self):
        """Read forecasts and baseline plans only, never the execution tape."""
        metadata = self._metadata()
        for name in ('forecasts.npz', 'plans.json'):
            if _sha(self.path/name) != metadata['sha256'][name]:
                raise CacheIntegrityError(f'Cached {name} was changed')
        try:
            with np.load(self.path/'forecasts.npz', allow_pickle=False) as values:
                if set(values.files) != {'forecasts'}:
                    raise CacheIntegrityError('Unexpected forecast archive fields')
                forecasts = self._forecasts(values['forecasts'])
            plans = self._plans(json.loads((self.path/'plans.json').read_text()))
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise CacheIntegrityError('Malformed cached inputs') from error
        forecasts.setflags(write=False)
        return forecasts, plans, metadata

    def load_tape(self, *, after_selection=False):
        """The workflow must finish the new candidate path before calling this."""
        if after_selection is not True:
            raise PermissionError('Execution tape is unavailable before candidate selection')
        metadata = self._metadata()
        path = self.path/'tape.npz'
        if _sha(path) != metadata['sha256']['tape.npz']:
            raise CacheIntegrityError('Cached execution tape was changed')
        try:
            with np.load(path, allow_pickle=False) as values:
                if set(values.files) != {'positions_by_id', 'order', 'human_ids'}:
                    raise CacheIntegrityError('Unexpected execution archive fields')
                positions, order, ids = (values[key] for key in ('positions_by_id', 'order', 'human_ids'))
            k, horizon = len(self.problem['human_starts']), int(self.problem['horizon'])
            if positions.shape != (horizon+1, k, 2) or order.shape != (horizon+1, k) or ids.shape != (k,):
                raise CacheIntegrityError('Cached execution tape has incorrect dimensions')
            if any(array.dtype.kind not in 'iu' for array in (positions, order, ids)) or len(set(map(int, ids))) != k:
                raise CacheIntegrityError('Invalid execution tape identities/types')
            if not np.array_equal(np.sort(order, axis=1), np.broadcast_to(np.arange(k), order.shape)):
                raise CacheIntegrityError('Invalid execution priority ordering')
            height, width = self.problem['shape']
            if np.any(positions < 0) or np.any(positions[..., 0] >= width) or np.any(positions[..., 1] >= height):
                raise CacheIntegrityError('Cached execution coordinates leave the grid')
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise CacheIntegrityError('Malformed cached execution tape') from error
        from ._support.execution_tapes import ExecutionTape
        positions.setflags(write=False)
        order.setflags(write=False)
        return ExecutionTape(positions, order, tuple(map(int, ids)))
