"""Fetch and verify pinned author inputs into an untracked external cache.

Only fixed public HTTPS source URLs are used. Source contents are never
executed here, changed in transit, or silently replaced when a cache is bad.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
from urllib.parse import urlparse
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = ROOT / '.comparison_sources'
REPOSITORY = 'https://github.com/GitAB2/Path_planning_mprl'
HISTORICAL_COMMIT = 'c5e974d4d5080d5dd8999f1e981fd39c51f29b28'
RRT_COMMIT = '3bd5a07351a56571179f0285133c96a055281c98'
MPRL_COMMIT = 'e2c186c301b214349f289b6331c0ff530706a689'
MAX_SOURCE_BYTES = 1024 * 1024

# These are source/input pins, not copies of the authors' implementations.
# Values preserve source bytes, including their original line endings.
SOURCE_SPECS = {
    'astar': {
        'relative_path': 'c5e974d4/method/a_star.py', 'commit': HISTORICAL_COMMIT,
        'repository_path': 'method/a_star.py',
        'sha256': 'ecb7509205e5e43b7cfcd2cca82a5d6d784bbb2026c395ead549de3c240a80b2'},
    'mdp': {
        'relative_path': 'c5e974d4/method/mdp.py', 'commit': HISTORICAL_COMMIT,
        'repository_path': 'method/mdp.py',
        'sha256': '03c9b93359f9d368f019741392bd73ff13728130a5ecf9bf37fb0b6ff5a842d4'},
    'environment': {
        'relative_path': 'c5e974d4/environment.py', 'commit': HISTORICAL_COMMIT,
        'repository_path': 'environment.py',
        'sha256': 'b153612203493194b561b5e14c86e3370ecb41f4e406959820241d2146449fdc'},
    'humans': {
        'relative_path': 'c5e974d4/main.py', 'commit': HISTORICAL_COMMIT,
        'repository_path': 'main.py',
        'sha256': '0702b2a1e9665881f13edfe84b332fb10e58b7e2a455c515c97be76f4e613524'},
    'rrt': {
        'relative_path': '3bd5a073/method/rrt_star.py', 'commit': RRT_COMMIT,
        'repository_path': 'method/rrt_star.py',
        'sha256': '7bae0f029aafd60fe09b4afc252f54d5ef2b66f9f315a1e5a6108887ed9f452f'},
    'rrt_environment': {
        'relative_path': '3bd5a073/environment.py', 'commit': RRT_COMMIT,
        'repository_path': 'environment.py',
        'sha256': 'a16735e36f39d1be85d30a225f62f9a1bc17b39f9ccfd3df1d3dc368aad5d726'},
    'mprl_main': {
        'relative_path': 'released/main.py', 'commit': MPRL_COMMIT,
        'repository_path': 'main.py',
        'sha256': '602f360b52899cab1635bd8687638e9bdecc12d6bf844637c16c942551a1a07f'},
    'mprl_environment': {
        'relative_path': 'released/environment.py', 'commit': MPRL_COMMIT,
        'repository_path': 'environment.py',
        'sha256': '00af929e900f6a82d41bd0cb1363eef93dab513559cd42f8b110c93e5394d038'},
    'mprl_agent': {
        'relative_path': 'released/method/mprl.py', 'commit': MPRL_COMMIT,
        'repository_path': 'method/mprl.py',
        'sha256': '8bf08c843b21887708c7d7c0929a078826688ccbf3100cec7ae656d77bb5b838'},
    'mprl_paths': {
        'relative_path': 'released/mluti_paths.py', 'commit': MPRL_COMMIT,
        'repository_path': 'mluti_paths.py',
        'sha256': 'e503b5062e0a6dcfaf351fee8790a304b2f61ae06875db75f88e46ebb283b46d'},
    'warehouse_map': {
        'relative_path': 'c5e974d4/yaml/40x40.yaml', 'commit': HISTORICAL_COMMIT,
        'repository_path': 'yaml/40x40.yaml',
        'sha256': '77f29632baffeb2083356cf776008ea93725b983833d182786f6514232cadd0a'},
    'warehouse_map_10': {
        'relative_path': 'c5e974d4/yaml/10x10.yaml', 'commit': HISTORICAL_COMMIT,
        'repository_path': 'yaml/10x10.yaml',
        'sha256': 'b9ae4b26cc9a28d06875ef699fee0e0671a01fa1df1af38cafd1aac1a99ba095'},
    'warehouse_map_20': {
        'relative_path': 'c5e974d4/yaml/20x20.yaml', 'commit': HISTORICAL_COMMIT,
        'repository_path': 'yaml/20x20.yaml',
        'sha256': 'c6ee25567f61db456ec3ed1aee7c225e10b1ca05e7466f23b346f4b3b2767e99'},
}


def _spec(role):
    try:
        return SOURCE_SPECS[role]
    except KeyError as error:
        raise ValueError(f'Unknown pinned source role: {role!r}') from error


def _verified(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f'Pinned author source hash differs: {path}. '
                         'The workflow will not overwrite a changed source cache.')
    return path


def _download(spec):
    url = ('https://raw.githubusercontent.com/GitAB2/Path_planning_mprl/'
           f"{spec['commit']}/{spec['repository_path']}")
    request = Request(url, headers={'User-Agent': 'risk-aware-dp-planner-comparison/1'})
    with urlopen(request, timeout=30) as response:
        final = urlparse(response.geturl())
        if final.scheme != 'https' or final.hostname != 'raw.githubusercontent.com':
            raise ValueError('Pinned source download redirected outside its HTTPS host')
        data = response.read(MAX_SOURCE_BYTES + 1)
    if len(data) > MAX_SOURCE_BYTES:
        raise ValueError('Pinned source response exceeds the source-size limit')
    if hashlib.sha256(data).hexdigest() != spec['sha256']:
        raise ValueError(f"Downloaded source hash differs: {spec['repository_path']}")
    return data


def source_path(role, source_dir=None, fetch=False):
    """Return one hash-verified file, downloading only when explicitly enabled."""
    spec = _spec(role)
    folder = Path(source_dir) if source_dir is not None else DEFAULT_SOURCE_DIR
    path = folder.expanduser().resolve()/spec['relative_path']
    if path.is_file():
        return _verified(path, spec['sha256'])
    if path.exists():
        raise ValueError(f'Expected a regular source file: {path}')
    if not fetch:
        raise FileNotFoundError(f'Pinned {role} input missing: {path}. '
                                'Run python compare.py --fetch-baselines first.')
    data = _download(spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix='.source-', dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        # Exclusive atomic publication preserves a concurrent valid writer,
        # and never replaces an already-present modified source.
        try:
            os.link(temporary, path)
        except FileExistsError:
            return _verified(path, spec['sha256'])
        return _verified(path, spec['sha256'])
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def source_record(role, source_dir=None, fetch=False):
    spec = _spec(role)
    path = source_path(role, source_dir, fetch=fetch)
    return {'role': role, 'repository': REPOSITORY, 'commit': spec['commit'],
        'repository_path': spec['repository_path'], 'local_path': str(path),
        'sha256': spec['sha256'],
        'source_url': f"{REPOSITORY}/blob/{spec['commit']}/{spec['repository_path']}"}


def fetch_sources(source_dir=None, roles=None):
    """Populate requested pinned inputs without storing them in version control."""
    selected = list(SOURCE_SPECS) if roles is None else list(roles)
    for role in selected:
        _spec(role)
    return [source_record(role, source_dir, fetch=True) for role in selected]


def source_availability(source_dir=None, roles=None):
    """Inspect files without network access, imports, training or execution."""
    selected = list(SOURCE_SPECS) if roles is None else list(roles)
    result = {}
    for role in selected:
        try:
            result[role] = {'available': True, **source_record(role, source_dir)}
        except (OSError, ValueError) as error:
            result[role] = {'available': False, 'reason': str(error)}
    return result
