"""Local saved-run discovery and exact historical code restoration. Never trains."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('kmeans', 'herding', 'kcenter', 'kmedoids')


def cache_root():
    base = Path(os.environ.get('LOCALAPPDATA', Path.home()/'.cache'))
    return base/'HopfieldResearchExplorer'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def safe_relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or ':' in name or '\\' in name:
        raise ValueError('Invalid archived relative path')
    return Path(*path.parts)


def exact_bytes(path, expected, fallback=None):
    candidates = [path.read_bytes()] if path.is_file() else []
    if fallback is not None:
        candidates.append(fallback)
    # A Windows-written historical run may hash CRLF while Git/notebook cells
    # retain LF. Accept a representation only when its full saved hash matches.
    normalized = [data.replace(b'\r\n', b'\n') for data in candidates]
    candidates += normalized + [data.replace(b'\n', b'\r\n') for data in normalized]
    for data in candidates:
        if sha(data) == expected:
            return data
    raise ValueError(f'Cannot restore exact saved source: {path.name}')


def git_bytes(repo, commit, name):
    result = subprocess.run(['git', '-C', str(repo), 'show', f'{commit}:{name}'],
                            capture_output=True, check=False)
    return result.stdout if result.returncode == 0 else None


def restore_runtime(source_run, *, repo=ROOT, cache=None):
    """Materialize checksum-identical helpers/reference files outside the workspace.

    Line endings are restored only when the resulting bytes match the recorded
    SHA256. Actual code differences are restored from the recorded local commit.
    Notebook module cells are read as text, never executed to recover source.
    """
    repo = Path(repo)
    source = read_json(Path(source_run)/'manifest.json')['protocol']['source']
    runtime_files, reference_files = source['runtime_files'], source['reference_files']
    commit = source.get('reference_commit', '')
    if not re.fullmatch(r'[0-9a-f]{40}', commit or ''):
        commit = None
    identity = sha(json.dumps([runtime_files, reference_files], sort_keys=True).encode())
    base = Path(cache or cache_root())/'versions'/identity
    helpers, reference = base/'runtime', base/'reference'
    if helpers.is_dir() and reference.is_dir():
        cached_runtime = {p.name: sha(p.read_bytes()) for p in helpers.glob('fh_*.py')}
        refs_match = all((reference/safe_relative(name)).is_file() and
            sha((reference/safe_relative(name)).read_bytes()) == expected for name, expected in reference_files.items())
        adapters_match = all((helpers/name).is_file() and (helpers/name).read_bytes() ==
            (repo/'notebooks/runtime'/name).read_bytes() for name in ('fixed_memory_explorer.py', 'fixed_memory_sweep.py'))
        if cached_runtime == runtime_files and refs_match and adapters_match:
            return helpers, reference
    helpers.mkdir(parents=True, exist_ok=True)
    reference.mkdir(parents=True, exist_ok=True)
    archived = {}
    for name, expected in runtime_files.items():
        relative = safe_relative(name)
        if relative.parent != Path('.') or not name.startswith('fh_') or not name.endswith('.py'):
            raise ValueError('Unexpected saved runtime module')
        try:
            fallback = git_bytes(repo, commit, f'notebooks/runtime/{name}') if commit else None
            archived[name] = exact_bytes(repo/'notebooks/runtime'/relative, expected, fallback)
        except ValueError:
            for notebook in sorted((repo/'notebooks').glob('*.ipynb')):
                for cell in read_json(notebook).get('cells', []):
                    text = ''.join(cell.get('source', []))
                    if text.startswith('%%writefile') and '\n' in text:
                        line, body = text.split('\n', 1)
                        if line.split('/')[-1].strip('"') == name:
                            try: archived[name] = exact_bytes(repo/'notebooks/runtime'/relative, expected, body.encode())
                            except ValueError: pass
            if name not in archived:
                raise ValueError(f'Exact archived helper unavailable: {name}')
    # Include historical imports such as benchmarks.validation, not just the
    # subset listed in the old identity. Git receives arguments, never shell text.
    if commit:
        tree = subprocess.run(['git', '-C', str(repo), 'ls-tree', '-r', '--name-only', commit,
                               '--', 'benchmarks', 'src/hopfieldpc'], capture_output=True, text=True)
        if tree.returncode == 0:
            for name in tree.stdout.splitlines():
                if name.endswith('.py'):
                    relative = safe_relative(name)
                    target = reference/relative
                    data = git_bytes(repo, commit, name)
                    if data is not None:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(data)
    for name, expected in reference_files.items():
        relative = safe_relative(name)
        if relative.parts[0] not in ('benchmarks', 'src'):
            raise ValueError('Unexpected saved reference module')
        fallback = git_bytes(repo, commit, name) if commit else None
        data = exact_bytes(repo/relative, expected, fallback)
        target = reference/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    # Untracked/local benchmark utilities can be required by fixture references.
    for name in ('benchmarks/__init__.py', 'benchmarks/validation.py', 'benchmarks/datasets.py'):
        target = reference/name
        if not target.exists() and (repo/name).is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((repo/name).read_bytes())
    for name, data in archived.items():
        (helpers/name).write_bytes(data)
    for name in ('fixed_memory_explorer.py', 'fixed_memory_sweep.py'):
        (helpers/name).write_bytes((repo/'notebooks/runtime'/name).read_bytes())
    # Reject incomplete or extra hashed module sets; do not relax identities.
    actual_runtime = {p.name: sha(p.read_bytes()) for p in sorted(helpers.glob('fh_*.py'))}
    actual_reference = {name: sha((reference/safe_relative(name)).read_bytes()) for name in reference_files}
    if actual_runtime != runtime_files or actual_reference != reference_files:
        raise ValueError('Restored source checksums differ from the saved experiment')
    return helpers, reference


@dataclass
class AutoSelection:
    service: object
    source: Path
    data: Path
    comparison: object = None


def remember(source, data, comparison=None, *, cache=None):
    folder = Path(cache or cache_root()); folder.mkdir(parents=True, exist_ok=True)
    path = folder/'last_run.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(source=str(source), data=str(data),
                                         comparison=str(comparison) if comparison else None)), encoding='utf8')
    temporary.replace(path)


def bundle_catalog(repo=ROOT):
    entries = []
    for path in (Path(repo)/'bundles').rglob('bundle.json'):
        try:
            m = read_json(path)
            if m.get('format') not in ('hopfield-query-bundle-v1', 'hopfield-query-bundle-v2'): continue
            label = f'{m["dataset"]} · seed {m["seed"]}'
            if m.get('phase') == 1:
                label += ' · 3 layers'
            if m['config']['profile'].startswith('smoke'):
                label += ' (smoke test)'
            entries.append(dict(label=label, path=path.parent.resolve(), metadata=m))
        except (OSError, ValueError, KeyError, TypeError): continue
    # Only distinguish runs when the user has multiple models for a dataset/seed.
    entries.sort(key=lambda e:(e['metadata']['config']['profile'].startswith('smoke'), e['label'], str(e['path'])))
    from collections import Counter
    counts = Counter(e['label'] for e in entries)
    seen = Counter()
    for entry in entries:
        label = entry['label']
        if counts[label] > 1:
            seen[label] += 1
            entry['label'] = f'{label} · run {seen[label]}'
    return entries


def find_and_load(*, repo=ROOT, cache=None, loader=None):
    from dashboard.service import open_service, Unavailable
    repo = Path(repo).resolve(); cache = Path(cache or cache_root())
    loader = loader or open_service
    remembered = {}
    try: remembered = read_json(cache/'last_run.json')
    except (OSError, ValueError): pass
    portable_errors = []
    catalog = bundle_catalog(repo)
    catalog.sort(key=lambda e:(not e['metadata']['config']['profile'].startswith('smoke'),
                               e['metadata'].get('phase') == 1, str(e['path'])==remembered.get('source')), reverse=True)
    for entry in catalog:
        try:
            smoke = entry['metadata']['config']['profile'].startswith('smoke')
            service = loader(entry['path'], repo/'data', None, allow_smoke=smoke)
            remember(entry['path'], repo/'data', None, cache=cache)
            return AutoSelection(service, entry['path'], repo/'data')
        except (OSError, ValueError, RuntimeError) as error: portable_errors.append(str(error))
    manifests = set()
    roots = [repo/'reports', repo/'HopfieldMemory', repo/'HopfieldPC/reports']
    roots += [p for p in repo.glob('experiment-id *') if p.is_dir()]
    for root in roots:
        if root.exists(): manifests.update(root.rglob('manifest.json'))
    if remembered.get('source'):
        manifests.add(Path(remembered['source'])/'manifest.json')
    runs, comparisons = [], []
    for path in manifests:
        try:
            m = read_json(path)
            if m.get('status') == 'complete' and m.get('read_only_verified') and 'context' in m:
                comparisons.append((path.parent, m))
            cfg = m.get('protocol', {}).get('config', {})
            ready = m.get('status') in ('complete', 'source_ready')
            if not ready or cfg.get('main_capacity') != 8 or not cfg.get('seeds'): continue
            if not all((path.parent/f'seed_{seed}/banks/{method}_k8.npz').is_file()
                       for seed in cfg['seeds'] for method in METHODS): continue
            smoke = str(cfg.get('profile', '')).startswith('smoke')
            rank = (not smoke, str(path.parent.resolve()) == remembered.get('source'),
                    len(cfg['seeds']), cfg.get('epochs', 0), path.parent.name)
            runs.append((rank, path.parent, cfg))
        except (OSError, ValueError, TypeError): continue
    datasets = [Path(remembered['data'])] if remembered.get('data') else []
    datasets += [repo/'data', repo/'datasets', repo/'HopfieldPC/data']
    datasets = [p for p in datasets if all((p/'MNIST/raw'/name).is_file() for name in
        ('train-images-idx3-ubyte', 'train-labels-idx1-ubyte', 't10k-images-idx3-ubyte', 't10k-labels-idx1-ubyte'))]
    if not datasets:
        details = '\nRejected imported bundles: ' + '; '.join(portable_errors[:2]) if portable_errors else ''
        raise Unavailable('No local MNIST data or usable imported model found. Use Import model for a server-trained ZIP, or restore data for a legacy run. No training or download was started.' + details)
    errors = []
    for _, source, cfg in sorted(runs, reverse=True):
        source_hash = sha((source/'manifest.json').read_bytes())
        related = sorted([path for path, m in comparisons if m['context'].get('original_manifest_sha256') == source_hash])
        chosen = related[-1] if related else None
        if remembered.get('comparison') and Path(remembered['comparison']) in related:
            chosen = Path(remembered['comparison'])
        for data in datasets:
            try:
                service = loader(source, data, chosen, allow_smoke=str(cfg['profile']).startswith('smoke'))
                # Verify at least one real bank, not just file names, before auto-selecting.
                service.memory_bank(cfg['seeds'][0], 8, 'kmeans')
                remember(source.resolve(), data.resolve(), chosen, cache=cache)
                return AutoSelection(service, source.resolve(), data.resolve(), chosen)
            except (OSError, ValueError, RuntimeError) as error:
                errors.append(f'{source.name}: {error}')
    details = '\n'.join(errors[:4])
    raise Unavailable('No compatible saved experiment could be opened automatically. No training was started.' + ('\n'+details if details else ''))
