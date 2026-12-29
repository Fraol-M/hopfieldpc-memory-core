import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from dashboard.discovery import (find_and_load, read_json, remember, restore_runtime, safe_relative, sha)
from dashboard.service import Unavailable


def dataset(repo):
    path = repo/'data/MNIST/raw'; path.mkdir(parents=True)
    for name in ('train-images-idx3-ubyte', 'train-labels-idx1-ubyte', 't10k-images-idx3-ubyte', 't10k-labels-idx1-ubyte'):
        (path/name).write_bytes(b'fixture')


def run(repo, name, smoke=True, seeds=(0,)):
    path = repo/'reports'/name
    cfg = dict(profile='smoke_v2' if smoke else 'full_v2_5ep', main_capacity=8, epochs=5, seeds=list(seeds))
    for seed in seeds:
        folder = path/f'seed_{seed}/banks'; folder.mkdir(parents=True)
        for method in ('kmeans', 'herding', 'kcenter', 'kmedoids'):
            (folder/f'{method}_k8.npz').write_bytes(b'fixture')
    (path/'manifest.json').write_text(json.dumps(dict(status='complete', protocol=dict(config=cfg))))
    return path, cfg


def test_auto_discovery_prefers_research_and_remembers_selection(tmp_path):
    repo = tmp_path/'repo'; dataset(repo)
    smoke, _ = run(repo, 'newer_smoke')
    research, cfg = run(repo, 'older_research', smoke=False, seeds=(0, 1, 2))
    opened = []
    remember(smoke.resolve(), repo/'data', None, cache=tmp_path/'cache')
    def loader(source, data, comparison, **kwargs):
        opened.append((source, data, kwargs))
        return SimpleNamespace(cfg=cfg, memory_bank=lambda *a: None)
    selected = find_and_load(repo=repo, cache=tmp_path/'cache', loader=loader)
    assert selected.source == research.resolve()
    assert opened[0][2]['allow_smoke'] is False
    assert read_json(tmp_path/'cache/last_run.json')['source'] == str(research.resolve())


def test_auto_smoke_and_corrupt_candidate_fallback(tmp_path):
    repo = tmp_path/'repo'; dataset(repo)
    older, cfg = run(repo, '01_valid')
    broken, _ = run(repo, '02_corrupt')
    def loader(source, data, comparison, **kwargs):
        if source == broken: raise ValueError('Corrupted committed input')
        assert kwargs['allow_smoke'] is True
        return SimpleNamespace(cfg=cfg, memory_bank=lambda *a: None)
    result = find_and_load(repo=repo, cache=tmp_path/'cache', loader=loader)
    assert result.source == older.resolve()


def test_no_artifacts_never_starts_training(tmp_path):
    def forbidden(*args, **kwargs): pytest.fail('No loader call without a dataset')
    with pytest.raises(Unavailable, match='No local MNIST'):
        find_and_load(repo=tmp_path, cache=tmp_path/'cache', loader=forbidden)


def test_exact_historical_restore_keeps_notebooks_and_source_unchanged(service, tmp_path):
    repo = Path(__file__).resolve().parents[2]
    before = {str(p): sha(p.read_bytes()) for p in (repo/'notebooks').rglob('*.ipynb')}
    saved = read_json(service.source/'manifest.json')['protocol']['source']
    helpers, reference = restore_runtime(service.source, cache=tmp_path/'cache')
    assert {p.name: sha(p.read_bytes()) for p in helpers.glob('fh_*.py')} == saved['runtime_files']
    assert {name: sha((reference/name).read_bytes()) for name in saved['reference_files']} == saved['reference_files']
    assert before == {str(p): sha(p.read_bytes()) for p in (repo/'notebooks').rglob('*.ipynb')}
    # A damaged cache is repaired, never accepted by skipping the hash check.
    victim = next(helpers.glob('fh_*.py')); victim.write_bytes(b'corrupt')
    restore_runtime(service.source, cache=tmp_path/'cache')
    assert sha(victim.read_bytes()) == saved['runtime_files'][victim.name]
    with pytest.raises(ValueError): safe_relative('../escape.py')
