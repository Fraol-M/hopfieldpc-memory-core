"""Recall numerical contracts and execution of every delivered notebook cell."""
import ast
from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import nbformat
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('recall_test_runtime', ROOT/'runtime/frozen_recall.py')
recall = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recall)


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def fixture_config(tmp_path):
    rng = np.random.default_rng(9)
    x = rng.normal(size=(40, 64)).astype(np.float32)
    source = tmp_path/'embeddings.npz'
    np.savez_compressed(source, embeddings=x, labels=np.arange(40) % 10,
                        source_ids=np.arange(40)*3+7, center=x.mean(0))
    return dict(source=str(source), value_key='embeddings', expected_dim=64,
                seed=0, noise_seed=12, sizes=[10, 40], noisy_sizes=[40],
                exact_betas=[2, 200], noisy_betas=[200], noise_levels=[0., .15, .35],
                reads=3, scores=['centered_cosine'], batch_size=7, device='cpu',
                tolerance=1e-3, extra_banks={})


def test_direct_recurrence_and_original_value_mixture():
    memory = torch.tensor([[2., 0.], [0., 3.], [-1., -2.]])
    rows = torch.arange(3)
    direction = torch.from_numpy(recall.noise_directions(3, 2, 11))
    actual = recall.recall_batch(memory, rows, torch.zeros(2), 'cosine', 2., memory,
                                 rows, direction, .35, 3, 1e-3)
    query = memory + .35 * memory.norm(dim=1, keepdim=True) * direction
    for step in range(3):
        scores = torch.nn.functional.normalize(query, dim=1) @ torch.nn.functional.normalize(memory, dim=1).T
        weights = torch.softmax(2*scores, dim=1)
        query = weights @ memory
        np.testing.assert_allclose(actual[step, :, 1], weights[rows, rows], atol=1e-6)
        error = (query-memory).norm(dim=1)/memory.norm(dim=1)
        np.testing.assert_allclose(actual[step, :, 2], error, atol=1e-6)
        np.testing.assert_allclose(actual[step, :, 8], .35, atol=1e-6)


def test_resume_nested_prefixes_and_manifest_binding(tmp_path):
    cfg = fixture_config(tmp_path)
    output = tmp_path/'out'
    recall.run(cfg, output, max_tasks=1)
    shard = next((output/'tasks').glob('*/batch_00000000.npz'))
    old = shard.stat().st_mtime_ns
    rows = recall.run(cfg, output)
    assert all(row['complete'] for row in rows)
    assert all(row['tested_rows'] == row['n'] for row in rows)
    assert shard.stat().st_mtime_ns == old
    assert len(rows) == 6*3  # 4 exact tasks and 2 additional noisy tasks
    _, order, tasks = recall.prepare(cfg, output)
    with np.load(output/'nested_order.npz') as saved:
        np.testing.assert_array_equal(saved['pool_rows'], order)
    assert len({recall.task_key(t) for t in tasks}) == len(tasks)
    changed = deepcopy(cfg); changed['noise_seed'] += 1
    with pytest.raises(ValueError, match='different inputs'):
        recall.run(changed, output)
    # Recompute one missing shard, preserving all other checkpoints.
    shard.unlink()
    again = recall.run(cfg, output)
    assert shard.exists()
    assert rows == again


def test_missing_labels_and_corrupt_shard(tmp_path):
    cfg = fixture_config(tmp_path)
    source = tmp_path/'no_labels.npz'
    np.savez_compressed(source, embeddings=np.eye(12, 64, dtype=np.float32))
    cfg.update(source=str(source), sizes=[10], noisy_sizes=[], extra_banks={})
    output = tmp_path/'out'
    rows = recall.run(cfg, output)
    assert all(row['top1_class'] is None and row['true_class_mass'] is None for row in rows)
    shard = next((output/'tasks').glob('*/batch_00000000.npz'))
    np.savez_compressed(shard, metrics=np.zeros((1, 1, 1)))
    with pytest.raises(ValueError, match='Invalid checkpoint'):
        recall.summarize(output)


def test_refuse_oversized_pool_and_invalid_center(tmp_path):
    cfg = fixture_config(tmp_path)
    cfg['sizes'] = [55000]
    cfg['noisy_sizes'] = []
    with pytest.raises(ValueError, match='exceeds'):
        recall.prepare(cfg, tmp_path/'out')
    with pytest.raises(ValueError, match='degenerate'):
        recall.transform(torch.zeros(2, 3), torch.zeros(3), 'cosine')
    source = tmp_path/'wrong_center.npz'
    np.savez_compressed(source, embeddings=np.ones((40, 64), dtype=np.float32), center=np.zeros(64))
    cfg.update(source=str(source), sizes=[10])
    with pytest.raises(ValueError, match='center differs'):
        recall.prepare(cfg, tmp_path/'wrong')


def test_centered_cue_uses_uniform_attention():
    memory = torch.tensor([[1., 0.], [-1., 0.]])
    zero = torch.zeros(1, 2)
    metrics = recall.recall_batch(memory, None, torch.zeros(2), 'centered_cosine', 2.,
                                 zero, torch.tensor([0]), zero, 0., 3, 1e-3)
    np.testing.assert_allclose(metrics[:, :, 1], .5)
    np.testing.assert_allclose(metrics[:, :, 5], np.log(2), atol=1e-6)


def test_standalone_notebook_all_cells(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use('Agg')
    cfg = fixture_config(tmp_path)
    banks = tmp_path/'banks'; banks.mkdir()
    pool = recall.load_bank(cfg['source'])
    for method in ('kmeans', 'herding', 'kcenter', 'kmedoids'):
        np.savez_compressed(banks/f'{method}_k8.npz', values=pool['values'][:10],
                            labels=pool['labels'][:10], source_ids=np.arange(10))
    nb = nbformat.read(ROOT/'frozen_memory_recall.ipynb', as_version=4)
    nbformat.validate(nb)
    namespace = {'__name__': '__main__'}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('FROZEN_RECALL_PROFILE', 'full')
    monkeypatch.setenv('FROZEN_RECALL_SOURCE', str(tmp_path))
    monkeypatch.setenv('FROZEN_RECALL_OUTPUT', str(tmp_path/'run'))
    for cell in nb.cells:
        if cell.cell_type != 'code':
            continue
        ast.parse(cell.source)
        source = cell.source
        if 'config' in cell.metadata.get('tags', []):
            source = source.replace('[10, 40, 100, 256, 1000, 4000, 10000, 25000, 55000]', '[10, 40]')
            source = source.replace('[1000, 10000, 55000]', '[40]')
        exec(compile(source, '<notebook-cell>', 'exec'), namespace)
    assert namespace['complete']['complete'].all()
    assert set(namespace['complete'].bank) == {'original', 'kmeans', 'herding', 'kcenter', 'kmedoids'}
    assert (tmp_path/'run/full/summary.csv').exists()
    assert (tmp_path/'run/full/exact_centered_cosine.png').exists()
    embedded = namespace['RUNTIME_SOURCE']
    assert embedded == (ROOT/'runtime/frozen_recall.py').read_text(encoding='utf8')


def test_bundled_exports_and_server_launcher(tmp_path):
    import hashlib
    import json
    bundle = ROOT/'recall_assets/smoke_seed_0'
    provenance = json.loads((bundle/'provenance.json').read_text(encoding='utf8'))
    assert provenance['profile'] == 'smoke_v2'
    model_metadata = json.loads((bundle/'model.json').read_text(encoding='utf8'))
    assert provenance['epochs'] == model_metadata['selected_epoch'] == 5
    for name, expected in provenance['files_sha256'].items():
        assert hashlib.sha256((bundle/name).read_bytes()).hexdigest() == expected
    assert recall.load_bank(bundle/'embeddings.npz')['values'].shape == (320, 64)
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    result = subprocess.run([sys.executable, str(ROOT/'run_frozen_recall.py'),
                             '--pilot-only', '--device', 'cpu', '--output', str(tmp_path/'results')],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr
    assert 'SMOKE TEST ONLY' in result.stdout
    assert (tmp_path/'results/pilot/summary.csv').exists()
