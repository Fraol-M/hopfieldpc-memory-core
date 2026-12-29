"""Download-free explorer tests against real frozen inference and saved artifacts."""
import importlib
import json
from pathlib import Path
import shutil
import sys

import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pytest
import torch

from test_fixed_hopfield_notebook import (ROOT, runtime, threads, analysis_cached_run,
                                          sweep_runtime)
from test_stepwise_recovery import extensions, paired_source


@pytest.fixture(scope='module')
def explorer_module(runtime, sweep_runtime):
    notebook = nbformat.read(ROOT/'notebooks/fixed_hopfield_explorer.ipynb', as_version=4)
    cell = next(c for c in notebook.cells if 'explorer-module' in c.metadata.get('tags', []))
    body = cell.source.split('\n', 1)[1]
    assert body == (ROOT/'notebooks/runtime/fixed_memory_explorer.py').read_text(encoding='utf8')
    folder = Path(runtime['common'].__file__).parent
    (folder/'fixed_memory_explorer.py').write_text(body, encoding='utf8')
    module = importlib.import_module('fixed_memory_explorer')
    yield module
    sys.modules.pop('fixed_memory_explorer', None)


@pytest.fixture(scope='module')
def explorer_source(runtime, paired_source, tmp_path_factory):
    # The recovery fixture intentionally retains historical synthetic predictions
    # while replacing its query encodings. Build matching exports for this test.
    original, data = paired_source
    source = tmp_path_factory.mktemp('explorer-source')/'source'
    shutil.copytree(original, source)
    c = runtime['common']
    with torch.no_grad():
        for seed in (0, 1, 2):
            root = source/f'seed_{seed}'
            model = c.build_baseline_net(seed).eval().requires_grad_(False)
            model.load_state_dict(torch.load(root/'model.pt', weights_only=True)['model'])
            ids = runtime['pipeline']._load_npz(root/'split_ids.npz')
            center = runtime['pipeline']._load_npz(root/'embeddings.npz')['center']
            for kind, level in [('clean', 0.), ('gaussian', .1)]:
                z = torch.from_numpy(runtime['pipeline']._load_npz(root/f'queries/test_{kind}_{level:g}.npz')['embeddings'])
                predictions = dict(source_ids=ids['test'], labels=data[3][ids['test']].numpy(),
                                   direct=c.predict(model, z, 'cpu', 256))
                for method in c.METHODS:
                    for k in (1, 4, 8, 16):
                        bank = runtime['pipeline']._load_npz(root/f'banks/{method}_k{k}.npz')
                        bank = {key: torch.from_numpy(bank[key]) for key in ('values', 'labels')}
                        bank['center'] = torch.from_numpy(center)
                        predictions[f'{method}_k{k}_beta20'] = c.predict(model, z, 'cpu', 256, bank, 20.)
                c.atomic_npz(root/f'predictions/{kind}_{level:g}.npz', **predictions)
            meta = json.loads((root/'evaluation.json').read_text())
            meta['files'] = {name: c.file_hash(root/name) for name in meta['files']}
            c.atomic_json(root/'evaluation.json', meta)
    return source, data


@pytest.fixture(scope='module')
def comparison(sweep_runtime, explorer_source, tmp_path_factory):
    source, data = explorer_source
    config = dict(betas=[20.], gaussian_sigmas=[0., .1], steps=[1, 2], capacity=8)
    sweep = sweep_runtime.FixedMemorySweep(source, '.', config, device='cpu',
        allow_smoke=True, data=data, output_root=tmp_path_factory.mktemp('explorer-comparison'))
    return sweep.run()


def test_notebook_is_read_only_and_original_outputs_are_preserved():
    notebook = nbformat.read(ROOT/'notebooks/fixed_hopfield_explorer.ipynb', as_version=4)
    nbformat.validate(notebook)
    assert all(not c.get('outputs') for c in notebook.cells)
    tags = {t for c in notebook.cells for t in c.metadata.get('tags', [])}
    assert {'explorer-module', 'explorer-launch', 'explorer-paths'} <= tags
    assert not {'sweep-run', 'recovery-run', 'train'} & tags
    comparison = nbformat.read(ROOT/'notebooks/fixed_hopfield_prototype_comparison.ipynb', as_version=4)
    original = nbformat.read(ROOT/'notebooks/fixed_hopfield_retrieval_analysis.ipynb', as_version=4)
    assert comparison.cells[1:35] == original.cells[1:35]


def test_outcomes_and_confusions_have_known_counts(explorer_module):
    m = explorer_module
    labels, direct, prediction = [0, 1, 2, 3], [0, 2, 2, 4], [1, 1, 2, 4]
    assert np.flatnonzero(m.outcome_mask(labels, direct, prediction, 'helped')).tolist() == [1]
    assert np.flatnonzero(m.outcome_mask(labels, direct, prediction, 'harmed')).tolist() == [0]
    assert np.flatnonzero(m.outcome_mask(labels, direct, prediction, 'both wrong')).tolist() == [3]
    assert m.outcome_mask(labels, direct, prediction, digit=2).sum() == 1
    confusion = m.confusion_counts(labels, prediction)
    assert confusion.sum() == 4 and confusion.trace() == 2
    assert confusion[0, 1] == 1 and confusion[3, 4] == 1


def test_predictions_attention_and_noise_pairing_are_read_only(
        explorer_module, runtime, explorer_source, comparison, monkeypatch):
    source, data = explorer_source
    c = runtime['common']
    before = {str(p.relative_to(source)): c.file_hash(p) for p in source.rglob('*') if p.is_file()}

    def forbidden(*args, **kwargs):
        raise AssertionError('The explorer must not train, build banks or prepare sweep outputs')

    monkeypatch.setattr(torch.optim.Adam, 'step', forbidden)
    monkeypatch.setattr(runtime['pipeline'], 'build_bank', forbidden)
    monkeypatch.setattr(explorer_module.FixedMemorySweep, '_prepare', forbidden)
    explorer = explorer_module.MemoryExplorer(source, '.', comparison['root'],
                                               allow_smoke=True, data=data)
    assert len(explorer.rows) > 0
    predictions = explorer.predictions(0, 'gaussian', .1, 8, 20., 2)
    for method in c.METHODS:
        saved = comparison['per_seed']
        expected = saved[(saved.seed == 0) & (saved.sigma == .1) & (saved.method == method) & (saved.steps == 2)].iloc[0]
        assert (predictions[method] == predictions['labels']).mean() == pytest.approx(expected.accuracy)
    example = explorer.example(0, 'gaussian', .1, 8, 20., 2, digit=3)
    index = int(np.flatnonzero(predictions['source_ids'] == example['source_id'])[0])
    ids = predictions['source_ids']
    expected_images = c.corrupt_images(data[2][ids], 'gaussian', .1,
        torch.Generator().manual_seed(c.corruption_seed(0, 'gaussian', .1, stream=0)))
    np.testing.assert_array_equal(example['noisy'], expected_images[index].numpy())
    assert example['label'] == 3
    for method in c.METHODS:
        detail = example['methods'][method]
        assert detail['prediction'] == predictions[method][index]
        assert detail['class_attention'].sum() == pytest.approx(1., abs=1e-6)
        assert all(v['proxy'] == (method == 'kmeans') for v in detail['memories'])
        assert all(v['source_id'] in explorer._prepared['ids']['train'] for v in detail['memories'])
    fig = explorer_module.plot_example(example)
    assert len(fig.axes) == 18  # two inputs + four attention panels + twelve memories
    plt.close(fig)
    clean = explorer.example(0, 'clean', 0., 8, 20., 1)
    np.testing.assert_array_equal(clean['clean'], clean['noisy'])
    pca = explorer.geometry(0, 8, 3)
    assert pca['representatives'].shape == (4, 8, 2)
    # Confusion/example calls must not create caches or modify model/source files.
    after = {str(p.relative_to(source)): c.file_hash(p) for p in source.rglob('*') if p.is_file()}
    assert before == after


def test_missing_or_unrun_settings_do_not_trigger_inference(
        explorer_module, explorer_source):
    source, data = explorer_source
    explorer = explorer_module.MemoryExplorer(source, '.', allow_smoke=True, data=data)
    with pytest.raises(explorer_module.Unavailable, match='not part'):
        explorer.predictions(0, 'gaussian', .1, 4, 50., 2)
    with pytest.raises(explorer_module.Unavailable, match='No saved embeddings'):
        explorer.predictions(0, 'gaussian', .999, 8, 20., 1)
    with pytest.raises(explorer_module.Unavailable, match='No examples match'):
        explorer.example(0, 'clean', 0., 8, 20., 1, digit=99)


def test_export_tampering_is_rejected(explorer_module, runtime, explorer_source, comparison, tmp_path):
    source, data = explorer_source
    root = tmp_path/'bad-comparison'; root.mkdir()
    (root/'manifest.json').write_text((comparison['root']/'manifest.json').read_text(), encoding='utf8')
    (root/'per_seed.csv').write_text('seed,accuracy\n0,1.0\n', encoding='utf8')
    with pytest.raises(ValueError, match='Export checksum mismatch'):
        explorer_module.MemoryExplorer(source, '.', root, allow_smoke=True, data=data)


def test_widget_button_renders_views(explorer_module, explorer_source, comparison, capsys):
    pytest.importorskip('ipywidgets')
    source, data = explorer_source
    explorer = explorer_module.MemoryExplorer(source, '.', comparison['root'], allow_smoke=True, data=data)
    ui = explorer_module.launch_explorer(explorer)
    for view in ['Overview', 'Confusions', 'Examples', 'Geometry', 'Capacity', 'Beta', 'Steps']:
        ui['view'].value = view
        ui['render'](None)
        output = capsys.readouterr().out
        assert 'Cannot display safely' not in output, output
        assert 'Unavailable:' not in output, output
