"""Phase 1 checks require the server dependencies. No dataset downloads or CUDA needed."""
import csv
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.datasets import DATASETS, build_dataset_model
from benchmarks.placements import DIMS, LAYERS, bank_path, classify, features, read
from dashboard.portable import PortableService
from hopfieldpc.bundles import FORMAT, METHODS, import_bundle, pack_bundle, validate_bundle


@pytest.fixture(scope='module', autouse=True)
def workflow():
    # The original notebook tests install their own snapshot of fh_* at runtime.
    # Keep the server module search path and imports local to these tests.
    original_path, original_modules = sys.path[:], set(sys.modules)
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('FH_REFERENCE_ROOT', str(Path(__file__).resolve().parents[2]))
        patch.setenv('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        try:
            from notebooks import run_multilayer
            yield run_multilayer
        finally:
            torch.set_num_threads(previous)
            sys.path[:] = original_path
            for name in set(sys.modules) - original_modules:
                if name.startswith('fh_') or name in ('layer_banks', 'layer_evaluation',
                        'prepare_full_experiment', 'frozen_recall', 'notebooks.run_multilayer'):
                    sys.modules.pop(name)


@pytest.mark.parametrize('key', DATASETS)
def test_split_rejoins_original_classifier(key):
    model = build_dataset_model(2, key).eval().requires_grad_(False)
    x = torch.rand(5, 1, 28, 28)
    direct = model(x)[0]
    for layer in LAYERS:
        z = features(model, x, layer)
        assert z.shape == (5, DIMS[layer])
        torch.testing.assert_close(classify(model, z, layer), direct)
    with pytest.raises(ValueError):
        classify(model, z, 'L1')


@pytest.mark.parametrize('method', METHODS)
def test_class_selection_matches_reference(method):
    from fh_builders import select_class
    from fh_common import make_config
    from layer_banks import select
    cfg = make_config('smoke_v2')
    x = torch.randn(65, 25, generator=torch.Generator().manual_seed(13))
    v, ids, proxy = select(x, method, 1, cfg)
    ref, ref_ids, _ = select_class(x.numpy(), 8, method, 1)
    np.testing.assert_allclose(ref, v.numpy(), atol=1e-6)
    assert np.array_equal(ids, ref_ids)
    if method == 'kmeans':
        assert torch.equal(proxy, torch.cdist(v, x).argmin(1))
    else:
        assert torch.equal(proxy, ids)


def test_real_release_is_required(tmp_path, workflow):
    with pytest.raises(FileNotFoundError, match='Missing mnist'):
        workflow.saved_input(tmp_path, 'mnist', 0, False)
    with pytest.raises(ValueError, match='retrain'):
        workflow.make_base(SimpleNamespace(smoke=False), 'fashion-mnist', 0)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA is unavailable'))])
def test_device_preflight(device, workflow):
    workflow.check_device(torch.device(device))


def test_layer_report_pools_only_complete_matching_seeds(tmp_path, workflow):
    from itertools import product
    from dashboard.recall import layer_report
    from hopfieldpc.bundles import LAYER_FORMAT, sha
    from fh_common import atomic_json

    def install(seed, protocol):
        folder = tmp_path/f'model-{seed}'
        folder.mkdir(exist_ok=True)
        rows = [dict(model_seed=seed, layer='L5', bank=method, n=80, score='centered_cosine',
                     beta=beta, noise=noise, read=step, top1_row=.5, relative_l2=.1*seed)
                for method, beta, noise, step in product(METHODS, (20., 100., 200.), (0., .15, .35), (1, 2, 3))]
        workflow.write_csv(folder/'recall.csv', rows)
        m = dict(seed=seed, format=LAYER_FORMAT, config={'profile': 'server_v1'},
                 dataset='KMNIST', dataset_key='kmnist', phase1_protocol=protocol,
                 files={'recall.csv': {'sha256': sha(folder/'recall.csv')}})
        atomic_json(folder/'bundle.json', m)
        return folder, m

    folder, m = install(0, 'A')
    install(1, 'A')
    install(2, 'B')
    assert layer_report(folder, m, 'L5').seeds == (0,)
    other, _ = install(2, 'A')
    report = layer_report(folder, m, 'L5')
    assert report.seeds == (0, 1, 2)
    summary = report.summary(prototypes=True, noise=.15, size=80, beta=100., average=True)
    np.testing.assert_allclose(summary.error, .1)
    np.testing.assert_allclose(summary.error_sd, .1)
    (other/'recall.csv').write_bytes(b'bad')
    assert layer_report(folder, m, 'L5').seeds == (0,)


def source_archive(root, workflow):
    from fh_builders import build_bank
    from fh_common import make_config, state_hash
    from fh_pipeline import split_indices
    cfg = make_config('smoke_v2')
    spec = DATASETS['kmnist']
    model = build_dataset_model(0, 'kmnist').eval().requires_grad_(False)
    rng = torch.Generator().manual_seed(111)
    x = torch.randint(256, (400, 1, 28, 28), dtype=torch.uint8, generator=rng)
    y = torch.arange(10).repeat_interleave(40)
    q = torch.randint(256, (100, 1, 28, 28), dtype=torch.uint8, generator=rng)
    labels = torch.arange(10).repeat_interleave(10)
    ids = split_indices((x,y,q,labels), cfg, 0)
    train = ids['train']
    z = model.encoder(x[train].float()/255).numpy()
    base = root/'base'
    (base/'banks').mkdir(parents=True)
    torch.save(model.state_dict(), base/'weights.pt')
    np.savez(base/'pixels.npz', train_images=x.numpy(), train_labels=y.numpy(),
             test_images=q.numpy(), test_labels=labels.numpy())
    np.savez(base/'embeddings.npz', embeddings=z, labels=y[train].numpy(),
             source_ids=train.numpy(), center=z.mean(0, dtype=np.float64).astype(np.float32))
    costs = []
    for method in METHODS:
        bank = build_bank(z, y[train].numpy(), train.numpy(), method, 8, 0)
        bank.pop('class_records')
        bank['preview_source_ids'] = (np.concatenate([train[y[train]==c][:8] for c in range(10)])
                                      if method == 'kmeans' else bank['source_ids'])
        np.savez(base/bank_path('L8', method), **bank)
        costs.append(dict(method=method,construction_seconds=1.,incremental_peak_rss_bytes=1,
                          prototype_vector_bytes=80*64*4))
    workflow.write_csv(base/'construction.csv', costs)
    workflow.write_csv(base/'training_history.csv', [dict(seed=0, epoch=1, direct_loss=2., clean_val_accuracy=.1)])
    m = dict(format=FORMAT, architecture='cnn-28x28-64-v1', config=cfg, dataset_key='kmnist',
             class_names=spec['classes'], dataset=spec['name'], normalization=spec['normalization'],
             seed=0, training_embeddings=320, model_sha256=state_hash(model))
    return pack_bundle(base, root/'source.zip', m), int(ids['test'][0])


def test_server_to_desktop_and_resume(tmp_path, monkeypatch, workflow):
    archive, image_id = source_archive(tmp_path, workflow)
    args = SimpleNamespace(smoke=True, output_root=tmp_path, device='cpu', check_only=False)
    # Keep one fixed cue to compare all paths without training or downloading.
    monkeypatch.setattr(workflow, 'conditions', lambda: [('clean', 0.)])
    work, target = workflow.run_seed(args, 'kmnist', 0, archive, 'fixture')
    destination = import_bundle(target, tmp_path/'installed')
    service = PortableService(destination, allow_smoke=True)
    assert service.multilayer and len(service.rows)==13 and len(service.costs())==12
    assert len(service.table('recall.csv')) == 324
    preview = service.preview_query(index=image_id)
    result = service.query_layers(preview, 0, 8, 20., 1)
    assert len(result['layers']) == 3
    for layer in LAYERS:
        assert len(service.metrics(service.settings[0], layer=layer)) == 5
        summary = service.recall(layer).summary(prototypes=True, noise=.15, size=80,
                                               beta=200., average=False)
        assert len(summary) == 12
        selected = service.query_layers(preview, 0, 8, 20., 1, layer)
        assert selected['query_vector'].shape == (DIMS[layer],)
        q = torch.from_numpy(selected['query_vector']).unsqueeze(0)
        for method in METHODS:
            bank = service.memory_bank(0, 8, method, layer)
            values = torch.from_numpy(bank['values'])
            h, weights = read(q, values, torch.from_numpy(bank['center']), 20.)
            expected = classify(service.model, h, layer).softmax(1)[0]
            detail = result['layers'][layer]['methods'][method]
            assert np.allclose(detail['probabilities'], expected.numpy())
            np.testing.assert_allclose(detail['retrieved_vector'], selected['methods'][method]['retrieved_vector'])
            assert detail['top_index'] == int(weights.argmax())
            assert bank['images'].shape == (80,1,28,28)
    with (work/'accuracy.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == 13
    monkeypatch.setattr(workflow,'build_layer',lambda *a: pytest.fail('reconstructed a completed bank'))
    assert workflow.run_seed(args, 'kmnist', 0, archive, 'fixture') == (work, target)
    with pytest.raises(ValueError,match='Changed inputs'):
        workflow.run_seed(args, 'kmnist', 0, archive, 'other')
    (destination/bank_path('L1','herding')).write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='checksum'):
        validate_bundle(destination)
