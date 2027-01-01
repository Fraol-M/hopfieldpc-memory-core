"""Phase 1. Frozen, one-placement-at-a-time memory classification and portable exports."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'notebooks'))
from prepare_full_experiment import conditions, prepare  # also sets reference paths and CUDA environment

import numpy as np
import torch

from benchmarks.datasets import DATASETS, build_dataset_model
from benchmarks.placements import DIMS, LAYERS, bank_path
from fh_common import (METHODS, atomic_json, atomic_npz, digest, file_hash,
                       implementation_identity, make_config, seed_everything, state_hash)
from fh_pipeline import split_indices
from hopfieldpc.bundles import FORMAT, LAYER_FORMAT, arrays, import_bundle, pack_bundle, validate_bundle
from layer_banks import build_layer, select
from layer_evaluation import evaluate, latency, materialize, prototype_recall

RELEASE = 'trained-memory-20261229'
REPO = 'Fraol-M/hopfieldpc-memory-core'
K = 8
TABLES = ('accuracy', 'construction', 'recall', 'training_history')


def saved_input(root, key, seed, fetch):
    checksums = json.loads(Path(__file__).with_name('phase1_inputs.json').read_text())
    name = next(n for n in checksums if n.startswith(key+'_') and n.endswith(f'_seed{seed}.zip'))
    paths = (root/key/'portable'/name, root/name)
    for path in paths:
        if path.is_file():
            if file_hash(path) != checksums[name]:
                raise ValueError(f'Prior bundle does not match {RELEASE}: {path}')
            return path
    if not fetch:
        raise FileNotFoundError(f'Missing {name} in {root}. Use --fetch-missing to get it from the fork.')
    if not shutil.which('gh'):
        raise RuntimeError(f'Need GitHub CLI on PATH to download {name}, or copy it to {root}')
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        print(f'Downloading {name} from {REPO}', flush=True)
        subprocess.run(['gh', 'release', 'download', RELEASE, '--repo', REPO,
                        '--pattern', name, '--dir', tmp], check=True)
        downloaded = Path(tmp)/name
        if file_hash(downloaded) != checksums[name]:
            raise ValueError(f'Unexpected release file {name}')
        downloaded.replace(root/name)
    return root/name


def make_base(args, key, seed):
    """Only KMNIST is new in production. Smoke models live in their own tree."""
    if key != 'kmnist' and not args.smoke:
        raise ValueError('Refusing to retrain a previously trained dataset')
    root = args.output_root/'base'/key/f'seed_{seed}'
    pointer = root/'portable_bundles.json'
    if not pointer.exists():
        prepare(root, args.data_dir, dataset=key, device=args.device, seeds=[seed],
                epochs=1 if args.smoke else 20, smoke=args.smoke, resume='latest')
    packages = json.loads(pointer.read_text())['packages']
    if len(packages) != 1:
        raise ValueError(f'Expected one package in {pointer}')
    return Path(packages[0])


def load_source(folder, key, seed, smoke):
    meta = validate_bundle(folder)
    cfg = meta['config']
    expected = ('smoke_v2', 1, 320) if smoke else ('server_v1', 20, 55000)
    if (meta['format'] != FORMAT or key != meta['dataset_key'] or seed != meta['seed']
            or (cfg['profile'], cfg['epochs'], meta['training_embeddings']) != expected
            or cfg['main_capacity'] != K or cfg['main_beta'] != 20. or seed not in cfg['seeds']):
        raise ValueError('Wrong dataset, seed, model profile, capacity or beta in source bundle')
    model = build_dataset_model(seed, key)
    model.load_state_dict(torch.load(folder/'weights.pt', map_location='cpu', weights_only=True))
    model.eval().requires_grad_(False)
    if state_hash(model) != meta['model_sha256']:
        raise ValueError('Model tensor hash does not match the trained checkpoint')
    train = arrays(folder/'embeddings.npz')
    p = arrays(folder/'pixels.npz')

    def pixels(name):
        x = torch.from_numpy(p[name])
        x = x.float()/255 if x.dtype == torch.uint8 else x.float()
        if tuple(x.shape[1:]) != (1,28,28) or not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError('Invalid bundled pixels')
        return x

    train_x, test_x = pixels('train_images'), pixels('test_images')
    y, labels = torch.from_numpy(p['train_labels']), torch.from_numpy(p['test_labels'])
    ids = split_indices((train_x, y, test_x, labels), cfg, seed)
    if (not np.array_equal(ids['train'].numpy(), train['source_ids'])
            or not np.array_equal(y[ids['train']].numpy(), train['labels'])
            or train['embeddings'].shape != (expected[2], 64)
            or not np.allclose(train['center'], train['embeddings'].mean(0, dtype=np.float64), atol=1e-6)):
        raise ValueError('Source features, training split or labels do not match')
    with torch.inference_mode():
        sample = model.encoder(train_x[ids['train'][:64]])
        # Export was produced on CUDA. Allow small CPU/CUDA convolution differences.
        if not torch.allclose(sample, torch.from_numpy(train['embeddings'][:64]), atol=.01, rtol=.001):
            raise ValueError('Frozen model does not reproduce the original training features')
    print(f'Verified {key} seed {seed} | {meta["model_sha256"][:12]} | {len(train["labels"])} training rows', flush=True)
    return meta, model, train, train_x, test_x[ids['test']], labels[ids['test']].numpy()


def read_csv(path):
    with path.open(newline='', encoding='utf8') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    tmp = path.with_suffix('.pending')
    with tmp.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


@torch.inference_mode()
def check_device(device):
    """Exercise device-specific operations before starting the long job."""
    from benchmarks.placements import features, classify, read
    model = build_dataset_model(0, 'mnist').eval().requires_grad_(False).to(device)
    rng = torch.Generator().manual_seed(0)
    batch = torch.rand(2, 1, 28, 28, generator=rng).to(device)
    cfg = make_config('smoke_v2')
    banks = {}
    for layer in LAYERS:
        sample = torch.rand(80, DIMS[layer], generator=rng)
        banks[layer] = {}
        for method in METHODS:
            values, _, _ = select(sample[:16].to(device), method, 0, cfg)
            assert values.shape == (K, DIMS[layer])
            banks[layer][method] = dict(values=sample.numpy(), center=sample.mean(0).numpy(),
                                        labels=np.repeat(np.arange(10), K))
    for (layer, method), (values, center, keys, _) in materialize(banks, device).items():
        query = features(model, batch, layer)
        output, _ = read(query, values, center, 20., keys=keys)
        if not torch.isfinite(classify(model, output, layer)).all():
            raise FloatingPointError(f'Device check failed at {layer}/{method}')
    print(f'Device check passed on {device} for all 12 paths.', flush=True)


def protocol(args):
    files = [Path(__file__), ROOT/'benchmarks/placements.py', ROOT/'notebooks/prepare_full_experiment.py',
             ROOT/'notebooks/phase1_inputs.json']
    files += [ROOT/'notebooks/runtime'/s for s in ('layer_banks.py', 'layer_evaluation.py', 'frozen_recall.py')]
    return dict(phase=1, layers=DIMS, methods=list(METHODS), k=K, beta=20., steps=1,
                device=args.device, smoke=args.smoke, conditions=[list(a) for a in conditions()],
                sources={p.name: file_hash(p) for p in files}, implementation=implementation_identity(),
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if args.device == 'cuda' else None,
                dataset_keys=args.datasets, seeds=args.seeds)


def run_seed(args, key, seed, source, run_id):
    device = torch.device(args.device)
    work = args.output_root/'work'/key/f'seed_{seed}'
    target = args.output_root/'portable'/f'phase1_{key}_seed{seed}.zip'
    folder = import_bundle(source, work/'inputs')
    meta, model, train, train_x, test_x, labels = load_source(folder, key, seed, args.smoke)
    if args.check_only:
        return
    identity = digest([run_id, file_hash(source)])
    progress = work/'source.json'
    if progress.exists() and json.loads(progress.read_text())['identity'] != identity:
        raise ValueError(f'Changed inputs for {work}. Use a fresh output root.')
    atomic_json(progress, dict(identity=identity, input=source.name, model=meta['model_sha256']))
    done = work/'complete.json'
    if done.exists():
        marker = json.loads(done.read_text())
        if marker['identity'] != identity or file_hash(target) != marker['sha256']:
            raise ValueError(f'Completed package changed: {target}')
        for name, checksum in marker['tables'].items():
            if checksum != file_hash(work/name):
                raise ValueError(f'Changed results: {work/name}')
        print(f'Already complete: {target.name}', flush=True)
        return work, target

    cfg = meta['config']
    model.to(device)
    print(f'Frozen {key}, seed {seed}. Reusing all four L8 banks.', flush=True)
    banks = {'L8': {}}
    for method in METHODS:
        b = arrays(folder/bank_path('L8', method))
        banks['L8'][method] = dict(**b, center=train['center'])
    costs = [dict(seed=seed, layer='L8', method=r['method'], k=K, dim=64,
                  construction_seconds=float(r['construction_seconds']),
                  incremental_peak_rss_bytes=int(r['incremental_peak_rss_bytes']),
                  gpu_peak_extra_bytes=0, prototype_vector_bytes=int(r['prototype_vector_bytes']),
                  build_source='original-cpu') for r in read_csv(folder/'construction.csv')]
    if len(costs) != 4 or {c['method'] for c in costs} != set(METHODS):
        raise ValueError('Missing late bank cost records')
    for layer in ('L5', 'L1'):
        banks[layer], metrics = build_layer(model, train_x, train, layer, seed, cfg, device, work/layer)
        costs.extend(metrics)

    with torch.inference_mode():
        times = latency(model, banks, test_x, cfg['main_beta'], device)
        for row in costs:
            row.update(latency_ms=times[row['layer'], row['method']], direct_ms=times['none', 'direct'])
        accuracy = evaluate(model, banks, test_x, labels, seed, cfg, device, conditions())
        recall = prototype_recall(banks, seed, device)
    if state_hash(model) != meta['model_sha256']:
        raise AssertionError('Evaluation changed the frozen checkpoint')
    if len(accuracy) != 13*len(conditions()) or len(recall) != 324:
        raise AssertionError('Partial evaluation')
    write_csv(work/'accuracy.csv', accuracy)
    write_csv(work/'construction.csv', costs)
    write_csv(work/'recall.csv', recall)
    shutil.copyfile(folder/'training_history.csv', work/'training_history.csv')
    with tempfile.TemporaryDirectory(dir=work) as stage:
        stage = Path(stage)
        (stage/'banks').mkdir()
        for name in ['weights.pt', 'pixels.npz', 'embeddings.npz', *(bank_path('L8', m) for m in METHODS)]:
            shutil.copyfile(folder/name, stage/name)
        for layer in ('L1', 'L5'):
            for method in METHODS:
                atomic_npz(stage/bank_path(layer, method), **banks[layer][method])
        for name in TABLES:
            shutil.copyfile(work/f'{name}.csv', stage/f'{name}.csv')
        manifest = dict(meta, format=LAYER_FORMAT, phase=1, layers=DIMS,
                        phase1_protocol=run_id, input_sha256=file_hash(source),
                        evaluation='One replacement read per path, train-mean centered cosine',
                        recall='Each method queries its own 80 prototypes. Relative Gaussian noise, seed 1729.')
        pack_bundle(stage, target, manifest)
    atomic_json(done, dict(identity=identity, sha256=file_hash(target),
                           tables={f'{t}.csv': file_hash(work/f'{t}.csv') for t in TABLES}))
    print(f'OFFLINE QUERY BUNDLE: {target}', flush=True)
    return work, target

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', choices=list(DATASETS), nargs='+', default=list(DATASETS))
    parser.add_argument('--seeds', type=int, nargs='+', choices=[0, 1, 2])
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    parser.add_argument('--reuse-root', type=Path, default=ROOT/'reports/full_memory')
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--fetch-missing', action='store_true', help='Use gh to fetch missing prior bundles from the fork')
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--check-only', action='store_true', help='Validate previous bundles without building or training')
    checks.add_argument('--smoke', action='store_true', help='Isolated 320-image pipeline test, seed 0, one epoch')
    args = parser.parse_args()
    args.seeds = args.seeds or ([0] if args.smoke else [0, 1, 2])
    if args.smoke and args.seeds != [0]:
        parser.error('The smoke profile uses seed 0 only')
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.datasets)) != len(args.datasets):
        parser.error('Datasets and seeds must be distinct')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Specify --device cpu for a CPU check.')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_everything(0, 4)
    args.output_root = (args.output_root or ROOT/'reports'/('phase1_smoke' if args.smoke else 'phase1')).resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    config = protocol(args)
    manifest = args.output_root/'protocol.json'
    if not args.check_only:
        # A separately launched experiment with identical settings must stay
        # distinct when the desktop finds sibling seed packages.
        previous = json.loads(manifest.read_text()) if manifest.is_file() else None
        config['experiment_id'] = previous['experiment_id'] if previous else uuid.uuid4().hex
        if previous and previous != config:
            raise ValueError('Protocol, datasets, seeds or software changed. Use a new --output-root.')
        atomic_json(manifest, config)
    run_id = digest(config)
    inputs = {}
    # Fail before expensive work if any requested original seed is missing.
    for key in args.datasets:
        if key != 'kmnist' and not args.smoke:
            for seed in args.seeds:
                inputs[key, seed] = saved_input(args.reuse_root, key, seed, args.fetch_missing)
    if args.check_only:
        check_device(torch.device(args.device))
        for (key, seed), source in inputs.items():
            run_seed(args, key, seed, source, run_id)
        print(f'Checked {len(inputs)} previous models. No training started.')
        return
    results = {name: [] for name in TABLES}
    packages = {}
    for key in args.datasets:
        for seed in args.seeds:
            source = inputs.get((key, seed)) or make_base(args, key, seed)
            work, target = run_seed(args, key, seed, source, run_id)
            packages[target.name] = file_hash(target)
            for name in TABLES:
                results[name].extend(dict(dataset=key, **row) for row in read_csv(work/f'{name}.csv'))
                write_csv(args.output_root/f'{name}.csv', results[name])
            if args.device == 'cuda':
                torch.cuda.empty_cache()
    atomic_json(args.output_root/'complete.json', dict(protocol=run_id, bundles=packages,
                banks=len(results['construction']), csv_sha256={name: file_hash(args.output_root/f'{name}.csv') for name in TABLES}))
    print(f'PHASE 1 COMPLETE | {len(packages)} models | {len(results["construction"])} banks | {args.output_root}')


if __name__ == '__main__':
    main()
