"""Checksum-verified portable inference bundles; no training or downloads on load."""
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import zipfile

import numpy as np
import torch

METHODS = ('kmeans', 'herding', 'kcenter', 'kmedoids')
FORMAT = 'hopfield-query-bundle-v1'
LAYER_FORMAT = 'hopfield-query-bundle-v2'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key:data[key].copy() for key in data.files}


def array_signature(*values):
    h = hashlib.sha256()
    for value in values:
        a = value.detach().cpu().contiguous().numpy() if isinstance(value, torch.Tensor) else np.ascontiguousarray(value)
        h.update(str(a.shape).encode()); h.update(str(a.dtype).encode()); h.update(memoryview(a).cast('B'))
    return h.hexdigest()


def relative(name):
    p = PurePosixPath(name)
    if not name or p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:
        raise ValueError('Unsafe artifact path')
    return Path(*p.parts)


def validate_bundle(folder):
    from benchmarks.datasets import DATASETS, dataset_key
    folder = Path(folder).resolve()
    m = json.loads((folder/'bundle.json').read_text(encoding='utf8'))
    if m.get('format') not in (FORMAT, LAYER_FORMAT) or m.get('architecture') != 'cnn-28x28-64-v1':
        raise ValueError('Unsupported query bundle format/architecture')
    spec = DATASETS[dataset_key(m['dataset_key'])]
    if m['class_names'] != spec['classes'] or m['normalization'] != spec['normalization']:
        raise ValueError('Dataset labels or preprocessing do not match this model contract')
    required = {'weights.pt', 'pixels.npz', 'embeddings.npz'} | {f'banks/{method}.npz' for method in METHODS}
    if m['format'] == LAYER_FORMAT:
        from benchmarks.placements import DIMS, bank_path
        if m.get('layers') != DIMS or m.get('phase') != 1:
            raise ValueError('Incompatible layer metadata')
        required.update(bank_path(layer, method) for layer in DIMS for method in METHODS)
        required.update(['accuracy.csv', 'construction.csv', 'training_history.csv', 'recall.csv'])
    if not required.issubset(m['files']): raise ValueError('Incomplete inference bundle')
    for name, info in m['files'].items():
        path = folder/relative(name)
        if path.is_symlink() or not path.resolve().is_relative_to(folder) or not path.is_file():
            raise ValueError(f'Missing or unsafe artifact: {name}')
        if path.stat().st_size != info['bytes'] or sha(path) != info['sha256']:
            raise ValueError(f'Artifact checksum mismatch: {name}')
    return m


def pack_bundle(folder, target, metadata):
    """Seal a fresh directory with a hash for each file, then publish atomically."""
    folder, target = Path(folder), Path(target)
    files = {p.relative_to(folder).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
             for p in folder.rglob('*') if p.is_file() and p != folder/'bundle.json'}
    (folder/'bundle.json').write_text(json.dumps(dict(metadata, files=files), indent=2,
                                                allow_nan=False), encoding='utf8')
    validate_bundle(folder)
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix('.pending')
    with zipfile.ZipFile(pending, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for name in [*files, 'bundle.json']:
            archive.write(folder/name, name)
    pending.replace(target)
    return target


def _verify_stage(path):
    m = json.loads(path.read_text(encoding='utf8'))
    for name, expected in m['files'].items():
        target = path.parent/relative(name)
        if sha(target) != expected: raise ValueError(f'Corrupt source stage: {target}')
    return m


def export_bundle(run, seed, output, *, data=None):
    """Copy a matched frozen model/bank set; include pixels for offline previews."""
    from benchmarks.datasets import DATASETS, dataset_key, build_dataset_model
    run, output = Path(run).resolve(), Path(output).resolve()
    source = json.loads((run/'manifest.json').read_text(encoding='utf8'))
    if source['status'] not in ('source_ready', 'complete'):
        raise ValueError('Finish training, construction and evaluation before export')
    cfg = source['protocol']['config']
    if seed not in cfg['seeds']: raise ValueError('Seed was not trained')
    declared = source['protocol'].get('dataset_key', source['protocol'].get('dataset','MNIST'))
    key = dataset_key('mnist' if declared == 'synthetic_fixture' else declared)
    spec = DATASETS[key]
    if source['protocol'].get('preprocessing', spec['normalization']) != spec['normalization']:
        raise ValueError('Training normalization differs from the exported model contract')
    base = run/f'seed_{seed}'
    model_meta = _verify_stage(base/'model.json')
    embedding_meta = _verify_stage(base/'embeddings.json')
    if embedding_meta['model_sha256'] != model_meta['model_sha256']:
        raise ValueError('Features belong to a different checkpoint')
    train = arrays(base/'embeddings.npz')
    if data is None:
        raise ValueError('Pass the verified dataset tensors used by this run to export offline previews')
    x, y, test_x, test_y = data
    if array_signature(*data) != source['protocol']['data_sha256']:
        raise ValueError('Export pixels differ from the dataset used to train this checkpoint')
    ids = train['source_ids']
    if not np.array_equal(np.asarray(y)[ids], train['labels']): raise ValueError('Training pixel IDs/labels mismatch')
    def pixel_array(tensor):
        tensor = torch.as_tensor(tensor).cpu()
        quantized = tensor.mul(255).round().to(torch.uint8)
        return quantized.numpy() if torch.equal(quantized.float().div(255), tensor) else tensor.numpy()
    output.mkdir(parents=True, exist_ok=True)
    stem = f'{key}_{run.name}_seed{seed}'
    with tempfile.TemporaryDirectory(prefix='bundle-export-', dir=output) as temporary:
        folder = Path(temporary)
        state = torch.load(base/'model.pt', map_location='cpu', weights_only=True)
        architecture_check = build_dataset_model(seed, key)
        architecture_check.load_state_dict(state['model'], strict=True)
        del architecture_check
        torch.save(state['model'], folder/'weights.pt')
        np.savez_compressed(folder/'embeddings.npz', **train)
        np.savez_compressed(folder/'pixels.npz', train_images=pixel_array(x), train_labels=np.asarray(y),
                            test_images=pixel_array(test_x), test_labels=np.asarray(test_y))
        (folder/'banks').mkdir()
        for method in METHODS:
            _verify_stage(base/f'banks/{method}_k8.json')
            bank = arrays(base/f'banks/{method}_k8.npz')
            preview_ids = bank['source_ids'].copy()
            if method == 'kmeans':
                for i, (vector, label) in enumerate(zip(bank['values'], bank['labels'])):
                    positions = np.flatnonzero(train['labels'] == label)
                    nearest = positions[np.linalg.norm(train['embeddings'][positions]-vector, axis=1).argmin()]
                    preview_ids[i] = ids[nearest]
            else:
                lookup = {int(source_id):i for i, source_id in enumerate(ids)}
                positions = np.array([lookup[int(v)] for v in bank['source_ids']])
                if not np.array_equal(bank['values'], train['embeddings'][positions]):
                    raise ValueError('Exemplar values do not match their source embeddings')
            np.savez_compressed(folder/f'banks/{method}.npz', **bank, preview_source_ids=preview_ids)
        for name in ('accuracy.csv', 'construction.csv', 'training_history.csv'):
            if (run/name).exists():
                with (run/name).open(newline='', encoding='utf8') as stream:
                    reader = csv.DictReader(stream); names = reader.fieldnames
                    rows = [row for row in reader if int(row['seed']) == seed]
                with (folder/name).open('w', newline='', encoding='utf8') as stream:
                    writer = csv.DictWriter(stream, fieldnames=names); writer.writeheader(); writer.writerows(rows)
        m = dict(format=FORMAT, architecture='cnn-28x28-64-v1', dataset_key=key, dataset=spec['name'],
                 class_names=spec['classes'], normalization=spec['normalization'], seed=seed,
                 config=cfg, training_embeddings=len(ids), source_manifest_sha256=sha(run/'manifest.json'),
                 model_sha256=model_meta['model_sha256'], source_run=run.name,
                 validation_accuracy=model_meta['history'][-1]['clean_val_accuracy'],
                 minimum_validation_accuracy=source.get('minimum_validation_accuracy',0.),
                 purpose='Offline frozen inference; no optimizer, training, or downloads required')
        return pack_bundle(folder, output/(stem+'.zip'), m)


def import_bundle(archive_path, destination):
    """Extract only declared regular files, verify, and install without overwrites."""
    destination = Path(destination).resolve(); destination.mkdir(parents=True, exist_ok=True)
    archive_path = Path(archive_path).resolve()
    with zipfile.ZipFile(archive_path) as archive:
        entries = archive.infolist()
        if len({entry.filename for entry in entries}) != len(entries): raise ValueError('Duplicate archive members')
        if sum(entry.file_size for entry in entries) > 2*1024**3: raise ValueError('Bundle exceeds 2 GiB unpacked limit')
        if archive.getinfo('bundle.json').file_size > 1024**2: raise ValueError('Oversized artifact manifest')
        m = json.loads(archive.read('bundle.json'))
        allowed = set(m['files']) | {'bundle.json'}
        if {e.filename for e in entries} != allowed: raise ValueError('Archive members differ from manifest')
        target = destination/(archive_path.stem+'_'+sha(archive_path)[:10])
        if target.exists(): validate_bundle(target); return target
        temporary = Path(tempfile.mkdtemp(prefix='.import-', dir=destination))
        try:
            for entry in entries:
                path = temporary/relative(entry.filename)
                if stat.S_ISLNK(entry.external_attr >> 16) or entry.is_dir(): raise ValueError('Only regular artifact files are allowed')
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as src, path.open('wb') as dst: shutil.copyfileobj(src, dst)
            validate_bundle(temporary)
            temporary.rename(target)
        finally:
            if temporary.exists() and temporary.resolve().is_relative_to(destination): shutil.rmtree(temporary)
    return target
