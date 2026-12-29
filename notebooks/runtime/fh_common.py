"""Shared contracts for the self-contained fixed-memory notebook runtime."""
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import uuid

import numpy as np
import torch
import torch.nn.functional as F

REFERENCE_ROOT = Path(os.environ['FH_REFERENCE_ROOT']).resolve()
sys.path.insert(0, str(REFERENCE_ROOT))
sys.path.insert(0, str(REFERENCE_ROOT / 'src'))
from benchmarks.mnist_baseline import (
    build_baseline_net, corrupt_images, corruption_seed, encode, environment_info,
    load_mnist, make_splits, robust_auc,
)
from benchmarks.mnist_prototype_retrieval import kmeans
from hopfieldpc.functional import hopfield_retrieve

METHODS = ('kmeans', 'herding', 'kcenter', 'kmedoids')
FAMILIES = ('gaussian', 'salt_pepper', 'occlusion')
GRIDS = {'gaussian': [0., .1, .2, .3, .5, .7, 1.],
         'salt_pepper': [0., .05, .1, .2, .3, .4],
         'occlusion': [0, 7, 10, 14]}
COVERAGE_LEVELS = [('clean', 0.), ('gaussian', .4), ('salt_pepper', .15), ('occlusion', 10)]
EPSILON = 1e-8
PROFILES = ('full_v2_5ep', 'baseline_v1_3ep', 'smoke_v2', 'server_v1')


def is_smoke(cfg):
    return cfg['profile'] == 'smoke_v2'


def profile_label(cfg):
    label = 'SMOKE TEST - execution check only' if is_smoke(cfg) else 'MNIST fixed Hopfield'
    return f"{label} | {cfg['profile']} | {cfg['epochs']} clean epoch(s)"


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def array_hash(*values):
    h = hashlib.sha256()
    for v in values:
        a = v.detach().cpu().contiguous().numpy() if isinstance(v, torch.Tensor) else np.ascontiguousarray(v)
        h.update(str(a.shape).encode()); h.update(str(a.dtype).encode()); h.update(a.tobytes())
    return h.hexdigest()


def state_hash(model):
    return digest({k: array_hash(v) for k, v in sorted(model.state_dict().items())})


def implementation_identity():
    here = Path(__file__).parent
    runtime = {p.name: file_hash(p) for p in sorted(here.glob('fh_*.py'))}
    reference_paths = ['benchmarks/mnist_baseline.py', 'benchmarks/mnist_prototype_retrieval.py', 'benchmarks/datasets.py']
    reference_paths += [str(p.relative_to(REFERENCE_ROOT)).replace('\\', '/')
                        for p in sorted((REFERENCE_ROOT / 'src/hopfieldpc').glob('*.py'))]
    reference = {p: file_hash(REFERENCE_ROOT / p) for p in reference_paths}
    try:
        reference_commit = subprocess.check_output(['git','-C',str(REFERENCE_ROOT),'rev-parse','HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        reference_commit = None
    versions = {p: importlib.metadata.version(p) for p in
                ('torch', 'torchvision', 'numpy', 'scipy', 'kmedoids', 'matplotlib', 'pandas', 'psutil')}
    return {'runtime_sha256': digest(runtime), 'runtime_files': runtime,
            'reference_sha256': digest(reference), 'reference_files': reference,
            'reference_commit': reference_commit,
            'versions': versions, 'python': platform.python_version()}


def seed_everything(seed, threads):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_config(profile='full_v2_5ep'):
    # Old names retain their old epoch meaning, but resolve to explicit identities.
    profile = {'full':'baseline_v1_3ep', 'smoke':'smoke_v2'}.get(profile, profile)
    if profile not in PROFILES:
        raise ValueError(f'profile must be one of {PROFILES}')
    smoke = profile == 'smoke_v2'
    return dict(profile=profile, seeds=[0] if smoke else [0, 1, 2],
                epochs=1 if smoke else 3 if profile=='baseline_v1_3ep' else 20 if profile=='server_v1' else 5, learning_rate=.001,
                batch_size=128, eval_batch_size=256, threads=4, builder_threads=1,
                capacities=[1, 4, 8, 16], main_capacity=8, main_beta=20.,
                betas=[5., 20., 50., 100.], num_classes=10,
                train_per_class=32 if smoke else None,
                val_per_class=8 if smoke else None,
                test_per_class=10 if smoke else None,
                val_size=5000, builder_timeout_seconds=3600,
                kmeans_iterations=25, medoid_max_iter=100, medoid_restarts=1,
                device='auto', epsilon=EPSILON, protocol_version=2,
                diagnostic_seed=0, diagnostic_digit=0, diagnostic_test_index=0,
                diagnostic_noise_kind='gaussian', diagnostic_noise_level=.5)


def validate_config(cfg):
    expected = set(make_config())
    if set(cfg) != expected:
        raise ValueError(f'Unknown or missing configuration keys: {set(cfg) ^ expected}')
    if cfg['profile'] not in PROFILES or cfg['device'] not in ('auto', 'cpu', 'cuda'):
        raise ValueError('Invalid profile or device')
    for key in ('epochs', 'batch_size', 'eval_batch_size', 'threads', 'builder_threads', 'num_classes',
                'builder_timeout_seconds', 'kmeans_iterations', 'medoid_max_iter', 'medoid_restarts', 'val_size'):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('learning_rate', 'main_beta', 'epsilon'):
        x = cfg[key]
        if isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) or x <= 0:
            raise ValueError(f'{key} must be positive and finite')
    for key in ('seeds', 'capacities', 'betas'):
        xs = cfg[key]
        if not isinstance(xs, list) or not xs or len(set(xs)) != len(xs):
            raise ValueError(f'{key} must be a nonempty unique list')
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in xs):
            raise ValueError(f'Invalid {key}')
    if any(type(x) is not int or x < 0 for x in cfg['seeds']):
        raise ValueError('Seeds must be nonnegative integers')
    if any(type(x) is not int or x < 1 for x in cfg['capacities']) or any(x <= 0 for x in cfg['betas']):
        raise ValueError('Capacities and beta must be positive')
    if cfg['main_capacity'] not in cfg['capacities'] or cfg['main_beta'] not in cfg['betas']:
        raise ValueError('Main settings must be in the ablation grids')
    if type(cfg['main_capacity']) is not int or cfg['medoid_restarts'] != 1:
        raise ValueError('Use an integer main capacity and the declared single medoid restart')
    for key in ('train_per_class', 'val_per_class', 'test_per_class'):
        if cfg[key] is not None and (type(cfg[key]) is not int or cfg[key] < 1):
            raise ValueError(f'Invalid {key}')
    if cfg['protocol_version'] != 2 or type(cfg['protocol_version']) is not int:
        raise ValueError('Unsupported notebook protocol version')
    if type(cfg['diagnostic_seed']) is not int or cfg['diagnostic_seed'] not in cfg['seeds']:
        raise ValueError('Diagnostic seed must belong to the declared seeds')
    if type(cfg['diagnostic_digit']) is not int or not 0 <= cfg['diagnostic_digit'] < cfg['num_classes']:
        raise ValueError('Invalid diagnostic digit')
    if type(cfg['diagnostic_test_index']) is not int or cfg['diagnostic_test_index'] < 0:
        raise ValueError('Invalid diagnostic test index')
    if (cfg['diagnostic_noise_kind'] not in FAMILIES or
            cfg['diagnostic_noise_level'] not in GRIDS[cfg['diagnostic_noise_kind']] or
            cfg['diagnostic_noise_level'] == 0):
        raise ValueError('Diagnostic corruption must be a declared nonzero test condition')
    if cfg['profile'] == 'server_v1':
        if any(cfg[k] is not None for k in ('train_per_class','val_per_class','test_per_class')) or cfg['val_size'] != 5000:
            raise ValueError('Server research runs require the full 55,000/5,000/10,000 split')
    elif not is_smoke(cfg):
        required = make_config(cfg['profile'])
        # A modified research protocol must receive a distinct profile, rather than a false full label.
        for key in ('seeds', 'epochs', 'learning_rate', 'batch_size', 'capacities', 'betas',
                    'main_capacity', 'main_beta', 'num_classes', 'train_per_class',
                    'val_per_class', 'test_per_class', 'val_size'):
            if cfg[key] != required[key]:
                raise ValueError(f'Full profile must follow the declared {cfg["profile"]} protocol: {key}')
    return cfg


def finite(x, name):
    if not torch.isfinite(x).all():
        raise FloatingPointError(f'Nonfinite {name}')


def validate_bank(values, labels, center, k, classes=10, epsilon=EPSILON):
    if values.ndim != 2 or len(values) != classes * k or values.dtype != torch.float32:
        raise ValueError('Invalid prototype shape/count/dtype')
    if labels.shape != (len(values),) or center.shape != (values.shape[1],):
        raise ValueError('Invalid label/center shape')
    if labels.dtype != torch.int64 or not torch.equal(torch.bincount(labels, minlength=classes), torch.full((classes,), k)):
        raise ValueError('Every class must have exactly the requested number of prototypes')
    finite(values, 'bank'); finite(center, 'center')
    norms = (values - center).norm(dim=1)
    if not torch.isfinite(norms).all() or (norms <= epsilon).any():
        raise FloatingPointError('Degenerate centered prototype; no substitute bank is allowed')


@torch.no_grad()
def retrieve(queries, values, center, beta, epsilon=EPSILON, *, return_attention=False):
    if queries.ndim != 2 or values.ndim != 2 or queries.shape[1] != values.shape[1]:
        raise ValueError('Query and memory must be [N,D] with matching dimensions')
    if center.shape != (queries.shape[1],):
        raise ValueError('Center must be [D]')
    if isinstance(beta, bool) or not math.isfinite(float(beta)) or beta <= 0:
        raise ValueError('beta must be positive and finite')
    finite(queries, 'query'); finite(values, 'memory'); finite(center, 'center')
    if ((values-center).norm(dim=1) <= epsilon).any():
        raise FloatingPointError('Degenerate memory')
    q = F.normalize(queries-center, dim=1, eps=epsilon)
    m = F.normalize(values-center, dim=1, eps=epsilon)
    _, weights = hopfield_retrieve(q, m, beta=float(beta), normalize=False)
    result = weights @ values
    finite(result, 'retrieval'); finite(weights, 'attention')
    return (result, weights) if return_attention else result


@torch.no_grad()
def predict(model, embeddings, device, batch_size, bank=None, beta=None, epsilon=EPSILON,
            *, return_class_attention=False):
    model.eval()
    values = center = None
    if bank is not None:
        values, center = bank['values'].to(device), bank['center'].to(device)
    if return_class_attention and bank is None:
        raise ValueError('Attention diagnostics require a memory bank')
    chunks, attention_chunks = [], []
    if return_class_attention:
        routing = F.one_hot(bank['labels'].to(device), num_classes=int(bank['labels'].max())+1).to(values.dtype)
    for start in range(0, len(embeddings), batch_size):
        q = embeddings[start:start+batch_size].to(device)
        if return_class_attention:
            h, weights = retrieve(q, values, center, beta, epsilon, return_attention=True)
            attention_chunks.append((weights @ routing).cpu().numpy())
        else:
            h = q if bank is None else retrieve(q, values, center, beta, epsilon)
        logits = model.head(h)
        finite(logits, 'classifier logits')
        chunks.append(logits.argmax(1).cpu().numpy().astype(np.int16))
    predictions = np.concatenate(chunks)
    return (predictions, np.concatenate(attention_chunks)) if return_class_attention else predictions


def paired_metrics(predictions, direct, labels):
    predictions, direct, labels = map(np.asarray, (predictions, direct, labels))
    if labels.ndim != 1 or predictions.shape != labels.shape or direct.shape != labels.shape or len(labels) == 0:
        raise ValueError('Matching nonempty prediction/label vectors required')
    a, d = predictions == labels, direct == labels
    helped, harmed = int((a & ~d).sum()), int((d & ~a).sum())
    acc, base = int(a.sum())/len(a), int(d.sum())/len(d)
    assert abs((acc-base)-(helped-harmed)/len(a)) < 1e-12
    return dict(accuracy=acc, correct=int(a.sum()), evaluated=len(a), helped=helped, harmed=harmed,
                both_correct=int((a & d).sum()), both_wrong=int((~a & ~d).sum()),
                delta_vs_direct=acc-base)


@torch.no_grad()
def coverage(queries, targets, bank, batch_size=256, epsilon=EPSILON):
    result = []
    for start in range(0, len(queries), batch_size):
        q = F.normalize(queries[start:start+batch_size]-bank['center'], dim=1, eps=epsilon)
        distances = (1-q @ F.normalize(bank['values']-bank['center'], dim=1, eps=epsilon).T).clamp(0, 2)
        same = targets[start:start+batch_size, None] == bank['labels'][None]
        nearest = distances.masked_fill(~same, float('inf')).min(1).values
        finite(nearest, 'coverage')
        result.append(nearest)
    return float(torch.cat(result).double().mean())
