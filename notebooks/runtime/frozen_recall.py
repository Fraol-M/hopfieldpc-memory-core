"""Batched, restartable stored-pattern recall. No training or bank selection."""
from pathlib import Path
import csv
import hashlib
import json
import math
import os
import platform
import time

import numpy as np
import torch
import torch.nn.functional as F

VERSION = 1
METRICS = ('top1_row', 'target_weight', 'relative_l2', 'cosine_to_target',
           'within_tolerance', 'entropy', 'top1_class', 'true_class_mass',
           'cue_relative_l2')
SCORES = ('centered_cosine', 'cosine', 'dot')


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')
    os.replace(temp, path)


def atomic_npz(path, **arrays):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    os.replace(temp, path)


def load_bank(path, value_key='embeddings'):
    """Read numeric NPZ only; labels are optional, IDs default to row numbers."""
    with np.load(path, allow_pickle=False) as a:
        values = np.array(a[value_key], dtype=np.float32, order='C', copy=True)
        labels = a['labels'].copy() if 'labels' in a else None
        ids = a['source_ids'].copy() if 'source_ids' in a else np.arange(len(values))
        center = a['center'].copy() if 'center' in a else None
    if values.ndim != 2 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError('Expected a nonempty finite [N,D] embedding matrix')
    if ids.shape != (len(values),) or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError('source_ids must be a one-dimensional integer array')
    if labels is not None and (labels.shape != (len(values),) or
                              not np.issubdtype(labels.dtype, np.integer)):
        raise ValueError('labels must be a one-dimensional integer array')
    if center is not None and (center.shape != (values.shape[1],) or not np.isfinite(center).all()):
        raise ValueError('center must be a finite [D] vector')
    return dict(values=values, labels=labels, source_ids=ids, center=center)


def make_tasks(config, pool_count):
    sizes = config['sizes']
    if not sizes or sizes != sorted(set(sizes)) or any(type(n) is not int or n < 1 for n in sizes):
        raise ValueError('sizes must be distinct increasing positive integers')
    if sizes[-1] > pool_count:
        raise ValueError(f'N={sizes[-1]} exceeds the available {pool_count} rows; change sizes explicitly')
    tasks = []
    for n in sizes:
        for score in config['scores']:
            for beta in config['exact_betas']:
                tasks.append(dict(bank='original', n=n, score=score, beta=float(beta), noise=0.))
            if n in config['noisy_sizes']:
                for beta in config['noisy_betas']:
                    for noise in config['noise_levels']:
                        tasks.append(dict(bank='original', n=n, score=score, beta=float(beta), noise=float(noise)))
    for name, spec in config.get('extra_banks', {}).items():
        bank = load_bank(spec['path'], spec.get('value_key', 'values'))
        for score in config['scores']:
            for beta in config['exact_betas']:
                tasks.append(dict(bank=name, n=len(bank['values']), score=score, beta=float(beta), noise=0.))
            for beta in config['noisy_betas']:
                for noise in config['noise_levels']:
                    tasks.append(dict(bank=name, n=len(bank['values']), score=score, beta=float(beta), noise=float(noise)))
    unique = {json.dumps(t, sort_keys=True): t for t in tasks}
    return list(unique.values())


def task_key(task):
    return hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest()[:20]


def transform(values, center, score, *, require_nonzero=True):
    if score == 'dot':
        return values
    x = values - center if score == 'centered_cosine' else values
    if require_nonzero and (x.norm(dim=1) <= 1e-8).any():
        raise ValueError(f'{score} has a zero/degenerate vector; choose a different score explicitly')
    return F.normalize(x, dim=1, eps=1e-8)


def noise_directions(count, dim, seed):
    """A fixed direction per canonical pool row; independent of bank N and method."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((count, dim)).astype(np.float32)
    z /= np.linalg.norm(z, axis=1, keepdims=True).clip(1e-12)
    return z


@torch.inference_mode()
def recall_batch(memory, labels, center, score, beta, clean, target_rows,
                 directions, noise, reads, tolerance):
    """Metrics of each read's attention and returned original-value mixture."""
    keys = transform(memory, center, score)
    clean_norm = clean.norm(dim=1).clamp_min(1e-12)
    query = clean + noise * clean_norm[:, None] * directions
    cue_error = (query - clean).norm(dim=1) / clean_norm
    batch = torch.arange(len(clean), device=memory.device)
    out = []
    for _ in range(reads):
        # As in the existing runtime, a cue at the center normalizes to zero
        # and receives uniform attention. Degenerate MEMORY keys still fail.
        weights = torch.softmax(beta * (transform(query, center, score, require_nonzero=False) @ keys.T), dim=1)
        top = weights.argmax(dim=1)  # ties resolve to the first row
        result = weights @ memory  # always ORIGINAL stored values, never normalized keys
        relative_l2 = (result - clean).norm(dim=1) / clean_norm
        cosine = F.cosine_similarity(result, clean, dim=1)
        if labels is None:
            class_top = class_mass = torch.full_like(relative_l2, float('nan'))
        else:
            target_labels = labels[target_rows]
            class_top = (labels[top] == target_labels).float()
            class_mass = (weights * (labels[None, :] == target_labels[:, None])).sum(dim=1)
        # Clamp only log argument so exact zero probabilities contribute zero.
        entropy = -(weights * weights.clamp_min(1e-30).log()).sum(dim=1)
        metrics = torch.stack(((top == target_rows).float(), weights[batch, target_rows],
                               relative_l2, cosine, (relative_l2 <= tolerance).float(),
                               entropy, class_top, class_mass, cue_error), dim=1)
        if not torch.isfinite(metrics[:, :6]).all():
            raise FloatingPointError('Nonfinite recall result; inspect score scale and input values')
        out.append(metrics.cpu().numpy())
        query = result
    return np.stack(out)


def _validate(config):
    if not config['scores'] or any(s not in SCORES for s in config['scores']):
        raise ValueError(f'scores must be selected from {SCORES}')
    for key in ('exact_betas', 'noisy_betas'):
        if not config[key] or any(not math.isfinite(b) or b <= 0 for b in config[key]):
            raise ValueError(f'{key} must contain positive finite values')
    if any(not math.isfinite(s) or s < 0 for s in config['noise_levels']):
        raise ValueError('Noise levels must be finite and nonnegative')
    for key in ('batch_size', 'reads'):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if not math.isfinite(config['tolerance']) or config['tolerance'] <= 0:
        raise ValueError('tolerance must be positive and finite')
    names = config.get('extra_banks', {})
    if 'original' in names or any(not name or not all(c.isalnum() or c == '_' for c in name) for name in names):
        raise ValueError('Use unique alphanumeric/underscore extra-bank names, excluding original')
    if not set(config['noisy_sizes']).issubset(config['sizes']):
        raise ValueError('noisy_sizes must be included in sizes')


def prepare(config, output):
    _validate(config)
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    pool = load_bank(config['source'], config.get('value_key', 'embeddings'))
    if len(np.unique(pool['source_ids'])) != len(pool['values']):
        raise ValueError('Original pool must have unique source IDs (centroids belong in extra_banks)')
    if (pool['values'].astype(np.float64)**2).sum(axis=1).min() <= 1e-20:
        raise ValueError('Zero-norm pool rows make relative noise/reconstruction ambiguous')
    if config.get('expected_dim') is not None and pool['values'].shape[1] != config['expected_dim']:
        raise ValueError('Embedding dimension does not match expected_dim')
    mean = pool['values'].astype(np.float64).mean(0).astype(np.float32)
    if pool['center'] is not None and not np.allclose(pool['center'], mean, rtol=1e-5, atol=1e-6):
        raise ValueError('Exported center differs from the full input pool mean')
    files = {'original': file_hash(config['source'])}
    for name, spec in config.get('extra_banks', {}).items():
        bank = load_bank(spec['path'], spec.get('value_key', 'values'))
        if bank['values'].shape[1] != pool['values'].shape[1]:
            raise ValueError(f'{name} has a different embedding dimension')
        if (bank['values'].astype(np.float64)**2).sum(axis=1).min() <= 1e-20:
            raise ValueError(f'{name} has a zero-norm row')
        files[name] = file_hash(spec['path'])
    tasks = make_tasks(config, len(pool['values']))
    manifest = dict(version=VERSION, config=config, input_sha256=files,
                    runtime_sha256=file_hash(__file__), metrics=list(METRICS),
                    noise_definition='q=x+sigma*norm(x)*unit_gaussian_direction',
                    center_policy='exported pool center, else full pool mean; fixed across N',
                    row_identity='bank row; argmax ties choose first row',
                    numpy=np.__version__, torch=torch.__version__, python=platform.python_version())
    path = output/'manifest.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf8')) != manifest:
            raise ValueError('Output belongs to different inputs, code, config or software. Choose a new output folder.')
    else:
        atomic_json(path, manifest)
    # Canonicalize by source ID before seeded permutation. Prefixes are nested.
    canonical = np.argsort(pool['source_ids'], kind='stable')
    order = canonical[np.random.default_rng(config['seed']).permutation(len(canonical))]
    permutation = output/'nested_order.npz'
    if permutation.exists():
        with np.load(permutation, allow_pickle=False) as a:
            if not np.array_equal(a['pool_rows'], order) or not np.array_equal(a['source_ids'], pool['source_ids'][order]):
                raise ValueError('Saved nested order is inconsistent')
    else:
        atomic_npz(permutation, pool_rows=order, source_ids=pool['source_ids'][order])
    return pool, order, tasks


def _read_shard(path, reads, count):
    with np.load(path, allow_pickle=False) as a:
        v = a['metrics'].copy()
    if v.shape != (reads, count, len(METRICS)) or not np.isfinite(v[:, :, :6]).all():
        raise ValueError(f'Invalid checkpoint: {path}')
    return v


def summarize(output):
    output = Path(output)
    manifest = json.loads((output/'manifest.json').read_text(encoding='utf8'))
    cfg = manifest['config']
    rows = []
    for path in sorted((output/'tasks').glob('*/task.json')):
        info = json.loads(path.read_text(encoding='utf8'))
        task = info['task']; n = task['n']
        sums = np.zeros((cfg['reads'], len(METRICS)), dtype=np.float64)
        counts = np.zeros_like(sums)
        seen = 0
        for start in range(0, n, cfg['batch_size']):
            shard = path.parent/f'batch_{start:08d}.npz'
            if not shard.exists():
                continue
            count = min(cfg['batch_size'], n-start)
            v = _read_shard(shard, cfg['reads'], count)
            sums += np.nansum(v, axis=1, dtype=np.float64)
            counts += np.isfinite(v).sum(axis=1)
            seen += count
        for step in range(cfg['reads']):
            means = np.divide(sums[step], counts[step], out=np.full(len(METRICS), np.nan), where=counts[step] > 0)
            row = dict(**task, read=step+1, tested_rows=seen, complete=seen == n,
                       **{name: float(v) if np.isfinite(v) else None for name, v in zip(METRICS, means)})
            rows.append(row)
    if rows:
        tmp = output/'summary.csv.tmp'
        with tmp.open('w', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        os.replace(tmp, output/'summary.csv')
    return rows


def run(config, output, *, max_tasks=None):
    """Resume atomic per-query-batch shards; max_tasks supports a timed pilot."""
    pool, order, tasks = prepare(config, output)
    output = Path(output).expanduser().resolve()
    device = torch.device(config['device'] if config['device'] != 'auto' else
                          'cuda' if torch.cuda.is_available() else 'cpu')
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    environment = dict(device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None)
    env_path = output/'execution_device.json'
    if env_path.exists() and json.loads(env_path.read_text()) != environment:
        raise ValueError('Resume requires the same execution device; choose a new output for another device')
    atomic_json(env_path, environment)
    center_np = pool['center'] if pool['center'] is not None else pool['values'].astype(np.float64).mean(0).astype(np.float32)
    center = torch.tensor(center_np, device=device)
    all_directions = noise_directions(len(pool['values']), pool['values'].shape[1], config['noise_seed'])
    print(f'{device}: {len(tasks)} unique tasks; {len(pool["values"]):,} pool rows. Every bank row is queried.', flush=True)
    print('Estimated total query-memory pairs across all reads:',
          f'{sum(t["n"]**2 * config["reads"] for t in tasks):,}', flush=True)
    for index, task in enumerate(tasks[:max_tasks] if max_tasks is not None else tasks):
        root = output/'tasks'/task_key(task); root.mkdir(parents=True, exist_ok=True)
        metadata = dict(task=task)
        if (root/'task.json').exists() and json.loads((root/'task.json').read_text()) != metadata:
            raise ValueError('Task metadata mismatch')
        atomic_json(root/'task.json', metadata)
        n = task['n']
        starts = list(range(0, n, config['batch_size']))
        if all((root/f'batch_{start:08d}.npz').exists() for start in starts):
            print(f'[{index+1}/{len(tasks)}] saved: {task}', flush=True)
            continue
        if task['bank'] == 'original':
            positions = order[:n]
            bank = dict(values=pool['values'][positions],
                        labels=None if pool['labels'] is None else pool['labels'][positions])
            directions = all_directions[positions]
        else:
            spec = config['extra_banks'][task['bank']]
            bank = load_bank(spec['path'], spec.get('value_key', 'values'))
            directions = noise_directions(n, pool['values'].shape[1], config['noise_seed'])
        memory = torch.tensor(bank['values'], device=device)
        labels = None if bank['labels'] is None else torch.tensor(bank['labels'], device=device)
        # Fail on degenerate score keys before writing any batch results.
        transform(memory, center, task['score'])
        if device.type == 'cuda': torch.cuda.synchronize()
        started = time.perf_counter(); new_rows = 0
        for start in starts:
            stop = min(start+config['batch_size'], n)
            shard = root/f'batch_{start:08d}.npz'
            if shard.exists():
                _read_shard(shard, config['reads'], stop-start)
                continue
            targets = torch.arange(start, stop, device=device)
            metrics = recall_batch(memory, labels, center, task['score'], task['beta'],
                                   memory[start:stop], targets,
                                   torch.tensor(directions[start:stop], device=device),
                                   task['noise'], config['reads'], config['tolerance'])
            atomic_npz(shard, metrics=metrics, bank_rows=np.arange(start, stop))
            new_rows += stop-start
            if (start // config['batch_size']) % 20 == 0:
                print(f'  {task["bank"]} N={n} beta={task["beta"]} noise={task["noise"]}: {stop}/{n}', flush=True)
        if device.type == 'cuda': torch.cuda.synchronize()
        atomic_json(root/'last_execution.json', dict(new_rows=new_rows, wall_seconds=time.perf_counter()-started))
        print(f'[{index+1}/{len(tasks)}] complete: {task}', flush=True)
        summarize(output)
    return summarize(output)
