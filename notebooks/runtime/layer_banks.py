"""Full-pool banks with one class resident at a time and resumable class shards."""
import json
import threading
import time
from contextlib import contextmanager

import kmedoids
import numpy as np
import psutil
import torch

from benchmarks.mnist_prototype_retrieval import kmeans
from benchmarks.placements import DIMS, features
from fh_common import METHODS, atomic_json, atomic_npz, file_hash
from hopfieldpc.bundles import arrays


@contextmanager
def measure(device):
    """Peak extra RSS sampled during selection, plus allocator peak on CUDA."""
    process = psutil.Process()
    baseline = process.memory_info().rss
    samples = [baseline]
    stop = threading.Event()

    def sample():
        while not stop.wait(.01):
            samples[0] = max(samples[0], process.memory_info().rss)

    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        initial = torch.cuda.memory_allocated(device)
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    result = {}
    try:
        start = time.perf_counter()
        yield result
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        result['construction_seconds'] = time.perf_counter() - start
    finally:
        stop.set()
        thread.join()
    result['incremental_peak_rss_bytes'] = max(samples[0], process.memory_info().rss) - baseline
    result['gpu_peak_extra_bytes'] = (torch.cuda.max_memory_allocated(device) - initial
                                      if device.type == 'cuda' else 0)


def distances(x):
    """Euclidean distances in double precision. Avoid an n by n by d tensor."""
    distances = x @ x.T
    norms = distances.diagonal().clone()
    distances.mul_(-2).add_(norms[:, None]).add_(norms[None, :]).clamp_min_(0).sqrt_()
    distances.fill_diagonal_(0)
    return distances.cpu().numpy()


def select(x, method, seed, cfg):
    """Same raw Euclidean objectives as fh_builders.select_class, on the chosen device."""
    k = cfg['main_capacity']
    if len(x) < k or not torch.isfinite(x).all():
        raise ValueError('Need finite features and at least k candidates per class')
    if method == 'kmeans':
        centers = kmeans(x, k, generator=torch.Generator(device=x.device).manual_seed(seed),
                         iters=cfg['kmeans_iterations'])
        proxies = torch.cdist(centers, x).argmin(1)
        return centers, torch.full_like(proxies, -1), proxies

    work = x.double()
    if method == 'kmedoids':
        result = kmedoids.fasterpam(distances(work), k, max_iter=cfg['medoid_max_iter'],
                                     init='random', random_state=seed, n_cpu=1)
        idx = torch.as_tensor(np.asarray(result.medoids, dtype=np.int64), device=x.device)
    elif method in ('herding', 'kcenter'):
        # ||x - target||^2 = ||x||^2 - 2 x.target + ||target||^2.
        # Keep only n distances, even when the feature map has 25,088 values.
        norm = work.norm(dim=1).square()
        mean = work.mean(0)
        total = torch.zeros_like(mean)
        chosen = torch.zeros(len(work), device=x.device, dtype=torch.bool)
        nearest = torch.full_like(norm, torch.inf)
        picks = []
        for step in range(k):
            if method == 'herding' or step == 0:
                target = (step + 1) * mean - total
                scores = norm - 2 * (work @ target)
                pick = scores.masked_fill(chosen, torch.inf).argmin()
            else:
                pick = nearest.masked_fill(chosen, -torch.inf).argmax()
            picks.append(pick)
            chosen[pick] = True
            if method == 'herding':
                total += work[pick]
            else:
                nearest = torch.minimum(nearest, norm + norm[pick] - 2 * (work @ work[pick]))
        idx = torch.stack(picks)
    else:
        raise ValueError(f'Unknown memory method {method}')
    if idx.unique().numel() != k:
        raise ValueError('Repeated exemplar IDs')
    return x[idx], idx, idx


@torch.inference_mode()
def build_layer(model, pixels, train, layer, seed, cfg, device, root):
    """Checkpoint each class independently. Never serialize a full early feature pool."""
    root.mkdir(parents=True, exist_ok=True)
    k, dim = cfg['main_capacity'], DIMS[layer]
    blocks = {name: [] for name in METHODS}
    costs = {name: [] for name in METHODS}
    total = np.zeros(dim, dtype=np.float64)
    for label in range(10):
        ids = np.sort(train['source_ids'][train['labels'] == label])
        path, meta = root/f'class_{label}.npz', root/f'class_{label}.json'
        if meta.exists():
            row = json.loads(meta.read_text(encoding='utf8'))
            if file_hash(path) != row['sha256']:
                raise ValueError(f'Damaged class checkpoint {path}')
            block = arrays(path)
            print(f'{layer} class {label} reused', flush=True)
        else:
            print(f'{layer} class {label} | {len(ids)} candidates × {dim}', flush=True)
            x = torch.empty((len(ids), dim), device=device)
            for start in range(0, len(ids), cfg['eval_batch_size']):
                batch = pixels[ids[start:start+cfg['eval_batch_size']]].to(device)
                x[start:start+len(batch)] = features(model, batch, layer)
            block = {'sum': x.sum(0, dtype=torch.float64).cpu().numpy()}
            row = {'costs': {}}
            class_seed = (seed * 1009 + label * 101 + k * 17) % (2**31 - 1)
            for method in METHODS:
                with measure(device) as cost:
                    values, source, preview = select(x, method, class_seed, cfg)
                    block[method] = values.cpu().numpy()
                    block[method+'_ids'] = np.full(k, -1, dtype=np.int64) if method == 'kmeans' else ids[source.cpu().numpy()]
                    block[method+'_preview'] = ids[preview.cpu().numpy()]
                row['costs'][method] = cost
                print(f'  {method}: {cost["construction_seconds"]:.2f}s', flush=True)
            del x
            atomic_npz(path, **block)
            atomic_json(meta, dict(row, sha256=file_hash(path)))
        total += block['sum']
        for method in METHODS:
            blocks[method].append(block)
            costs[method].append(row['costs'][method])
    center = (total / len(train['labels'])).astype(np.float32)
    banks, metrics = {}, []
    for method, parts in blocks.items():
        values = np.concatenate([part[method] for part in parts])
        banks[method] = dict(values=values, center=center, labels=np.repeat(np.arange(10), k),
                             source_ids=np.concatenate([part[method+'_ids'] for part in parts]),
                             preview_source_ids=np.concatenate([part[method+'_preview'] for part in parts]))
        rows = costs[method]
        metrics.append(dict(seed=seed, layer=layer, method=method, k=k, dim=dim,
                            construction_seconds=sum(c['construction_seconds'] for c in rows),
                            incremental_peak_rss_bytes=max(c['incremental_peak_rss_bytes'] for c in rows),
                            gpu_peak_extra_bytes=max(c['gpu_peak_extra_bytes'] for c in rows),
                            prototype_vector_bytes=values.nbytes, build_source=f'classwise-{device.type}'))
    return banks, metrics
