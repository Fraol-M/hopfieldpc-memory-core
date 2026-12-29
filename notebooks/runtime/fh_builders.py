"""Raw Euclidean builders and the isolated CPU measurement worker."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import kmedoids
import numpy as np
import psutil
from scipy.spatial.distance import cdist
import torch

from fh_common import METHODS, array_hash, atomic_json, atomic_npz, finite, kmeans


def select_class(x, k, method, seed, kmeans_iterations=25, medoid_max_iter=100):
    x = np.asarray(x, dtype=np.float32, order='C')
    if x.ndim != 2 or not np.isfinite(x).all() or type(k) is not int or not 1 <= k <= len(x):
        raise ValueError('Finite candidate matrix and 1 <= k <= number of candidates required')
    if method not in METHODS:
        raise ValueError(f'Unknown builder {method}')
    if method == 'kmeans':
        if k == 1:
            values = torch.from_numpy(x).mean(0, keepdim=True)
        elif k == len(x):
            values = torch.from_numpy(x).clone()
        else:
            values = kmeans(torch.from_numpy(x), k,
                            generator=torch.Generator().manual_seed(seed), iters=kmeans_iterations)
        finite(values, 'centroids')
        return values.numpy().copy(), np.full(k, -1, dtype=np.int64), dict(solver='reference_kmeans++_lloyd', iterations=kmeans_iterations, restarts=1)
    work = x.astype(np.float64)
    selected = []
    available = np.ones(len(x), dtype=bool)
    if method == 'herding':
        mean, total = work.mean(0), np.zeros(x.shape[1], dtype=np.float64)
        for i in range(k):
            residual = work - ((i+1)*mean-total)
            scores = np.einsum('ij,ij->i', residual, residual)
            scores[~available] = np.inf
            idx = int(scores.argmin())
            selected.append(idx); available[idx] = False; total += work[idx]
        meta = dict(solver='raw_mean_matching_herding', initialization='nearest_class_mean', tie_rule='original_source_order')
    elif method == 'kcenter':
        residual = work-work.mean(0)
        first = int(np.einsum('ij,ij->i', residual, residual).argmin())
        nearest = np.full(len(x), np.inf)
        for i in range(k):
            idx = first if i == 0 else int(np.where(available, nearest, -np.inf).argmax())
            selected.append(idx); available[idx] = False
            residual = work-work[idx]
            nearest = np.minimum(nearest, np.einsum('ij,ij->i', residual, residual))
        meta = dict(solver='farthest_first_euclidean', initialization='nearest_class_mean', tie_rule='original_source_order')
    else:
        # A full per-class distance matrix. No CLARA, subsampling, or fallback.
        required = 3 * len(x)**2 * 8 + 256 * 1024**2
        if required > psutil.virtual_memory().available:
            raise MemoryError(f'Full-pool k-medoids memory preflight failed: estimated reserve {required} bytes')
        distances = cdist(work, work, metric='euclidean')
        np.fill_diagonal(distances, 0.)
        if k == 1:
            selected = [int(distances.sum(axis=1).argmin())]
            iterations = 0
        elif k == len(x):
            selected = list(range(len(x))); iterations = 0
        else:
            fit = kmedoids.fasterpam(distances, k, max_iter=medoid_max_iter,
                                     init='random', random_state=int(seed), n_cpu=1)
            selected = np.asarray(fit.medoids, dtype=np.int64).tolist()
            iterations = int(fit.n_iter)
        meta = dict(solver='kmedoids.fasterpam', initialization='seeded_random', restarts=1,
                    max_iter=medoid_max_iter, iterations=iterations, distance_dtype='float64',
                    distance_bytes=int(distances.nbytes), full_candidate_pool=True, n_cpu=1)
    ids = np.asarray(selected, dtype=np.int64)
    if len(ids) != k or len(np.unique(ids)) != k:
        raise ValueError('An exemplar builder returned duplicate or missing source IDs')
    return x[ids].copy(), ids, meta


def build_bank(embeddings, labels, source_ids, method, k, seed, classes=10,
               kmeans_iterations=25, medoid_max_iter=100):
    embeddings = np.asarray(embeddings, dtype=np.float32)
    labels, source_ids = np.asarray(labels), np.asarray(source_ids)
    if embeddings.ndim != 2 or labels.shape != (len(embeddings),) or source_ids.shape != labels.shape:
        raise ValueError('Candidate arrays must have matching lengths')
    if not np.isfinite(embeddings).all() or len(np.unique(source_ids)) != len(source_ids):
        raise ValueError('Candidates must be finite with unique source IDs')
    if set(np.unique(labels)) != set(range(classes)):
        raise ValueError('Candidate labels must cover exactly the configured classes')
    blocks, targets, sources, records = [], [], [], []
    for c in range(classes):
        positions = np.flatnonzero(labels == c)
        positions = positions[np.argsort(source_ids[positions], kind='stable')]
        class_seed = (int(seed)*1009 + c*101 + k*17) % (2**31-1)
        values, local_ids, meta = select_class(embeddings[positions], k, method, class_seed,
                                             kmeans_iterations, medoid_max_iter)
        original = np.full(k, -1, dtype=np.int64) if method == 'kmeans' else source_ids[positions[local_ids]]
        blocks.append(values); targets.extend([c]*k); sources.extend(original.tolist())
        records.append(dict(label=c, candidate_count=len(positions), seed=class_seed, **meta))
        gc.collect()
    return dict(values=np.concatenate(blocks).astype(np.float32), labels=np.asarray(targets, dtype=np.int64),
                source_ids=np.asarray(sources, dtype=np.int64), class_records=records)


def worker(job_path):
    job = json.loads(Path(job_path).read_text(encoding='utf-8'))
    torch.set_num_threads(job['threads'])
    with np.load(job['input'], allow_pickle=False) as a:
        z, labels, ids = a['embeddings'].copy(), a['labels'].copy(), a['source_ids'].copy()
    baseline = psutil.Process().memory_info().rss
    atomic_json(job['ready'], dict(baseline_rss_bytes=baseline))
    started = time.perf_counter()
    try:
        bank = build_bank(z, labels, ids, job['method'], job['k'], job['seed'], job['classes'],
                          job['kmeans_iterations'], job['medoid_max_iter'])
        elapsed = time.perf_counter()-started
        end_rss = psutil.Process().memory_info().rss
        atomic_json(job['finished'], dict(construction_seconds=elapsed, ending_rss_bytes=end_rss))
        atomic_npz(job['output'], values=bank['values'], labels=bank['labels'], source_ids=bank['source_ids'])
        atomic_json(job['result'], dict(status='complete', class_records=bank['class_records']))
    except Exception as exc:
        atomic_json(job['finished'], dict(construction_seconds=time.perf_counter()-started,
                                         ending_rss_bytes=psutil.Process().memory_info().rss))
        atomic_json(job['result'], dict(status='failed', error_type=type(exc).__name__, error=str(exc)))
        raise


def measured_build(input_path, job_dir, method, k, seed, cfg):
    """Profile one fresh process; serialization/imports are outside build timing."""
    job_dir = Path(job_dir); job_dir.mkdir(parents=True, exist_ok=False)
    job = dict(input=str(Path(input_path).resolve()), output=str((job_dir/'bank.npz').resolve()),
               ready=str((job_dir/'ready.json').resolve()), finished=str((job_dir/'finished.json').resolve()),
               result=str((job_dir/'result.json').resolve()), method=method, k=k, seed=seed,
               classes=cfg['num_classes'], threads=cfg['builder_threads'],
               kmeans_iterations=cfg['kmeans_iterations'], medoid_max_iter=cfg['medoid_max_iter'])
    atomic_json(job_dir/'job.json', job)
    env = dict(os.environ)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        env[name] = str(cfg['builder_threads'])
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
    peak, timed_out, start = 0, False, time.monotonic()
    with (job_dir/'stdout.log').open('w', encoding='utf-8') as out, (job_dir/'stderr.log').open('w', encoding='utf-8') as err:
        proc = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--job', str((job_dir/'job.json').resolve())],
                                stdout=out, stderr=err, env=env, creationflags=flags)
        monitor = psutil.Process(proc.pid)
        try:
            while proc.poll() is None:
                if Path(job['ready']).exists() and not Path(job['finished']).exists():
                    try: peak = max(peak, monitor.memory_info().rss)
                    except psutil.NoSuchProcess: pass
                if time.monotonic()-start > cfg['builder_timeout_seconds']:
                    timed_out = True; proc.kill(); break
                time.sleep(.005)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    if timed_out or proc.returncode != 0 or not Path(job['result']).exists():
        error = Path(job['result']).read_text(encoding='utf-8') if Path(job['result']).exists() else (job_dir/'stderr.log').read_text(encoding='utf-8')[-4000:]
        raise RuntimeError(f'{method} full-pool construction failed (timeout={timed_out}); logs: {job_dir}\n{error}')
    ready = json.loads(Path(job['ready']).read_text(encoding='utf-8'))
    finish = json.loads(Path(job['finished']).read_text(encoding='utf-8'))
    result = json.loads(Path(job['result']).read_text(encoding='utf-8'))
    peak = max(peak, ready['baseline_rss_bytes'], finish['ending_rss_bytes'])
    with np.load(job['output'], allow_pickle=False) as a:
        bank = {key: a[key].copy() for key in ('values', 'labels', 'source_ids')}
    bank['class_records'] = result['class_records']
    costs = dict(construction_seconds=finish['construction_seconds'],
                 baseline_rss_bytes=ready['baseline_rss_bytes'], peak_rss_bytes=peak,
                 incremental_peak_rss_bytes=peak-ready['baseline_rss_bytes'],
                 ram_measurement='fresh_process_RSS_sampled_every_5ms; baseline_and_end_included',
                 ram_sampling_seconds=.005, measured_fresh=True, solver='see_class_records')
    return bank, costs


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    worker(parser.parse_args().job)
