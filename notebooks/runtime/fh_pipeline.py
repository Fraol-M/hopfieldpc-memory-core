"""Training, provenance-checked stage caches, and read-only fixed-memory sweeps."""
from copy import deepcopy
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import time
import traceback
import uuid

import numpy as np
import torch
import torch.nn.functional as F

from fh_common import *
from fh_builders import build_bank, measured_build
from fh_checks import run_correctness_checks
from fh_diagnostics import euclidean_quality, shared_pca, attention_example, summarize_attention


def now():
    return datetime.now(timezone.utc).isoformat()


def _load_npz(path):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k].copy() for k in a.files}


def _cache_metadata(path, key):
    path = Path(path)
    if not path.exists():
        return None
    m = json.loads(path.read_text(encoding='utf-8'))
    if m.get('cache_key') != key:
        raise ValueError(f'Cache configuration/source mismatch: {path}')
    for name, checksum in m.get('files', {}).items():
        if not (path.parent/name).is_file() or file_hash(path.parent/name) != checksum:
            raise ValueError(f'Cache missing or corrupt: {path.parent/name}')
    return m


def _commit_metadata(path, key, filenames, **metadata):
    path = Path(path)
    atomic_json(path, dict(cache_key=key, files={n: file_hash(path.parent/n) for n in filenames}, **metadata))


def split_indices(data, cfg, seed):
    train_x, train_y, test_x, test_y = data
    if not is_smoke(cfg) and (len(train_y) != 60000 or len(test_y) != 10000):
        raise ValueError('Full profile requires the official 60,000 training / 10,000 test images')
    classes = cfg['num_classes']
    if set(train_y.unique().tolist()) != set(range(classes)) or set(test_y.unique().tolist()) != set(range(classes)):
        raise ValueError('Dataset classes do not match the protocol')
    permutation = torch.randperm(len(train_y), generator=torch.Generator().manual_seed(seed))
    if cfg['train_per_class'] is None:
        val_ids, train_ids = permutation[:cfg['val_size']], permutation[cfg['val_size']:]
        test_ids = torch.arange(len(test_y))
    else:
        train_parts, val_parts, test_parts = [], [], []
        test_order = torch.randperm(len(test_y), generator=torch.Generator().manual_seed(seed+9100))
        for c in range(classes):
            ids = permutation[train_y[permutation] == c]
            nv, nt, ns = cfg['val_per_class'], cfg['train_per_class'], cfg['test_per_class']
            if len(ids) < nv+nt:
                raise ValueError(f'Insufficient smoke candidates for class {c}')
            val_parts.append(ids[:nv]); train_parts.append(ids[nv:nv+nt])
            selected_test = test_order[test_y[test_order] == c][:ns]
            if len(selected_test) != ns:
                raise ValueError('Insufficient smoke test examples')
            test_parts.append(selected_test)
        train_ids, val_ids, test_ids = map(torch.cat, (train_parts, val_parts, test_parts))
    if set(train_ids.tolist()) & set(val_ids.tolist()):
        raise AssertionError('Train/validation overlap')
    for group, y in ((train_ids, train_y), (val_ids, train_y), (test_ids, test_y)):
        if len(group.unique()) != len(group):
            raise ValueError('Duplicate split IDs')
        counts = torch.bincount(y[group], minlength=classes)
        if (counts == 0).any():
            raise ValueError('A held-out or training split is missing classes')
    if (torch.bincount(train_y[train_ids], minlength=classes) < max(cfg['capacities'])).any():
        raise ValueError('Every class needs enough candidates for the largest budget')
    return dict(train=train_ids, val=val_ids, test=test_ids)


class Experiment:
    def __init__(self, cfg, output_root, data_dir, resume_run=None, data=None, dataset='mnist'):
        from benchmarks.datasets import DATASETS, dataset_key, load_dataset
        self.dataset = dataset_key(dataset)
        self.cfg = deepcopy(validate_config(cfg))
        self._cfg_hash = digest(self.cfg)
        torch.set_num_threads(cfg['threads'])
        self.preflight = run_correctness_checks()
        if data is not None and not is_smoke(cfg):
            raise ValueError('Injected synthetic data is allowed only in the smoke profile')
        self.data = tuple(data) if data is not None else load_dataset(self.dataset, data_dir, download=True)
        for x, y in ((self.data[0], self.data[1]), (self.data[2], self.data[3])):
            if x.ndim != 4 or x.shape[1:] != (1, 28, 28) or y.shape != (len(x),):
                raise ValueError('Expected MNIST image and label shapes')
            finite(x, 'dataset')
            if x.min() < 0 or x.max() > 1:
                raise ValueError('Pixels must be in [0,1]')
        self.identity = implementation_identity()
        requested = cfg['device']
        if requested == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA requested but unavailable')
        self.device = torch.device('cuda' if requested == 'auto' and torch.cuda.is_available() else
                                   'cpu' if requested == 'auto' else requested)
        environment = environment_info(self.device)
        self.protocol = dict(config=self.cfg, source=self.identity, data_sha256=array_hash(*self.data),
                             dataset='synthetic_fixture' if data is not None else DATASETS[self.dataset]['name'],
                             dataset_key=self.dataset, preprocessing=DATASETS[self.dataset]['normalization'],
                             class_names=DATASETS[self.dataset]['classes'],
                             resolved_device=str(self.device),
                             device_name=environment['gpu_model'] if self.device.type == 'cuda' else environment['cpu_model'],
                             environment=environment,
                             cpu_threads=cfg['threads'], corruption_grids=deepcopy(GRIDS),
                             validation_coverage_levels=deepcopy(COVERAGE_LEVELS), methods=list(METHODS))
        self.key = digest(self.protocol)
        if resume_run:
            self.root = Path(resume_run).resolve()
            self.manifest = json.loads((self.root/'manifest.json').read_text(encoding='utf-8'))
            if self.manifest['protocol_sha256'] != self.key:
                raise ValueError('Resume source/configuration/data/environment mismatch; start a new run')
        else:
            name = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
            self.root = Path(output_root).resolve()/cfg['profile']/name
            self.root.mkdir(parents=True, exist_ok=False)
            self.manifest = dict(run_id=name, profile=cfg['profile'], created_utc=now(),
                                 protocol_sha256=self.key, protocol=self.protocol, attempts=[])
        self.manifest['attempts'].append(dict(started_utc=now()))
        self.manifest['correctness_preflight'] = self.preflight
        self.manifest['status'] = 'running'
        atomic_json(self.root/'manifest.json', self.manifest)
        atomic_json(self.root/'resolved_config.json', self.cfg)
        print(f"{cfg['profile'].upper()} run: {self.root}\nDevice: {self.device}; protocol frozen: {self.key[:12]}", flush=True)

    def check_config(self):
        if digest(self.cfg) != self._cfg_hash:
            raise ValueError('Configuration changed after protocol freeze; start a new run')
        if (self.protocol['corruption_grids'] != GRIDS or
                self.protocol['validation_coverage_levels'] != COVERAGE_LEVELS or
                self.protocol['methods'] != list(METHODS) or self.identity != implementation_identity()):
            raise ValueError('Implementation or evaluation protocol changed after freeze')

    def _seed_root(self, seed):
        if seed not in self.cfg['seeds']:
            raise ValueError('Seed not in the frozen protocol')
        path = self.root/f'seed_{seed}'
        path.mkdir(exist_ok=True)
        return path

    def prepare_seed(self, seed):
        self.check_config()
        cfg, root = self.cfg, self._seed_root(seed)
        seed_everything(seed, cfg['threads'])
        ids = split_indices(self.data, cfg, seed)
        split_hash = array_hash(ids['train'], ids['val'], ids['test'])
        key = digest(dict(protocol=self.key, seed=seed, splits=split_hash))
        split_path = root/'split_ids.npz'
        if split_path.exists():
            stored = _load_npz(split_path)
            if any(not np.array_equal(stored[k], ids[k].numpy()) for k in ids):
                raise ValueError('Saved split IDs changed')
        else:
            atomic_npz(split_path, **{k: v.numpy() for k, v in ids.items()})
        if cfg['diagnostic_test_index'] >= len(ids['test']):
            raise ValueError('Diagnostic test index exceeds the selected test split')
        train_x, train_y, test_x, test_y = self.data
        tx, ty = train_x[ids['train']], train_y[ids['train']]
        vx, vy = train_x[ids['val']], train_y[ids['val']]
        from benchmarks.datasets import build_dataset_model
        model = build_dataset_model(seed, self.dataset).to(self.device)
        meta = _cache_metadata(root/'model.json', key)
        if meta:
            state = torch.load(root/'model.pt', map_location=self.device, weights_only=True)
            if state['cache_key'] != key:
                raise ValueError('Checkpoint identity mismatch')
            model.load_state_dict(state['model'])
            if state_hash(model) != meta['model_sha256']:
                raise ValueError('Model tensor checksum mismatch')
            print(f'seed {seed}: reused final CNN checkpoint', flush=True)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
            shuffle = torch.Generator().manual_seed(seed+1100)
            history = []
            start_epoch = 0
            resume_path = root/'training_resume.pt'
            if resume_path.exists():
                partial = torch.load(resume_path, map_location=self.device, weights_only=True)
                if partial['cache_key'] != key:
                    raise ValueError('Training resume checkpoint belongs to a different protocol')
                start_epoch = partial['completed_epoch']
                history = partial['history']
                if type(start_epoch) is not int or not 1 <= start_epoch <= cfg['epochs'] or len(history) != start_epoch:
                    raise ValueError('Invalid training resume epoch/history')
                model.load_state_dict(partial['model'], strict=True)
                optimizer.load_state_dict(partial['optimizer'])
                shuffle.set_state(partial['shuffle_state'].cpu())
                torch.set_rng_state(partial['torch_rng_state'].cpu())
                if self.device.type == 'cuda':
                    torch.cuda.set_rng_state_all([state.cpu() for state in partial['cuda_rng_states']])
                if any(not torch.isfinite(v).all() for v in model.state_dict().values()):
                    raise ValueError('Nonfinite training resume model')
                print(f'seed {seed}: resumed after epoch {start_epoch}', flush=True)
            for epoch in range(start_epoch, cfg['epochs']):
                model.train(); total_loss = 0.
                order = torch.randperm(len(tx), generator=shuffle)
                for start in range(0, len(order), cfg['batch_size']):
                    rows = order[start:start+cfg['batch_size']]
                    optimizer.zero_grad(set_to_none=True)
                    z = model.encoder(tx[rows].to(self.device))
                    logits = model.head(z)
                    finite(z, 'training embedding'); finite(logits, 'training logits')
                    loss = F.cross_entropy(logits, ty[rows].to(self.device))
                    finite(loss, 'training loss')
                    loss.backward()
                    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                        raise FloatingPointError('Nonfinite CNN gradients')
                    optimizer.step()
                    total_loss += float(loss.detach())*len(rows)
                model.eval()
                with torch.no_grad():
                    vz = encode(model.encoder, vx, batch_size=cfg['eval_batch_size'], device=self.device)
                vp = predict(model, vz, self.device, cfg['eval_batch_size'])
                history.append(dict(epoch=epoch+1, direct_loss=total_loss/len(tx),
                                    clean_val_accuracy=int((vp == vy.numpy()).sum())/len(vy)))
                partial = dict(cache_key=key, completed_epoch=epoch+1, history=history,
                    model=model.state_dict(), optimizer=optimizer.state_dict(),
                    shuffle_state=shuffle.get_state(), torch_rng_state=torch.get_rng_state(),
                    cuda_rng_states=torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else [])
                pending = root/'training_resume.pending.pt'
                torch.save(partial, pending); pending.replace(resume_path)
                atomic_json(root/'training_history.json',dict(profile=cfg['profile'],seed=seed,history=history))
                print(f"seed {seed}, epoch {epoch+1}/{cfg['epochs']}: loss {history[-1]['direct_loss']:.4f}, val {history[-1]['clean_val_accuracy']:.3%}", flush=True)
            atomic_json(root/'training_history.json',dict(profile=cfg['profile'],seed=seed,history=history))
            state = dict(cache_key=key, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         history=history, selected_epoch=cfg['epochs'], shuffle_state=shuffle.get_state())
            tmp = root/'model.pending.pt'
            torch.save(state, tmp); tmp.replace(root/'model.pt')
            _commit_metadata(root/'model.json', key, ['model.pt','training_history.json'],
                             model_sha256=state_hash(model), selected_epoch=cfg['epochs'], history=history)
        model.eval().requires_grad_(False)
        model_hash = state_hash(model)
        embedding_key = digest(dict(stage=key, model=model_hash))
        em = _cache_metadata(root/'embeddings.json', embedding_key)
        if em:
            arrays = _load_npz(root/'embeddings.npz')
        else:
            with torch.no_grad():
                embeddings = encode(model.encoder, tx, batch_size=cfg['eval_batch_size'], device=self.device)
            finite(embeddings, 'final training embeddings')
            arrays = dict(embeddings=embeddings.numpy(), labels=ty.numpy(), source_ids=ids['train'].numpy(),
                          center=embeddings.double().mean(0).float().numpy())
            atomic_npz(root/'embeddings.npz', **arrays)
            _commit_metadata(root/'embeddings.json', embedding_key, ['embeddings.npz'],
                             candidate_count=len(ty), model_sha256=model_hash,
                             split_sha256=split_hash, center_policy='post_training_train_mean')
        if not np.array_equal(arrays['labels'], ty.numpy()) or not np.array_equal(arrays['source_ids'], ids['train'].numpy()):
            raise ValueError('Embedding candidate IDs/labels mismatch')
        if arrays['embeddings'].ndim!=2 or arrays['embeddings'].shape[1]!=64:
            raise ValueError('This fixed comparison requires the reference 64D hidden embeddings')
        if not np.allclose(arrays['center'], arrays['embeddings'].astype(np.float64).mean(0).astype(np.float32), rtol=0, atol=1e-6):
            raise ValueError('Center does not match training embeddings')
        if state_hash(model) != model_hash:
            raise AssertionError('Embedding extraction changed the model')
        return dict(seed=seed, root=root, ids=ids, key=key, model=model, model_hash=model_hash,
                    history=meta['history'] if meta else history,
                    arrays=arrays, embedding_key=embedding_key, candidate_file=root/'embeddings.npz',
                    val_images=vx, val_labels=vy, test_images=test_x[ids['test']], test_labels=test_y[ids['test']])

    def bank(self, prepared, method, k):
        self.check_config()
        if method not in METHODS or k not in self.cfg['capacities']:
            raise ValueError('Builder/budget not in protocol')
        root = prepared['root']/'banks'; root.mkdir(exist_ok=True)
        stem = f'{method}_k{k}'
        path, meta_path = root/(stem+'.npz'), root/(stem+'.json')
        key = digest(dict(embeddings=prepared['embedding_key'], method=method, k=k))
        meta = _cache_metadata(meta_path, key)
        a = prepared['arrays']
        if meta:
            bank = _load_npz(path)
            bank['class_records'] = meta['class_records']
            costs = meta['costs']
        else:
            print(f"seed {prepared['seed']}: {method}, {k}/digit, full selected training pool", flush=True)
            if k == self.cfg['main_capacity']:
                job_dir = prepared['root']/'construction_jobs'/(stem+'_'+uuid.uuid4().hex[:8])
                bank, costs = measured_build(prepared['candidate_file'], job_dir, method, k, prepared['seed'], self.cfg)
            else:
                previous_threads = torch.get_num_threads()
                try:
                    torch.set_num_threads(self.cfg['builder_threads'])
                    bank = build_bank(a['embeddings'], a['labels'], a['source_ids'], method, k,
                                      prepared['seed'], self.cfg['num_classes'],
                                      self.cfg['kmeans_iterations'], self.cfg['medoid_max_iter'])
                finally:
                    torch.set_num_threads(previous_threads)
                costs = None  # The declared cost benchmark is at the main budget only.
            atomic_npz(path, values=bank['values'], labels=bank['labels'], source_ids=bank['source_ids'])
            _commit_metadata(meta_path, key, [path.name], costs=costs,
                             class_records=bank['class_records'], candidate_count=len(a['labels']),
                             construction_geometry='raw_euclidean', measured_at_main_budget=k == self.cfg['main_capacity'])
        values = torch.from_numpy(bank['values']).clone()
        labels = torch.from_numpy(bank['labels']).clone()
        center = torch.from_numpy(a['center']).clone()
        validate_bank(values, labels, center, k, self.cfg['num_classes'], self.cfg['epsilon'])
        if method != 'kmeans':
            lookup = {int(v): i for i, v in enumerate(a['source_ids'])}
            ids = bank['source_ids']
            if len(np.unique(ids)) != len(ids) or any(int(i) not in lookup for i in ids):
                raise ValueError('Exemplar provenance is invalid')
            positions = np.asarray([lookup[int(i)] for i in ids])
            if not np.array_equal(a['embeddings'][positions], bank['values']) or not np.array_equal(a['labels'][positions], bank['labels']):
                raise ValueError('Exemplar is not its declared training source/class')
        elif not (bank['source_ids'] == -1).all():
            raise ValueError('Centroids must not claim a training-example source ID')
        return dict(values=values, labels=labels, center=center, source_ids=bank['source_ids'],
                    costs=costs, class_records=bank['class_records'],
                    sha256=array_hash(values, labels, center, bank['source_ids']),
                    cache_key=key, artifact_sha256=file_hash(path), cache_hit=meta is not None)

    def queries(self, prepared, split, kind, level):
        if split not in ('val', 'test'):
            raise ValueError('Only held-out query splits are allowed')
        if kind not in FAMILIES and kind != 'clean':
            raise ValueError('Unknown corruption')
        if float(level) == 0:
            kind, level = 'clean', 0.
        path = prepared['root']/'queries'; path.mkdir(exist_ok=True)
        name = f'{split}_{kind}_{float(level):g}'
        key = digest(dict(seed_key=prepared['key'], model=prepared['model_hash'],
                          split=split, kind=kind, level=level, stream=1 if split == 'val' else 0))
        meta = _cache_metadata(path/(name+'.json'), key)
        if meta:
            z = _load_npz(path/(name+'.npz'))['embeddings']
        else:
            images = prepared[split+'_images']
            if kind != 'clean':
                gen = torch.Generator().manual_seed(corruption_seed(prepared['seed'], kind, level, stream=1 if split == 'val' else 0))
                images = corrupt_images(images, kind, level, gen)
            with torch.no_grad():
                z = encode(prepared['model'].encoder, images, batch_size=self.cfg['eval_batch_size'], device=self.device).numpy()
            if not np.isfinite(z).all():
                raise FloatingPointError('Invalid held-out embeddings')
            atomic_npz(path/(name+'.npz'), embeddings=z)
            _commit_metadata(path/(name+'.json'), key, [name+'.npz'])
        return torch.from_numpy(z)

    def evaluate_seed(self, prepared, banks):
        self.check_config()
        model, cfg = prepared['model'], self.cfg
        before_model = state_hash(model)
        before_banks = {name: array_hash(b['values'], b['labels'], b['center'], b['source_ids']) for name, b in banks.items()}
        if before_model != prepared['model_hash'] or any(before_banks[name] != b['sha256'] for name,b in banks.items()):
            raise ValueError('Model or bank tensors changed before evaluation')
        bank_identities = [dict(method=method, k=k, sha256=checksum)
                           for (method,k),checksum in sorted(before_banks.items())]
        eval_key = digest(dict(stage=prepared['key'], model=prepared['model_hash'], banks=bank_identities))
        meta = _cache_metadata(prepared['root']/'evaluation.json', eval_key)
        if meta:
            print(f"seed {prepared['seed']}: reused verified evaluation", flush=True)
            return json.loads((prepared['root']/'metrics.json').read_text(encoding='utf-8'))
        labels = prepared['test_labels'].numpy()
        rows, auc_rows, coverage_rows, cost_rows, attention_rows = [], [], [], [], []
        configurations = [('direct', None, None)]
        for method in METHODS:
            settings = {(k, cfg['main_beta']) for k in cfg['capacities']}
            settings |= {(cfg['main_capacity'], float(beta)) for beta in cfg['betas']}
            configurations.extend((method, k, beta) for k, beta in sorted(settings))
        conditions = [('clean', 0.)]+[(kind, level) for kind in FAMILIES for level in GRIDS[kind] if level != 0]
        for kind, level in conditions:
            queries = self.queries(prepared, 'test', kind, level)
            direct = predict(model, queries, self.device, cfg['eval_batch_size'])
            predictions = {'direct': direct}
            for method, k, beta in configurations:
                bank = None if method == 'direct' else banks[(method, k)]
                main_setting = bank is not None and k==cfg['main_capacity'] and beta==cfg['main_beta']
                if main_setting:
                    pred, class_attention = predict(model, queries, self.device, cfg['eval_batch_size'],
                                                    bank, beta, cfg['epsilon'], return_class_attention=True)
                    predictions[f'{method}_class_attention'] = class_attention
                    attention_rows.append(dict(seed=prepared['seed'], method=method, kind=kind, level=level,
                                               **summarize_attention(class_attention,pred,labels)))
                else:
                    pred = direct if bank is None else predict(model, queries, self.device, cfg['eval_batch_size'], bank, beta, cfg['epsilon'])
                key = method if bank is None else f'{method}_k{k}_beta{beta:g}'
                predictions[key] = pred
                sections = ['main','capacity','beta'] if bank is None else [s for s, yes in
                            [('main', k == cfg['main_capacity'] and beta == cfg['main_beta']),
                             ('capacity', beta == cfg['main_beta']), ('beta', k == cfg['main_capacity'])] if yes]
                rows.append(dict(seed=prepared['seed'], method=method, k=k, beta=beta,
                                 kind=kind, level=level, sections='|'.join(sections),
                                 **paired_metrics(pred, direct, labels)))
            pred_root = prepared['root']/'predictions'; pred_root.mkdir(exist_ok=True)
            atomic_npz(pred_root/f'{kind}_{float(level):g}.npz', source_ids=prepared['ids']['test'].numpy(),
                       labels=labels, **predictions)
        for method, k, beta in configurations:
            subset = [r for r in rows if r['method'] == method and r['k'] == k and r['beta'] == beta]
            clean = next(r['accuracy'] for r in subset if r['kind'] == 'clean')
            for kind in FAMILIES:
                curve = [clean if level == 0 else next(r['accuracy'] for r in subset if r['kind'] == kind and r['level'] == level)
                         for level in GRIDS[kind]]
                auc_rows.append(dict(seed=prepared['seed'], method=method, k=k, beta=beta, kind=kind,
                                     clean_accuracy=clean, auc=float(robust_auc(GRIDS[kind], curve)),
                                     sections=subset[0]['sections']))
        for method in METHODS:
            bank = banks[(method, cfg['main_capacity'])]
            for kind, level in COVERAGE_LEVELS:
                q = self.queries(prepared, 'val', kind, level)
                coverage_rows.append(dict(seed=prepared['seed'], method=method, kind=kind, level=level,
                                          split='validation', evaluated=len(q),
                                          mean_same_class_cosine_distance=coverage(q, prepared['val_labels'], bank, cfg['eval_batch_size'], cfg['epsilon'])))
            cost_rows.append(dict(seed=prepared['seed'], method=method, k=cfg['main_capacity'],
                                  candidates=len(prepared['arrays']['labels']), entries=len(bank['values']),
                                  prototype_vector_bytes=bank['values'].numel()*bank['values'].element_size(),
                                  shared_center_bytes=bank['center'].numel()*bank['center'].element_size(),
                                  bank_artifact_sha256=bank['artifact_sha256'],
                                  measurements_reused=bank['cache_hit'], **bank['costs']))
        quality_rows, diagnostic_files = self.supplementary_diagnostics(prepared,banks)
        if state_hash(model) != before_model or any(p.requires_grad for p in model.parameters()):
            raise AssertionError('Evaluation changed the frozen model')
        after_banks = {name: array_hash(b['values'], b['labels'], b['center'], b['source_ids']) for name, b in banks.items()}
        if before_banks != after_banks:
            raise AssertionError('Evaluation mutated memory')
        result = dict(seed=prepared['seed'], profile=cfg['profile'], model_sha256=before_model,
                      split_sha256=array_hash(*prepared['ids'].values()),
                      rows=rows, auc=auc_rows, coverage=coverage_rows, costs=cost_rows,
                      training_history=prepared['history'], memory_quality=quality_rows,
                      attention_summary=attention_rows,
                      read_only_verified=True, candidate_count=len(prepared['arrays']['labels']))
        atomic_json(prepared['root']/'metrics.json', result)
        prediction_files = [f'predictions/{kind}_{float(level):g}.npz' for kind,level in conditions]
        _commit_metadata(prepared['root']/'evaluation.json', eval_key,
                         ['metrics.json']+prediction_files+diagnostic_files, read_only_verified=True)
        return result

    def supplementary_diagnostics(self, prepared, banks):
        cfg, root, a = self.cfg, prepared['root'], prepared['arrays']
        main = {method:banks[(method,cfg['main_capacity'])] for method in METHODS}
        quality = []
        for method, bank in main.items():
            predictions = predict(prepared['model'], bank['values'], self.device, cfg['eval_batch_size'])
            quality.append(dict(seed=prepared['seed'], method=method,
                                representative_kind='synthetic_centroid' if method=='kmeans' else 'training_exemplar',
                                **euclidean_quality(a['embeddings'],a['labels'],bank,predictions)))
        files = []
        if prepared['seed']==cfg['diagnostic_seed']:
            diag = root/'diagnostics';diag.mkdir(exist_ok=True)
            atomic_npz(diag/'pca.npz', **shared_pca(a['embeddings'],a['labels'],a['source_ids'],main,cfg['diagnostic_digit']))
            index = cfg['diagnostic_test_index']
            kind,level = cfg['diagnostic_noise_kind'],cfg['diagnostic_noise_level']
            clean = self.queries(prepared,'test','clean',0.)[index:index+1]
            noisy = self.queries(prepared,'test',kind,level)[index:index+1]
            queries = torch.cat([clean,noisy])
            example = attention_example(prepared['model'],queries,main,cfg['main_beta'],self.device,
                                        cfg['eval_batch_size'],cfg['epsilon'])
            # Reproduce the whole-split corruption stream before taking this image.
            generator = torch.Generator().manual_seed(corruption_seed(prepared['seed'],kind,level,stream=0))
            noisy_images = corrupt_images(prepared['test_images'],kind,level,generator)
            images = torch.stack([prepared['test_images'][index],noisy_images[index]])
            # The illustration must agree with the predictions/masses exported during evaluation.
            for condition,which in [('clean_0',0),(f'{kind}_{float(level):g}',1)]:
                saved = _load_npz(root/'predictions'/(condition+'.npz'))
                for method_index,method in enumerate(METHODS):
                    key = f'{method}_k{cfg["main_capacity"]}_beta{cfg["main_beta"]:g}'
                    assert example['predictions'][method_index,which]==saved[key][index]
                    np.testing.assert_allclose(example['class_attention'][method_index,which],
                                               saved[method+'_class_attention'][index],atol=2e-6)
            atomic_npz(diag/'attention_example.npz', **example, images=images.numpy(),
                       true_label=np.asarray(int(prepared['test_labels'][index])),
                       source_id=np.asarray(int(prepared['ids']['test'][index])))
            files = ['diagnostics/pca.npz','diagnostics/attention_example.npz']
        return quality, files

    def run(self):
        self.check_config()
        results = []
        try:
            for seed in self.cfg['seeds']:
                prepared = self.prepare_seed(seed)
                banks = {}
                # Measure fresh main-budget builds before the unprofiled capacity jobs.
                budgets = [self.cfg['main_capacity']]+[k for k in self.cfg['capacities'] if k != self.cfg['main_capacity']]
                for k in budgets:
                    for method in METHODS:
                        banks[(method, k)] = self.bank(prepared, method, k)
                results.append(self.evaluate_seed(prepared, banks))
                del prepared, banks
                gc.collect()
                if self.device.type == 'cuda': torch.cuda.empty_cache()
            from fh_reports import write_reports
            report = write_reports(self.root, self.cfg, results)
            self.manifest.update(status='complete', completed_utc=now(),
                                 completed_seeds=[r['seed'] for r in results],
                                 exports=report['exports'])
            atomic_json(self.root/'manifest.json', self.manifest)
            return report
        except Exception as exc:
            self.manifest.update(status='failed', failed_utc=now(), error_type=type(exc).__name__, error=str(exc))
            atomic_json(self.root/'manifest.json', self.manifest)
            atomic_json(self.root/('failure_'+uuid.uuid4().hex[:8]+'.json'),
                        dict(error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc()))
            raise
