"""Adapter around the existing frozen experiment reader; no artifact writes."""
from dataclasses import dataclass
from collections import OrderedDict
import importlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import threading

import numpy as np
import pandas as pd

# Plain Python string columns keep saved-table reading independent of optional
# Arrow native libraries, and are consistent across supported pandas versions.
pd.options.mode.string_storage = 'python'

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT/'notebooks/runtime'
LOCK = threading.RLock()
METHODS = ('kmeans', 'herding', 'kcenter', 'kmedoids')
ALL_METHODS = ('direct', *METHODS)
NAMES = dict(direct='Direct CNN', kmeans='K-means', herding='Herding',
             kcenter='K-Center Greedy', kmedoids='K-Medoids')
COLORS = dict(direct='#334155', kmeans='#0072B2', herding='#E69F00',
              kcenter='#009E73', kmedoids='#CC79A7')


class Unavailable(ValueError):
    """A saved measurement, query, or compatible setting is unavailable."""


def open_service(source, data_dir=None, comparison=None, **kwargs):
    if (Path(source)/'bundle.json').is_file():
        from dashboard.portable import PortableService
        return PortableService(source, allow_smoke=kwargs.get('allow_smoke', False))
    return DashboardService(source, data_dir, comparison, **kwargs)


@dataclass(frozen=True, order=True)
class Setting:
    kind: str
    level: float
    k: int
    beta: float
    steps: int


def runtime_module(source_run=None):
    """Read existing helpers in place without generating files in notebooks/."""
    with LOCK:
        runtime = RUNTIME
        if source_run is not None:
            from dashboard.discovery import read_json, restore_runtime
            saved = read_json(Path(source_run)/'manifest.json')['protocol']['source']
            loaded = sys.modules.get('fh_common')
            if loaded is not None:
                identity = loaded.implementation_identity()
                if any(identity[key] != saved[key] for key in ('runtime_sha256', 'reference_sha256')):
                    raise Unavailable('This run needs a different saved code version. Restart the app so automatic discovery can restore that version safely.')
            else:
                runtime, reference = restore_runtime(source_run)
                os.environ['FH_REFERENCE_ROOT'] = str(reference)
        os.environ.setdefault('FH_REFERENCE_ROOT', str(ROOT))
        if str(runtime) not in sys.path:
            sys.path.insert(0, str(runtime))
        previous = sys.dont_write_bytecode
        try:
            sys.dont_write_bytecode = True
            import matplotlib
            matplotlib.use('Agg')
            module = importlib.import_module('fixed_memory_explorer')
            importlib.import_module('fh_diagnostics')
            return module
        finally:
            sys.dont_write_bytecode = previous


class DashboardService:
    def __init__(self, source, data_dir, comparison=None, *, device='cpu',
                 allow_smoke=False, data=None):
        if not str(source).strip() or not str(data_dir).strip():
            raise Unavailable('Enter the saved source run and the MNIST data directory.')
        self.module = runtime_module(source)
        with LOCK:
            self.reader = self.module.MemoryExplorer(source, data_dir, comparison or None,
                device=device, allow_smoke=allow_smoke, data=data)
        self.cfg = self.reader.cfg
        self.source = self.reader.source
        self.rows = self.reader.rows
        self.settings = self._settings()
        self._geometry_cache = None
        self._bank_cache = OrderedDict()
        self.capacities = [k for k in self.cfg['capacities'] if all(
            (self.source/f'seed_{seed}/banks/{m}_k{k}.npz').is_file()
            for seed in self.cfg['seeds'] for m in METHODS)]

    def memory_bank(self, seed, k, method):
        """Actual stored vectors plus explicitly identified training-image previews."""
        import torch
        if method not in METHODS or seed not in self.cfg['seeds'] or k not in self.capacities:
            raise Unavailable('This saved memory bank is unavailable.')
        key = (seed, k, method)
        with LOCK, torch.inference_mode():
            if key in self._bank_cache:
                self._bank_cache.move_to_end(key)
                return self._bank_cache[key]
            p = self._call('_seed', seed)
            bank = self._call('_bank', p, method, k)
            train = self.module.read_arrays(p['root']/'embeddings.npz')
            preview_ids = bank['source_ids'].copy()
            if method == 'kmeans':
                for i, (vector, label) in enumerate(zip(bank['values'], bank['labels'])):
                    positions = np.flatnonzero(train['labels'] == label)
                    nearest = positions[np.argmin(np.linalg.norm(train['embeddings'][positions]-vector, axis=1))]
                    preview_ids[i] = train['source_ids'][nearest]
            predictions = p['model'].head(torch.from_numpy(bank['values']).to(self.reader.reader.device)).argmax(1).cpu().numpy()
            result = dict(**bank, images=self.reader.reader.data[0][preview_ids].numpy(),
                preview_source_ids=preview_ids, predictions=predictions, proxy=method=='kmeans',
                method=method, seed=seed, k=k)
            self._bank_cache[key] = result
            while len(self._bank_cache)>4:
                self._bank_cache.popitem(last=False)
            return result

    def preview_query(self, index=0, digit=None, image=None, label=None,
                      source_name='Uploaded image', kind='gaussian', level=.35,
                      noise_seed=1729, invert=False):
        """Make a fresh pixel-space cue without training, caches, or bank reads."""
        import torch
        from dashboard.query import image_tensor, validate_noise
        validate_noise(kind, level, noise_seed)
        if type(index) is not int or index < 0:
            raise ValueError('Sample number must be a nonnegative integer.')
        if digit is not None and (type(digit) is not int or not 0 <= digit <= 9):
            raise ValueError('Digit filter must be 0 through 9 or All.')
        if label is not None and (type(label) is not int or not 0 <= label <= 9):
            raise ValueError('The supplied label must be 0 through 9 or Unknown.')
        if image is None:
            images, labels = self.reader.reader.data[2:4]
            labels = np.asarray(labels)
            matches = np.flatnonzero(np.ones(len(labels), dtype=bool) if digit is None else labels == digit)
            if not len(matches): raise Unavailable('No test images match this digit.')
            count = len(matches); index = min(index, count-1)
            test_id = int(matches[index]); label = int(labels[test_id])
            clean = image_tensor(images[test_id])
            source_name = f'{getattr(self,"dataset_name","MNIST")} test ID {test_id}'
        else:
            count, index, test_id = 1, 0, None
            clean = image_tensor(image)
        if invert: clean = 1-clean
        with torch.inference_mode():
            noisy = clean.clone() if kind == 'clean' else self.module.corrupt_images(
                clean, kind, level, torch.Generator().manual_seed(noise_seed))
        names = getattr(self, 'class_names', [str(i) for i in range(10)])
        return dict(clean=clean[0].numpy().copy(), noisy=noisy[0].numpy().copy(),
                    label=label, source_name=source_name, test_id=test_id, index=index,
                    label_name=None if label is None else names[label],
                    count=count, kind=kind, level=level, noise_seed=noise_seed,
                    inverted=bool(invert), uploaded=image is not None)

    def query_memory(self, preview, seed, k, beta, steps):
        """Read the SAME newly encoded noisy cue through each verified frozen bank."""
        import torch
        from dashboard.query import image_tensor
        if seed not in self.cfg['seeds'] or k not in self.capacities:
            raise Unavailable('Choose an available model seed and saved memory capacity.')
        if not math.isfinite(beta) or beta <= 0:
            raise ValueError('Beta must be positive and finite.')
        if type(steps) is not int or not 1 <= steps <= 20:
            raise ValueError('Choose between 1 and 20 retrieval reads.')
        with LOCK, torch.inference_mode():
            p = self._call('_seed', seed)
            model = p['model']
            if model.training or any(v.requires_grad for v in model.parameters()):
                raise ValueError('Interactive inference requires a frozen evaluation-mode model.')
            device = self.reader.reader.device
            noisy = image_tensor(preview['noisy']).to(device)
            query = model.encoder(noisy)
            label = preview['label']
            def prediction(state):
                probs = torch.softmax(model.head(state), dim=1)[0]
                selected = int(probs.argmax())
                return dict(prediction=selected, prediction_name=getattr(self,'class_names',[str(i) for i in range(10)])[selected], confidence=float(probs[selected]),
                            probabilities=probs.cpu().numpy().copy(),
                            correct=None if label is None else selected == label)
            results = {}
            train = self.module.read_arrays(p['root']/'embeddings.npz')
            for method in METHODS:
                bank = self.memory_bank(seed, k, method)
                values = torch.from_numpy(bank['values']).to(device)
                center = torch.from_numpy(bank['center']).to(device)
                state = query.clone()
                states = [state[0].cpu().numpy().copy()]
                for _ in range(steps):
                    state, weights = self.module.retrieve(state, values, center, beta,
                                                          self.cfg['epsilon'], return_attention=True)
                    states.append(state[0].cpu().numpy().copy())
                weights = weights[0].cpu().numpy().copy()
                retrieved = state[0].cpu().numpy().copy()
                top = int(weights.argmax())
                nearest = int(np.linalg.norm(train['embeddings']-retrieved, axis=1).argmin())
                preview_id = int(train['source_ids'][nearest])
                results[method] = dict(**prediction(state), weights=weights,
                    states=np.stack(states), retrieved_vector=retrieved, top_index=top,
                    top_weight=float(weights[top]), top_label=int(bank['labels'][top]),
                    top_image=bank['images'][top].copy(), top_source_id=int(bank['preview_source_ids'][top]),
                    top_label_name=getattr(self,'class_names',[str(i) for i in range(10)])[int(bank['labels'][top])],
                    proxy=bank['proxy'], output_preview=self.reader.reader.data[0][preview_id].numpy().copy(),
                    output_preview_id=preview_id, output_preview_label=int(train['labels'][nearest]),
                    output_preview_label_name=getattr(self,'class_names',[str(i) for i in range(10)])[int(train['labels'][nearest])])
            return dict(preview=preview, direct=prediction(query), methods=results,
                        query_vector=query[0].cpu().numpy().copy(), seed=seed, k=k,
                        beta=beta, steps=steps)

    def retrieval(self, seed, setting, index=0, digit=None, outcome='all', method='kmeans', memory_method='kmeans'):
        """Keep the paired input fixed; inspect one method's exact raw-vector updates."""
        import torch
        with LOCK, torch.inference_mode():
            sample = self.example(seed, setting, index=index, digit=digit, outcome=outcome, method=method)
            p = self._call('_seed', seed)
            position = int(np.flatnonzero(p['ids']['test']==sample['source_id'])[0])
            noisy = self._call('_query', p, setting.kind, setting.level)[position:position+1]
            clean = self._call('_query', p, 'clean', 0.)[position:position+1]
            bank = self.memory_bank(seed, setting.k, memory_method)
            device = self.reader.reader.device
            state = torch.from_numpy(noisy).to(device)
            states = [state.cpu().numpy()[0].copy()]
            for _ in range(setting.steps):
                state, weights = self.module.retrieve(state,
                    torch.from_numpy(bank['values']).to(device), torch.from_numpy(bank['center']).to(device),
                    setting.beta, self.cfg['epsilon'], return_attention=True)
                states.append(state.cpu().numpy()[0].copy())
            prediction = int(p['model'].head(state).argmax(1).item())
            if prediction != sample['methods'][memory_method]['prediction']:
                raise ValueError('Walkthrough prediction differs from the verified reader.')
            retrieved = state.cpu().numpy()[0]
            train = self.module.read_arrays(p['root']/'embeddings.npz')
            # Unconstrained post-hoc preview: no true digit is used to pick it.
            distances = np.linalg.norm(train['embeddings']-retrieved, axis=1)
            nearest = int(distances.argmin()); source_id = int(train['source_ids'][nearest])
            return dict(sample=sample, bank=bank, method=memory_method, weights=weights[0].cpu().numpy(),
                clean_vector=clean[0], noisy_vector=noisy[0], retrieved_vector=retrieved,
                states=np.stack(states), prediction=prediction,
                preview_image=self.reader.reader.data[0][source_id].numpy(),
                preview_source_id=source_id, preview_label=int(train['labels'][nearest]),
                preview_distance=float(distances[nearest]))

    def _settings(self):
        cfg = self.cfg
        conditions = None
        for seed in cfg['seeds']:
            folders = [self.source/f'seed_{seed}/queries']
            if self.reader.comparison:
                folders.append(self.reader.comparison/f'queries/seed_{seed}')
            found = set()
            for folder in folders:
                for path in folder.glob('test_*.json'):
                    kind, raw = path.stem[5:].rsplit('_', 1)
                    if kind in ('clean', 'gaussian', 'salt_pepper', 'occlusion'):
                        # Original occlusion metadata stores an integer side;
                        # preserve its JSON type for the existing provenance key.
                        found.add((kind, int(float(raw)) if kind == 'occlusion' else float(raw)))
            conditions = found if conditions is None else conditions & found
        configurations = {(k, float(b), 1) for k in cfg['capacities'] for b in cfg['betas']
                          if k == cfg['main_capacity'] or b == cfg['main_beta']}
        sweep = self.reader.sweep_manifest
        if sweep:
            c = sweep['context']['config']
            configurations.update((c['capacity'], float(b), s) for b in c['betas'] for s in c['steps'])
        result = []
        for (kind, level), (k, beta, steps) in itertools.product(conditions or [], configurations):
            try:
                self.reader.validate_setting(k, beta, steps, kind, level)
            except self.module.Unavailable:
                continue
            if all((self.source/f'seed_{seed}/banks/{m}_k{k}.npz').is_file()
                   for seed in cfg['seeds'] for m in METHODS):
                result.append(Setting(kind, level, k, beta, steps))
        return sorted(set(result))

    def _require(self, seed, setting):
        if seed not in self.cfg['seeds'] or setting not in self.settings:
            raise Unavailable('This seed / noise / capacity / beta / step setting has no saved inputs.')

    def _call(self, name, *args, **kwargs):
        with LOCK:
            try:
                return getattr(self.reader, name)(*args, **kwargs)
            except self.module.Unavailable as error:
                raise Unavailable(str(error)) from error

    def predictions(self, seed, setting):
        self._require(seed, setting)
        return self._call('predictions', seed, setting.kind, setting.level,
                          setting.k, setting.beta, setting.steps)

    def examples(self, seed, setting, digit=None, outcome='all', method='kmeans'):
        result = self.predictions(seed, setting)
        return np.flatnonzero(self.module.outcome_mask(result['labels'], result['direct'],
                             result[method], outcome, digit))

    def example(self, seed, setting, index=0, digit=None, outcome='all', method='kmeans'):
        self._require(seed, setting)
        return self._call('example', seed, setting.kind, setting.level, setting.k,
                          setting.beta, setting.steps, digit=digit, outcome=outcome,
                          filter_method=method, index=index)

    def confusions(self, seed, setting):
        result = self.predictions(seed, setting)
        matrices = {m: self.module.confusion_counts(result['labels'], result[m]) for m in ALL_METHODS}
        paired = []
        for m in METHODS:
            a, b = result[m] == result['labels'], result['direct'] == result['labels']
            paired.append(dict(method=m, helped=int((a & ~b).sum()), harmed=int((~a & b).sum()),
                               accuracy=float(a.mean()), delta_vs_direct=float(a.mean()-b.mean())))
        return matrices, pd.DataFrame(paired)

    def table(self, name):
        return self._call('source_table', name)

    def training(self):
        try:
            return self.table('training_history.csv')
        except Unavailable:
            records = []
            with LOCK:
                for seed in self.cfg['seeds']:
                    folder = self.source/f'seed_{seed}'
                    meta = self.module.verified_metadata(folder/'model.json')
                    if 'training_history.json' not in meta['files']:
                        raise Unavailable('No verified training history was saved with this checkpoint.')
                    history = json.loads((folder/'training_history.json').read_text(encoding='utf8'))
                    records.extend(dict(seed=seed, **r) for r in history['history'])
            return pd.DataFrame(records)

    def costs(self):
        return self._call('construction_costs')

    def geometry(self, seed, k, digit):
        key = (seed, k, digit)
        with LOCK:
            if self._geometry_cache is None or self._geometry_cache[0] != key:
                self._geometry_cache = (key, self._call('geometry', seed, k, digit))
            return self._geometry_cache[1]

    def metrics(self, setting, axis='level', layer='L8'):
        if self.rows.empty:
            raise Unavailable('No evaluation tables were exported. Load a completed comparison to view accuracy charts.')
        rows = self.rows.copy()
        if 'layer' in rows:
            rows = rows[rows.layer.eq(layer) | rows.method.eq('direct')]
        if axis == 'level':
            family = setting.kind
            if family == 'clean':
                families = [f for f in ('gaussian', 'salt_pepper', 'occlusion') if rows.kind.eq(f).any()]
                family = families[0] if families else 'clean'
            rows = rows[rows.kind.isin(['clean', family])]
            for col, value in [('k', setting.k), ('beta', setting.beta), ('steps', setting.steps)]:
                rows = rows[rows[col].eq(value) | rows.method.eq('direct')]
            rows.attrs['family'] = family
        else:
            rows = rows[rows.kind.eq(setting.kind) & rows.level.eq(setting.level)]
            for col, value in [('k', setting.k), ('beta', setting.beta), ('steps', setting.steps)]:
                if col != axis:
                    rows = rows[rows[col].eq(value) | rows.method.eq('direct')]
            # CNN is independent of capacity, beta and retrieval depth.
            direct = rows[rows.method.eq('direct')]
            memory = rows[rows.method.isin(METHODS)]
            if len(direct) and len(memory):
                copies = [direct.assign(**{axis: value}) for value in sorted(memory[axis].unique())]
                rows = pd.concat([memory, *copies], ignore_index=True)
        if not rows.method.isin(METHODS).any():
            raise Unavailable('No exported evaluation rows match these settings.')
        # Never average multiple corruption conditions into one curve point.
        if rows.duplicated(['seed', 'method', axis]).any():
            raise ValueError('Duplicate seed/condition rows would distort the chart.')
        return rows


def aggregate_accuracy(rows, axis='level'):
    grouped = rows.groupby(['method', axis]).accuracy.agg(['mean', 'std', 'count']).reset_index()
    grouped['std'] = grouped['std'].fillna(0.)
    return grouped
