"""Offline reader for server-exported models, data and banks."""
from copy import deepcopy
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.datasets import build_dataset_model
from benchmarks.mnist_baseline import corrupt_images
from benchmarks.placements import LAYERS, DIMS, bank_path, classify, features, read
from hopfieldpc.bundles import LAYER_FORMAT, arrays, validate_bundle
from hopfieldpc.functional import hopfield_retrieve
from dashboard.service import DashboardService, LOCK, METHODS, Setting, Unavailable


def retrieve(query, values, center, beta, epsilon, *, return_attention=False):
    q = F.normalize(query-center, dim=1, eps=epsilon)
    keys = F.normalize(values-center, dim=1, eps=epsilon)
    _, weights = hopfield_retrieve(q, keys, beta=beta, normalize=False)
    result = weights @ values
    return (result, weights) if return_attention else result


class PortableService(DashboardService):
    supported_views = ['Live query', 'Stored memories', 'Overview', 'Training', 'Computational cost']

    def __init__(self, source, *, allow_smoke=False):
        import pandas as pd
        self.source = Path(source).resolve()
        self.bundle = m = validate_bundle(self.source)
        self.multilayer = m['format'] == LAYER_FORMAT
        self.layers = LAYERS if self.multilayer else ('L8',)
        self.cfg = deepcopy(m['config']); self.cfg['seeds'] = [m['seed']]
        if self.cfg['profile'].startswith('smoke') and not allow_smoke:
            raise Unavailable('This is a smoke-test bundle; explicitly allow smoke artifacts to inspect it')
        self.dataset_name, self.dataset_key = m['dataset'], m['dataset_key']
        self.class_names = m['class_names']
        self.capacities = [8]
        self.model = build_dataset_model(m['seed'], m['dataset_key'])
        state = torch.load(self.source/'weights.pt', map_location='cpu', weights_only=True)
        self.model.load_state_dict(state, strict=True)
        if any(not torch.isfinite(v).all() for v in self.model.state_dict().values()):
            raise ValueError('Nonfinite model weights')
        self.model.eval().requires_grad_(False)
        self._train = arrays(self.source/'embeddings.npz')
        pixels = arrays(self.source/'pixels.npz')
        def decode(value):
            tensor = torch.from_numpy(value)
            tensor = tensor.float().div(255) if tensor.dtype == torch.uint8 else tensor.float()
            if tensor.ndim != 4 or tuple(tensor.shape[1:]) != (1,28,28) or not torch.isfinite(tensor).all() or tensor.min()<0 or tensor.max()>1:
                raise ValueError('Invalid offline image pixels')
            return tensor
        data = (decode(pixels['train_images']), torch.from_numpy(pixels['train_labels']).long(),
                decode(pixels['test_images']), torch.from_numpy(pixels['test_labels']).long())
        z, labels, ids = (self._train[k] for k in ('embeddings','labels','source_ids'))
        if z.shape != (len(ids),64) or len(np.unique(ids)) != len(ids) or not np.isfinite(z).all():
            raise ValueError('Invalid offline feature pool')
        if len(ids) != m['training_embeddings'] or (not self.cfg['profile'].startswith('smoke') and len(ids) != 55000):
            raise ValueError('Training-pool size differs from the declared bundle scope')
        if (ids < 0).any() or (ids >= len(data[0])).any() or not np.array_equal(data[1][ids].numpy(), labels):
            raise ValueError('Feature IDs do not match the bundled training pixels/labels')
        self._prepared = dict(model=self.model, root=self.source, seed=m['seed'])
        self.reader = SimpleNamespace(reader=SimpleNamespace(data=data, device=torch.device('cpu')),
                                      _prepared=self._prepared, comparison=None)
        self.module = SimpleNamespace(corrupt_images=corrupt_images, retrieve=retrieve,
                                      read_arrays=lambda path:self._train if Path(path)==self.source/'embeddings.npz' else arrays(path))
        self._bank_cache = {}
        self.rows = self.table('accuracy.csv') if 'accuracy.csv' in m['files'] else pd.DataFrame()
        # Server exports evaluate exactly one read; legacy dashboard tables carry
        # this column explicitly, whereas the server CSV records it in metadata.
        if len(self.rows) and 'steps' not in self.rows:
            self.rows = self.rows.assign(steps=1)
        if self.multilayer:
            expected = {('none', 'direct'), *((layer, method) for layer in LAYERS for method in METHODS)}
            if (self.rows.empty or not self.rows.seed.eq(m['seed']).all()
                    or not self.rows.accuracy.between(0, 1).all()
                    or self.rows.duplicated(['layer', 'method', 'kind', 'level']).any()
                    or any(set(zip(r.layer, r.method)) != expected
                           for _, r in self.rows.groupby(['kind', 'level']))):
                raise ValueError('Invalid or incomplete multi-layer evaluation')
        conditions = self.rows[['kind','level']].drop_duplicates().itertuples(index=False,name=None) if len(self.rows) else [('clean',0.)]
        self.settings = [Setting(kind, int(level) if kind=='occlusion' else float(level),8,float(self.cfg['main_beta']),1)
                         for kind,level in conditions]

    def _call(self, name, *args, **kwargs):
        if name == '_seed' and args[0] == self.bundle['seed']: return self._prepared
        raise Unavailable('This view is not included in the offline inference bundle')

    def memory_bank(self, seed, k, method, layer='L8'):
        if seed != self.bundle['seed'] or k != 8 or method not in METHODS or layer not in self.layers:
            raise Unavailable('Choose this bundle’s saved seed and K=8 memory bank')
        if (layer, method) not in self._bank_cache:
            b = arrays(self.source/bank_path(layer, method))
            center = self._train['center'] if layer == 'L8' else b.pop('center')
            if (b['values'].shape != (80, DIMS[layer]) or b['labels'].shape != (80,)
                    or center.shape != (DIMS[layer],) or not np.isfinite(center).all()
                    or b['values'].dtype != np.float32 or not np.isfinite(b['values']).all()):
                raise ValueError('Invalid portable memory shape/values')
            if (b['labels']<0).any() or (b['labels']>=10).any() or not np.array_equal(np.bincount(b['labels'],minlength=10),np.full(10,8)):
                raise ValueError('Each memory bank must contain eight rows per class')
            preview_ids = b.pop('preview_source_ids')
            if (preview_ids < 0).any() or (preview_ids >= len(self.reader.reader.data[0])).any():
                raise ValueError('Invalid memory preview IDs')
            if (preview_ids.shape != (80,) or not np.isin(preview_ids, self._train['source_ids']).all()
                    or not np.array_equal(self.reader.reader.data[1][preview_ids].numpy(), b['labels'])
                    or (method == 'kmeans' and not (b['source_ids'] == -1).all())
                    or (method != 'kmeans' and not np.array_equal(preview_ids, b['source_ids']))):
                raise ValueError('Memory sources do not match training split or class')
            with torch.inference_mode():
                predictions = classify(self.model, torch.from_numpy(b['values']), layer).argmax(1).numpy()
            self._bank_cache[layer, method] = dict(**b, center=center, layer=layer,
                images=self.reader.reader.data[0][preview_ids].numpy(), preview_source_ids=preview_ids,
                predictions=predictions, proxy=method=='kmeans', method=method, seed=seed,k=k,
                class_names=self.class_names)
        return self._bank_cache[layer, method]

    @torch.inference_mode()
    def query_layers(self, preview, seed, k, beta, steps, layer='all'):
        """One shared image, independent replacement at each selected depth."""
        from dashboard.query import image_tensor
        if not self.multilayer or layer not in ('all', *self.layers):
            raise Unavailable('Select a phase 1 model to compare layers')
        if not math.isfinite(beta) or beta <= 0 or type(steps) is not int or not 1 <= steps <= 20:
            raise ValueError('Choose a positive beta and between 1 and 20 reads')
        x = image_tensor(preview['noisy'])

        def prediction(logits):
            probs = logits.softmax(1)[0]
            pred = int(probs.argmax())
            return dict(prediction=pred, prediction_name=self.class_names[pred],
                        confidence=float(probs[pred]), probabilities=probs.numpy().copy(),
                        correct=None if preview['label'] is None else pred == preview['label'])

        with LOCK:
            if self.model.training or any(p.requires_grad for p in self.model.parameters()):
                raise ValueError('Only frozen checkpoints can be queried')
            result = dict(preview=preview, seed=seed, k=k, beta=beta, steps=steps,
                          direct=prediction(self.model.head(self.model.encoder(x))), layer=layer)
            layers = {}
            for depth in self.layers if layer == 'all' else (layer,):
                q = features(self.model, x, depth)
                methods = {}
                for method in METHODS:
                    bank = self.memory_bank(seed, k, method, depth)
                    values, center = (torch.from_numpy(bank[key]) for key in ('values', 'center'))
                    states = [q]
                    for _ in range(steps):
                        h, weights = read(states[-1], values, center, beta, self.cfg['epsilon'])
                        states.append(h)
                    idx = int(weights[0].argmax())
                    methods[method] = dict(**prediction(classify(self.model, h, depth)),
                        weights=weights[0].numpy(), states=torch.cat(states).numpy(),
                        retrieved_vector=h[0].numpy(), layer=depth, top_index=idx,
                        top_weight=float(weights[0, idx]), top_image=bank['images'][idx],
                        top_label=int(bank['labels'][idx]), proxy=bank['proxy'],
                        top_label_name=self.class_names[int(bank['labels'][idx])],
                        top_source_id=int(bank['preview_source_ids'][idx]))
                layers[depth] = dict(methods=methods, query_vector=q[0].numpy())
        if layer == 'all':
            return dict(result, layers=layers)
        return dict(result, **layers[layer])

    def recall(self, layer):
        from dashboard.recall import RecallReport
        from benchmarks.placements import LAYER_NAMES
        frame = self.table('recall.csv')
        frame = frame.loc[frame.layer == layer]
        seed = self.bundle['seed']
        if (frame.empty or not frame.model_seed.eq(seed).all() or not frame.n.eq(80).all()
                or set(frame.bank) != set(METHODS) or not frame.top1_row.between(0, 1).all()
                or not np.isfinite(frame.relative_l2).all() or (frame.relative_l2 < 0).any()
                or set(frame['read']) != {1, 2, 3}
                or frame.duplicated(['bank', 'read', 'noise', 'beta']).any()):
            raise ValueError('Invalid phase 1 recall measurements')
        return RecallReport(frame, seed, (seed,), f'{self.dataset_name} / {LAYER_NAMES[layer]}')

    def table(self, name):
        import pandas as pd
        if name not in self.bundle['files']: raise Unavailable(f'{name} was not exported')
        return pd.read_csv(self.source/name)

    def training(self): return self.table('training_history.csv')

    def costs(self): return self.table('construction.csv')
