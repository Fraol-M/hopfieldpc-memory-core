"""Offline reader for server-exported models, data and banks."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.datasets import build_dataset_model
from benchmarks.mnist_baseline import corrupt_images
from hopfieldpc.bundles import arrays, validate_bundle
from hopfieldpc.functional import hopfield_retrieve
from dashboard.service import DashboardService, METHODS, Setting, Unavailable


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
        conditions = self.rows[['kind','level']].drop_duplicates().itertuples(index=False,name=None) if len(self.rows) else [('clean',0.)]
        self.settings = [Setting(kind, int(level) if kind=='occlusion' else float(level),8,float(self.cfg['main_beta']),1)
                         for kind,level in conditions]

    def _call(self, name, *args, **kwargs):
        if name == '_seed' and args[0] == self.bundle['seed']: return self._prepared
        raise Unavailable('This view is not included in the offline inference bundle')

    def memory_bank(self, seed, k, method):
        if seed != self.bundle['seed'] or k != 8 or method not in METHODS:
            raise Unavailable('Choose this bundle’s saved seed and K=8 memory bank')
        if method not in self._bank_cache:
            b = arrays(self.source/f'banks/{method}.npz')
            if b['values'].shape != (80,64) or b['labels'].shape != (80,) or not np.isfinite(b['values']).all():
                raise ValueError('Invalid portable memory shape/values')
            if (b['labels']<0).any() or (b['labels']>=10).any() or not np.array_equal(np.bincount(b['labels'],minlength=10),np.full(10,8)):
                raise ValueError('Each memory bank must contain eight rows per class')
            preview_ids = b.pop('preview_source_ids')
            if (preview_ids < 0).any() or (preview_ids >= len(self.reader.reader.data[0])).any():
                raise ValueError('Invalid memory preview IDs')
            with torch.inference_mode(): predictions = self.model.head(torch.from_numpy(b['values'])).argmax(1).numpy()
            self._bank_cache[method] = dict(**b, center=self._train['center'],
                images=self.reader.reader.data[0][preview_ids].numpy(), preview_source_ids=preview_ids,
                predictions=predictions, proxy=method=='kmeans', method=method, seed=seed,k=k,
                class_names=self.class_names)
        return self._bank_cache[method]

    def table(self, name):
        import pandas as pd
        if name not in self.bundle['files']: raise Unavailable(f'{name} was not exported')
        return pd.read_csv(self.source/name)

    def training(self): return self.table('training_history.csv')

    def costs(self): return self.table('construction.csv')
