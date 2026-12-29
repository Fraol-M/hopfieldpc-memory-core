"""Interactive, read-only views of frozen Hopfield experiments (Jupyter/Colab).

No training, model selection, downloads, or artifact writes. Query embeddings must
already exist. Only classifier/retrieval inference is performed when needed.
"""
from collections import OrderedDict
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from fh_common import (METHODS, array_hash, corruption_seed, corrupt_images, digest,
                       file_hash, implementation_identity, retrieve, validate_bank)
from fh_reports import COLORS, NAMES
from fixed_memory_sweep import (FixedMemorySweep, diagnostic_context, read_arrays,
                                verified_metadata)


class Unavailable(ValueError):
    """The requested saved setting or artifact is unavailable."""


def confusion_counts(labels, predictions):
    matrix = np.zeros((10, 10), dtype=np.int64)
    np.add.at(matrix, (np.asarray(labels, dtype=int), np.asarray(predictions, dtype=int)), 1)
    return matrix


def outcome_mask(labels, direct, prediction, outcome='all', digit=None):
    labels, direct, prediction = map(np.asarray, (labels, direct, prediction))
    a, b = prediction == labels, direct == labels
    masks = {'all': np.ones(len(labels), dtype=bool), 'helped': a & ~b,
             'harmed': ~a & b, 'wrong': ~a, 'both wrong': ~a & ~b}
    mask = masks[outcome].copy()
    if digit is not None:
        mask &= labels == digit
    return mask


class MemoryExplorer:
    """Open an explicit source and optional completed sweep; never pick a run.

    Uses the existing sweep's checkpoint/split/bank validation without calling
    its run/_prepare methods, which create output folders. Only one seed and two
    prediction conditions are kept in memory at a time.
    """
    def __init__(self, source_run, data_dir, comparison_run=None, *, device='cpu',
                 allow_smoke=False, data=None):
        self.source = Path(source_run).expanduser().resolve()
        self.reader = FixedMemorySweep(self.source, data_dir, device=device,
                                      allow_smoke=allow_smoke, data=data)
        audit = self.reader.audit()
        if not audit['ready']:
            raise Unavailable('Restore the saved artifacts / local MNIST files:\n' + '\n'.join(audit['missing']))
        self.cfg = self.reader.cfg
        self.manifest = self.reader.original
        identity = implementation_identity()
        for key in ('runtime_sha256', 'reference_sha256'):
            if identity[key] != self.manifest['protocol']['source'][key]:
                raise ValueError(f'Original implementation fingerprint differs: {key}')
        from fh_common import load_mnist
        self.reader.data = tuple(data) if data is not None else load_mnist(Path(data_dir))
        if array_hash(*self.reader.data) != self.manifest['protocol']['data_sha256']:
            raise ValueError('Dataset fingerprint differs from the saved experiment')
        self.source_hash = file_hash(self.source/'manifest.json')
        self.comparison = Path(comparison_run).expanduser().resolve() if comparison_run else None
        self.sweep_manifest = None
        if self.comparison:
            self.sweep_manifest = json.loads((self.comparison/'manifest.json').read_text(encoding='utf8'))
            m = self.sweep_manifest
            if m['status'] != 'complete' or not m.get('read_only_verified'):
                raise ValueError('Choose a completed, read-only-verified comparison')
            context = m['context']
            if context['original_manifest_sha256'] != self.source_hash:
                raise ValueError('Comparison belongs to a different source manifest')
            if any(file_hash(self.source/p) != sha for p, sha in context['original_inputs'].items()):
                raise ValueError('Comparison inputs differ from the saved source')
        self._prepared = None
        self._predictions = OrderedDict()
        self._images = None
        self.rows = self._load_rows()

    def _checked_table(self, root, name, manifest):
        path = root/name
        if not path.exists():
            raise Unavailable(f'{name} is not saved in {root}')
        if not manifest or name not in manifest['files']:
            raise Unavailable(f'{name} has no export checksum; regenerate the report with its original runtime')
        if file_hash(path) != manifest['files'][name]:
            raise ValueError(f'Export checksum mismatch: {path}')
        return pd.read_csv(path)

    def source_table(self, name):
        path = self.source/'export_manifest.json'
        manifest = json.loads(path.read_text(encoding='utf8')) if path.exists() else None
        return self._checked_table(self.source, name, manifest)

    def construction_costs(self):
        try:
            return self.source_table('construction.csv')
        except Unavailable:
            # Fresh sweep sources skip report generation but retain measured
            # construction costs in each committed main-budget bank metadata.
            records = []
            for seed in self.cfg['seeds']:
                for method in METHODS:
                    path = self.source/f'seed_{seed}/banks/{method}_k{self.cfg["main_capacity"]}.json'
                    meta = verified_metadata(path)
                    if not meta.get('costs'):
                        raise Unavailable('Construction measurements were not saved for this source')
                    bank = read_arrays(path.with_suffix('.npz'))
                    records.append(dict(meta['costs'], seed=seed, method=method,
                                        prototype_vector_bytes=bank['values'].nbytes))
            return pd.DataFrame(records)

    def _load_rows(self):
        parts = []
        try:
            original = self.source_table('accuracy.csv')
            original['steps'] = 1
            parts.append(original)
        except Unavailable:
            pass
        if self.comparison:
            sweep = self._checked_table(self.comparison, 'per_seed.csv', self.sweep_manifest)
            sweep['kind'] = np.where(sweep.sigma.eq(0), 'clean', 'gaussian')
            sweep['level'] = sweep.sigma
            sweep['k'] = self.sweep_manifest['context']['config']['capacity']
            direct = sweep[['seed', 'kind', 'level', 'direct_accuracy']].drop_duplicates()
            if direct.duplicated(['seed', 'kind', 'level']).any():
                raise ValueError('Inconsistent paired direct-CNN results')
            direct = direct.rename(columns={'direct_accuracy': 'accuracy'})
            direct = direct.assign(method='direct', k=0, beta=0., steps=1)
            parts.extend([sweep, direct])
        if not parts:
            return pd.DataFrame()
        rows = pd.concat(parts, ignore_index=True)
        keys = ['seed', 'method', 'k', 'beta', 'steps', 'kind', 'level']
        if (rows.groupby(keys).accuracy.agg(lambda x: x.max()-x.min()) > 1e-10).any():
            raise ValueError('Original and comparison accuracies disagree; do not combine these reports')
        return rows.drop_duplicates(keys)

    def _seed(self, seed):
        if seed not in self.cfg['seeds']:
            raise Unavailable('Seed was not trained in this run')
        if file_hash(self.source/'manifest.json') != self.source_hash:
            raise ValueError('Source manifest changed; reopen the explorer')
        if self._prepared is None or self._prepared['seed'] != seed:
            with diagnostic_context(self.cfg['threads']):
                self._prepared = self.reader._seed(seed)
            self._predictions.clear()
            self._images = None
        return self._prepared

    def _bank(self, p, method, k):
        folder = p['root']/f'banks/{method}_k{k}'
        if not folder.with_suffix('.json').exists():
            raise Unavailable(f'{method}: K={k} bank was not saved')
        meta = verified_metadata(folder.with_suffix('.json'))
        embedding_meta = verified_metadata(p['root']/'embeddings.json')
        if meta['cache_key'] != digest(dict(embeddings=embedding_meta['cache_key'], method=method, k=k)):
            raise ValueError('Memory bank provenance differs from the selected embedding/method/capacity')
        bank = read_arrays(folder.with_suffix('.npz'))
        train = read_arrays(p['root']/'embeddings.npz')
        bank['center'] = train['center']
        validate_bank(*(torch.from_numpy(bank[key]) for key in ('values', 'labels', 'center')),
                      k, 10, self.cfg['epsilon'])
        if method != 'kmeans':
            lookup = {int(s): i for i, s in enumerate(train['source_ids'])}
            positions = np.array([lookup[int(s)] for s in bank['source_ids']])
            if not np.array_equal(bank['values'], train['embeddings'][positions]) or not np.array_equal(bank['labels'], train['labels'][positions]):
                raise ValueError('Exemplar does not match its training source')
        elif not np.all(bank['source_ids'] == -1):
            raise ValueError('Synthetic centers cannot claim exemplar IDs')
        return bank

    def _query(self, p, kind, level):
        name = f'test_{kind}_{float(level):g}.json'
        candidates = [p['root']/'queries'/name]
        if self.comparison:
            candidates.append(self.comparison/f'queries/seed_{p["seed"]}'/name)
        path = next((v for v in candidates if v.exists()), None)
        if path is None:
            raise Unavailable(f'No saved embeddings for {kind} {level:g}. Run that inference comparison first.')
        meta = verified_metadata(path)
        expected = digest(dict(seed_key=p['key'], model=p['model_hash'], split='test', kind=kind, level=level, stream=0))
        if meta['cache_key'] != expected:
            raise ValueError('Query/checkpoint/split/noise provenance mismatch')
        z = read_arrays(path.with_suffix('.npz'))['embeddings']
        if z.shape != (len(p['ids']['test']), 64) or not np.isfinite(z).all():
            raise ValueError('Invalid saved query embeddings')
        return z

    def validate_setting(self, k, beta, steps, kind, level):
        original = steps == 1 and k in self.cfg['capacities'] and beta in self.cfg['betas'] and (k == self.cfg['main_capacity'] or beta == self.cfg['main_beta'])
        sweep = False
        if self.sweep_manifest:
            c = self.sweep_manifest['context']['config']
            sweep = k == c['capacity'] and beta in c['betas'] and steps in c['steps'] and (kind == 'clean' or kind == 'gaussian' and level in c['gaussian_sigmas'])
        if not original and not sweep:
            raise Unavailable('This beta / capacity / step combination was not part of the saved protocol')

    @torch.no_grad()
    def predictions(self, seed, kind, level, k, beta, steps):
        self.validate_setting(k, beta, steps, kind, level)
        p = self._seed(seed)
        key = (seed, kind, level, k, beta, steps)
        if key in self._predictions:
            return self._predictions[key]
        z = self._query(p, kind, level)
        labels = self.reader.data[3][p['ids']['test']].numpy()
        device = self.reader.device
        banks = {m: self._bank(p, m, k) for m in METHODS}
        result = {m: [] for m in ('direct', *METHODS)}
        with diagnostic_context(self.cfg['threads']):
            for start in range(0, len(z), self.cfg['eval_batch_size']):
                q = torch.from_numpy(z[start:start+self.cfg['eval_batch_size']]).to(device)
                result['direct'].append(p['model'].head(q).argmax(1).cpu().numpy())
                for method, bank in banks.items():
                    h = q
                    for _ in range(steps):
                        h = retrieve(h, torch.from_numpy(bank['values']).to(device), torch.from_numpy(bank['center']).to(device), beta, self.cfg['epsilon'])
                    result[method].append(p['model'].head(h).argmax(1).cpu().numpy())
        result = {m: np.concatenate(v) for m, v in result.items()}
        result.update(labels=labels, source_ids=p['ids']['test'])
        # Verify against saved predictions when the original single-step export exists.
        saved = p['root']/f'predictions/{kind}_{float(level):g}.npz'
        if saved.exists() and steps == 1:
            verified_metadata(p['root']/'evaluation.json')
            previous = read_arrays(saved)
            if not np.array_equal(previous['source_ids'], result['source_ids']) or not np.array_equal(previous['labels'], labels):
                raise ValueError('Saved predictions are not paired with these test examples')
            for method in ('direct', *METHODS):
                name = 'direct' if method == 'direct' else f'{method}_k{k}_beta{beta:g}'
                if name in previous and not np.array_equal(previous[name], result[method]):
                    raise ValueError('Predictions differ from the original runtime; use its compatible device/environment')
        self._predictions[key] = result
        while len(self._predictions) > 2:
            self._predictions.popitem(last=False)
        return result

    @torch.no_grad()
    def example(self, seed, kind, level, k, beta, steps, *, digit=None,
                outcome='all', filter_method='kmeans', index=0, top=3):
        result = self.predictions(seed, kind, level, k, beta, steps)
        selected = np.flatnonzero(outcome_mask(result['labels'], result['direct'], result[filter_method], outcome, digit))
        if not len(selected):
            raise Unavailable('No examples match this digit / outcome filter')
        if not 0 <= index < len(selected):
            raise Unavailable(f'Example index must be between 0 and {len(selected)-1}')
        i = int(selected[index]); p = self._seed(seed)
        image_key = (seed, kind, level)
        if self._images is None or self._images[0] != image_key:
            clean = self.reader.data[2][p['ids']['test']]
            noisy = clean
            if kind != 'clean':
                generator = torch.Generator().manual_seed(corruption_seed(seed, kind, level, stream=0))
                noisy = corrupt_images(clean, kind, level, generator)
            self._images = (image_key, clean, noisy)
        clean, noisy = (v[i].numpy() for v in self._images[1:])
        q = torch.from_numpy(self._query(p, kind, level)[i:i+1]).to(self.reader.device)
        details = {}
        train = read_arrays(p['root']/'embeddings.npz')
        for method in METHODS:
            bank = self._bank(p, method, k)
            h = q
            for _ in range(steps):
                h, weights = retrieve(h, torch.from_numpy(bank['values']).to(h.device), torch.from_numpy(bank['center']).to(h.device), beta, self.cfg['epsilon'], return_attention=True)
            weights = weights[0].cpu().numpy()
            ranked = np.argsort(-weights, kind='stable')[:top]
            memories = []
            for j in ranked:
                sid = int(bank['source_ids'][j])
                proxy = method == 'kmeans'
                if proxy:
                    same = np.flatnonzero(train['labels'] == bank['labels'][j])
                    closest = same[np.argmin(np.linalg.norm(train['embeddings'][same]-bank['values'][j], axis=1))]
                    sid = int(train['source_ids'][closest])
                memories.append(dict(image=self.reader.data[0][sid].numpy(), source_id=sid,
                                     label=int(bank['labels'][j]), weight=float(weights[j]), proxy=proxy))
            details[method] = dict(prediction=int(result[method][i]),
                class_attention=np.bincount(bank['labels'], weights=weights, minlength=10), memories=memories)
        return dict(clean=clean, noisy=noisy, source_id=int(result['source_ids'][i]),
                    label=int(result['labels'][i]), direct=int(result['direct'][i]), methods=details,
                    matched=len(selected), index=index,
                    setting=f'Seed {seed}, {kind} {level:g}, K={k}/digit, beta={beta:g}, steps={steps}')

    def metric_rows(self, k, beta, steps, kind):
        if self.rows.empty:
            raise Unavailable('No exported evaluation tables. Complete the comparison first.')
        rows = self.rows
        mask = rows.method.eq('direct') | (rows.k.eq(k) & rows.beta.eq(beta) & rows.steps.eq(steps))
        return rows[mask & rows.kind.isin(['clean', kind])].copy()

    def geometry(self, seed, k, digit):
        from fh_diagnostics import shared_pca
        p = self._seed(seed)
        train = read_arrays(p['root']/'embeddings.npz')
        banks = {m: {key: torch.from_numpy(value) for key, value in self._bank(p, m, k).items()} for m in METHODS}
        return shared_pca(train['embeddings'], train['labels'], train['source_ids'], banks, digit)


def plot_example(example, methods=METHODS):
    fig = plt.figure(figsize=(4*len(methods), 10), layout='constrained')
    grid = fig.add_gridspec(5, len(methods))
    for col, (name, image) in enumerate([('Clean', example['clean']), ('Evaluated input', example['noisy'])]):
        ax = fig.add_subplot(grid[0, col]); ax.imshow(image.squeeze(), cmap='gray', vmin=0, vmax=1)
        ax.set_title(name); ax.axis('off')
    for col, method in enumerate(methods):
        detail = example['methods'][method]
        ax = fig.add_subplot(grid[1, col])
        ax.bar(range(10), detail['class_attention'], color=COLORS[method])
        ax.set(ylim=(0, 1), xticks=range(10), title=f'{NAMES[method]}: predicts {detail["prediction"]}', xlabel='Memory class', ylabel='Attention mass')
        for row, memory in enumerate(detail['memories']):
            ax = fig.add_subplot(grid[row+2, col]); ax.imshow(memory['image'].squeeze(), cmap='gray', vmin=0, vmax=1)
            label = 'Center proxy (not the center)' if memory['proxy'] else 'Selected training exemplar'
            ax.set_title(f'{label}\nID {memory["source_id"]}, digit {memory["label"]}, weight {memory["weight"]:.3f}', fontsize=9)
            ax.axis('off')
    fig.suptitle(f'{example["setting"]}\nTest ID {example["source_id"]}; true digit {example["label"]}; CNN predicts {example["direct"]}\n'
                 f'Match {example["index"]+1}/{example["matched"]}. Attention is routing mass, not classifier confidence.')
    return fig


def launch_explorer(explorer):
    """Display controls; calculation runs only when the user presses Update view."""
    import ipywidgets as w
    from IPython.display import display, clear_output
    cfg = explorer.cfg
    sweep = explorer.sweep_manifest['context']['config'] if explorer.sweep_manifest else {}
    view = w.Dropdown(description='View', options=['Overview', 'Confusions', 'Examples', 'Training', 'Geometry', 'Cost', 'Capacity', 'Beta', 'Steps'])
    seed = w.Dropdown(description='Seed', options=cfg['seeds'])
    capacity = w.Dropdown(description='Per digit', options=cfg['capacities'], value=cfg['main_capacity'])
    beta = w.Dropdown(description='Beta', options=sorted(set(cfg['betas'] + sweep.get('betas', []))), value=cfg['main_beta'])
    steps = w.Dropdown(description='Steps', options=sweep.get('steps', [1]))
    conditions = {('clean', 0.)}
    if not explorer.rows.empty:
        conditions.update((r.kind, float(r.level)) for r in explorer.rows[['kind', 'level']].drop_duplicates().itertuples())
    condition = w.Dropdown(description='Input', options=[(f'{a} {b:g}', (a, b)) for a, b in sorted(conditions)])
    digit = w.Dropdown(description='Digit', options=[('All', None)] + [(str(d), d) for d in range(10)])
    outcome = w.Dropdown(description='Outcome', options=['all', 'helped', 'harmed', 'wrong', 'both wrong'])
    method = w.Dropdown(description='Filter method', options=[(NAMES[m], m) for m in METHODS])
    index = w.BoundedIntText(description='Match index', min=0, max=9999, value=0)
    zoom = w.Checkbox(description='Zoom accuracy axis', value=False)
    update = w.Button(description='Update view', button_style='primary', icon='refresh')
    output = w.Output()

    def render(_):
        with output:
            clear_output(wait=True)
            figures = []
            try:
                kind, level = condition.value
                k, b, depth = capacity.value, beta.value, steps.value
                if view.value in ('Examples', 'Confusions'):
                    explorer.validate_setting(k, b, depth, kind, level)
                if view.value == 'Examples':
                    sample = explorer.example(seed.value, kind, level, k, b, depth,
                        digit=digit.value, outcome=outcome.value, filter_method=method.value, index=index.value)
                    figures.append(plot_example(sample))
                elif view.value == 'Confusions':
                    r = explorer.predictions(seed.value, kind, level, k, b, depth)
                    fig, axes = plt.subplots(1, 5, figsize=(19, 4), layout='constrained')
                    matrices = [confusion_counts(r['labels'], r[m]) for m in ('direct', *METHODS)]
                    vmax = max(a.max() for a in matrices)
                    for ax, m, matrix in zip(axes, ('direct', *METHODS), matrices):
                        im = ax.imshow(matrix, vmin=0, vmax=vmax, cmap='Blues')
                        ax.set(title=f'{NAMES[m]}\n{np.trace(matrix)/matrix.sum():.2%}', xlabel='Predicted', ylabel='True', xticks=range(10), yticks=range(10))
                    fig.colorbar(im, ax=axes, label='Example count'); figures.append(fig)
                    fig.suptitle(f'Seed {seed.value}, {kind} {level:g}; K={k}/digit, beta={b:g}, steps={depth}')
                    display(pd.DataFrame([dict(method=NAMES[m], helped=int(((r[m]==r['labels']) & (r['direct']!=r['labels'])).sum()), harmed=int(((r[m]!=r['labels']) & (r['direct']==r['labels'])).sum())) for m in METHODS]))
                elif view.value == 'Geometry':
                    d = 0 if digit.value is None else digit.value
                    pca = explorer.geometry(seed.value, k, d)
                    fig, axes = plt.subplots(1, 4, figsize=(17, 4), layout='constrained')
                    for j, (ax, m) in enumerate(zip(axes, METHODS)):
                        ax.scatter(*pca['background'].T, c='#cccccc', s=3, rasterized=True)
                        ax.scatter(*pca['representatives'][j].T, c=COLORS[m], marker='X' if m=='kmeans' else 'o', edgecolors='black', s=65)
                        ax.set(title=NAMES[m], xlim=pca['limits'][:, 0], ylim=pca['limits'][:, 1], xlabel='PC1', ylabel='PC2')
                    fig.suptitle(f'Seed {seed.value}, digit {d}: shared training-only PCA ({pca["explained_variance_ratio"].sum():.1%} variance). 2D projection only.')
                    figures.append(fig)
                    try:
                        quality = explorer.source_table('memory_quality_per_class.csv')
                        print('Saved main-capacity quality measurements (raw 64D distances):')
                        if k == cfg['main_capacity']:
                            display(quality[quality.seed.eq(seed.value) & quality.label.eq(d)])
                        else:
                            print('Quality table is only available at the main capacity.')
                    except Unavailable:
                        pass
                elif view.value == 'Training':
                    try:
                        history = explorer.source_table('training_history.csv')
                    except Unavailable:
                        records = []
                        for s in cfg['seeds']:
                            root = explorer.source/f'seed_{s}'
                            verified_metadata(root/'model.json')
                            h = json.loads((root/'training_history.json').read_text(encoding='utf8'))['history']
                            records.extend(dict(seed=s, **r) for r in h)
                        history = pd.DataFrame(records)
                    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
                    for s, frame in history.groupby('seed'):
                        axes[0].plot(frame.epoch, frame.direct_loss, label=f'Seed {s}')
                        axes[1].plot(frame.epoch, frame.clean_val_accuracy*100, label=f'Seed {s}')
                    axes[0].set(ylabel='Training cross entropy', xlabel='Epoch')
                    axes[1].set(ylabel='Clean validation accuracy (%)', xlabel='Epoch', ylim=(0, 100))
                    axes[1].legend(); figures.append(fig)
                elif view.value == 'Cost':
                    costs = explorer.construction_costs()
                    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout='constrained')
                    for ax, metric, label, scale in zip(axes, ['construction_seconds', 'incremental_peak_rss_bytes', 'prototype_vector_bytes'], ['Selection time (s)', 'Incremental peak RAM (MiB)', 'Vector storage (KiB)'], [1, 2**20, 2**10]):
                        values = [costs[costs.method.eq(m)][metric].to_numpy()/scale for m in METHODS]
                        ax.bar(range(4), [v.mean() for v in values], color=[COLORS[m] for m in METHODS])
                        for j, v in enumerate(values): ax.scatter(np.full(len(v), j), v, color='black', s=12)
                        ax.set(xticks=range(4), xticklabels=[NAMES[m] for m in METHODS], ylabel=label)
                        ax.tick_params(axis='x', rotation=25)
                    fig.suptitle('Main-budget construction only; excludes shared CNN training and embedding extraction. Dots = seeds.')
                    figures.append(fig); display(costs)
                else:
                    rows = explorer.metric_rows(k, b, depth, kind)
                    x = {'Overview': 'level', 'Capacity': 'k', 'Beta': 'beta', 'Steps': 'steps'}[view.value]
                    if view.value != 'Overview':
                        rows = explorer.rows
                        rows = rows[rows.kind.eq(kind) & rows.level.eq(level)]
                        for column, value in [('k', k), ('beta', b), ('steps', depth)]:
                            if column != x: rows = rows[rows[column].eq(value) | rows.method.eq('direct')]
                    else:
                        rows = rows.copy(); rows.loc[rows.kind.eq('clean'), 'level'] = 0.
                    if rows.empty or not rows.method.isin(METHODS).any():
                        raise Unavailable('No saved metric rows for these settings')
                    fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
                    bounds = []
                    for m in ('direct', *METHODS):
                        frame = rows[rows.method.eq(m)]
                        if frame.empty: continue
                        if m == 'direct' and x != 'level':
                            mean = frame.accuracy.mean()*100
                            bounds.append(mean)
                            ax.axhline(mean, color=COLORS[m], linestyle='--', label=NAMES[m]); continue
                        stats = frame.groupby(x).accuracy.agg(['mean', 'std', 'count']).sort_index()
                        avg = stats['mean'].to_numpy()*100; sd = stats['std'].fillna(0).to_numpy()*100
                        bounds.extend(avg-sd); bounds.extend(avg+sd)
                        ax.plot(stats.index, avg, 'o-', color=COLORS[m], label=NAMES[m])
                        if (stats['count'] > 1).any(): ax.fill_between(stats.index, np.clip(avg-sd, 0, 100), np.clip(avg+sd, 0, 100), color=COLORS[m], alpha=.12)
                    title = f'{kind}; K={k}/digit, beta={b:g}, steps={depth}\nAll saved seeds; shading = sample SD (not a confidence interval)'
                    ax.set(xlabel=x, ylabel='Test accuracy (%)', ylim=(0, 100), title=title)
                    if zoom.value:
                        lo, hi = min(bounds), max(bounds)
                        padding = max(.1, (hi-lo)*.1)
                        ax.set_ylim(max(0., lo-padding), min(100., hi+padding))
                        ax.set_ylabel('Test accuracy (%) — zoomed axis')
                    ax.legend(); figures.append(fig)
                    display(rows[[c for c in ['seed', 'method', 'kind', 'level', 'k', 'beta', 'steps', 'accuracy', 'delta_vs_direct', 'helped', 'harmed'] if c in rows]])
                for fig in figures: display(fig)
                print(f'{cfg["profile"]}; {cfg["epochs"]} epochs; source {explorer.source.name}. Seed control applies to example/confusion/geometry views. Training/metric/cost views include all saved seeds.')
                if cfg['profile'].startswith('smoke'): print('SMOKE FIXTURE — execution check only; not research evidence.')
            except (Unavailable, FileNotFoundError) as error:
                print('Unavailable:', error)
            except Exception as error:
                print(f'Cannot display safely ({type(error).__name__}): {error}')
            finally:
                for fig in figures: plt.close(fig)

    update.on_click(render)
    display(w.VBox([w.HTML('<b>Frozen Hopfield research explorer</b><br>Choose a view and press Update. Saved settings only; no training or artifact writes. Examples/confusions may run frozen inference. Outcome filters use labels only after prediction.'),
                    w.HBox([view, seed, condition]), w.HBox([capacity, beta, steps]),
                    w.HBox([digit, outcome, method]), w.HBox([index, zoom, update]), output]))
    return dict(view=view, update=update, output=output, render=render)
