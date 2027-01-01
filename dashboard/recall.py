"""Read saved self-recall measurements for a matching offline model."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dashboard.discovery import bundle_catalog, read_json, sha
from dashboard.service import METHODS, Unavailable


@dataclass
class RecallReport:
    rows: pd.DataFrame
    seed: int
    seeds: tuple
    dataset: str

    def conditions(self, prototypes):
        return self.rows[self.rows.bank.ne('original') == prototypes]

    def summary(self, *, prototypes, noise, size, beta, average):
        rows = self.conditions(prototypes)
        rows = rows[rows.noise.eq(noise) & rows.n.eq(size) & rows.beta.eq(beta)]
        if not average:
            rows = rows[rows.model_seed.eq(self.seed)]
        seeds = self.seeds if average else (self.seed,)
        banks = METHODS if prototypes else ('original',)
        if len(rows) != len(seeds)*len(banks)*3:
            raise Unavailable('This setting has no complete three-read comparison.')
        summary = rows.groupby(['bank', 'read']).agg(
            selection=('top1_row', 'mean'), selection_sd=('top1_row', 'std'),
            error=('relative_l2', 'mean'), error_sd=('relative_l2', 'std')).reset_index()
        summary.attrs.update(dataset=self.dataset, seeds=seeds, prototypes=prototypes,
                             noise=noise, size=size, beta=beta)
        return summary


def _layer_rows(folder, bundle, layer):
    from itertools import product
    path = folder/'recall.csv'
    if path.is_symlink() or sha(path.read_bytes()) != bundle['files']['recall.csv']['sha256']:
        raise ValueError('Recall checksum mismatch')
    frame = pd.read_csv(path)
    frame = frame.loc[frame.layer == layer]
    expected = set(product(METHODS, (1, 2, 3), (0., .15, .35), (20., 100., 200.)))
    actual = set(zip(frame.bank, frame['read'], frame.noise, frame.beta))
    if (len(frame) != len(expected) or actual != expected or not frame.n.eq(80).all()
            or not frame.score.eq('centered_cosine').all() or not frame.model_seed.eq(bundle['seed']).all()
            or not frame.top1_row.between(0, 1).all() or not np.isfinite(frame.relative_l2).all()
            or (frame.relative_l2 < 0).any()):
        raise ValueError('Invalid phase 1 recall measurements')
    return frame


def layer_report(folder, bundle, layer):
    """A partial install always shows just the selected seed."""
    from benchmarks.placements import LAYER_NAMES
    from hopfieldpc.bundles import LAYER_FORMAT
    seed = bundle['seed']
    dataset = f'{bundle["dataset"]} / {LAYER_NAMES[layer]}'
    selected = _layer_rows(folder, bundle, layer)
    single = RecallReport(selected, seed, (seed,), dataset)
    if bundle['config']['profile'].startswith('smoke') or not bundle.get('phase1_protocol'):
        return single
    frames = {seed: selected}
    for path in folder.parent.glob('*/bundle.json'):
        if path.parent == folder or path.parent.is_symlink():
            continue
        try:
            other = read_json(path)
            if (other.get('format') != LAYER_FORMAT or other['dataset_key'] != bundle['dataset_key']
                    or other.get('phase1_protocol') != bundle['phase1_protocol']
                    or other['config']['profile'] != bundle['config']['profile']):
                continue
            sibling = other['seed']
            if sibling not in (0, 1, 2) or sibling in frames:
                return single
            frames[sibling] = _layer_rows(path.parent, other, layer)
        except (KeyError, ValueError, TypeError, OSError, AttributeError):
            continue
    if set(frames) != {0, 1, 2}:
        return single
    return RecallReport(pd.concat(frames.values(), ignore_index=True), seed, (0, 1, 2), dataset)


def _read_seed(folder, model, checksums):
    manifest = read_json(folder/'manifest.json')
    cfg = manifest['config']
    if manifest['input_sha256']['original'] != model['files']['embeddings.npz']['sha256']:
        raise Unavailable('These results used different training embeddings.')
    if cfg['profile'] != 'full' or cfg['reads'] != 3 or 'centered_cosine' not in cfg['scores']:
        raise Unavailable('Choose a full three-read experiment with centered cosine scoring.')
    if manifest['noise_definition'] != 'q=x+sigma*norm(x)*unit_gaussian_direction':
        raise Unavailable('The recall experiment uses a different definition of noise.')
    path = folder/'summary.csv'
    expected = checksums.get((model['dataset_key'], model['seed']))
    if expected and sha(path.read_bytes()) != expected:
        raise Unavailable('The saved recall CSV differs from its recorded checksum.')
    rows = pd.read_csv(path)
    rows = rows.loc[rows.score.eq('centered_cosine')].copy()
    keys = ['bank', 'n', 'beta', 'noise', 'read']
    if (rows.empty or not rows.complete.eq(True).all() or not rows.tested_rows.eq(rows.n).all()
            or rows.duplicated(keys).any() or rows[keys].isna().any().any()
            or not rows.bank.isin(['original', *METHODS]).all()
            or not np.isfinite(rows[['top1_row', 'relative_l2', 'beta', 'noise', 'n']]).all().all()
            or not rows.top1_row.between(0, 1).all() or (rows.relative_l2 < 0).any()
            or (rows.noise < 0).any() or (rows.beta <= 0).any() or (rows.n <= 0).any()
            or (rows.n % 1 != 0).any() or not rows['read'].isin([1, 2, 3]).all()
            or not rows.groupby(keys[:-1]).size().eq(3).all()):
        raise Unavailable('The recall CSV has incomplete, duplicate or invalid measurements.')
    original = rows[rows.bank.eq('original')]
    if original.empty or original.n.max() > model['training_embeddings']:
        raise Unavailable('The original bank size is incompatible with this model.')
    extra = rows[rows.bank.ne('original')]
    if not extra.empty:
        if not extra.n.eq(80).all() or not extra.groupby(['beta', 'noise', 'read']).size().eq(len(METHODS)).all():
            raise Unavailable('A prototype comparison needs all four 80-vector banks.')
        # Bundle banks include additional preview IDs, so their ZIP bytes differ.
        # Check that all bank inputs were taken from the same frozen seed directory.
        source = Path(cfg['source']).parent
        for method in METHODS:
            if (Path(cfg['extra_banks'][method]['path']) != source/'banks'/f'{method}_k8.npz'
                    or not manifest['input_sha256'].get(method)):
                raise Unavailable('The prototype inputs do not match the frozen source directory.')
    rows['model_seed'] = model['seed']
    protocol = (manifest['runtime_sha256'], cfg['seed'], cfg['noise_seed'],
                manifest['center_policy'], manifest['row_identity'], set(rows[keys].itertuples(index=False, name=None)))
    return rows, protocol


def _report(root, bundle, repo):
    folder = root/bundle['dataset_key']
    seed = bundle['seed']
    provenance = root/'comparison'/'provenance.json'
    checksums = {}
    if provenance.is_file():
        checksums = {(s['dataset'], s['model_seed']): s['summary_sha256']
                     for s in read_json(provenance)['sources']}
    rows, protocol = _read_seed(folder/f'seed_{seed}'/'full', bundle, checksums)
    models = {seed: bundle}
    for entry in bundle_catalog(repo):
        m = entry['metadata']
        if (m['dataset_key'] == bundle['dataset_key'] and m['source_run'] == bundle['source_run']
                and m.get('source_manifest_sha256') == bundle.get('source_manifest_sha256')):
            models.setdefault(m['seed'], m)
    # Never mix runs or silently present a partial average as the full experiment.
    seeds = tuple(sorted(bundle['config']['seeds']))
    frames = [rows]
    for other in seeds:
        if other == seed: continue
        try:
            frame, identity = _read_seed(folder/f'seed_{other}'/'full', models[other], checksums)
        except (KeyError, ValueError, TypeError, OSError):
            break
        if identity != protocol: break
        frames.append(frame)
    if len(frames) != len(seeds):
        return RecallReport(rows, seed, (seed,), bundle['dataset'])
    return RecallReport(pd.concat(frames, ignore_index=True), seed, seeds, bundle['dataset'])


def load_recall(bundle, repo, folder=None):
    """Use one complete result folder, never a smoke or unrelated CSV fallback."""
    repo = Path(repo)
    roots = [Path(folder)] if folder else [
        *sorted((repo/'artifacts').glob('recall_results*'), reverse=True),
        *sorted((repo/'outputs').glob('frozen_recall*'), reverse=True)]
    matches = []
    reason = 'No saved recall results match this model.'
    for root in roots:
        if not (root/bundle['dataset_key']/f'seed_{bundle["seed"]}'/'full'/'manifest.json').is_file():
            continue
        try:
            matches.append(_report(root, bundle, repo))
        except (KeyError, ValueError, TypeError, OSError) as exc:
            reason = f'Cannot open the recall results. {exc}'
    if len(matches) > 1:
        raise Unavailable('Several recall experiments match this model. Select a results folder.')
    if not matches:
        raise Unavailable(reason + ' Choose the extracted results folder that contains the dataset folders.')
    return matches[0]
