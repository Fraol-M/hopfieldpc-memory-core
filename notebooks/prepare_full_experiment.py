"""Train the full MNIST baseline, freeze four banks, and export a UI-ready run."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ['FH_REFERENCE_ROOT'] = str(ROOT)
sys.path.insert(0, str(ROOT/'notebooks/runtime'))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src'))


def conditions():
    return [('clean', 0.), ('gaussian', .1), ('gaussian', .35), ('gaussian', .5),
            ('salt_pepper', .05), ('salt_pepper', .15), ('salt_pepper', .3),
            ('occlusion', 7), ('occlusion', 10), ('occlusion', 14)]


def write_exports(root, cfg, records, costs, history):
    from fh_common import atomic_json, file_hash
    frames = {'accuracy.csv': records, 'construction.csv': costs, 'training_history.csv': history}
    for name, rows in frames.items():
        pending = root/(name+'.pending')
        with pending.open('w', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        pending.replace(root/name)
    atomic_json(root/'export_manifest.json', dict(profile=cfg['profile'],
        evaluation='Main capacity and beta, one read; all declared conditions, no test tuning',
        files={name:file_hash(root/name) for name in frames}))


def prepare(output_root, data_dir, *, device='cuda', resume=None, smoke=False, data=None):
    import torch
    from fh_common import (METHODS, make_config, atomic_json, file_hash, paired_metrics,
                           predict, state_hash)
    from fh_pipeline import Experiment
    from fixed_memory_sweep import SOURCE_ROLE
    output_root, data_dir = Path(output_root).resolve(), Path(data_dir).resolve()
    profile = 'smoke_v2' if smoke else 'full_v2_5ep'
    cfg = make_config(profile); cfg['device'] = device
    workflow_hash = file_hash(__file__)
    if resume == 'latest':
        pointer = json.loads((output_root/'latest_run.json').read_text(encoding='utf8'))
        resume = pointer['run_dir']
    if resume:
        old = json.loads((Path(resume)/'manifest.json').read_text(encoding='utf8'))
        if old.get('source_role') != SOURCE_ROLE or old.get('server_workflow_sha256') != workflow_hash:
            raise ValueError('Resume requires this same server workflow and source role')
    torch.set_float32_matmul_precision('highest')
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
    experiment = Experiment(cfg, output_root, data_dir, resume_run=resume, data=data)
    root = experiment.root
    experiment.manifest.update(source_role=SOURCE_ROLE, status='source_building',
        server_workflow_sha256=workflow_hash, original_comparison_completed=False,
        prepared_capacity=8, note='Full training split; main K=8/beta20 evaluation. Other capacity/beta ablations were not exported.')
    atomic_json(root/'manifest.json', experiment.manifest)
    output_root.mkdir(parents=True, exist_ok=True)
    atomic_json(output_root/'latest_run.json', dict(run_dir=str(root), profile=profile))
    print('SAVE THIS RUN PATH:', root, flush=True)
    print('Protocol:', profile, '| epochs:', cfg['epochs'], '| seeds:', cfg['seeds'], flush=True)
    print('Training images/seed:', 320 if smoke else 55000,
          '| validation:', 80 if smoke else 5000, '| test:', 100 if smoke else 10000, flush=True)
    records, costs, history, completed = [], [], [], []
    try:
        for seed in cfg['seeds']:
            prepared = experiment.prepare_seed(seed)
            expected = 320 if smoke else 55000
            if len(prepared['arrays']['embeddings']) != expected:
                raise ValueError(f'Expected exactly {expected} training embeddings')
            banks = {method:experiment.bank(prepared, method, 8) for method in METHODS}
            for method, bank in banks.items():
                costs.append(dict(seed=seed, method=method, k=8, **bank['costs'],
                    prototype_vector_bytes=bank['values'].numel()*bank['values'].element_size()))
            history.extend(dict(seed=seed, **row) for row in prepared['history'])
            labels = prepared['test_labels'].numpy()
            for kind, level in conditions():
                z = experiment.queries(prepared, 'test', kind, level)
                before = state_hash(prepared['model'])
                direct = predict(prepared['model'], z, experiment.device, cfg['eval_batch_size'])
                row = dict(seed=seed, method='direct', k=0, beta=0., kind=kind, level=level,
                           sections='main', n=len(labels), **paired_metrics(direct, direct, labels))
                records.append(row)
                print(f'seed {seed} | {kind} {level:g} | Direct CNN {row["accuracy"]:.2%}', flush=True)
                for method, bank in banks.items():
                    pred = predict(prepared['model'], z, experiment.device, cfg['eval_batch_size'],
                                   bank=bank, beta=cfg['main_beta'], epsilon=cfg['epsilon'])
                    row = dict(seed=seed, method=method, k=8, beta=cfg['main_beta'], kind=kind,
                               level=level, sections='main', n=len(labels), **paired_metrics(pred, direct, labels))
                    records.append(row)
                    print(f'  {method}: {row["accuracy"]:.2%}', flush=True)
                if before != state_hash(prepared['model']):
                    raise AssertionError('Evaluation changed frozen model weights')
            completed.append(seed)
            experiment.manifest['prepared_seeds'] = completed.copy()
            write_exports(root, cfg, records, costs, history)
            atomic_json(root/'manifest.json', experiment.manifest)
            del prepared, banks
            if experiment.device.type == 'cuda': torch.cuda.empty_cache()
        experiment.manifest.update(status='source_ready', prepared_seeds=completed,
            main_evaluation_complete=True, evaluation_conditions=conditions())
        atomic_json(root/'manifest.json', experiment.manifest)
        print('\nREADY:', root, flush=True)
        print('Classifier results:', root/'accuracy.csv', flush=True)
        print('Recall export:', root/'seed_0/embeddings.npz', flush=True)
        return root
    except BaseException as error:
        experiment.manifest.update(status='source_failed', error_type=type(error).__name__, error=str(error))
        atomic_json(root/'manifest.json', experiment.manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cuda', 'cpu', 'auto'], default='cuda')
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    parser.add_argument('--output-root', type=Path, default=ROOT/'reports/full_memory')
    parser.add_argument('--resume', help='Exact run folder, or latest under output-root')
    parser.add_argument('--smoke', action='store_true', help='Explicit installation check only: 320 images, one epoch')
    args = parser.parse_args()
    prepare(args.output_root, args.data_dir, device=args.device, resume=args.resume, smoke=args.smoke)


if __name__ == '__main__':
    main()
