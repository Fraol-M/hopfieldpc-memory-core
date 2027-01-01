"""Matched one-read classification and separate stored-prototype self-recall."""
import time

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.mnist_baseline import corrupt_images, corruption_seed
from benchmarks.placements import LAYERS, DIMS, classify, features, read
from fh_common import METHODS, paired_metrics, validate_bank
from frozen_recall import noise_directions, recall_batch


def materialize(banks, device):
    result = {}
    for layer in LAYERS:
        for method in METHODS:
            bank = banks[layer][method]
            x, y, c = (torch.from_numpy(bank[key]) for key in ('values', 'labels', 'center'))
            if x.shape != (80, DIMS[layer]) or c.shape != (DIMS[layer],):
                raise ValueError(f'Incorrect bank dimensions for {layer}/{method}')
            # The shared validator checks class counts against a CPU reference.
            validate_bank(x, y, c, 8, 10, 1e-8)
            x, y, c = x.to(device), y.to(device), c.to(device)
            result[layer, method] = x, c, F.normalize(x-c, dim=1), y
    return result


def logits(model, query, layer, bank, beta):
    values, center, keys, _ = bank
    state, _ = read(query, values, center, beta, keys=keys)
    return classify(model, state, layer)


@torch.inference_mode()
def evaluate(model, banks, test_images, labels, seed, cfg, device, conditions):
    """Corrupt once per condition, independent reads from the unmodified input."""
    beta = cfg['main_beta']
    prepared = materialize(banks, device)
    batch_size = cfg['eval_batch_size']
    rows = []
    for kind, level in conditions:
        images = test_images
        if kind != 'clean':
            g = torch.Generator().manual_seed(corruption_seed(seed, kind, level, stream=0))
            images = corrupt_images(images, kind, level, g)
        outputs = {('none', 'direct'): []}
        outputs.update({pair: [] for pair in prepared})
        for batch in images.split(batch_size):
            batch = batch.to(device)
            for layer in LAYERS:
                q = features(model, batch, layer)
                if layer == 'L8':
                    outputs['none', 'direct'].append(classify(model, q, layer))
                for method in METHODS:
                    pred = logits(model, q, layer, prepared[layer, method], beta)
                    outputs[layer, method].append(pred)
        predictions = {}
        for key, chunks in outputs.items():
            scores = torch.cat(chunks)
            if not torch.isfinite(scores).all():
                raise FloatingPointError(f'Nonfinite predictions for {key}')
            predictions[key] = scores.argmax(1).cpu().numpy()
        baseline = predictions['none', 'direct']
        for (layer, method), pred in predictions.items():
            memory = method != 'direct'
            rows.append(dict(seed=seed, layer=layer, method=method, k=8 if memory else 0,
                             beta=beta if memory else 0., steps=int(memory), kind=kind,
                             level=level, n=len(labels), **paired_metrics(pred, baseline, labels)))
        print(f'seed {seed} | {kind} {level:g} | CNN {rows[-13]["accuracy"]:.2%} | 12 banks evaluated', flush=True)
    return rows


@torch.inference_mode()
def latency(model, banks, inputs, beta, device):
    """Median single-image time through the whole model. Inputs/keys already resident."""
    prepared = materialize(banks, device)
    x = inputs[:1].to(device)
    result = {}
    for layer, method in [('none', 'direct'), *prepared]:
        samples = []
        for i in range(12):
            if device.type == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            if method == 'direct':
                model.head(model.encoder(x))
            else:
                logits(model, features(model, x, layer), layer, prepared[layer, method], beta)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            if i >= 2:
                samples.append(1000 * (time.perf_counter()-start))
        result[layer, method] = float(np.median(samples))
    return result


@torch.inference_mode()
def prototype_recall(banks, seed, device):
    """Test each bank's own 80 targets. Do not compare these as class predictions."""
    prepared = materialize(banks, device)
    rows = []
    for layer in LAYERS:
        directions = torch.from_numpy(noise_directions(80, DIMS[layer], 1729)).to(device)
        ids = torch.arange(80, device=device)
        for method in METHODS:
            values, center, _, labels = prepared[layer, method]
            for beta in (20., 100., 200.):
                for noise in (0., .15, .35):
                    metrics = recall_batch(values, labels, center, 'centered_cosine', beta,
                                           values, ids, directions, noise, 3, .001)
                    for r, step in enumerate(metrics, start=1):
                        rows.append(dict(model_seed=seed, layer=layer, bank=method, n=len(values),
                                         score='centered_cosine', beta=beta, noise=noise, read=r,
                                         top1_row=float(step[:, 0].mean(dtype=np.float64)),
                                         relative_l2=float(step[:, 2].mean(dtype=np.float64))))
    return rows
