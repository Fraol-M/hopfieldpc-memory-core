"""Read-only supplementary diagnostics; no representative selection or writes."""
import numpy as np
from scipy.spatial.distance import cdist
import torch
from fh_common import METHODS, array_hash, predict, retrieve, state_hash


def euclidean_quality(embeddings, labels, bank, prototype_predictions):
    """Raw 64D Euclidean, class-constrained distances, evaluated on ALL candidates."""
    x = np.asarray(embeddings, dtype=np.float64)
    labels = np.asarray(labels)
    values = bank['values'].cpu().numpy().astype(np.float64)
    targets = bank['labels'].cpu().numpy()
    rows = []
    for c in np.unique(labels):
        candidates, representatives = x[labels==c], values[targets==c]
        nearest = cdist(candidates, representatives, 'euclidean').min(1)
        rows.append(dict(label=int(c), candidates=len(candidates), memories=len(representatives),
                         mean_nearest_euclidean=float(nearest.mean()),
                         covering_radius=float(nearest.max()),
                         mean_matching_error=float(np.linalg.norm(representatives.mean(0)-candidates.mean(0))),
                         memory_correct=int((prototype_predictions[targets==c]==c).sum())))
    total = sum(r['candidates'] for r in rows)
    return dict(mean_nearest_euclidean=sum(r['mean_nearest_euclidean']*r['candidates'] for r in rows)/total,
                covering_radius=max(r['covering_radius'] for r in rows),
                mean_matching_error=float(np.mean([r['mean_matching_error'] for r in rows])),
                memory_classification_percent=100*sum(r['memory_correct'] for r in rows)/len(values),
                distance_space='raw_embedding_euclidean_same_class', per_class=rows)


def shared_pca(embeddings, labels, source_ids, banks, digit):
    selected = np.asarray(labels)==digit
    x = np.asarray(embeddings, dtype=np.float64)[selected]
    if min(x.shape) < 2:
        raise ValueError('PCA requires at least two training examples and dimensions')
    mean = x.mean(0)
    _, singular, components = np.linalg.svd(x-mean, full_matrices=False)
    axes = components[:2].copy()
    # Fix arbitrary singular-vector signs for reproducible presentation.
    for axis in axes:
        if axis[np.abs(axis).argmax()] < 0:
            axis *= -1
    background = (x-mean) @ axes.T
    projected = np.stack([(b['values'][b['labels']==digit].numpy()-mean) @ axes.T for b in banks.values()])
    all_points = np.concatenate([background, projected.reshape(-1,2)])
    lo, hi = all_points.min(0), all_points.max(0)
    padding = np.maximum((hi-lo)*.07, 1e-6)
    variance = singular**2
    ratios = variance[:2]/variance.sum() if variance.sum()>0 else np.zeros(2)
    return dict(background=background, representatives=projected, components=axes, mean=mean,
                explained_variance_ratio=ratios, limits=np.stack([lo-padding,hi+padding]),
                source_ids=np.asarray(source_ids)[selected], methods=np.asarray(list(banks)),
                digit=np.asarray(digit))


@torch.no_grad()
def attention_example(model, queries, banks, beta, device, batch_size, epsilon):
    """No query targets accepted: produce weights and predictions first."""
    direct = predict(model, queries, device, batch_size)
    attentions, classes, predictions = [], [], []
    for bank in banks.values():
        h, weights = retrieve(queries.to(device), bank['values'].to(device), bank['center'].to(device),
                              beta, epsilon, return_attention=True)
        routing = torch.nn.functional.one_hot(bank['labels'].to(device),
                                               num_classes=int(bank['labels'].max())+1).to(weights.dtype)
        attentions.append(weights.cpu().numpy())
        classes.append((weights @ routing).cpu().numpy())
        predictions.append(model.head(h).argmax(1).cpu().numpy())
    return dict(attention=np.stack(attentions), class_attention=np.stack(classes),
                predictions=np.stack(predictions), direct_predictions=direct,
                methods=np.asarray(list(banks)))


def summarize_attention(class_attention, predictions, labels):
    """Targets enter only this post-retrieval analysis, never the lookup."""
    mass = class_attention[np.arange(len(labels)), labels]
    correct = predictions==labels
    return dict(mean_correct_class_attention=float(mass.mean()),
                mean_attention_when_correct=float(mass[correct].mean()) if correct.any() else None,
                mean_attention_when_wrong=float(mass[~correct].mean()) if (~correct).any() else None,
                accuracy=float(correct.mean()), evaluated=len(labels))
