"""Shared frozen CNN split points for server evaluation and offline queries."""
import torch
import torch.nn.functional as F

from benchmarks.mnist_baseline import MNIST_MEAN, MNIST_STD

SHAPES = {'L1': (32, 28, 28), 'L5': (64, 7, 7), 'L8': (64,)}
LAYERS = tuple(SHAPES)
DIMS = {layer: int(torch.Size(shape).numel()) for layer, shape in SHAPES.items()}
LAYER_NAMES = {'L1': 'Early · L1', 'L5': 'Middle · L5', 'L8': 'Late · L8'}


def features(model, images, layer):
    """Return one flattened activation per image. L1 is post-ReLU, pre-pool."""
    if layer == 'L8':
        return model.encoder(images)
    e = model.encoder
    x = (images - getattr(e, 'pixel_mean', MNIST_MEAN)) / getattr(e, 'pixel_std', MNIST_STD)
    x = e.relu1(e.conv1(x))
    if layer == 'L1':
        return x.flatten(1)
    if layer == 'L5':
        return e.flatten(e.pool2(e.relu2(e.conv2(e.pool1(x)))))
    raise ValueError(f'Unknown placement {layer}')


def classify(model, x, layer):
    """Resume the frozen encoder directly after the selected insertion point."""
    if x.ndim != 2 or layer not in DIMS or x.shape[1] != DIMS[layer]:
        raise ValueError(f'Wrong activation shape for {layer}: {x.shape}')
    e = model.encoder
    if layer == 'L1':
        x = x.reshape(-1, *SHAPES[layer])
        x = e.flatten(e.pool2(e.relu2(e.conv2(e.pool1(x)))))
    if layer != 'L8':
        x = e.fc2(e.relu3(e.fc1(x)))
    return model.head(x)


def read(query, values, center, beta, epsilon=1e-8, *, keys=None):
    """Centered cosine for addressing, unmodified stored values for replacement."""
    q = F.normalize(query - center, dim=1, eps=epsilon)
    if keys is None:
        keys = F.normalize(values - center, dim=1, eps=epsilon)
    weights = torch.softmax((q @ keys.T) * beta, dim=1)
    return weights @ values, weights


def bank_path(layer, method):
    # Keep the original 64D paths so existing recall tooling can read them.
    if layer not in LAYERS:
        raise ValueError(f'Unknown layer {layer}')
    return f'banks/{method}.npz' if layer == 'L8' else f'banks/{layer}/{method}.npz'
