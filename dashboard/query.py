"""Input validation and local image loading for interactive frozen inference."""
import math

import numpy as np

NOISE_NAMES = {'Gaussian': 'gaussian', 'Salt & pepper': 'salt_pepper',
               'Occlusion': 'occlusion', 'None': 'clean'}


def validate_noise(kind, level, noise_seed):
    if kind not in NOISE_NAMES.values():
        raise ValueError('Choose Gaussian, salt & pepper, occlusion, or no noise.')
    if not math.isfinite(level) or level < 0:
        raise ValueError('Noise amount must be finite and nonnegative.')
    if kind in ('gaussian', 'salt_pepper') and level > 1:
        raise ValueError('Gaussian standard deviation and salt & pepper probability must be between 0 and 1.')
    if kind == 'occlusion' and (level != int(level) or level > 28):
        raise ValueError('Occlusion side length must be an integer from 0 to 28 pixels.')
    if kind == 'clean' and level != 0:
        raise ValueError('Choose amount 0 for no noise.')
    if type(noise_seed) is not int or not 0 <= noise_seed < 2**63:
        raise ValueError('Noise seed must be a nonnegative integer below 2^63.')


def image_tensor(image):
    import torch
    x = torch.as_tensor(np.asarray(image).copy(), dtype=torch.float32, device='cpu')
    if x.shape == (28, 28): x = x[None, None]
    elif x.shape == (1, 28, 28): x = x[None]
    if x.shape != (1, 1, 28, 28) or not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError('Input must be one finite 28 x 28 grayscale image with pixels in [0, 1].')
    return x.clone()


def load_image(path):
    """Explicit 28x28 grayscale letterbox, with no automatic intensity inversion."""
    from PIL import Image, ImageOps
    with Image.open(path) as original:
        rgba = ImageOps.exif_transpose(original).convert('RGBA')
        background = Image.new('RGBA', rgba.size, (0, 0, 0, 255))
        gray = Image.alpha_composite(background, rgba).convert('L')
        thumb = ImageOps.contain(gray, (28, 28), Image.Resampling.LANCZOS)
        canvas = Image.new('L', (28, 28), 0)
        canvas.paste(thumb, ((28-thumb.width)//2, (28-thumb.height)//2))
        return np.asarray(canvas, dtype=np.float32).copy()/255.
