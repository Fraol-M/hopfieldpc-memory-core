"""Live query contracts: real frozen inference on one shared, newly corrupted cue."""
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from dashboard import charts
from dashboard.query import image_tensor, load_image, validate_noise
from dashboard.service import METHODS


def digest_files(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(folder).rglob('*') if p.is_file()}


def test_input_validation_and_upload_letterbox(tmp_path):
    from PIL import Image
    path = tmp_path/'digit.png'
    Image.fromarray(np.full((40, 20), 255, dtype=np.uint8)).save(path)
    image = load_image(path)
    assert image.shape == (28, 28)
    assert image[:, 0].max() == 0
    assert image[:, 14].min() == 1
    assert image_tensor(image).shape == (1, 1, 28, 28)
    for kind, level in [('salt_pepper', 1.1), ('gaussian', float('nan')),
                        ('occlusion', 4.5), ('occlusion', 29), ('clean', .2)]:
        with pytest.raises(ValueError): validate_noise(kind, level, 0)
    with pytest.raises(ValueError): image_tensor(np.full((28, 28), 255))


@pytest.mark.parametrize('kind,level', [('clean', 0), ('gaussian', .27), ('salt_pepper', .31), ('occlusion', 9)])
def test_live_preview_is_reproducible_and_uses_actual_pixels(service, kind, level):
    before = digest_files(service.source)
    a = service.preview_query(index=2, kind=kind, level=level, noise_seed=81)
    b = service.preview_query(index=2, kind=kind, level=level, noise_seed=81)
    np.testing.assert_array_equal(a['noisy'], b['noisy'])
    raw = service.reader.reader.data[2][a['test_id']].numpy()
    np.testing.assert_array_equal(a['clean'], raw)
    if kind == 'clean': np.testing.assert_array_equal(a['clean'], a['noisy'])
    else: assert not np.array_equal(a['clean'], a['noisy'])
    assert 0 <= a['noisy'].min() <= a['noisy'].max() <= 1
    assert digest_files(service.source) == before


def test_live_reads_all_banks_without_query_caches_and_preserves_source(service, monkeypatch):
    before = digest_files(service.source)
    monkeypatch.setattr(service, 'settings', [])
    monkeypatch.setattr(service.reader, '_query', lambda *a: pytest.fail('Live input must not use query caches'))
    preview = service.preview_query(index=3, digit=3, kind='salt_pepper', level=.37, noise_seed=19)
    result = service.query_memory(preview, 0, 8, 20., 3)
    model = service.reader._prepared['model']
    with torch.inference_mode():
        expected_query = model.encoder(torch.from_numpy(preview['noisy'])[None])
        probs = torch.softmax(model.head(expected_query), dim=1)[0]
    np.testing.assert_allclose(result['query_vector'], expected_query[0].numpy(), atol=1e-6)
    assert result['direct']['prediction'] == int(probs.argmax())
    assert result['direct']['confidence'] == pytest.approx(float(probs.max()))
    assert preview['label'] == 3
    for method in METHODS:
        detail = result['methods'][method]
        bank = service.memory_bank(0, 8, method)
        np.testing.assert_array_equal(detail['states'][0], result['query_vector'])
        np.testing.assert_allclose(detail['retrieved_vector'], detail['weights'] @ bank['values'], rtol=1e-5, atol=1e-6)
        assert detail['weights'].sum() == pytest.approx(1., abs=1e-6)
        assert detail['top_index'] == int(detail['weights'].argmax())
        assert detail['correct'] == (detail['prediction'] == 3)
        assert detail['proxy'] == (method == 'kmeans')
        assert detail['states'].shape == (4, 64)
    figure = charts.polish(charts.live_query(result))
    assert len(figure.axes) == 4
    for ax, method in zip(figure.axes, METHODS):
        np.testing.assert_array_equal(ax.images[0].get_array(), result['methods'][method]['top_image'].squeeze())
    attention = charts.live_query(result, 'Attention')
    for ax, method in zip(attention.axes, METHODS):
        np.testing.assert_allclose([patch.get_height() for patch in ax.patches], result['methods'][method]['weights'])
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    assert digest_files(service.source) == before


def test_uploaded_query_unknown_label_and_inversion(service):
    image = np.zeros((28, 28), dtype=np.float32)
    image[6:22, 10:18] = .8
    preview = service.preview_query(image=image, kind='clean', level=0, invert=True)
    assert preview['test_id'] is None and preview['count'] == 1
    np.testing.assert_allclose(preview['clean'][0], 1-image)
    result = service.query_memory(preview, 0, 8, 10., 1)
    assert result['direct']['correct'] is None
    assert all(detail['correct'] is None for detail in result['methods'].values())
