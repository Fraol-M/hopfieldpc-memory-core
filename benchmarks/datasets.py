"""Explicit 28x28 dataset/model contracts shared by server and local inference."""
from pathlib import Path

import torch

from benchmarks.mnist_baseline import MnistEncoder, build_baseline_net

DATASETS = {
    'mnist': dict(name='MNIST', folder='MNIST', classes=[str(i) for i in range(10)],
                  normalization=dict(mean=.1307, std=.3081)),
    'fashion-mnist': dict(name='Fashion-MNIST', folder='FashionMNIST',
        classes=['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal',
                 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'],
        normalization=dict(mean=.5, std=.5)),
    'kmnist': dict(name='KMNIST', folder='KMNIST',
        classes=['o', 'ki', 'su', 'tsu', 'na', 'ha', 'ma', 'ya', 're', 'wo'],
        normalization=dict(mean=.5, std=.5)),
}


def dataset_key(value):
    key = str(value).strip().lower().replace('_', '-').replace(' ', '-')
    key = {'fashionmnist': 'fashion-mnist'}.get(key, key)
    if key not in DATASETS:
        raise ValueError(f'Unsupported dataset {value!r}; choose {list(DATASETS)}')
    return key


def load_dataset(value, data_dir, *, download=False):
    import torchvision.datasets as datasets
    key = dataset_key(value)
    if key == 'kmnist' and (Path(data_dir)/'KMNIST-mirror/train.parquet').is_file():
        return _kmnist_mirror(data_dir, download)
    factory = getattr(datasets, DATASETS[key]['folder'])
    result = []
    for training in (True, False):
        try:
            ds = factory(root=str(Path(data_dir)), train=training, download=download)
        except (RuntimeError, OSError) as error:
            if key != 'kmnist' or not download:
                raise
            print(f'Torchvision KMNIST unavailable ({error}). Trying verified KMNIST mirror.', flush=True)
            return _kmnist_mirror(data_dir, download)
        result.extend([ds.data.float().div(255).unsqueeze(1), ds.targets.long()])
    return tuple(result)


def _kmnist_mirror(data_dir, download):
    """KMNIST's original HTTP host is blocked on some Jupyter installations."""
    import io
    from urllib.request import urlopen
    import shutil
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image
    from hopfieldpc.bundles import sha

    base = Path(data_dir)/'KMNIST-mirror'
    files = [('train', 60000, 'e9eb80e7baa826bbe4bdc3f34302bd7a3ec4c9ef115f5b19472438b93f440842'),
             ('test', 10000, '6a0b2095400a7816350bb46b79425d822f37c0f16bad93cc7fefcfe793a8d472')]
    result = []
    for split, count, digest in files:
        path = base/f'{split}.parquet'
        if not path.exists() and download:
            base.mkdir(exist_ok=True, parents=True)
            url = f'https://huggingface.co/datasets/tanganke/kmnist/resolve/main/kmnist/{split}-00000-of-00001.parquet'
            tmp = path.with_suffix('.pending')
            print(f'Downloading {split} KMNIST images', flush=True)
            with urlopen(url, timeout=120) as response, tmp.open('wb') as out:
                shutil.copyfileobj(response, out)
            if sha(tmp) != digest:
                raise ValueError(f'Unexpected KMNIST download checksum for {split}')
            tmp.replace(path)
        if sha(path) != digest:
            raise ValueError(f'KMNIST cache changed: {path}')
        with pq.ParquetFile(path) as source:
            table = source.read(columns=['image', 'label'])
        if len(table) != count:
            raise ValueError('Unexpected KMNIST split size')
        pixels = np.empty((count, 1, 28, 28), dtype=np.uint8)
        for i, record in enumerate(table['image']):
            with Image.open(io.BytesIO(record['bytes'].as_py())) as im:
                if im.size != (28, 28) or im.mode != 'L':
                    raise ValueError('Expected grayscale KMNIST images')
                pixels[i, 0] = np.asarray(im)
        result.extend([torch.from_numpy(pixels).float().div_(255), torch.tensor(table['label'].to_pylist())])
    return tuple(result)


class DatasetEncoder(MnistEncoder):
    def __init__(self, mean, std):
        super().__init__()
        self.pixel_mean, self.pixel_std = float(mean), float(std)

    def forward(self, images):
        x = (images-self.pixel_mean)/self.pixel_std
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        return self.fc2(self.relu3(self.fc1(self.flatten(x))))


def build_dataset_model(seed, value):
    key = dataset_key(value)
    model = build_baseline_net(seed)
    if key != 'mnist':
        with torch.random.fork_rng(devices=[]):
            encoder = DatasetEncoder(**DATASETS[key]['normalization'])
        encoder.load_state_dict(model.encoder.state_dict(), strict=True)
        model.encoder = encoder
    return model
