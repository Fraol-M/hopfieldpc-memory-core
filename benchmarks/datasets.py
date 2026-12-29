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
    factory = datasets.MNIST if key == 'mnist' else datasets.FashionMNIST
    result = []
    for training in (True, False):
        ds = factory(root=str(Path(data_dir)), train=training, download=download)
        result.extend([ds.data.float().div(255).unsqueeze(1), ds.targets.long()])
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
