#!/usr/bin/env python3
"""Create a small, balanced CIFAR-10 pilot from the verified official archive."""
import argparse
import csv
import hashlib
import pickle
import random
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

EXPECTED_MD5 = 'c58f30108f718f92721af3b95e74349a'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', default='data/cifar-10-mirror.tar.gz')
    args = parser.parse_args()
    archive = Path(args.archive)
    digest = hashlib.md5()
    with archive.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != EXPECTED_MD5:
        parser.error('Archive checksum does not match the official CIFAR-10 archive; download it again')
    train, test = [], []
    with tarfile.open(archive, 'r:gz') as tar:
        for name in [f'data_batch_{i}' for i in range(1, 6)] + ['test_batch']:
            stream = tar.extractfile(f'cifar-10-batches-py/{name}')
            batch = pickle.load(stream, encoding='bytes')  # trusted archive verified above
            target = test if name == 'test_batch' else train
            target.extend((name, i, label, data) for i, (label, data) in enumerate(zip(batch[b'labels'], batch[b'data'])))
    seed = 42
    rng = random.Random(seed)
    splits = {'train': [], 'validation': [], 'test': []}
    for label in range(10):
        candidates = [item for item in train if item[2] == label]
        rng.shuffle(candidates)
        splits['train'].extend(candidates[:100])
        splits['validation'].extend(candidates[100:120])
        candidates = [item for item in test if item[2] == label]
        rng.shuffle(candidates)
        splits['test'].extend(candidates[:20])
    root = Path('data/cifar10_pilot').resolve()
    records = {}
    for split, items in splits.items():
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        records[split] = []
        for name, index, label, data in items:
            path = folder / f'{name}_{index:05d}_class{label}.png'
            Image.fromarray(np.asarray(data, dtype=np.uint8).reshape(3, 32, 32).transpose(1, 2, 0)).save(path)
            records[split].append((str(path), label))
        with (root / f'{split}.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['path', 'label'])
            writer.writerows(records[split])
    # Both training conditions use the exact same images; only selected rows get dropout.
    selected = set(rng.sample(range(len(records['train'])), 100))
    for name, apply_dropout in [('clean', False), ('dropout_10_percent_images', True)]:
        with (root / f'{name}.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['path', 'source', 'seed'])
            writer.writerows((path, 'corrupted' if apply_dropout and i in selected else 'real', seed)
                             for i, (path, _) in enumerate(records['train']))
    print(f'Prepared 1000 training, 200 validation and 200 test images in {root}')
    print('Created matching clean and 10%-of-images dropout manifests')


if __name__ == '__main__':
    main()
