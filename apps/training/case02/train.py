"""Обучение первой CNN: python -m apps.training.case02.train --help."""

import argparse
import json
from pathlib import Path
import random
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import SyntheticDataset, target_stats
from .model import InverseCNN

DEFAULT_DATA = Path('data/ds_synth_12order/bp12_assembly_synth_dataset_1000k_s2p')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=Path('artifacts/case02/cnn.pt'))
    parser.add_argument('--train-limit', type=int, default=10000)
    parser.add_argument('--val-limit', type=int, default=1000)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    args = parser.parse_args()
    if min(args.train_limit, args.val_limit, args.epochs, args.batch_size) < 1 or args.workers < 0:
        parser.error('Размеры выборок, число эпох и batch-size должны быть положительными')

    preparation_start = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    selected_device = args.device
    if selected_device == 'auto':
        selected_device = ('cuda' if torch.cuda.is_available() else
                           'mps' if torch.backends.mps.is_available() else 'cpu')
    if selected_device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA недоступна в текущем окружении')
    if selected_device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS недоступен в текущем окружении')
    device = torch.device(selected_device)
    train = SyntheticDataset(args.data, 'train', args.train_limit)
    val = SyntheticDataset(args.data, 'val', args.val_limit)
    mean, std = target_stats(train)
    mean_device, std_device = mean.to(device), std.to(device)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val, batch_size=args.batch_size, num_workers=args.workers)
    model = InverseCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.HuberLoss()
    info = json.loads((args.data / 'dataset_info.json').read_text(encoding='utf-8'))
    preparation_seconds = time.perf_counter() - preparation_start
    training_start = time.perf_counter()
    best = float('inf')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f'device={device} train={len(train)} val={len(val)}', flush=True)
    for epoch in range(args.epochs):
        scores = []
        for loader, training in ((train_loader, True), (val_loader, False)):
            model.train(training)
            total = 0.0
            with torch.set_grad_enabled(training):
                for inputs, targets in loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    loss = loss_fn(model(inputs), (targets - mean_device) / std_device)
                    if training:
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    total += loss.item() * len(inputs)
            scores.append(total / len(loader.dataset))
        print(f'epoch={epoch + 1} train_loss={scores[0]:.6f} val_loss={scores[1]:.6f}', flush=True)
        if scores[1] < best:
            best = scores[1]
            torch.save({'state_dict': model.state_dict(), 'target_mean': mean, 'target_std': std,
                        'frequencies_hz': info['frequencies_hz'], 'seed': args.seed,
                        'train_count': len(train), 'val_count': len(val),
                        'epoch': epoch + 1, 'val_loss': best,
                        'training_config': {'batch_size': args.batch_size, 'workers': args.workers,
                                            'max_epochs': args.epochs, 'learning_rate': 1e-3},
                        'environment': {'python': platform.python_version(),
                                        'platform': platform.platform(), 'device': str(device),
                                        'torch': str(torch.__version__), 'numpy': str(np.__version__)},
                        'preparation_seconds': preparation_seconds,
                        'training_seconds_to_checkpoint': time.perf_counter() - training_start,
                        'dataset_fingerprint': info['source_dataset_fingerprint']}, args.output)


if __name__ == '__main__':
    main()
