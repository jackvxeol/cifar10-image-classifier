"""Evaluate a trained SmallCNN checkpoint on the CIFAR-10 test set.

Usage:
    python evaluate.py [--checkpoint checkpoints/best.pth] [--batch-size N]

Prints overall test accuracy and per-class accuracy.
"""

import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import CLASSES, SmallCNN
from train import MEAN, STD


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Evaluate SmallCNN on CIFAR-10 test set")
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/best.pth")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--data-dir", type=str, default="./data")
    args = parser.parse_args()

    torch.set_num_threads(os.cpu_count() or 4)
    device = torch.device("cpu")

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    )
    test_set = datasets.CIFAR10(
        root=args.data_dir, train=False, download=True, transform=transform
    )
    loader = DataLoader(
        test_set, batch_size=args.batch_size, shuffle=False, num_workers=2
    )

    model = SmallCNN(num_classes=10)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    print(f"loaded checkpoint: {args.checkpoint}")
    print(f"test set: {len(test_set)} images")

    correct = 0
    total = 0
    class_correct = [0] * 10
    class_total = [0] * 10
    for images, labels in loader:
        outputs = model(images.to(device))
        _, predicted = outputs.max(1)
        labels = labels.to(device)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        for label, pred in zip(labels.tolist(), predicted.tolist()):
            class_total[label] += 1
            if label == pred:
                class_correct[label] += 1

    print(f"\noverall test accuracy: {correct / total:.4f} ({correct}/{total})")
    print("\nper-class accuracy:")
    for i, name in enumerate(CLASSES):
        acc = class_correct[i] / class_total[i] if class_total[i] else 0.0
        print(f"  {name:10s}: {acc:.4f} ({class_correct[i]}/{class_total[i]})")


if __name__ == "__main__":
    main()
