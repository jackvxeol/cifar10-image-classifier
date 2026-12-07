"""Train the SmallCNN on CIFAR-10.

Usage:
    python train.py [--epochs N] [--batch-size N] [--lr LR] [--data-dir DIR]

Downloads CIFAR-10 with torchvision on first run (into ./data).
Trains on CPU, logs loss/accuracy per epoch to stdout and to
training.log, and saves the best checkpoint to
checkpoints/best.pth.
"""

import argparse
import logging
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import SmallCNN, count_parameters

# CIFAR-10 channel statistics (standard values for this dataset).
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)


def get_loaders(data_dir: str, batch_size: int, num_workers: int = 2):
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    test_transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    )
    train_set = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    test_set = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, test_loader


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss_sum += criterion(outputs, labels).item() * labels.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    return loss_sum / total, correct / total


def main():
    parser = argparse.ArgumentParser(description="Train SmallCNN on CIFAR-10")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
    parser.add_argument("--log-file", type=str, default="./training.log")
    parser.add_argument("--resume", type=str, default=None,
                        help="checkpoint to resume from (plain state_dict)")
    parser.add_argument("--resume-epoch", type=int, default=0,
                        help="epoch the resume checkpoint was saved after")
    parser.add_argument("--resume-best-acc", type=float, default=0.0,
                        help="best test accuracy achieved before resuming")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(
                args.log_file, mode="a" if args.resume else "w"
            ),
            logging.StreamHandler(),
        ],
    )
    log = logging.getLogger(__name__)

    torch.set_num_threads(os.cpu_count() or 4)
    device = torch.device("cpu")
    log.info("device: cpu (threads=%d)", torch.get_num_threads())
    log.info(
        "hyperparameters: epochs=%d batch_size=%d lr=%g",
        args.epochs,
        args.batch_size,
        args.lr,
    )

    train_loader, test_loader = get_loaders(args.data_dir, args.batch_size)
    log.info(
        "dataset: train=%d images, test=%d images",
        len(train_loader.dataset),
        len(test_loader.dataset),
    )

    model = SmallCNN(num_classes=10).to(device)
    log.info("model: SmallCNN, trainable parameters=%d", count_parameters(model))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_acc = 0.0
    best_path = os.path.join(args.checkpoint_dir, "best.pth")
    start_epoch = 1
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(state)
        best_acc = args.resume_best_acc
        start_epoch = args.resume_epoch + 1
        # Rebuild the cosine schedule from the resumed point so the
        # learning rate keeps decaying toward the end of training.
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs - args.resume_epoch)
        )
        log.info(
            "resumed from %s (after epoch %d, best test acc=%.4f); "
            "continuing epochs %d-%d",
            args.resume,
            args.resume_epoch,
            best_acc,
            start_epoch,
            args.epochs,
        )

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        start = time.time()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        scheduler.step()
        train_loss = running_loss / total
        train_acc = correct / total
        test_loss, test_acc = evaluate(model, test_loader, device)
        elapsed = time.time() - start
        log.info(
            "epoch %d/%d: train loss=%.4f train acc=%.4f | "
            "test loss=%.4f test acc=%.4f | %.1fs",
            epoch,
            args.epochs,
            train_loss,
            train_acc,
            test_loss,
            test_acc,
            elapsed,
        )
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), best_path)
            log.info("  saved new best checkpoint -> %s (test acc=%.4f)", best_path, best_acc)

    log.info("training finished. best test accuracy: %.4f", best_acc)
    log.info("best checkpoint: %s", best_path)


if __name__ == "__main__":
    main()
