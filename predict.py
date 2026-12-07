"""Classify a single image file with the trained SmallCNN.

Usage:
    python predict.py path/to/image.jpg [--checkpoint checkpoints/best.pth]

The image is resized to 32x32 and normalized the same way as the
training data. Prints the top-3 predicted CIFAR-10 classes with
probabilities.
"""

import argparse
import os

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from model import CLASSES, SmallCNN
from train import MEAN, STD


def main():
    parser = argparse.ArgumentParser(description="Classify one image with SmallCNN")
    parser.add_argument("image", type=str, help="path to an image file")
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/best.pth")
    args = parser.parse_args()

    torch.set_num_threads(os.cpu_count() or 4)
    device = torch.device("cpu")

    model = SmallCNN(num_classes=10)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    transform = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    image = Image.open(args.image).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1)[0]
    top3 = torch.topk(probs, 3)
    print(f"image: {args.image}")
    for prob, idx in zip(top3.values.tolist(), top3.indices.tolist()):
        print(f"  {CLASSES[idx]:10s}: {prob:.4f}")


if __name__ == "__main__":
    main()
