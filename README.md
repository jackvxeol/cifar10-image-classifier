# CIFAR-10 Image Classifier

A small convolutional neural network for image classification on
[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), written in
PyTorch. A learning/portfolio project — small model, CPU training, real
measured results, no hype.

## Model

`SmallCNN`: three convolutional blocks (conv → batch norm → ReLU →
max-pool) followed by a fully connected classifier. **815,018 trainable
parameters.** Input 32×32 RGB, output 10 classes (airplane, automobile,
bird, cat, deer, dog, frog, horse, ship, truck).

## Results (measured on this machine)

Trained for **2 epochs** on the full CIFAR-10 training set (50,000
images), batch size 128, Adam, learning rate 0.001, CPU.

| | |
|---|---|
| Overall test accuracy | **62.91%** (6,291 / 10,000) |
| Train accuracy (epoch 2) | 55.04% |
| Epoch 1 test accuracy | 51.78% |
| Epoch 2 test accuracy | 62.91% |

Per-class test accuracy (best checkpoint):

| Class | Accuracy |
|---|---|
| automobile | 88.8% |
| horse | 73.7% |
| truck | 73.6% |
| ship | 69.0% |
| airplane | 67.0% |
| dog | 66.9% |
| frog | 66.7% |
| deer | 62.1% |
| bird | 36.8% |
| cat | 24.5% |

Cats and birds are the hardest classes for this small model, as usual
for CIFAR-10. More epochs, data augmentation, or a larger model would
improve it; the training log (`training.log`) shows the full run.

## Files

- `model.py` — the SmallCNN definition
- `train.py` — training loop; saves the best checkpoint to
  `checkpoints/best.pth` (checkpoints are git-ignored)
- `evaluate.py` — evaluates a checkpoint on the 10,000-image test set
- `predict.py` — classifies a single image file
- `requirements.txt` — torch, torchvision, Pillow, numpy

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train (downloads CIFAR-10 automatically on first run)
python train.py --epochs 4 --batch-size 128

# Evaluate the best checkpoint
python evaluate.py

# Classify one image
python predict.py path/to/image.png
```

CPU-only; no GPU required. Each epoch takes a few minutes on a
4-core CPU.


## Tech stack

Python · PyTorch · torchvision · Pillow · NumPy

## License

MIT — see [LICENSE](LICENSE).
