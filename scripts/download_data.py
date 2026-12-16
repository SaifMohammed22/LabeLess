"""Download CIFAR-10 (train and test) into data/cifar10."""

from pathlib import Path

from torchvision.datasets import CIFAR10

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "cifar10"

if __name__ == "__main__":
    CIFAR10(root=DATA_DIR, train=True, download=True)
    CIFAR10(root=DATA_DIR, train=False, download=True)
