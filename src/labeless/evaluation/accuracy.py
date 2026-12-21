import torch
import torch.nn as nn
from torch.utils.data import DataLoader

@torch.no_grad()
def evaluate(model, loader, device) -> float:
    """Top-1 accuracy of `model` on `loader`, as a fraction in [0, 1]"""
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)  # (B, 10)
        preds = torch.argmax(logits, dim=1)    # (B,)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total
