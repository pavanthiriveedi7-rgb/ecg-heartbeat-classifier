import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.utils.class_weight import compute_class_weight

def make_class_weights(y, device, num_classes=5):
    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    full = np.ones(num_classes, dtype=np.float32)
    for c, w in zip(classes, weights):
        full[c] = w
    return torch.tensor(full, dtype=torch.float32, device=device)

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()
