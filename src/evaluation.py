import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from src.config import ARTIFACTS, CLASSES

def evaluate(model, loader, device):
    model.eval()
    logits_all, targets_all = [], []
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits_all.append(model(X).cpu())
            targets_all.append(y.cpu())
    logits = torch.cat(logits_all)
    targets = torch.cat(targets_all)
    probs = torch.softmax(logits, dim=1).numpy()
    preds = probs.argmax(axis=1)
    report = classification_report(
        targets.numpy(), preds, target_names=CLASSES,
        output_dict=True, zero_division=0
    )
    cm = confusion_matrix(targets.numpy(), preds)
    return {
        "probs": probs,
        "preds": preds,
        "targets": targets.numpy(),
        "report": report,
        "confusion_matrix": cm.tolist(),
    }

def save_report(results, path=ARTIFACTS / "test_report.json"):
    payload = {
        "classification_report": results["report"],
        "confusion_matrix": results["confusion_matrix"],
    }
    Path(path).write_text(json.dumps(payload, indent=2))
