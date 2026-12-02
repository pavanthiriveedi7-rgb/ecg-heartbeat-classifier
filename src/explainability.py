import numpy as np
import torch

def occlusion_importance(model, x_tensor, device, window=10, stride=5):
    model.eval()
    x = x_tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
        predicted = probs.argmax().item()
        base_score = probs[predicted].item()

    importance = np.zeros(x_tensor.shape[-1], dtype=np.float32)
    for start in range(0, x_tensor.shape[-1] - window, stride):
        masked = x_tensor.clone()
        masked[start:start + window] = 0.0
        masked = masked.unsqueeze(0).to(device)
        with torch.no_grad():
            p = torch.softmax(model(masked), dim=1)[0]
            score = p[predicted].item()
        importance[start:start + window] += base_score - score

    maximum = importance.max()
    if maximum > 0:
        importance /= maximum
    return importance
