import numpy as np
import torch
from torch.utils.data import Dataset

from src.preprocessing import augment_window, preprocess_window

class ECGBeatDataset(Dataset):
    def __init__(self, X, y, train=False, seed=42):
        self.X = X
        self.y = y
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = preprocess_window(self.X[idx])
        if self.train:
            x = augment_window(x, self.rng)
        return (
            torch.from_numpy(x).float().unsqueeze(0),
            torch.tensor(self.y[idx], dtype=torch.long),
        )
