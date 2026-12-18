import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class ECGDataset(Dataset):
    def __init__(self, split, augment=False):
        self.X = np.load(f"X_{split}.npy")
        self.y = np.load(f"y_{split}.npy")
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i].copy())
        if self.augment:
            x = x * (1 + 0.1 * torch.randn(12, 1))
            x = x + 0.01 * torch.randn_like(x)
        y = torch.tensor([self.y[i]])
        return x, y

def get_loaders(batch_size=64):
    train_dl = DataLoader(ECGDataset("train", augment=True), batch_size=batch_size,
                          shuffle=True, drop_last=True, num_workers=0)
    val_dl   = DataLoader(ECGDataset("val"),  batch_size=256, shuffle=False, num_workers=0)
    test_dl  = DataLoader(ECGDataset("test"), batch_size=256, shuffle=False, num_workers=0)
    return train_dl, val_dl, test_dl

if __name__ == "__main__":
    train_dl, val_dl, test_dl = get_loaders()
    xb, yb = next(iter(train_dl))
    print("batch X:", xb.shape, xb.dtype)
    print("batch y:", yb.shape, yb.dtype)
    print("first 10 labels:", yb[:10].flatten().tolist())
    print("batches per epoch:", len(train_dl))
