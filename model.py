import torch
import torch.nn as nn

class ResBlock1d(nn.Module):
    def __init__(self, c_in, c_out, stride, k=7):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, k, stride, padding=k // 2, bias=False)
        self.bn1   = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, k, 1, padding=k // 2, bias=False)
        self.bn2   = nn.BatchNorm1d(c_out)
        if c_in == c_out and stride == 1:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride, bias=False),
                                      nn.BatchNorm1d(c_out))
        self.act = nn.ReLU()

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.skip(x))

class ResNet1d(nn.Module):
    def __init__(self, n_leads=12, n_out=1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, 64, 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(3, 2, 1))
        self.stages = nn.Sequential(
            ResBlock1d(64, 64, 1), ResBlock1d(64, 128, 2),
            ResBlock1d(128, 256, 2), ResBlock1d(256, 256, 2))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(256, n_out)

    def forward(self, x):
        x = self.stem(x)
        x = self.stages(x)
        x = self.pool(x).squeeze(-1)
        return self.head(self.drop(x))

if __name__ == "__main__":
    from dataset import get_loaders
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("device:", device)

    model = ResNet1d().to(device)
    print("parameters:", sum(p.numel() for p in model.parameters()))

    train_dl, _, _ = get_loaders()
    xb, yb = next(iter(train_dl))
    xb = xb.to(device)

    model.eval()
    with torch.no_grad():
        h = model.stem(xb);              print("after stem:  ", tuple(h.shape))
        for i, block in enumerate(model.stages):
            h = block(h);                print(f"after stage {i+1}:", tuple(h.shape))
        h = model.pool(h).squeeze(-1);   print("after pool:  ", tuple(h.shape))
        logits = model(xb);              print("output:      ", tuple(logits.shape))
        print("first 5 probabilities:", torch.sigmoid(logits[:5]).flatten().cpu().numpy().round(3))
