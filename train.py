import time, numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from dataset import get_loaders
from model import ResNet1d

torch.manual_seed(0); np.random.seed(0)
device = "mps" if torch.backends.mps.is_available() else "cpu"
train_dl, val_dl, _ = get_loaders()
y_val = np.load("y_val.npy")

model = ResNet1d().to(device)

y_tr = np.load("y_train.npy")
pos_weight = torch.tensor([(1 - y_tr.mean()) / y_tr.mean()], dtype=torch.float32, device=device)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

EPOCHS = 30
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=EPOCHS * len(train_dl))

@torch.no_grad()
def predict(dl):
    model.eval()
    return torch.cat([torch.sigmoid(model(xb.to(device))).cpu() for xb, _ in dl]).numpy().ravel()

best_auc, bad_epochs = 0.0, 0
for epoch in range(EPOCHS):
    t0 = time.time()
    model.train()
    losses = []
    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())

    val_auc = roc_auc_score(y_val, predict(val_dl))
    print(f"epoch {epoch+1:2d}  train loss {np.mean(losses):.3f}  val AUROC {val_auc:.3f}  ({time.time()-t0:.0f}s)")

    if val_auc > best_auc:
        best_auc, bad_epochs = val_auc, 0
        torch.save(model.state_dict(), "best.pt")
        print("   -> new best, saved")
    else:
        bad_epochs += 1
        if bad_epochs >= 8:
            print("no improvement for 8 epochs, stopping early")
            break

print("best val AUROC:", round(best_auc, 3))
