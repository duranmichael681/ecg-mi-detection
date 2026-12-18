import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.calibration import calibration_curve
from dataset import get_loaders
from model import ResNet1d

device = "mps" if torch.backends.mps.is_available() else "cpu"
_, val_dl, test_dl = get_loaders()
y_val, y_test = np.load("y_val.npy"), np.load("y_test.npy")

model = ResNet1d().to(device)
model.load_state_dict(torch.load("best.pt", map_location=device))
model.eval()

@torch.no_grad()
def predict(dl):
    return torch.cat([torch.sigmoid(model(xb.to(device))).cpu() for xb, _ in dl]).numpy().ravel()

p_val, p_test = predict(val_dl), predict(test_dl)

# 1. AUROC with a 95% range
auc = roc_auc_score(y_test, p_test)
rng = np.random.default_rng(0)
boot = []
for _ in range(1000):
    i = rng.integers(0, len(y_test), len(y_test))
    boot.append(roc_auc_score(y_test[i], p_test[i]))
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"1. Test AUROC: {auc:.3f}  (95% CI {lo:.3f}-{hi:.3f})")

# 2. Pick the alarm cutoff on VALIDATION for 90% specificity, then apply it to test
fpr, tpr, thr = roc_curve(y_val, p_val)
t = thr[np.searchsorted(fpr, 0.10, side="right") - 1]
sens = (p_test[y_test == 1] >= t).mean()
spec = (p_test[y_test == 0] < t).mean()
print(f"2. Cutoff {t:.3f}: catches {sens:.1%} of MIs, correctly clears {spec:.1%} of non-MIs")

# 3. Calibration
print(f"3. Brier score: {brier_score_loss(y_test, p_test):.3f}  (lower is better)")
frac_pos, mean_pred = calibration_curve(y_test, p_test, n_bins=10)

# 4. Subgroups
labels = pd.read_csv("labels.csv", index_col="ecg_id")
meta = labels[labels.strat_fold == 10]
groups = {"sex=0": meta.sex == 0, "sex=1": meta.sex == 1,
          "age<60": meta.age < 60, "age>=60": meta.age >= 60}
print("4. Subgroups:")
for name, mask in groups.items():
    m = mask.values
    print(f"   {name:8s} n={m.sum():4d}  MIs={int(y_test[m].sum()):3d}  AUROC={roc_auc_score(y_test[m], p_test[m]):.3f}")

# Plots
fpr_t, tpr_t, _ = roc_curve(y_test, p_test)
fig, ax = plt.subplots(1, 2, figsize=(11, 5))
ax[0].plot(fpr_t, tpr_t); ax[0].plot([0, 1], [0, 1], "--", c="gray")
ax[0].set(title=f"ROC curve (AUROC {auc:.3f})", xlabel="False alarm rate", ylabel="MIs caught")
ax[1].plot(mean_pred, frac_pos, "o-"); ax[1].plot([0, 1], [0, 1], "--", c="gray")
ax[1].set(title="Calibration", xlabel="Model's predicted risk", ylabel="Actual MI rate")
plt.tight_layout(); plt.savefig("results.png", dpi=150); plt.show()
