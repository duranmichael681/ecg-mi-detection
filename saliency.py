import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from model import ResNet1d

device = "mps" if torch.backends.mps.is_available() else "cpu"
model = ResNet1d().to(device)
model.load_state_dict(torch.load("best.pt", map_location=device))
model.eval()

X_test, y_test = np.load("X_test.npy"), np.load("y_test.npy")
a, b = np.load("platt.npy")
labels = pd.read_csv("labels.csv", index_col="ecg_id")
test_ids = labels.index[labels.strat_fold == 10]
db = pd.read_csv("ptb-xl/ptbxl_database.csv", index_col="ecg_id")
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

with torch.no_grad():
    z = np.concatenate([model(torch.from_numpy(X_test[k:k+256]).to(device)).cpu().numpy().ravel()
                        for k in range(0, len(X_test), 256)])
prob = 1 / (1 + np.exp(-(a * z + b)))

mi_rows = np.where(y_test == 1)[0]
i = mi_rows[np.argmax(prob[mi_rows])]
ecg_id = test_ids[i]
print("ECG id:", ecg_id, "  calibrated MI risk:", round(float(prob[i]), 3))
print("cardiologist codes:", db.loc[ecg_id, "scp_codes"])

x = torch.from_numpy(X_test[i:i+1]).to(device).requires_grad_(True)
model(x).sum().backward()
sal = (x.grad * x).abs()[0].detach().cpu().numpy()
sal = np.array([np.convolve(s, np.ones(10) / 10, mode="same") for s in sal])

share = sal.sum(axis=1) / sal.sum()
top = np.argsort(share)[::-1][:4]
print("leads the model relied on most:", [(LEADS[k], f"{share[k]:.0%}") for k in top])

fig, axes = plt.subplots(12, 1, figsize=(12, 16), sharex=True)
for k, ax in enumerate(axes):
    sig = X_test[i, k]
    ax.imshow(sal[k][None], aspect="auto", cmap="Reds", alpha=0.6,
              extent=(0, 1000, sig.min(), sig.max()), vmin=0, vmax=sal.max())
    ax.plot(sig, c="black", lw=0.8)
    ax.set_ylabel(LEADS[k], rotation=0, labelpad=20)
    ax.set_yticks([])
axes[-1].set_xlabel("time (1/100 s)")
fig.suptitle(f"ECG {ecg_id}: MI risk {prob[i]:.0%}. Red = where the model looked")
plt.tight_layout(); plt.savefig("saliency.png", dpi=150); plt.show()
