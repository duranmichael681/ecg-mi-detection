import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

X = np.load("X100.npy")
labels = pd.read_csv("labels.csv", index_col="ecg_id")
y = labels.y_mi.values.astype(np.float32)
folds = labels.strat_fold.values

b, a = butter(N=3, Wn=[0.5, 40], btype="bandpass", fs=100)
X_filt = filtfilt(b, a, X, axis=-1).astype(np.float32)

train = folds <= 8
val   = folds == 9
test  = folds == 10

mu  = X_filt[train].mean(axis=(0, 2), keepdims=True)
std = X_filt[train].std(axis=(0, 2), keepdims=True) + 1e-6
X_norm = (X_filt - mu) / std

for name, m in [("train", train), ("val", val), ("test", test)]:
    np.save(f"X_{name}.npy", X_norm[m])
    np.save(f"y_{name}.npy", y[m])
    print(name, X_norm[m].shape, y[m].shape)
np.save("norm_stats.npy", np.stack([mu, std]))

print("train mean per lead:", X_norm[train].mean(axis=(0, 2)).round(2))
print("train std  per lead:", X_norm[train].std(axis=(0, 2)).round(2))

fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
ax[0].plot(X[0, 1]);      ax[0].set_title("lead II, raw (millivolts)")
ax[1].plot(X_norm[0, 1]); ax[1].set_title("lead II, filtered + normalized")
plt.tight_layout(); plt.show()
