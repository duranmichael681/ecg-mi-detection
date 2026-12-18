import numpy as np, pandas as pd, wfdb, matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

ROOT = Path("ptb-xl")
df = pd.read_csv(ROOT / "ptbxl_database.csv", index_col="ecg_id")
print(len(df), "records")

signals = []
for f in tqdm(df.filename_lr):
    sig, meta = wfdb.rdsamp(str(ROOT / f))
    signals.append(sig.T.astype(np.float32))
X = np.stack(signals)
print(X.shape, meta["sig_name"], meta["fs"])
print("any NaN:", np.isnan(X).any())
np.save("X100.npy", X)

plt.plot(X[0, 1]); plt.title("record 1, lead II"); plt.show()
EOF
