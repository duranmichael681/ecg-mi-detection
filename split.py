import numpy as np, pandas as pd

X = np.load("X100.npy")
labels = pd.read_csv("labels.csv", index_col="ecg_id")
assert len(X) == len(labels)                  # rows must line up 1-to-1

train = (labels.strat_fold <= 8).values
val   = (labels.strat_fold == 9).values
test  = (labels.strat_fold == 10).values

for name, m in [("train", train), ("val", val), ("test", test)]:
    print(f"{name:5s} ECGs: {m.sum():5d}  patients: {labels.patient_id[m].nunique():5d}  MI rate: {labels.y_mi[m].mean():.3f}")

p_tr = set(labels.patient_id[train]); p_va = set(labels.patient_id[val]); p_te = set(labels.patient_id[test])
print("patients shared train/test:", len(p_tr & p_te))
print("patients shared train/val: ", len(p_tr & p_va))
print("ECGs per patient (max):", labels.patient_id.value_counts().max())
