import ast, pandas as pd
from pathlib import Path

ROOT = Path("ptb-xl")
df  = pd.read_csv(ROOT / "ptbxl_database.csv", index_col="ecg_id")
scp = pd.read_csv(ROOT / "scp_statements.csv", index_col=0)
scp = scp[scp.diagnostic == 1]          # keep diagnosis codes only (not rhythm/shape codes)

print("raw:", type(df.scp_codes.iloc[0]), df.scp_codes.iloc[0])
df["scp_codes"] = df.scp_codes.apply(ast.literal_eval)   # text -> real dictionary
print("parsed:", type(df.scp_codes.iloc[0]), df.scp_codes.iloc[0])

df["classes"] = df.scp_codes.apply(
    lambda codes: {scp.loc[c, "diagnostic_class"] for c in codes if c in scp.index})
df["y_mi"] = df.classes.apply(lambda s: int("MI" in s))

print(df.y_mi.value_counts())
print("no diagnostic class:", (df.classes.str.len() == 0).sum())
print(df.groupby("strat_fold").y_mi.mean().round(3))

df[["patient_id", "age", "sex", "strat_fold", "y_mi"]].to_csv("labels.csv")
