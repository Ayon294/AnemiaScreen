import pandas as pd
from pathlib import Path

MASTER_CSV = Path(r"C:\Users\Israd Ahmed Ayon\AnemiaScreen\master_with_cbc.csv")
OUT_DIR = Path(r"C:\Users\Israd Ahmed Ayon\AnemiaScreen\splits_cbc")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15

df = pd.read_csv(MASTER_CSV)
df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

n = len(df)
n_train = int(n * TRAIN_FRAC)
n_val = int(n * VAL_FRAC)

train_df = df.iloc[:n_train]
val_df = df.iloc[n_train:n_train+n_val]
test_df = df.iloc[n_train+n_val:]

train_df.to_csv(OUT_DIR / "train.csv", index=False)
val_df.to_csv(OUT_DIR / "val.csv", index=False)
test_df.to_csv(OUT_DIR / "test.csv", index=False)

print("DONE")
print("Train:", len(train_df))
print("Val  :", len(val_df))
print("Test :", len(test_df))
print("\nClass balance:")
print("Train:\n", train_df["label"].value_counts())
print("Val:\n", val_df["label"].value_counts())
print("Test:\n", test_df["label"].value_counts())
