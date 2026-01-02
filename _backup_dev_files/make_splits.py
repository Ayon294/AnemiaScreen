import pandas as pd
from pathlib import Path

MASTER_CSV = Path(r"C:\Users\Israd Ahmed Ayon\AnemiaScreen\master.csv")
OUT_DIR = Path(r"C:\Users\Israd Ahmed Ayon\AnemiaScreen\splits")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

df = pd.read_csv(MASTER_CSV)

# Shuffle reproducibly
df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

n = len(df)
n_train = int(n * TRAIN_FRAC)
n_val = int(n * VAL_FRAC)
# rest goes to test
n_test = n - n_train - n_val

train_df = df.iloc[:n_train]
val_df = df.iloc[n_train:n_train+n_val]
test_df = df.iloc[n_train+n_val:]

train_path = OUT_DIR / "train.csv"
val_path = OUT_DIR / "val.csv"
test_path = OUT_DIR / "test.csv"

train_df.to_csv(train_path, index=False)
val_df.to_csv(val_path, index=False)
test_df.to_csv(test_path, index=False)

print("DONE")
print("Train:", len(train_df), train_path)
print("Val  :", len(val_df), val_path)
print("Test :", len(test_df), test_path)

# Optional sanity check: class balance
print("\nClass balance (label counts):")
print("Train:\n", train_df["label"].value_counts())
print("Val:\n", val_df["label"].value_counts())
print("Test:\n", test_df["label"].value_counts())
