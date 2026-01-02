import pandas as pd
from PIL import Image
from pathlib import Path

# Paths
TRAIN_CSV = Path(r"C:\Users\Israd Ahmed Ayon\AnemiaScreen\splits\train.csv")

# Settings (adjust if needed)
IMAGE_SIZE = (224, 224)
MAX_CHARS_PREVIEW = 200  # just to preview

df = pd.read_csv(TRAIN_CSV)
print("Train rows:", len(df))
print(df.head(2)[["case_id","label"]])

def load_text(path):
    return Path(path).read_text(encoding="utf-8", errors="ignore")

for i in range(2):
    row = df.iloc[i]

    img_path = row["image_path"]
    cbc_path = row["cbc_path"]
    morph_path = row["morph_path"]
    label = int(row["label"])

    # Load image
    img = Image.open(img_path).convert("RGB")
    img_resized = img.resize(IMAGE_SIZE)

    # Load texts
    cbc_text = load_text(cbc_path)
    morph_text = load_text(morph_path)

    print("\n==============================")
    print("Sample", i)
    print("case_id:", row["case_id"])
    print("label:", label)
    print("image path:", img_path)
    print("image size(original):", img.size, " resized:", img_resized.size)
    print("cbc path:", cbc_path)
    print("morph path:", morph_path)
    print("\nCBC text preview:\n", cbc_text[:MAX_CHARS_PREVIEW])
    print("\nMorphology text preview:\n", morph_text[:MAX_CHARS_PREVIEW])
    print("==============================")
