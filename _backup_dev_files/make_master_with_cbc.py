import re
import pandas as pd
from pathlib import Path

MASTER_IN = Path(r"C:\Users\Israd Ahmed Ayon\AnemiaScreen\master.csv")
MASTER_OUT = Path(r"C:\Users\Israd Ahmed Ayon\AnemiaScreen\master_with_cbc.csv")

# CBC fields we want (you can add more later)
TARGETS = {
    "WBC": ["WBC"],
    "RBC": ["RBC"],
    "Hemoglobin": ["Hemoglobin", "Hb"],
    "HCT": ["HCT", "Hematocrit"],
    "MCV": ["MCV"],
    "MCH": ["MCH"],
    "MCHC": ["MCHC"],
    "RDW": ["RDW"],
    "Platelets": ["Platelets", "PLT"]
}

# Extract first floating/integers from a string, e.g. "17 g/dL" -> 17.0
num_re = re.compile(r"(-?\d+(\.\d+)?)")

def extract_value(line: str):
    m = num_re.search(line)
    if not m:
        return None
    return float(m.group(1))

def parse_cbc_file(cbc_path: str):
    text = Path(cbc_path).read_text(encoding="utf-8", errors="ignore")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    out = {k: None for k in TARGETS.keys()}

    # For each line, see if it starts with a target test name like "RBC,"
    for ln in lines:
        # split by comma because your file is like: RBC,6.16 x10.e 6/μl,4.5 --- 5.5
        parts = [p.strip() for p in ln.split(",")]
        if not parts:
            continue
        test_name = parts[0]

        for key, aliases in TARGETS.items():
            if test_name in aliases:
                # value is usually in parts[1]
                if len(parts) > 1:
                    val = extract_value(parts[1])
                else:
                    val = extract_value(ln)
                out[key] = val

    return out

def main():
    df = pd.read_csv(MASTER_IN)

    cbc_features = []
    missing_count = 0

    for idx, row in df.iterrows():
        feats = parse_cbc_file(row["cbc_path"])
        if all(v is None for v in feats.values()):
            missing_count += 1
        cbc_features.append(feats)

    feats_df = pd.DataFrame(cbc_features)
    out_df = pd.concat([df, feats_df], axis=1)

    out_df.to_csv(MASTER_OUT, index=False)
    print("Saved:", MASTER_OUT)
    print("Rows:", len(out_df))
    print("Rows with all CBC missing:", missing_count)
    print("Columns added:", list(feats_df.columns))

    # show how many values missing per field
    print("\nMissing per CBC field:")
    print(out_df[list(TARGETS.keys())].isna().sum())

if __name__ == "__main__":
    main()
