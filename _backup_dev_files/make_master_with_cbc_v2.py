import re
import pandas as pd
from pathlib import Path

MASTER_IN = Path(r"C:\Users\Israd Ahmed Ayon\AnemiaScreen\master.csv")
MASTER_OUT = Path(r"C:\Users\Israd Ahmed Ayon\AnemiaScreen\master_with_cbc.csv")

# Add lots of aliases + allow partial matching
TARGETS = {
    "WBC": ["WBC", "WHITE BLOOD CELL", "LEUKOCYTE"],
    "RBC": ["RBC", "RED BLOOD CELL"],
    "Hemoglobin": ["HEMOGLOBIN", "HGB", "HB", "HGB.", "HGB%"],
    "HCT": ["HCT", "HEMATOCRIT", "PCV"],
    "MCV": ["MCV"],
    "MCH": ["MCH"],
    "MCHC": ["MCHC"],
    "RDW": ["RDW", "RDW-CV", "RDWCV", "RDW CV", "RDW-SD", "RDW SD"],
    "Platelets": ["PLATELETS", "PLT", "PLATELET"]
}

# capture first decimal/integer number
num_re = re.compile(r"(-?\d+(\.\d+)?)")

def extract_value(text: str):
    m = num_re.search(text)
    if not m:
        return None
    try:
        return float(m.group(1))
    except:
        return None

def normalize_name(s: str) -> str:
    s = s.strip().upper()
    # remove extra symbols to help match
    s = s.replace(":", "").replace("/", " ").replace("_", " ")
    s = s.replace("-", " ").replace(".", "")
    s = re.sub(r"\s+", " ", s)
    return s

def matches(test_name_norm: str, alias_norm: str) -> bool:
    # Exact match OR alias contained in test_name OR test_name contained in alias
    return (test_name_norm == alias_norm) or (alias_norm in test_name_norm) or (test_name_norm in alias_norm)

def parse_cbc_file(cbc_path: str):
    text = Path(cbc_path).read_text(encoding="utf-8", errors="ignore")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    out = {k: None for k in TARGETS.keys()}

    for ln in lines:
        # Most files are CSV-like: Test, Results/Units, Normal Range
        parts = [p.strip() for p in ln.split(",")]
        if not parts:
            continue

        test_name_raw = parts[0]
        test_name = normalize_name(test_name_raw)

        # candidate value text is usually parts[1]
        value_text = parts[1] if len(parts) > 1 else ln

        for key, aliases in TARGETS.items():
            if out[key] is not None:
                continue
            for a in aliases:
                alias = normalize_name(a)
                if matches(test_name, alias):
                    out[key] = extract_value(value_text)
                    break

    return out

def main():
    df = pd.read_csv(MASTER_IN)

    cbc_features = []
    for _, row in df.iterrows():
        feats = parse_cbc_file(row["cbc_path"])
        cbc_features.append(feats)

    feats_df = pd.DataFrame(cbc_features)
    out_df = pd.concat([df, feats_df], axis=1)

    out_df.to_csv(MASTER_OUT, index=False)
    print("Saved:", MASTER_OUT)
    print("Rows:", len(out_df))
    print("Columns added:", list(feats_df.columns))

    print("\nMissing per CBC field:")
    print(out_df[list(TARGETS.keys())].isna().sum())

if __name__ == "__main__":
    main()
