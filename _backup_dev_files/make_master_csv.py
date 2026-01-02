import os
import csv
from pathlib import Path

# =======================
# YOUR PATHS (READY)
# =======================

ANEMIC_IMG_DIR = Path(r"C:\Walls\AneRBC dataset a benchmark dataset for computer-aided anemia diagnosis using RBC images. httpsdoi.org10.1093databasebaae120\AneRBC_dataset\AneRBC-I\Anemic_individuals\Original_images")

HEALTHY_IMG_DIR = Path(r"C:\Walls\AneRBC dataset a benchmark dataset for computer-aided anemia diagnosis using RBC images. httpsdoi.org10.1093databasebaae120\AneRBC_dataset\AneRBC-I\Healthy_individuals\Original_images")

# Parent folder that contains Anemic_individuals and Healthy_individuals
REPORTS_ROOT = Path(r"C:\Walls\AneRBC dataset a benchmark dataset for computer-aided anemia diagnosis using RBC images. httpsdoi.org10.1093databasebaae120\AneRBC_dataset\AneRBC-I")

# Output CSV (will be created in your current project folder)
OUTPUT_CSV = Path(r"C:\Users\Israd Ahmed Ayon\AnemiaScreen\master.csv")

IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
REPORT_EXTS = (".txt", ".csv")  # try .txt first, then .csv

def list_images(folder: Path):
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])

def find_report(report_folder: Path, base_name: str):
    for ext in REPORT_EXTS:
        p = report_folder / f"{base_name}{ext}"
        if p.exists():
            return p
    return None

def build_rows(img_dir: Path, label: int, person_folder: str):
    rows = []
    missing = 0

    cbc_dir = REPORTS_ROOT / person_folder / "CBC_reports"
    morph_dir = REPORTS_ROOT / person_folder / "Morphology_reports"

    if not cbc_dir.exists():
        raise FileNotFoundError(f"CBC folder not found: {cbc_dir}")
    if not morph_dir.exists():
        raise FileNotFoundError(f"Morphology folder not found: {morph_dir}")

    for img_path in list_images(img_dir):
        base = img_path.stem          # e.g., 001_a or 001_h
        case_id = base

        cbc_path = find_report(cbc_dir, base)
        morph_path = find_report(morph_dir, base)

        if cbc_path is None or morph_path is None:
            print(f"[MISSING] {base} -> CBC:{cbc_path is not None} | Morph:{morph_path is not None}")
            missing += 1
            continue

        rows.append([case_id, str(img_path), str(cbc_path), str(morph_path), label])

    return rows, missing

def main():
    anemic_rows, anemic_missing = build_rows(ANEMIC_IMG_DIR, 1, "Anemic_individuals")
    healthy_rows, healthy_missing = build_rows(HEALTHY_IMG_DIR, 0, "Healthy_individuals")

    all_rows = anemic_rows + healthy_rows

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "image_path", "cbc_path", "morph_path", "label"])
        writer.writerows(all_rows)

    print("\n========== DONE ==========")
    print(f"Anemic images found : {len(list_images(ANEMIC_IMG_DIR))}")
    print(f"Healthy images found: {len(list_images(HEALTHY_IMG_DIR))}")
    print(f"Rows written        : {len(all_rows)}")
    print(f"Missing pairs       : {anemic_missing + healthy_missing}")
    print(f"Saved CSV at        : {OUTPUT_CSV}")
    print("==========================")

if __name__ == "__main__":
    main()
