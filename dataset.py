import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms

class AneRBCMultiModalDataset(Dataset):
    CBC_COLS = ["WBC", "RBC", "Hemoglobin", "HCT", "MCV", "MCH", "MCHC", "RDW", "Platelets"]

    def __init__(self, csv_path, tokenizer, max_len=128, image_size=224,
                 is_train=False, cbc_mean=None, cbc_std=None):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.is_train = is_train

        if is_train:
            self.img_tf = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.img_tf = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])

        self.cbc_mean = cbc_mean
        self.cbc_std = cbc_std

    def __len__(self):
        return len(self.df)

    def _read_text(self, path):
        return Path(path).read_text(encoding="utf-8", errors="ignore")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Image
        img = Image.open(row["image_path"]).convert("RGB")
        image = self.img_tf(img)

        # Morphology text -> tokens
        morph_text = self._read_text(row["morph_path"])
        enc = self.tokenizer(
            morph_text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

        # CBC vector
        cbc = row[self.CBC_COLS].to_numpy(dtype=np.float32)

        # Impute NaNs with train mean
        if self.cbc_mean is not None:
            nan_mask = np.isnan(cbc)
            cbc[nan_mask] = self.cbc_mean[nan_mask]

        # Normalize
        if self.cbc_mean is not None and self.cbc_std is not None:
            cbc = (cbc - self.cbc_mean) / (self.cbc_std + 1e-6)

        cbc_tensor = torch.tensor(cbc, dtype=torch.float32)
        label = torch.tensor(int(row["label"]), dtype=torch.long)

        return {
            "image": image,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "cbc": cbc_tensor,
            "label": label
        }

def compute_cbc_stats(csv_path):
    df = pd.read_csv(csv_path)
    cols = AneRBCMultiModalDataset.CBC_COLS
    x = df[cols].to_numpy(dtype=np.float32)
    mean = np.nanmean(x, axis=0)
    std = np.nanstd(x, axis=0)
    return mean, std
