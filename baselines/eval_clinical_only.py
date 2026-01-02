import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)

from dataset import AneRBCMultiModalDataset

TEST_CSV = r"C:\Users\Israd Ahmed Ayon\AnemiaScreen\splits_cbc\test.csv"
CKPT_PATH = r"outputs\checkpoints_baselines\clinical_only.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 4
IMAGE_SIZE = 224  # not used by model, but dataset needs it
CBC_DIM = 9

class ClinicalOnly(nn.Module):
    def __init__(self, text_model, cbc_dim=9, emb_dim=512, dropout=0.2):
        super().__init__()
        self.text_model = text_model
        h = text_model.config.hidden_size
        self.txt_proj = nn.Sequential(nn.Linear(h, emb_dim), nn.ReLU(), nn.Dropout(dropout))
        self.cbc_mlp = nn.Sequential(
            nn.Linear(cbc_dim, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, emb_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.head = nn.Sequential(
            nn.Linear(emb_dim * 2, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 2)
        )

    def forward(self, input_ids, attention_mask, cbc):
        out = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        f_txt = self.txt_proj(cls)
        f_cbc = self.cbc_mlp(cbc)
        logits = self.head(torch.cat([f_txt, f_cbc], dim=1))
        return logits

def main():
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)

    model_name = ckpt["model_name"]
    max_len = ckpt["max_len"]
    cbc_mean = ckpt["cbc_mean"]
    cbc_std = ckpt["cbc_std"]

    print("Loaded checkpoint:", CKPT_PATH)
    print("Model:", model_name, "| max_len:", max_len)
    print("Device:", DEVICE)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    text_model = AutoModel.from_pretrained(model_name)

    ds = AneRBCMultiModalDataset(
        TEST_CSV, tokenizer, max_len=max_len, image_size=IMAGE_SIZE,
        is_train=False, cbc_mean=cbc_mean, cbc_std=cbc_std
    )
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = ClinicalOnly(text_model=text_model, cbc_dim=CBC_DIM).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    all_probs = []
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for b in loader:
            logits = model(b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE), b["cbc"].to(DEVICE))
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            labels = b["label"].cpu().numpy()

            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds)
    rec = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn + 1e-9)
    specificity = tn / (tn + fp + 1e-9)
    auc = roc_auc_score(all_labels, all_probs)

    print("\n===== CLINICAL-ONLY TEST RESULTS =====")
    print(f"Accuracy    : {acc:.4f}")
    print(f"Precision   : {prec:.4f}")
    print(f"Recall      : {rec:.4f}")
    print(f"F1-score    : {f1:.4f}")
    print(f"Sensitivity : {sensitivity:.4f}")
    print(f"Specificity : {specificity:.4f}")
    print(f"ROC-AUC     : {auc:.4f}")

    print("\nConfusion Matrix [[TN, FP],[FN, TP]]:")
    print(cm)

if __name__ == "__main__":
    main()
