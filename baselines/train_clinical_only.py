import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import f1_score, accuracy_score

from dataset import AneRBCMultiModalDataset, compute_cbc_stats

TRAIN_CSV = r"C:\Users\Israd Ahmed Ayon\AnemiaScreen\splits_cbc\train.csv"
VAL_CSV   = r"C:\Users\Israd Ahmed Ayon\AnemiaScreen\splits_cbc\val.csv"

MODEL_NAME = "bert-base-uncased"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 4
MAX_LEN = 128
IMAGE_SIZE = 224
EPOCHS = 6
LR_BERT = 2e-5
LR_OTHER = 1e-4

SAVE_PATH = r"outputs\checkpoints_baselines\clinical_only.pt"
os.makedirs(r"outputs\checkpoints_baselines", exist_ok=True)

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
            nn.Linear(emb_dim*2, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 2)
        )

    def forward(self, input_ids, attention_mask, cbc):
        out = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:,0,:]
        f_txt = self.txt_proj(cls)
        f_cbc = self.cbc_mlp(cbc)
        logits = self.head(torch.cat([f_txt, f_cbc], dim=1))
        return logits

def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for b in loader:
            logits = model(b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE), b["cbc"].to(DEVICE))
            p = torch.argmax(logits, dim=1).cpu().numpy()
            preds.extend(p)
            labels.extend(b["label"].numpy())
    return accuracy_score(labels, preds), f1_score(labels, preds)

def main():
    print("Device:", DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    text_model = AutoModel.from_pretrained(MODEL_NAME)

    cbc_mean, cbc_std = compute_cbc_stats(TRAIN_CSV)

    train_ds = AneRBCMultiModalDataset(TRAIN_CSV, tokenizer, max_len=MAX_LEN, image_size=IMAGE_SIZE,
                                       is_train=False, cbc_mean=cbc_mean, cbc_std=cbc_std)
    val_ds = AneRBCMultiModalDataset(VAL_CSV, tokenizer, max_len=MAX_LEN, image_size=IMAGE_SIZE,
                                     is_train=False, cbc_mean=cbc_mean, cbc_std=cbc_std)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = ClinicalOnly(text_model=text_model).to(DEVICE)

    bert_params = list(model.text_model.parameters())
    other_params = [p for n,p in model.named_parameters() if not n.startswith("text_model.")]

    opt = torch.optim.AdamW([
        {"params": bert_params, "lr": LR_BERT},
        {"params": other_params, "lr": LR_OTHER}
    ])
    loss_fn = nn.CrossEntropyLoss()

    best_f1 = -1
    for epoch in range(1, EPOCHS+1):
        model.train()
        losses=[]
        for b in train_loader:
            opt.zero_grad()
            logits = model(b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE), b["cbc"].to(DEVICE))
            loss = loss_fn(logits, b["label"].to(DEVICE))
            loss.backward()
            opt.step()
            losses.append(loss.item())

        val_acc, val_f1 = evaluate(model, val_loader)
        print(f"Epoch {epoch}/{EPOCHS} loss={np.mean(losses):.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                "model_state": model.state_dict(),
                "cbc_mean": cbc_mean,
                "cbc_std": cbc_std,
                "model_name": MODEL_NAME,
                "max_len": MAX_LEN,
            }, SAVE_PATH)
            print("  ✅ Saved:", SAVE_PATH)

    print("Best val_f1:", best_f1)

if __name__ == "__main__":
    main()
