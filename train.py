import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import f1_score, accuracy_score

from dataset import AneRBCMultiModalDataset, compute_cbc_stats
from model import AnemiaScreen

TRAIN_CSV = r"C:\Users\Israd Ahmed Ayon\AnemiaScreen\splits_cbc\train.csv"
VAL_CSV   = r"C:\Users\Israd Ahmed Ayon\AnemiaScreen\splits_cbc\val.csv"

MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 4
MAX_LEN = 128
IMAGE_SIZE = 224
EPOCHS = 6

LR_BERT = 2e-5
LR_OTHER = 1e-4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_PATH = r"outputs\checkpoints\best_model.pt"

os.makedirs(r"outputs\checkpoints", exist_ok=True)

def evaluate(model, loader):
    model.eval()
    preds_all, labels_all = [], []
    with torch.no_grad():
        for batch in loader:
            logits, _ = model(
                batch["image"].to(DEVICE),
                batch["input_ids"].to(DEVICE),
                batch["attention_mask"].to(DEVICE),
                batch["cbc"].to(DEVICE)
            )
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            labels = batch["label"].cpu().numpy()
            preds_all.extend(preds)
            labels_all.extend(labels)

    acc = accuracy_score(labels_all, preds_all)
    f1 = f1_score(labels_all, preds_all)
    return acc, f1

def main():
    print("Device:", DEVICE)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    text_model = AutoModel.from_pretrained(MODEL_NAME)

    cbc_mean, cbc_std = compute_cbc_stats(TRAIN_CSV)
    print("CBC mean:", cbc_mean)
    print("CBC std :", cbc_std)

    train_ds = AneRBCMultiModalDataset(
        TRAIN_CSV, tokenizer, max_len=MAX_LEN, image_size=IMAGE_SIZE,
        is_train=True, cbc_mean=cbc_mean, cbc_std=cbc_std
    )
    val_ds = AneRBCMultiModalDataset(
        VAL_CSV, tokenizer, max_len=MAX_LEN, image_size=IMAGE_SIZE,
        is_train=False, cbc_mean=cbc_mean, cbc_std=cbc_std
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = AnemiaScreen(text_model=text_model, cbc_dim=9).to(DEVICE)

    bert_params = list(model.text_model.parameters())
    other_params = [p for n, p in model.named_parameters() if not n.startswith("text_model.")]

    optimizer = torch.optim.AdamW([
        {"params": bert_params, "lr": LR_BERT},
        {"params": other_params, "lr": LR_OTHER},
    ])
    criterion = torch.nn.CrossEntropyLoss()

    best_f1 = -1.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []

        for batch in train_loader:
            optimizer.zero_grad()
            logits, _ = model(
                batch["image"].to(DEVICE),
                batch["input_ids"].to(DEVICE),
                batch["attention_mask"].to(DEVICE),
                batch["cbc"].to(DEVICE)
            )
            loss = criterion(logits, batch["label"].to(DEVICE))
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        train_loss = float(np.mean(losses))
        val_acc, val_f1 = evaluate(model, val_loader)
        print(f"Epoch {epoch}/{EPOCHS} | train_loss={train_loss:.4f} | val_acc={val_acc:.4f} | val_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                "model_state": model.state_dict(),
                "cbc_mean": cbc_mean,
                "cbc_std": cbc_std,
                "model_name": MODEL_NAME,
                "max_len": MAX_LEN,
                "image_size": IMAGE_SIZE
            }, SAVE_PATH)
            print("  ✅ Saved best model:", SAVE_PATH)

    print("Training done. Best val_f1:", best_f1)

if __name__ == "__main__":
    main()
