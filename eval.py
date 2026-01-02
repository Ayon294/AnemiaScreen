import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)

from dataset import AneRBCMultiModalDataset
from model import AnemiaScreen

TEST_CSV = r"C:\Users\Israd Ahmed Ayon\AnemiaScreen\splits_cbc\test.csv"
CKPT_PATH = r"outputs\checkpoints\best_model.pt"

BATCH_SIZE = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)

    model_name = ckpt["model_name"]
    max_len = ckpt["max_len"]
    image_size = ckpt["image_size"]
    cbc_mean = ckpt["cbc_mean"]
    cbc_std = ckpt["cbc_std"]

    print("Loaded checkpoint:", CKPT_PATH)
    print("Model:", model_name, "| max_len:", max_len, "| image_size:", image_size)
    print("Device:", DEVICE)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    text_model = AutoModel.from_pretrained(model_name)

    ds = AneRBCMultiModalDataset(
        TEST_CSV, tokenizer, max_len=max_len, image_size=image_size,
        is_train=False, cbc_mean=cbc_mean, cbc_std=cbc_std
    )
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = AnemiaScreen(text_model=text_model, cbc_dim=9).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    all_probs = []
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            logits, alpha = model(
                batch["image"].to(DEVICE),
                batch["input_ids"].to(DEVICE),
                batch["attention_mask"].to(DEVICE),
                batch["cbc"].to(DEVICE),
            )
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()  # prob of class 1 (anemic)
            preds = np.argmax(logits.cpu().numpy(), axis=1)
            labels = batch["label"].cpu().numpy()

            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    # Metrics
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds)
    rec = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)

    # Confusion matrix: [[TN, FP],[FN, TP]]
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn + 1e-9)   # recall for positive class
    specificity = tn / (tn + fp + 1e-9)

    # ROC-AUC (needs probabilities)
    auc = roc_auc_score(all_labels, all_probs)

    print("\n===== TEST RESULTS =====")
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
