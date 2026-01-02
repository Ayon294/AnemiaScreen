import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score
import torchvision.models as models

import pandas as pd
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset

TRAIN_CSV = r"C:\Users\Israd Ahmed Ayon\AnemiaScreen\splits_cbc\train.csv"
VAL_CSV   = r"C:\Users\Israd Ahmed Ayon\AnemiaScreen\splits_cbc\val.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8
IMAGE_SIZE = 224
EPOCHS = 6
LR = 1e-4

SAVE_PATH = r"outputs\checkpoints_baselines\image_only.pt"
os.makedirs(r"outputs\checkpoints_baselines", exist_ok=True)

class ImgOnlyDS(Dataset):
    def __init__(self, csv_path, is_train=False):
        self.df = pd.read_csv(csv_path)
        if is_train:
            self.tf = transforms.Compose([
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.RandomHorizontalFlip(0.5),
                transforms.RandomRotation(10),
                transforms.ToTensor(),
                transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
            ])

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["image_path"]).convert("RGB")
        x = self.tf(img)
        y = int(row["label"])
        return x, torch.tensor(y, dtype=torch.long)

def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            logits = model(x)
            p = torch.argmax(logits, dim=1).cpu().numpy()
            preds.extend(p)
            labels.extend(y.numpy())
    return accuracy_score(labels, preds), f1_score(labels, preds)

def main():
    print("Device:", DEVICE)

    train_ds = ImgOnlyDS(TRAIN_CSV, is_train=True)
    val_ds = ImgOnlyDS(VAL_CSV, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    resnet.fc = nn.Linear(resnet.fc.in_features, 2)
    model = resnet.to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    best_f1 = -1
    for epoch in range(1, EPOCHS+1):
        model.train()
        losses = []
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            losses.append(loss.item())

        val_acc, val_f1 = evaluate(model, val_loader)
        print(f"Epoch {epoch}/{EPOCHS} loss={np.mean(losses):.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), SAVE_PATH)
            print("  ✅ Saved:", SAVE_PATH)

    print("Best val_f1:", best_f1)

if __name__ == "__main__":
    main()
