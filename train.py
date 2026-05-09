"""
train.py
--------
Trains EfficientNet-B0 on infrared big-cat images and saves the best weights.

Usage:
    python train.py --dataset_path ./data/train --test_path ./data/test --epochs 20

Dataset structure expected:
    data/
      train/
        jaguar/    *.jpg / *.png
        cheetah/   *.jpg / *.png
        tiger/     *.jpg / *.png
      test/
        jaguar/
        cheetah/
        tiger/
"""

import os
import argparse
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import Dataset, DataLoader

# ── Constants ─────────────────────────────────────────────────────────────────
CLASSES = ["jaguar", "cheetah", "tiger"]
IMG_SIZE = 224
BATCH_SIZE = 8
LR = 1e-5
EPOCHS = 20
SAVE_PATH = "best_ir_model.pth"


# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess_ir(path: str, train: bool = True) -> torch.Tensor:
    """Load, preprocess, and optionally augment one IR image."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32) / 255.0

    if train:
        if random.random() < 0.5:
            img = np.fliplr(img)
        if random.random() < 0.5:
            img = np.flipud(img)
        if random.random() < 0.5:
            img = np.rot90(img)
        noise = np.random.normal(0, 0.02, img.shape).astype(np.float32)
        img = img + noise

    img = np.clip(img, 0.0, 1.0)
    return torch.tensor(img, dtype=torch.float32).unsqueeze(0)  # [1, H, W]


# ── Dataset ───────────────────────────────────────────────────────────────────
class IRDataset(Dataset):
    def __init__(self, root_dir: str, train: bool = True):
        self.samples = []
        self.train = train
        for label, cls in enumerate(CLASSES):
            cls_path = os.path.join(root_dir, cls)
            if not os.path.isdir(cls_path):
                print(f"Warning: class folder not found: {cls_path}")
                continue
            for f in os.listdir(cls_path):
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")):
                    self.samples.append((os.path.join(cls_path, f), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = preprocess_ir(path, self.train)
        return img, label


# ── Model ─────────────────────────────────────────────────────────────────────
class EfficientNetIR(nn.Module):
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.model = timm.create_model("tf_efficientnet_b0", pretrained=True)
        # Single-channel (grayscale) input
        self.model.conv_stem = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False)
        # 3-class head
        self.model.classifier = nn.Linear(self.model.classifier.in_features, num_classes)

    def forward(self, x):
        return self.model(x)


# ── Training loop ─────────────────────────────────────────────────────────────
def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Datasets
    train_dataset = IRDataset(args.dataset_path, train=True)
    test_dataset  = IRDataset(args.test_path,    train=False)

    print(f"Train samples: {len(train_dataset)}")
    print(f"Test  samples: {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Model
    model = EfficientNetIR(num_classes=3).to(device)

    # Freeze backbone, train only classifier
    for param in model.model.parameters():
        param.requires_grad = False
    for param in model.model.classifier.parameters():
        param.requires_grad = True
    for param in model.model.conv_stem.parameters():
        param.requires_grad = True

    # Class-weighted loss
    class_counts = []
    for cls in CLASSES:
        cls_path = os.path.join(args.dataset_path, cls)
        class_counts.append(len([f for f in os.listdir(cls_path)
                                  if f.lower().endswith((".jpg",".jpeg",".png",".bmp",".tiff",".webp"))
                                  ]) if os.path.isdir(cls_path) else 1)

    weights = 1.0 / torch.tensor(class_counts, dtype=torch.float32)
    weights = weights / weights.sum()
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR
    )

    train_acc_history = []
    train_loss_history = []
    best_acc = 0.0

    print("\n── Training ──────────────────────────────────────")
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        acc = correct / total if total > 0 else 0
        train_acc_history.append(acc)
        train_loss_history.append(total_loss)
        print(f"Epoch {epoch+1:02d}/{args.epochs}  loss={total_loss:.4f}  acc={acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  ✅ Saved best model (acc={best_acc:.4f})")

    # ── Evaluation ────────────────────────────────────────────────────────────
    print("\n── Evaluation ────────────────────────────────────")
    model.load_state_dict(torch.load(SAVE_PATH, map_location=device))
    model.eval()

    all_preds = []
    all_labels = []
    correct = 0
    total = 0

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    test_acc = correct / total if total > 0 else 0
    print(f"\n✅ Test Accuracy: {test_acc:.4f} ({test_acc*100:.1f}%)")
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=CLASSES))

    # ── Plots ─────────────────────────────────────────────────────────────────
    epochs_range = range(1, args.epochs + 1)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    axes[0].plot(epochs_range, train_acc_history, marker="o", color="#1D9E75")
    axes[0].set_title("Training Accuracy vs Epochs")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_range, train_loss_history, marker="o", color="#D85A30")
    axes[1].set_title("Training Loss vs Epochs")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)

    cm = confusion_matrix(all_labels, all_preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=axes[2])
    axes[2].set_title("Confusion Matrix")
    axes[2].set_xlabel("Predicted"); axes[2].set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig("training_results.png", dpi=150)
    plt.show()
    print("\n📊 Saved training_results.png")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 on IR wildlife images")
    parser.add_argument("--dataset_path", type=str, default="data/train",
                        help="Path to training dataset (subfolders: jaguar/cheetah/tiger)")
    parser.add_argument("--test_path", type=str, default="data/test",
                        help="Path to test dataset (subfolders: jaguar/cheetah/tiger)")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help="Number of training epochs")
    args = parser.parse_args()
    train(args)
