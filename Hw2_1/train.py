"""
Hw2_1 - train.py
目標：照作業投影片的步驟完成 1.1 / 1.2 需要的訓練與輸出檔案

(1.1) Show Architecture:
    - GUI 按鈕按下後，要在 terminal 印出 LeNet-5 的架構
    - 作業指定要用 torchsummary.summary(model, (1, 32, 32))

(1.2) Train + Compare Sigmoid vs ReLU:
    - 兩個版本都要訓練 >= 15 epochs
    - 記錄每個 epoch 的 train/val loss & acc
    - 畫線圖並存成 jpg/png
    - 存 validation accuracy 最高的權重

輸出檔案（放在 Hw2_1/model/）：
    - Weight_Relu.pth / Weight_Sigmoid.pth
    - Loss&Acc_Relu.jpg / Loss&Acc_Sigmoid.jpg
"""

import os
import argparse
from typing import Tuple, Dict, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# 作業 1.1 指定 torchsummary.summary()
# pip install torchsummary
from torchsummary import summary


# -----------------------------
# 1) LeNet-5 from scratch
# -----------------------------
class LeNet5(nn.Module):
    """
    LeNet-5 (classic) - adapted for MNIST
    Input: (N, 1, 32, 32)
    Conv5x5 no padding -> AvgPool2 -> Conv5x5 no padding -> AvgPool2 -> FC -> FC -> FC(10)

    你投影片上的範例架構大致會長這樣：
        Conv2d(1, 6, kernel=5) -> AvgPool -> Conv2d(6, 16, kernel=5) -> AvgPool -> FC120 -> FC84 -> FC10
    """

    def __init__(self, activation: str = "relu"):
        super().__init__()

        if activation.lower() == "relu":
            act = nn.ReLU()
        elif activation.lower() == "sigmoid":
            act = nn.Sigmoid()
        else:
            raise ValueError("activation must be 'relu' or 'sigmoid'")

        # Feature extractor: Conv + Pool blocks
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1, padding=0),
            act,
            nn.AvgPool2d(kernel_size=2, stride=2),

            nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1, padding=0),
            act,
            nn.AvgPool2d(kernel_size=2, stride=2),
        )

        # After conv/pool:
        # 32x32
        # conv5 -> 28x28, pool -> 14x14
        # conv5 -> 10x10, pool -> 5x5
        # channel=16 => 16*5*5 = 400
        self.classifier = nn.Sequential(
            nn.Linear(16 * 5 * 5, 120),
            act,
            nn.Linear(120, 84),
            act,
            nn.Linear(84, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)  # flatten
        x = self.classifier(x)
        return x


# -----------------------------
# 2) Utility: accuracy
# -----------------------------
@torch.no_grad()
def compute_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    logits: (N, 10) 未做 softmax 的輸出
    targets: (N,)
    """
    pred = logits.argmax(dim=1)
    correct = (pred == targets).sum().item()
    return correct / targets.size(0)


# -----------------------------
# 3) One epoch train / val
# -----------------------------
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """
    回傳：epoch_train_loss, epoch_train_acc
    """
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        # 累加 loss / acc
        total_loss += loss.item() * x.size(0)
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total_samples += y.size(0)

    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """
    回傳：epoch_val_loss, epoch_val_acc
    """
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        logits = model(x)
        loss = criterion(logits, y)

        total_loss += loss.item() * x.size(0)
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total_samples += y.size(0)

    return total_loss / total_samples, total_correct / total_samples


# -----------------------------
# 4) Plot curves (1.2 output)
# -----------------------------
def plot_and_save_curves(
    history: Dict[str, List[float]],
    save_path: str,
) -> None:
    """
    history keys:
      - train_loss, val_loss, train_acc, val_acc
    依投影片要求：用 matplotlib.pyplot.plot() 畫 loss/acc 曲線並存檔
    """
    plt.figure(figsize=(10, 4))

    # Loss curve
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.title("Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    # Accuracy curve
    plt.subplot(1, 2, 2)
    plt.plot(history["train_acc"], label="Train Acc")
    plt.plot(history["val_acc"], label="Val Acc")
    plt.title("Accuracy Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


# -----------------------------
# 5) Main training logic
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--act", type=str, default="relu", choices=["relu", "sigmoid"],
                        help="Choose activation function version: relu or sigmoid")
    parser.add_argument("--epochs", type=int, default=15, help="At least 15 epochs (per homework)")
    parser.add_argument("--batch", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for Adam")
    parser.add_argument("--show-arch", action="store_true",
                        help="Only show architecture using torchsummary.summary() and exit")
    parser.add_argument("--data-dir", type=str, default="./data", help="MNIST download directory")
    parser.add_argument("--use-aug", action="store_true",
                        help="Enable data augmentation (optional). Note: too aggressive aug may hurt MNIST digits.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # (重要) 作業指定 MNIST 要 resize 28x28 -> 32x32
    # normalize 建議用 MNIST 常用 mean/std
    base_tf = [
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ]

    # 投影片示範有 flip/rotation，但 MNIST 垂直翻轉會把 6/9、2/5 等搞亂，
    # 所以我把 augmentation 做成「可選項」，你要完全照投影片可以開 --use-aug
    if args.use_aug:
        train_transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.RandomRotation(degrees=15),
            # transforms.RandomHorizontalFlip(p=0.5),  # 可開，但對某些數字可能不利
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
    else:
        train_transform = transforms.Compose(base_tf)

    val_transform = transforms.Compose(base_tf)

    # 下載 MNIST：train=True (60000), train=False (10000)
    train_ds = datasets.MNIST(root=args.data_dir, train=True, download=True, transform=train_transform)
    val_ds = datasets.MNIST(root=args.data_dir, train=False, download=True, transform=val_transform)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=2, pin_memory=True)

    model = LeNet5(activation=args.act).to(device)

    # -----------------------------
    # (1.1) Show architecture
    # -----------------------------
    if args.show_arch:
        # 作業要求：torchsummary.summary(model, (1,32,32))
        # 注意：input size 要是 (channels, H, W)
        summary(model, input_size=(1, 32, 32))
        return

    # -----------------------------
    # (1.2) Train & record curves
    # -----------------------------
    criterion = nn.CrossEntropyLoss()          # 投影片指定 Cross-Entropy
    optimizer = optim.Adam(model.parameters(), lr=args.lr)  # 投影片指定 Adam

    # 輸出資料夾（依作業結構：Hw2_1/model）
    save_dir = "model"
    os.makedirs(save_dir, exist_ok=True)

    weight_path = os.path.join(save_dir, f"Weight_{args.act.capitalize()}.pth")
    fig_path = os.path.join(save_dir, f"Loss&Acc_{args.act.capitalize()}.jpg")

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_acc = 0.0

    for epoch in range(args.epochs):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        va_loss, va_acc = validate_one_epoch(model, val_loader, criterion, device)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        print(f"[{epoch+1:02d}/{args.epochs}] "
              f"Train Loss: {tr_loss:.4f}, Train Acc: {tr_acc:.4f} | "
              f"Val Loss: {va_loss:.4f}, Val Acc: {va_acc:.4f}")

        # 存「驗證集最高準確率」的權重（投影片要求）
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save(model.state_dict(), weight_path)

    # 存曲線圖（投影片要求：matplotlib.pyplot.plot + savefig）
    plot_and_save_curves(history, fig_path)

    print("\nTraining finished.")
    print(f"Best Val Acc = {best_val_acc:.4f}")
    print(f"Saved best weight to: {weight_path}")
    print(f"Saved curves figure to: {fig_path}")


if __name__ == "__main__":
    main()
