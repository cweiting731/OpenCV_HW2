import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
from torchsummary import summary

# =========================
# Hyperparameters
# =========================
BATCH_SIZE = 128
EPOCHS = 20
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SAVE_DIR = "model"
os.makedirs(SAVE_DIR, exist_ok=True)

# =========================
# CIFAR-10 Dataset
# =========================
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15), # 增加旋轉
    transforms.RandomAffine(0, shear=10, scale=(0.8, 1.2)), # 增加仿射變換
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2), # 亮度顏色變化
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)) # CIFAR-10 標準差精確值
])


transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    )
])

dataset = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=True, transform=transform_train
)

# Train / Validation split (80% / 20%)
# 讀取兩次 dataset
full_train_dataset = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
full_val_dataset = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_test)

# 取得隨機索引
indices = list(range(len(full_train_dataset)))
train_size = int(0.8 * len(full_train_dataset))
train_indices = indices[:train_size]
val_indices = indices[train_size:]

# 使用 Subset 分開包裝
train_set = torch.utils.data.Subset(full_train_dataset, train_indices)
val_set = torch.utils.data.Subset(full_val_dataset, val_indices)

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

# =========================
# ResNet18 (Modified)
# =========================
model = resnet18(pretrained=False)

# 改第一層：3x3 conv, stride=1
model.conv1 = nn.Conv2d(
    3, 64, kernel_size=3, stride=1, padding=1, bias=False
)

# 移除 maxpool
model.maxpool = nn.Identity()

# 改最後 FC
model.fc = nn.Linear(512, 10)

model = model.to(DEVICE)

# =========================
# Loss & Optimizer
# =========================
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.SGD(
    model.parameters(),
    lr=0.1,
    momentum=0.9,
    weight_decay=5e-4
)

scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS
)


# 展示架構
# print("device:", DEVICE)
# print("Model Architecture:")
# print("-------------------")
# print(model)

# =========================
# Training Loop
# =========================
train_losses, val_losses = [], []
train_accs, val_accs = [], []

best_val_acc = 0.0

for epoch in range(EPOCHS):
    # ---- Train ----
    model.train()
    correct, total, running_loss = 0, 0, 0.0

    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)

        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        _, pred = out.max(1)
        correct += pred.eq(y).sum().item()
        total += y.size(0)

    train_loss = running_loss / total
    train_acc = correct / total
    train_losses.append(train_loss)
    train_accs.append(train_acc)

    # ---- Validation ----
    model.eval()
    correct, total, running_loss = 0, 0, 0.0

    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            loss = criterion(out, y)

            running_loss += loss.item() * x.size(0)
            _, pred = out.max(1)
            correct += pred.eq(y).sum().item()
            total += y.size(0)

    val_loss = running_loss / total
    val_acc = correct / total
    val_losses.append(val_loss)
    val_accs.append(val_acc)

    print(f"[{epoch+1:02d}/{EPOCHS}] "
          f"Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, "weight.pth"))
    
    scheduler.step()

# =========================
# Plot Loss & Accuracy
# =========================
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(train_losses, label="Train")
plt.plot(val_losses, label="Val")
plt.title("Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_accs, label="Train")
plt.plot(val_accs, label="Val")
plt.title("Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "Loss&Acc.jpg"))
plt.close()

print("Training finished.")
print(f"Best validation accuracy: {best_val_acc:.4f}")
