import torch
import torch.nn as nn
import torch.nn.functional as F


class LeNet5(nn.Module):
    """
    LeNet-5 (MNIST version)
    Input: (N, 1, 32, 32)
    """

    def __init__(self, activation="relu"):
        super().__init__()

        self.activation = activation
        if activation not in ["relu", "sigmoid"]:
            raise ValueError("activation must be 'relu' or 'sigmoid'")

        # C1 + S2
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        self.pool1 = nn.AvgPool2d(2)

        # C3 + S4
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool2 = nn.AvgPool2d(2)

        # C5 (Conv, not FC)
        self.conv3 = nn.Conv2d(16, 120, kernel_size=5)

        # F6 + Output
        self.fc1 = nn.Linear(120, 84)
        self.fc2 = nn.Linear(84, 10)

    def _apply_activation(self, x):
        """使用函數應用激活函數，不會在 summary 中顯示"""
        if self.activation == "relu":
            return F.relu(x)
        elif self.activation == "sigmoid":
            return torch.sigmoid(x)

    def forward(self, x):
        x = self.pool1(self._apply_activation(self.conv1(x)))
        x = self.pool2(self._apply_activation(self.conv2(x)))
        x = self._apply_activation(self.conv3(x))   # (N,120,1,1)
        x = x.view(x.size(0), -1)     # (N,120)
        x = self._apply_activation(self.fc1(x))
        x = self.fc2(x)               # logits
        return x
