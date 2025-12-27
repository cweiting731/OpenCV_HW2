import sys
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from pathlib import Path

from torchvision.models import resnet18
from PyQt5.QtWidgets import QMainWindow, QApplication, QFileDialog
from PyQt5.QtGui import QPixmap, QImage
from UI import Ui_MainWindow


# ======================================================
# CIFAR-10 classes
# ======================================================
CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


# ======================================================
# Main Window
# ======================================================
class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        self.cv_img = None
        self.base_path = Path(__file__).parent
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # -------------------------------
        # Button bindings
        # -------------------------------
        self.ui.btn_load_image.clicked.connect(self.load_image_func)
        self.ui.btn_show_architecture.clicked.connect(self.showArchitecture)
        self.ui.btn_show_acc_loss.clicked.connect(self.showAccLossCurve)
        self.ui.btn_predict.clicked.connect(self.predictImage)

        # -------------------------------
        # Load trained model
        # -------------------------------
        self.model = self.load_model()

        # Transform for inference
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.4914, 0.4822, 0.4465),
                std=(0.2470, 0.2435, 0.2616)
            )
        ])

    # ==================================================
    # Load trained model
    # ==================================================
    def load_model(self):
        model = resnet18(pretrained=False)

        model.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        model.maxpool = nn.Identity()
        model.fc = nn.Linear(512, 10)

        weight_path = self.base_path / ".." / "Hw2_2" / "model" / "weight.pth"
        model.load_state_dict(torch.load(weight_path, map_location=self.device))

        model.to(self.device)
        model.eval()

        return model

    # ==================================================
    # Load Image
    # ==================================================
    def load_image_func(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open File", "", "Image Files (*.png *.jpg *.bmp)"
        )

        if file_path:
            self.cv_img = cv2.imread(file_path)
            self.display_img_on_label(self.cv_img)

    def display_img_on_label(self, img):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        bytes_per_line = ch * w

        q_img = QImage(
            img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888
        )
        pixmap = QPixmap.fromImage(q_img)

        scaled = pixmap.scaled(
            self.ui.label_display.size(), 1
        )
        self.ui.label_display.setPixmap(scaled)

    # ==================================================
    # 1.1 Show Architecture
    # ==================================================
    def showArchitecture(self):
        print("Show Architecture button clicked.")
        print(self.model)

    # ==================================================
    # 1.2 Show Acc / Loss Curve
    # ==================================================
    def showAccLossCurve(self):
        img_path = self.base_path / ".." / "Hw2_2" / "model" / "Loss&Acc.jpg"
        img = cv2.imread(str(img_path))
        cv2.imshow("Accuracy / Loss Curve", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # ==================================================
    # 1.3 Predict Image
    # ==================================================
    def predictImage(self):
        if self.cv_img is None:
            print("No image loaded")
            return

        THRESHOLD = 0.6  # 你可以改成 0.5~0.7

        # --------------------------------------------------
        # 1) 前處理：保持你原本的輸入圖片流程（RGB / 32x32）
        #    不改你 label 上顯示的原圖，只把一份 copy 拿去推論
        # --------------------------------------------------
        img_bgr = self.cv_img.copy()
        img_bgr = cv2.resize(img_bgr, (32, 32))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # transforms.ToTensor() 期望輸入是 HWC 的 numpy (RGB)
        x = self.transform(img_rgb).unsqueeze(0).to(self.device)  # (1,3,32,32)

        # --------------------------------------------------
        # 2) Inference
        # --------------------------------------------------
        with torch.no_grad():
            logits = self.model(x)
            prob = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()  # (10,)

        pred_idx = int(np.argmax(prob))
        pred_prob = float(prob[pred_idx])

        # --------------------------------------------------
        # 3) Label：顯示預測物品 + (百分比)，含 threshold -> Others
        # --------------------------------------------------
        if pred_prob < THRESHOLD:
            self.ui.label_predict.setText(f"Predict: Others ({pred_prob*100:.1f}%)")
        else:
            pred_name = CLASSES[pred_idx]
            self.ui.label_predict.setText(f"Predict: {pred_name} ({pred_prob*100:.1f}%)")

        # --------------------------------------------------
        # 4) Probability histogram（非阻塞，避免卡住 PyQt）
        # --------------------------------------------------
        plt.figure(figsize=(8, 4))
        bars = plt.bar(range(10), prob)

        # (可選) 把 top-1 bar 標出來
        # bars[pred_idx].set_color("red")

        for i, (bar, p) in enumerate(zip(bars, prob)):
            h = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2.0, h, f"{p:.2f}",
                    ha="center", va="bottom", fontsize=9)

        plt.xticks(range(10), CLASSES, rotation=30, ha="right")
        plt.xlabel("Class")
        plt.ylabel("Probability")
        plt.title("CIFAR-10 Probability Distribution")
        plt.ylim(0, 1.1)
        plt.tight_layout()
        plt.show(block=False)


# ======================================================
# App entry
# ======================================================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
