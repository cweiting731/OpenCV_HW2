import sys
import cv2
import subprocess
import numpy as np
import torch
import torch.nn as nn
from torchsummary import summary
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from pathlib import Path

from PyQt5.QtWidgets import QMainWindow, QApplication, QFileDialog
from PyQt5.QtGui import QPixmap, QImage
from UI import Ui_MainWindow
from models import LeNet5

# ======================================================
# Main Window
# ======================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        # 存目前載入的圖片
        self.cv_img = None

        # 取得當前執行檔所在目錄
        self.base_path = Path(__file__).parent

        # -------------------------------
        # Button bindings
        # -------------------------------
        self.ui.btn_load_image.clicked.connect(self.load_image_func)
        self.ui.btn_show_architecture.clicked.connect(self.showArchitecture)
        self.ui.btn_show_acc_loss.clicked.connect(self.showAccLossCurve)
        self.ui.btn_predict.clicked.connect(self.predictImage)

        # -------------------------------
        # Load trained model (ReLU best)
        # -------------------------------
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        self.model = LeNet5(activation="relu").to(self.device)
        print("Loading trained model weights...")
        model_path = self.base_path / "model" / "Weight_Relu.pth"
        self.model.load_state_dict(
            torch.load(str(model_path), map_location=self.device)
        )
        print("Model weights loaded.")
        self.model.eval()
        print("Model set to eval mode.")

        # Inference transform (與訓練一致)
        self.infer_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        print("Inference transform set.")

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
        if img is None:
            return

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        bytes_per_line = ch * w

        q_img = QImage(
            img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888
        )
        pixmap = QPixmap.fromImage(q_img)

        scaled = pixmap.scaled(
            self.ui.label_display.size(),
            1  # Qt.KeepAspectRatio
        )
        self.ui.label_display.setPixmap(scaled)

    # ==================================================
    # 1.1 Show Architecture
    # ==================================================
    def showArchitecture(self):
        # 依投影片：直接在 terminal 顯示 torchsummary
        summary(self.model, input_size=(1, 32, 32))

    # ==================================================
    # 1.2 Show Acc / Loss Curve
    # ==================================================
    def showAccLossCurve(self):
        relu_path = self.base_path / "model" / "Loss&Acc_Relu.jpg"
        relu = cv2.imread(str(relu_path))
        if relu is None:
            print("ReLU Loss&Acc image not found!")
            return

        sigmoid_path = self.base_path / "model" / "Loss&Acc_Sigmoid.jpg"
        sigmoid = cv2.imread(str(sigmoid_path))
        if sigmoid is None:
            print("Sigmoid Loss&Acc image not found!")
            return
        
        # 調整兩張圖片為相同寬度
        h1, w1 = relu.shape[:2]
        h2, w2 = sigmoid.shape[:2]
        target_width = min(w1, w2)
        
        # 按比例縮放
        relu_resized = cv2.resize(relu, (target_width, int(h1 * target_width / w1)))
        sigmoid_resized = cv2.resize(sigmoid, (target_width, int(h2 * target_width / w2)))
        
        # 在每張圖片上方添加標題
        title_height = 60
        title_bg_relu = np.ones((title_height, target_width, 3), dtype=np.uint8) * 255
        title_bg_sigmoid = np.ones((title_height, target_width, 3), dtype=np.uint8) * 255
        
        # 添加標題文字
        cv2.putText(title_bg_relu, "ReLU Activation", 
                    (target_width//2 - 150, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
        cv2.putText(title_bg_sigmoid, "Sigmoid Activation", 
                    (target_width//2 - 180, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
        
        # 將標題和圖片拼接
        relu_with_title = np.vstack([title_bg_relu, relu_resized])
        sigmoid_with_title = np.vstack([title_bg_sigmoid, sigmoid_resized])
        
        # 垂直拼接兩張圖片
        combined = np.vstack([relu_with_title, sigmoid_with_title])
        
        # 等比例縮小 0.5 倍
        combined = cv2.resize(combined, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        
        # 創建可調整大小的視窗並顯示
        # cv2.namedWindow("Training / Validation Loss & Accuracy", cv2.WINDOW_NORMAL)
        # cv2.resizeWindow("Training / Validation Loss & Accuracy", 800, 1200)
        cv2.imshow("Training / Validation Loss & Accuracy", combined)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # ==================================================
    # 1.3 Predict
    # ==================================================
    def predictImage(self):
        if self.cv_img is None:
            print("No image loaded")
            return

        # 1. BGR → Gray
        gray = cv2.cvtColor(self.cv_img, cv2.COLOR_BGR2GRAY)

        # 2. 白底黑字 → 黑底白字（對齊 MNIST）
        gray = cv2.bitwise_not(gray)

        # 3. Resize to 32x32
        gray = cv2.resize(gray, (32, 32))

        # 4. To tensor
        img_tensor = self.infer_transform(gray)
        img_tensor = img_tensor.unsqueeze(0).to(self.device)  # (1,1,32,32)

        # 5. Inference
        with torch.no_grad():
            output = self.model(img_tensor)
            prob = torch.softmax(output, dim=1).cpu().numpy()[0]
            pred = np.argmax(prob)

        # 6. 顯示預測數字
        self.ui.label_predict.setText(f"Predict: {pred}")

        # 7. Probability histogram
        plt.figure()
        bars = plt.bar(range(10), prob)
        
        # 在每個 bar 上方顯示 probability 數值
        for i, (bar, p) in enumerate(zip(bars, prob)):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{p:.2f}',
                    ha='center', va='bottom', fontsize=9)
        
        plt.xlabel("Class")
        plt.ylabel("Probability")
        plt.title("Probability of each class")
        plt.xticks(range(10))  # 確保顯示所有 x 軸刻度 0-9
        plt.ylim(0, 1.1)  # 稍微加高以容納數值標籤
        plt.show(block=False)  # 非阻塞模式，避免與 PyQt 事件循環衝突


# ======================================================
# App entry
# ======================================================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
