import sys
import cv2
from PyQt5.QtWidgets import QMainWindow, QApplication, QFileDialog
from PyQt5.QtGui import QPixmap, QImage
from UI import Ui_MainWindow  # 這裡確保 UI.py 是你轉出來的檔名

class MainWindow(QMainWindow):
    def __init__(self):
        super(MainWindow, self).__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        
        # 定義一個變數來存目前讀取的圖片資料 (numpy array)
        self.cv_img = None

        # --- 綁定按鈕動作 ---
        # 1. 載入圖片按鈕
        self.ui.btn_load_image.clicked.connect(self.load_image_func)
        
        # 2. 範例：1.1 Color Conversion 按鈕
        self.ui.btn_show_architecture.clicked.connect(self.showArchitecture)
        # 3. 範例：1.2 Show Accuracy and Loss Curve 按鈕
        self.ui.btn_show_acc_loss.clicked.connect(self.showAccLossCurve)
        # 4. 範例：1.3 Predict Image 按鈕
        self.ui.btn_predict.clicked.connect(self.predictImage)

    def load_image_func(self):
        # 彈出視窗選檔案
        file_path, _ = QFileDialog.getOpenFileName(self, "Open File", "", "Image Files (*.png *.jpg *.bmp)")
        
        if file_path:
            # 使用 OpenCV 讀取圖片
            self.cv_img = cv2.imread(file_path)
            # 呼叫下方的顯示函式
            self.display_img_on_label(self.cv_img)

    def display_img_on_label(self, img):
        """將 OpenCV (BGR) 圖片轉為 QPixmap 並顯示在 Label 上"""
        if img is None:
            return
        
        # 1. 轉換顏色從 BGR (OpenCV) 到 RGB (Qt)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 2. 取得圖片尺寸
        height, width, channel = img_rgb.shape
        bytes_per_line = 3 * width
        
        # 3. 建立 QImage
        q_img = QImage(img_rgb.data, width, height, bytes_per_line, QImage.Format_RGB888)
        
        # 4. 轉成 QPixmap 並放到 Label 上
        pixmap = QPixmap.fromImage(q_img)
        
        # 如果你想讓圖片根據 Label 大小自動縮放且保持比例：
        scaled_pixmap = pixmap.scaled(self.ui.label_display.size(), 1) # 1 代表 KeepAspectRatio
        self.ui.label_display.setPixmap(scaled_pixmap)

    def showArchitecture(self):
        print("Show Architecture button clicked!")
    
    def showAccLossCurve(self):
        print("Show Accuracy and Loss Curve button clicked!")
    
    def predictImage(self):
        print("Predict Image button clicked!")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())