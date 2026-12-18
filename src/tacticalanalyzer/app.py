import os
import json
import time
from collections import OrderedDict
import cv2
import numpy as np
import psutil
import toga
from toga.style import Pack
from toga.style.pack import COLUMN, ROW, CENTER

class SmartRAMFrameBuffer:
    def __init__(self, max_ram_mb=512):
        self.max_bytes = max_ram_mb * 1024 * 1024
        self.current_bytes = 0
        self.cache = OrderedDict()

    def get(self, video_path, frame_idx):
        key = (video_path, frame_idx)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        return None

    def put(self, video_path, frame_idx, frame_array):
        if frame_array is None:
            return
        frame_size = frame_array.nbytes
        if frame_size > self.max_bytes:
            return
        key = (video_path, frame_idx)
        if key in self.cache:
            self.current_bytes -= self.cache[key].nbytes
            del self.cache[key]
        self.cache[key] = frame_array
        self.current_bytes += frame_size
        while self.cache and self.current_bytes > self.max_bytes:
            _, evicted = self.cache.popitem(last=False)
            self.current_bytes -= evicted.nbytes

    def get_usage_mb(self):
        return self.current_bytes / (1024 * 1024)

def compute_homography(calibration_pts):
    src_pts = np.array(calibration_pts, dtype=np.float32)
    dst_pts = np.array([[0, 0], [403.2, 0], [403.2, 165], [0, 165]], dtype=np.float32)
    H, _ = cv2.findHomography(src_pts, dst_pts)
    return H if (H is not None and np.linalg.det(H) != 0) else None

def apply_sharpen(cv_img):
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(cv_img, -1, kernel)

class AnylitekoApp(toga.App):
    def startup(self):
        self.ram_buffer = SmartRAMFrameBuffer()
        main_box = toga.Box(style=Pack(direction=COLUMN, padding=20, alignment=CENTER))

        title = toga.Label(
            "Anyliteko v3.2",
            style=Pack(padding=(0, 0, 10, 0), font_size=22, font_weight="bold")
        )
        avail_mb = int(psutil.virtual_memory().available / (1024 * 1024))
        self.status_label = toga.Label(
            f"الحالة: جاهز | الرام المتاحة: {avail_mb} MB",
            style=Pack(padding=(0, 0, 20, 0), font_size=14)
        )
        btn_test = toga.Button(
            "فحص محرك التحليل (OpenCV + NumPy)",
            on_press=self.test_engine,
            style=Pack(padding=10, width=280)
        )

        main_box.add(title)
        main_box.add(self.status_label)
        main_box.add(btn_test)

        self.main_window = toga.MainWindow(title=self.formal_name)
        self.main_window.content = main_box
        self.main_window.show()

    def test_engine(self, widget):
        self.status_label.text = f"OpenCV {cv2.__version__} | NumPy {np.__version__} يعمل بنجاح!"

def main():
    return AnylitekoApp()