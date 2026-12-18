import sys
import os
import json
import time
import traceback
from collections import OrderedDict
import cv2
import numpy as np
import psutil
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QSlider, QButtonGroup, QMessageBox,
    QSpinBox, QComboBox, QListWidget, QListWidgetItem, QSplitter,
    QInputDialog, QCheckBox, QGroupBox, QProgressDialog
)
from PyQt6.QtCore import Qt, QTimer, QPointF
from PyQt6.QtGui import (
    QImage, QPixmap, QPainter, QPen, QColor, QPolygonF,
    QShortcut, QKeySequence, QFont
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SNAPSHOTS_DIR = os.path.join(BASE_DIR, "Saved_Snapshots")
PROJECTS_DIR = os.path.join(BASE_DIR, "Projects_Data")
RECORDINGS_DIR = os.path.join(BASE_DIR, "Recorded_Analyses")
for d in (SNAPSHOTS_DIR, PROJECTS_DIR, RECORDINGS_DIR):
    os.makedirs(d, exist_ok=True)


def global_exception_hook(exctype, value, tb):
    err_msg = "".join(traceback.format_exception(exctype, value, tb))
    print(err_msg, file=sys.stderr)
    msg_box = QMessageBox()
    msg_box.setIcon(QMessageBox.Icon.Critical)
    msg_box.setWindowTitle("تنبيه خطأ برمجي")
    msg_box.setText("حدث خطأ غير متوقع:" + chr(10) + str(value))
    msg_box.setDetailedText(err_msg)
    msg_box.exec()


class SmartRAMFrameBuffer:
    """ذاكرة مؤقتة مرنة للرام تدعم عدة مقاطع مع حماية من امتلاء الذاكرة"""
    def __init__(self, max_ram_mb=2048):
        self.max_bytes = max_ram_mb * 1024 * 1024
        self.current_bytes = 0
        self.cache = OrderedDict()

    def set_limit_mb(self, mb):
        self.max_bytes = max(256, mb) * 1024 * 1024
        self._evict_if_needed()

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
        self._evict_if_needed()

    def _evict_if_needed(self):
        while self.cache and (
            self.current_bytes > self.max_bytes
            or psutil.virtual_memory().available < 1200 * 1024 * 1024
        ):
            _, evicted = self.cache.popitem(last=False)
            self.current_bytes -= evicted.nbytes

    def clear(self):
        self.cache.clear()
        self.current_bytes = 0

    def get_usage_mb(self):
        return self.current_bytes / (1024 * 1024)


class VideoCanvas(QLabel):
    def __init__(self, on_zoom_changed=None, parent=None):
        super().__init__(parent)
        self.on_zoom_changed = on_zoom_changed
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background-color: #0d0d12; border: 2px solid #2a2a3a; border-radius: 6px;")
        self.setMinimumSize(820, 480)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.current_tool = "NONE"
        self.drawings = []
        self.temp_points = []
        self.poly_points = []
        self.calibration_pts = []
        self.offside_players = []
        self.homography_matrix = None
        self.raw_pixmap = None
        self.sharpen_enabled = False

        self.zoom_factor = 1.0
        self.pan_offset = QPointF(0.0, 0.0)
        self.is_panning = False
        self.last_pan_pos = QPointF(0.0, 0.0)

    def apply_sharpen(self, cv_img):
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        return cv2.filter2D(cv_img, -1, kernel)

    def set_frame(self, cv_img):
        if cv_img is None or cv_img.size == 0:
            return
        img_to_show = self.apply_sharpen(cv_img) if self.sharpen_enabled else cv_img
        rgb_image = np.ascontiguousarray(cv2.cvtColor(img_to_show, cv2.COLOR_BGR2RGB))
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
        self.raw_pixmap = QPixmap.fromImage(qt_image)
        self.update()

    def get_base_transform(self):
        if not self.raw_pixmap:
            return 1.0, 0.0, 0.0
        pw, ph = self.raw_pixmap.width(), self.raw_pixmap.height()
        ww, wh = self.width(), self.height()
        if pw == 0 or ph == 0:
            return 1.0, 0.0, 0.0
        base_scale = min(ww / pw, wh / ph)
        total_scale = max(0.01, base_scale * self.zoom_factor)
        x_offset = (ww - pw * total_scale) / 2.0 + self.pan_offset.x()
        y_offset = (wh - ph * total_scale) / 2.0 + self.pan_offset.y()
        return total_scale, x_offset, y_offset

    def screen_to_image(self, screen_pos):
        scale, x_off, y_off = self.get_base_transform()
        return QPointF((screen_pos.x() - x_off) / scale, (screen_pos.y() - y_off) / scale)

    def set_zoom_level(self, new_zoom, anchor_screen_pos=None):
        if not self.raw_pixmap:
            return
        if anchor_screen_pos is None:
            anchor_screen_pos = QPointF(self.width() / 2.0, self.height() / 2.0)
        img_pt_before = self.screen_to_image(anchor_screen_pos)
        new_zoom = max(0.25, min(15.0, new_zoom))
        if abs(new_zoom - self.zoom_factor) < 0.001:
            return
        self.zoom_factor = new_zoom
        pw, ph = self.raw_pixmap.width(), self.raw_pixmap.height()
        ww, wh = self.width(), self.height()
        total_scale = min(ww / pw, wh / ph) * self.zoom_factor
        self.pan_offset = QPointF(
            anchor_screen_pos.x() - img_pt_before.x() * total_scale - (ww - pw * total_scale) / 2.0,
            anchor_screen_pos.y() - img_pt_before.y() * total_scale - (wh - ph * total_scale) / 2.0
        )
        if self.on_zoom_changed:
            self.on_zoom_changed(self.zoom_factor)
        self.update()

    def zoom_at_point(self, factor, anchor_screen_pos=None):
        self.set_zoom_level(self.zoom_factor * factor, anchor_screen_pos)

    def zoom_in(self):
        self.zoom_at_point(1.25)

    def zoom_out(self):
        self.zoom_at_point(0.8)

    def reset_zoom(self):
        self.zoom_factor = 1.0
        self.pan_offset = QPointF(0.0, 0.0)
        if self.on_zoom_changed:
            self.on_zoom_changed(self.zoom_factor)
        self.update()

    def pan_by(self, dx, dy):
        self.pan_offset += QPointF(dx, dy)
        self.update()

    def wheelEvent(self, event):
        if not self.raw_pixmap:
            return
        factor = 1.18 if event.angleDelta().y() > 0 else 0.85
        self.zoom_at_point(factor, event.position())

    def mousePressEvent(self, event):
        if not self.raw_pixmap:
            return
        self.setFocus()

        if event.button() == Qt.MouseButton.RightButton and self.current_tool == "POLYGON" and len(self.poly_points) >= 3:
            self.drawings.append({"type": "POLYGON", "points": [(p.x(), p.y()) for p in self.poly_points]})
            self.poly_points.clear()
            self.update()
            return

        if (event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton) or
            (event.button() == Qt.MouseButton.LeftButton and self.current_tool in ("PAN", "NONE"))):
            self.is_panning = True
            self.last_pan_pos = QPointF(event.pos())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        img_pos = self.screen_to_image(event.pos())

        if self.current_tool == "TEXT":
            text, ok = QInputDialog.getText(self, "إضافة ملاحظة", "اكتب النص أو اسم اللاعب:")
            if ok and text.strip():
                self.drawings.append({
                    "type": "TEXT",
                    "p1": (img_pos.x(), img_pos.y()),
                    "text": text.strip()
                })
                self.update()
            return

        if self.current_tool == "OFFSIDE_CAL":
            self.calibration_pts.append((img_pos.x(), img_pos.y()))
            if len(self.calibration_pts) == 4:
                if self.compute_homography():
                    self.current_tool = "OFFSIDE_PLAYERS"
                    QMessageBox.information(self, "تمت المعايرة", "الآن انقر على آخر مدافع، ثم على المهاجم.")
                else:
                    self.calibration_pts.clear()
                    QMessageBox.warning(self, "خطأ معايرة", "النقاط المحددة غير صالحة، يرجى تحديد زوايا منطقة الجزاء بوضوح.")
            self.update()

        elif self.current_tool == "OFFSIDE_PLAYERS":
            self.offside_players.append((img_pos.x(), img_pos.y()))
            if len(self.offside_players) == 2:
                self.calculate_offside_lines()
                self.current_tool = "NONE"
            self.update()

        elif self.current_tool == "POLYGON":
            self.poly_points.append(img_pos)
            self.update()

        elif self.current_tool in ("ARROW", "LINE", "SPOTLIGHT", "DISTANCE"):
            self.temp_points = [img_pos, img_pos]

    def mouseMoveEvent(self, event):
        if self.is_panning:
            delta = QPointF(event.pos()) - self.last_pan_pos
            self.pan_offset += delta
            self.last_pan_pos = QPointF(event.pos())
            self.update()
            return

        if self.temp_points and self.current_tool in ("ARROW", "LINE", "SPOTLIGHT", "DISTANCE"):
            self.temp_points[1] = self.screen_to_image(event.pos())
            self.update()

    def mouseReleaseEvent(self, event):
        if self.is_panning:
            self.is_panning = False
            self.setCursor(Qt.CursorShape.OpenHandCursor if self.current_tool == "PAN" else Qt.CursorShape.ArrowCursor)
            return

        if self.temp_points and self.current_tool in ("ARROW", "LINE", "SPOTLIGHT", "DISTANCE"):
            end_pos = self.screen_to_image(event.pos())
            item = {
                "type": self.current_tool,
                "p1": (self.temp_points[0].x(), self.temp_points[0].y()),
                "p2": (end_pos.x(), end_pos.y())
            }
            if self.current_tool == "DISTANCE":
                item["label"] = self.compute_distance_label(item["p1"], item["p2"])
            self.drawings.append(item)
            self.temp_points = []
            self.update()

    def compute_homography(self):
        try:
            src_pts = np.array(self.calibration_pts, dtype=np.float32)
            dst_pts = np.array([[0, 0], [403.2, 0], [403.2, 165], [0, 165]], dtype=np.float32)
            H, _ = cv2.findHomography(src_pts, dst_pts)
            if H is None or np.linalg.det(H) == 0:
                return False
            self.homography_matrix = H
            return True
        except Exception:
            return False

    def compute_distance_label(self, p1, p2):
        if self.homography_matrix is not None:
            try:
                pts = np.array([[p1, p2]], dtype=np.float32)
                pts_2d = cv2.perspectiveTransform(pts, self.homography_matrix)[0]
                dist_m = np.hypot(pts_2d[1][0] - pts_2d[0][0], pts_2d[1][1] - pts_2d[0][1]) / 10.0
                return f"{dist_m:.2f} m"
            except Exception:
                pass
        dist_px = np.hypot(p2[0] - p1[0], p2[1] - p1[1])
        return f"{dist_px:.0f} px (عاير الملعب للمتر)"

    def calculate_offside_lines(self):
        if self.homography_matrix is None:
            return
        try:
            H_inv = np.linalg.inv(self.homography_matrix)
            pts_video = np.array([self.offside_players], dtype=np.float32)
            pts_2d = cv2.perspectiveTransform(pts_video, self.homography_matrix)[0]

            colors = [(0, 170, 255), (255, 60, 60)]
            for i, pt in enumerate(pts_2d):
                y_coord = pt[1]
                line_2d = np.array([[[-400, y_coord], [800, y_coord]]], dtype=np.float32)
                line_video = cv2.perspectiveTransform(line_2d, H_inv)[0]
                p1 = (float(line_video[0][0]), float(line_video[0][1]))
                p2 = (float(line_video[1][0]), float(line_video[1][1]))
                self.drawings.append({"type": "OFFSIDE_LINE", "p1": p1, "p2": p2, "color": colors[i]})

            diff_cm = ((pts_2d[0][1] - pts_2d[1][1]) / 10.0) * 100
            if pts_2d[1][1] < pts_2d[0][1]:
                status = f"حالة تسلل (Offside) بفارق {abs(diff_cm):.1f} سم"
            else:
                status = f"وضع سليم (Onside) بفارق {abs(diff_cm):.1f} سم"
            QMessageBox.information(self, "قرار تقنية التسلل", status)
        except Exception as e:
            QMessageBox.warning(self, "خطأ حسابي", f"تعذر رسم خط التسلل: {e}")

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.raw_pixmap:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        scale, x_off, y_off = self.get_base_transform()
        painter.translate(x_off, y_off)
        painter.scale(scale, scale)

        painter.drawPixmap(0, 0, self.raw_pixmap)
        pen_scale = 1.0 / scale

        painter.setPen(QPen(QColor(255, 255, 0), 8 * pen_scale))
        for pt in self.calibration_pts:
            painter.drawPoint(QPointF(pt[0], pt[1]))

        if self.poly_points:
            painter.setPen(QPen(QColor(255, 100, 255), 3 * pen_scale))
            for i in range(len(self.poly_points) - 1):
                painter.drawLine(self.poly_points[i], self.poly_points[i + 1])

        all_items = self.drawings.copy()
        if self.temp_points:
            tmp = {
                "type": self.current_tool,
                "p1": (self.temp_points[0].x(), self.temp_points[0].y()),
                "p2": (self.temp_points[1].x(), self.temp_points[1].y())
            }
            if self.current_tool == "DISTANCE":
                tmp["label"] = self.compute_distance_label(tmp["p1"], tmp["p2"])
            all_items.append(tmp)

        font = QFont("Segoe UI", max(8, int(14 * pen_scale)), QFont.Weight.Bold)
        painter.setFont(font)

        for item in all_items:
            t = item["type"]
            if t == "POLYGON":
                painter.setPen(QPen(QColor(255, 80, 200), 2.5 * pen_scale))
                painter.setBrush(QColor(255, 80, 200, 55))
                painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in item["points"]]))
                continue
            elif t == "TEXT":
                pos = QPointF(item["p1"][0], item["p1"][1])
                painter.setPen(QPen(QColor(0, 0, 0), 3 * pen_scale))
                painter.drawText(pos + QPointF(2 * pen_scale, 2 * pen_scale), item["text"])
                painter.setPen(QPen(QColor(255, 235, 59), 2 * pen_scale))
                painter.drawText(pos, item["text"])
                continue

            p1 = QPointF(item["p1"][0], item["p1"][1])
            p2 = QPointF(item["p2"][0], item["p2"][1])
            if t == "LINE":
                painter.setPen(QPen(QColor(255, 255, 255), 3 * pen_scale, Qt.PenStyle.DashLine))
                painter.drawLine(p1, p2)
            elif t == "DISTANCE":
                painter.setPen(QPen(QColor(0, 229, 255), 3 * pen_scale))
                painter.drawLine(p1, p2)
                mid = (p1 + p2) / 2.0
                label = item.get("label", "")
                painter.setPen(QPen(QColor(0, 0, 0), 3 * pen_scale))
                painter.drawText(mid + QPointF(2 * pen_scale, -6 * pen_scale), label)
                painter.setPen(QPen(QColor(0, 229, 255), 2 * pen_scale))
                painter.drawText(mid + QPointF(0, -8 * pen_scale), label)
            elif t == "OFFSIDE_LINE":
                c = item["color"]
                painter.setPen(QPen(QColor(c[0], c[1], c[2]), 3 * pen_scale))
                painter.drawLine(p1, p2)
            elif t == "ARROW":
                self.draw_arrow(painter, p1, p2, QColor(255, 215, 0), pen_scale)
            elif t == "SPOTLIGHT":
                radius = np.hypot(p2.x() - p1.x(), p2.y() - p1.y())
                painter.setPen(QPen(QColor(0, 255, 150), 3 * pen_scale))
                painter.setBrush(QColor(0, 255, 150, 50))
                painter.drawEllipse(p1, radius, radius * 0.45)

    def draw_arrow(self, painter, p1, p2, color, pen_scale):
        painter.setPen(QPen(color, 4 * pen_scale))
        painter.setBrush(color)
        painter.drawLine(p1, p2)
        angle = np.arctan2(p2.y() - p1.y(), p2.x() - p1.x())
        arrow_size = 18 * pen_scale
        p_arrow1 = QPointF(p2.x() - arrow_size * np.cos(angle - np.pi / 6),
                           p2.y() - arrow_size * np.sin(angle - np.pi / 6))
        p_arrow2 = QPointF(p2.x() - arrow_size * np.cos(angle + np.pi / 6),
                           p2.y() - arrow_size * np.sin(angle + np.pi / 6))
        painter.drawPolygon(QPolygonF([p2, p_arrow1, p_arrow2]))

    def clear_all(self):
        self.drawings.clear()
        self.calibration_pts.clear()
        self.offside_players.clear()
        self.poly_points.clear()
        self.homography_matrix = None
        self.update()


class TacticalStudioApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pro Tactical Analyzer v3.0 - Updated (In/Out & Keyboard Seek)")
        self.setGeometry(40, 30, 1460, 880)
        self.setStyleSheet("""
            QMainWindow { background-color: #14141f; color: white; }
            QPushButton {
                background-color: #252538; color: #f0f0f5; border: 1px solid #3c3c54;
                padding: 6px 9px; border-radius: 5px; font-weight: bold; font-size: 11px;
            }
            QPushButton:hover { background-color: #34344e; }
            QPushButton:checked { background-color: #0078d7; border-color: #3399ff; }
            QLabel { color: #d0d0e0; font-size: 11px; }
            QSpinBox, QComboBox { background-color: #252538; color: white; border: 1px solid #3c3c54; padding: 3px 6px; border-radius: 4px; font-weight: bold; }
            QListWidget { background-color: #1b1b2b; color: #e0e0f0; border: 1px solid #33334d; border-radius: 5px; font-size: 12px; }
            QListWidget::item:selected { background-color: #0078d7; color: white; }
            QGroupBox { border: 1px solid #33334d; border-radius: 6px; margin-top: 8px; padding-top: 10px; font-weight: bold; color: #90caf9; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
            QCheckBox { color: #ffe082; font-weight: bold; font-size: 11px; }
        """)

        avail_mb = int(psutil.virtual_memory().available / (1024 * 1024))
        default_ram = max(1024, min(6144, int(avail_mb * 0.4)))
        self.ram_buffer = SmartRAMFrameBuffer(max_ram_mb=default_ram)

        self.clips = []
        self.active_clip_idx = -1

        self.cap = None
        self.video_path = ""
        self.current_frame_idx = 0
        self.total_frames = 0
        self.video_fps = 30.0
        self.playback_speed = 1.0
        self.is_playing = False

        # حلقة التكرار A-B والتوقف عند لمسة الكرة
        self.loop_a = None
        self.loop_b = None
        self.loop_enabled = False
        self.auto_pause_markers = True
        self.last_paused_marker_frame = -1

        # تحديد بداية ونهاية اللقطة للتسجيل والتصدير (In / Out)
        self.clip_in_frame = None
        self.clip_out_frame = None

        # مسجل الفيديو
        self.is_recording = False
        self.video_writer = None
        self.record_path = ""
        self.record_fps = 24
        self.record_size = (0, 0)
        self.record_start_time = 0.0

        self.timer = QTimer()
        self.timer.timeout.connect(self.next_frame)

        self.status_timer = QTimer()
        self.status_timer.timeout.connect(self.update_status)
        self.status_timer.start(300)

        self.record_timer = QTimer()
        self.record_timer.timeout.connect(self.capture_record_frame)

        self.init_ui(default_ram)
        self.setup_shortcuts()

    def setup_shortcuts(self):
        # تشغيل/إيقاف بـ Space
        sc_space = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        sc_space.setContext(Qt.ShortcutContext.ApplicationShortcut)
        sc_space.activated.connect(self.toggle_play)

        # التقديم والتأخير إطاراً بإطار بأسهم الكيبورد
        sc_right = QShortcut(QKeySequence(Qt.Key.Key_Right), self)
        sc_right.setContext(Qt.ShortcutContext.ApplicationShortcut)
        sc_right.activated.connect(lambda: self.step_frame(1))

        sc_left = QShortcut(QKeySequence(Qt.Key.Key_Left), self)
        sc_left.setContext(Qt.ShortcutContext.ApplicationShortcut)
        sc_left.activated.connect(lambda: self.step_frame(-1))

        # تقديم وتأخير سريع (10 إطارات) بـ Shift + الأسهم
        sc_shift_right = QShortcut(QKeySequence("Shift+Right"), self)
        sc_shift_right.setContext(Qt.ShortcutContext.ApplicationShortcut)
        sc_shift_right.activated.connect(lambda: self.step_frame(10))

        sc_shift_left = QShortcut(QKeySequence("Shift+Left"), self)
        sc_shift_left.setContext(Qt.ShortcutContext.ApplicationShortcut)
        sc_shift_left.activated.connect(lambda: self.step_frame(-10))

        # وضع علامة لمسة كرة سريعة بـ M
        sc_mark = QShortcut(QKeySequence("M"), self)
        sc_mark.setContext(Qt.ShortcutContext.ApplicationShortcut)
        sc_mark.activated.connect(lambda: self.add_marker("لمسة كرة"))

        # اختصارات تحديد بداية ونهاية اللقطة (I / O)
        sc_in = QShortcut(QKeySequence("I"), self)
        sc_in.setContext(Qt.ShortcutContext.ApplicationShortcut)
        sc_in.activated.connect(self.set_clip_in)

        sc_out = QShortcut(QKeySequence("O"), self)
        sc_out.setContext(Qt.ShortcutContext.ApplicationShortcut)
        sc_out.activated.connect(self.set_clip_out)

    def init_ui(self, default_ram):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        root_layout = QVBoxLayout(main_widget)

        # 1. شريط الأدوات الرئيسي
        toolbar = QHBoxLayout()
        btn_add_clips = QPushButton("📂 إضافة لقطة / لقطات")
        btn_add_clips.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_add_clips.clicked.connect(self.add_clips_dialog)
        toolbar.addWidget(btn_add_clips)

        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)

        tools = [
            ("✋ تحريك", "PAN"),
            ("📏 خط تسلل", "OFFSIDE_CAL"),
            ("📐 قياس مسافة", "DISTANCE"),
            ("➡️ سهم", "ARROW"),
            ("⭕ دائرة", "SPOTLIGHT"),
            ("➖ خط", "LINE"),
            ("⬟ ضغط", "POLYGON"),
            ("🔤 نص", "TEXT"),
        ]
        for label, mode in tools:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.clicked.connect(lambda checked, m=mode: self.select_tool(m))
            self.tool_group.addButton(btn)
            toolbar.addWidget(btn)

        btn_undo = QPushButton("↩️ تراجع")
        btn_undo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_undo.clicked.connect(self.undo_last)
        toolbar.addWidget(btn_undo)

        btn_clear = QPushButton("🗑️ مسح")
        btn_clear.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_clear.setStyleSheet("background-color: #8b1a1a;")
        btn_clear.clicked.connect(self.clear_canvas)
        toolbar.addWidget(btn_clear)

        btn_save_img = QPushButton("📸 لقطة")
        btn_save_img.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_save_img.setStyleSheet("background-color: #146c2e;")
        btn_save_img.clicked.connect(self.save_snapshot_auto)
        toolbar.addWidget(btn_save_img)

        self.btn_record = QPushButton("🔴 تسجيل فيديو")
        self.btn_record.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_record.setStyleSheet("background-color: #b71c1c; border-color: #ff5252;")
        self.btn_record.clicked.connect(self.toggle_recording)
        toolbar.addWidget(self.btn_record)

        root_layout.addLayout(toolbar)

        # 2. شريط التكبير، الوضوح، الرام، والتخزين
        nav_bar = QHBoxLayout()
        btn_zoom_out = QPushButton("🔍-")
        btn_zoom_out.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_zoom_out.clicked.connect(lambda: self.canvas.zoom_out())
        nav_bar.addWidget(btn_zoom_out)

        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.zoom_slider.setRange(25, 1000)
        self.zoom_slider.setValue(100)
        self.zoom_slider.setFixedWidth(120)
        self.zoom_slider.valueChanged.connect(lambda val: self.canvas.set_zoom_level(val / 100.0))
        nav_bar.addWidget(self.zoom_slider)

        btn_zoom_in = QPushButton("🔍+")
        btn_zoom_in.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_zoom_in.clicked.connect(lambda: self.canvas.zoom_in())
        nav_bar.addWidget(btn_zoom_in)

        btn_zoom_reset = QPushButton("🎯 توسيط")
        btn_zoom_reset.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_zoom_reset.clicked.connect(lambda: self.canvas.reset_zoom())
        nav_bar.addWidget(btn_zoom_reset)

        self.chk_sharpen = QCheckBox("✨ زيادة حدة")
        self.chk_sharpen.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.chk_sharpen.toggled.connect(self.toggle_sharpen)
        nav_bar.addWidget(self.chk_sharpen)

        nav_bar.addWidget(QLabel(" | 🧠 الرام (MB):"))
        self.ram_spinbox = QSpinBox()
        self.ram_spinbox.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.ram_spinbox.setRange(512, 16384)
        self.ram_spinbox.setSingleStep(512)
        self.ram_spinbox.setValue(default_ram)
        self.ram_spinbox.valueChanged.connect(lambda val: self.ram_buffer.set_limit_mb(val))
        nav_bar.addWidget(self.ram_spinbox)

        self.lbl_status = QLabel("الرام: 0 MB")
        self.lbl_status.setStyleSheet("color: #00e676; font-weight: bold;")
        nav_bar.addWidget(self.lbl_status)

        nav_bar.addStretch()

        btn_save_proj = QPushButton("💾 حفظ")
        btn_save_proj.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_save_proj.setStyleSheet("background-color: #005a9e;")
        btn_save_proj.clicked.connect(self.save_project_data)
        nav_bar.addWidget(btn_save_proj)

        btn_load_proj = QPushButton("📥 تحميل")
        btn_load_proj.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_load_proj.clicked.connect(self.load_project_data)
        nav_bar.addWidget(btn_load_proj)

        btn_open_folder = QPushButton("📁 المجلد")
        btn_open_folder.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_open_folder.clicked.connect(lambda: os.startfile(BASE_DIR) if os.name == "nt" else None)
        nav_bar.addWidget(btn_open_folder)

        root_layout.addLayout(nav_bar)

        # 3. المنطقة الوسطى: الفيديو + القائمة الجانبية (اللقطات + علامات لمس الكرة)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self.canvas = VideoCanvas(on_zoom_changed=self.sync_zoom_slider)
        splitter.addWidget(self.canvas)

        side_panel = QWidget()
        side_panel.setFixedWidth(290)
        side_layout = QVBoxLayout(side_panel)
        side_layout.setContentsMargins(6, 0, 0, 0)

        grp_clips = QGroupBox("🎞️ قائمة اللقطات (Multi-Clip)")
        clips_v = QVBoxLayout(grp_clips)
        self.clips_list = QListWidget()
        self.clips_list.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.clips_list.currentRowChanged.connect(self.switch_to_clip)
        clips_v.addWidget(self.clips_list)
        btn_del_clip = QPushButton("إزالة اللقطة المحددة")
        btn_del_clip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_del_clip.clicked.connect(self.remove_selected_clip)
        clips_v.addWidget(btn_del_clip)
        side_layout.addWidget(grp_clips, stretch=1)

        grp_marks = QGroupBox("⚽ لمسات الكرة والعلامات (Markers)")
        marks_v = QVBoxLayout(grp_marks)

        self.chk_auto_pause = QCheckBox("⏸️ توقف تلقائي عند كل علامة")
        self.chk_auto_pause.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.chk_auto_pause.setChecked(True)
        self.chk_auto_pause.toggled.connect(lambda v: setattr(self, "auto_pause_markers", v))
        marks_v.addWidget(self.chk_auto_pause)

        tag_row1 = QHBoxLayout()
        for t in ("لمسة كرة", "تمريرة مفتاحية"):
            b = QPushButton(f"+ {t}")
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda checked, tag=t: self.add_marker(tag))
            tag_row1.addWidget(b)
        marks_v.addLayout(tag_row1)

        tag_row2 = QHBoxLayout()
        for t in ("تسديدة", "تسلل / خطأ"):
            b = QPushButton(f"+ {t}")
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda checked, tag=t: self.add_marker(tag))
            tag_row2.addWidget(b)
        marks_v.addLayout(tag_row2)

        self.markers_list = QListWidget()
        self.markers_list.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.markers_list.itemClicked.connect(self.jump_to_marker)
        marks_v.addWidget(self.markers_list)

        btn_del_mark = QPushButton("حذف العلامة المحددة")
        btn_del_mark.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_del_mark.clicked.connect(self.remove_selected_marker)
        marks_v.addWidget(btn_del_mark)

        side_layout.addWidget(grp_marks, stretch=2)
        splitter.addWidget(side_panel)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        root_layout.addWidget(splitter, stretch=1)

        # 4. شريط التحكم السفلي (تشغيل، أسهم، سرعة، تحديد بداية/نهاية اللقطة، تكرار A-B)
        controls = QHBoxLayout()
        self.btn_play = QPushButton("▶️ تشغيل (Space)")
        self.btn_play.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_play.clicked.connect(self.toggle_play)
        controls.addWidget(self.btn_play)

        btn_prev = QPushButton("⏮️ (←)")
        btn_prev.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_prev.clicked.connect(lambda: self.step_frame(-1))
        controls.addWidget(btn_prev)

        btn_next = QPushButton("⏭️ (→)")
        btn_next.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_next.clicked.connect(lambda: self.step_frame(1))
        controls.addWidget(btn_next)

        controls.addWidget(QLabel("🐢:"))
        self.speed_combo = QComboBox()
        self.speed_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.speed_options = [
            ("0.1x", 0.1), ("0.25x", 0.25), ("0.5x", 0.5),
            ("0.75x", 0.75), ("1.0x", 1.0), ("1.5x", 1.5), ("2.0x", 2.0)
        ]
        for text, _ in self.speed_options:
            self.speed_combo.addItem(text)
        self.speed_combo.setCurrentIndex(4)
        self.speed_combo.currentIndexChanged.connect(self.change_playback_speed)
        controls.addWidget(self.speed_combo)

        btn_slow_toggle = QPushButton("0.25x")
        btn_slow_toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_slow_toggle.setStyleSheet("background-color: #4a3b69;")
        btn_slow_toggle.clicked.connect(self.quick_toggle_slow_motion)
        controls.addWidget(btn_slow_toggle)

        # أزرار تحديد بداية اللقطة ونهايتها + تصدير
        self.btn_set_in = QPushButton("📌 بداية [I]")
        self.btn_set_in.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_set_in.setToolTip("تحديد بداية اللقطة للتسجيل (I)")
        self.btn_set_in.clicked.connect(self.set_clip_in)
        controls.addWidget(self.btn_set_in)

        self.btn_set_out = QPushButton("🏁 نهاية [O]")
        self.btn_set_out.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_set_out.setToolTip("تحديد نهاية اللقطة للتسجيل (O)")
        self.btn_set_out.clicked.connect(self.set_clip_out)
        controls.addWidget(self.btn_set_out)

        self.btn_export_clip = QPushButton("🎥 تصدير")
        self.btn_export_clip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_export_clip.setStyleSheet("background-color: #6a1b9a; border-color: #ab47bc;")
        self.btn_export_clip.setToolTip("تصدير اللقطة المحددة بين البداية والنهاية إلى ملف MP4")
        self.btn_export_clip.clicked.connect(self.export_selected_clip)
        controls.addWidget(self.btn_export_clip)

        self.lbl_clip_range = QLabel("In:-- Out:--")
        self.lbl_clip_range.setStyleSheet("color: #ffd54f; font-weight: bold;")
        controls.addWidget(self.lbl_clip_range)

        self.btn_loop_a = QPushButton("A")
        self.btn_loop_a.setFixedWidth(26)
        self.btn_loop_a.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_loop_a.clicked.connect(self.set_loop_a)
        controls.addWidget(self.btn_loop_a)

        self.btn_loop_b = QPushButton("B")
        self.btn_loop_b.setFixedWidth(26)
        self.btn_loop_b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_loop_b.clicked.connect(self.set_loop_b)
        controls.addWidget(self.btn_loop_b)

        self.btn_loop_toggle = QPushButton("🔁")
        self.btn_loop_toggle.setFixedWidth(32)
        self.btn_loop_toggle.setCheckable(True)
        self.btn_loop_toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_loop_toggle.toggled.connect(self.toggle_ab_loop)
        controls.addWidget(self.btn_loop_toggle)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider.sliderMoved.connect(self.seek_video)
        controls.addWidget(self.slider, stretch=1)

        self.lbl_frame_info = QLabel("0 / 0")
        controls.addWidget(self.lbl_frame_info)

        root_layout.addLayout(controls)

    # --- تحديد بداية ونهاية اللقطة وتصديرها ---
    def set_clip_in(self):
        if not self.cap:
            return
        self.clip_in_frame = self.current_frame_idx
        self.btn_set_in.setStyleSheet("background-color: #2e7d32;")
        self.update_clip_range_label()

    def set_clip_out(self):
        if not self.cap:
            return
        self.clip_out_frame = self.current_frame_idx
        self.btn_set_out.setStyleSheet("background-color: #c62828;")
        self.update_clip_range_label()

    def reset_clip_range(self):
        self.clip_in_frame = None
        self.clip_out_frame = None
        self.btn_set_in.setStyleSheet("")
        self.btn_set_out.setStyleSheet("")
        self.update_clip_range_label()

    def update_clip_range_label(self):
        i_txt = f"{self.clip_in_frame}" if self.clip_in_frame is not None else "--"
        o_txt = f"{self.clip_out_frame}" if self.clip_out_frame is not None else "--"
        self.lbl_clip_range.setText(f"In:{i_txt} Out:{o_txt}")

    def export_selected_clip(self):
        if not self.cap or not self.video_path:
            QMessageBox.warning(self, "تنبيه", "يرجى فتح فيديو أولاً.")
            return
        if self.clip_in_frame is None or self.clip_out_frame is None:
            QMessageBox.information(self, "تحديد اللقطة", "يرجى الضغط على (بداية [I]) ثم (نهاية [O]) أولاً.")
            return
        start_f = min(self.clip_in_frame, self.clip_out_frame)
        end_f = max(self.clip_in_frame, self.clip_out_frame)
        total = end_f - start_f + 1
        if total <= 1:
            QMessageBox.warning(self, "تنبيه", "يجب أن تكون نهاية اللقطة بعد بدايتها.")
            return

        if self.is_playing:
            self.toggle_play()

        w = self.canvas.width() - (self.canvas.width() % 2)
        h = self.canvas.height() - (self.canvas.height() % 2)
        if w <= 0 or h <= 0:
            return

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(RECORDINGS_DIR, f"Clip_F{start_f}_to_F{end_f}_{timestamp}.mp4")
        out_fps = max(5.0, self.video_fps * self.playback_speed)
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
        if not writer.isOpened():
            QMessageBox.critical(self, "خطأ", "تعذر إنشاء ملف الفيديو.")
            return

        progress = QProgressDialog("جاري تصدير اللقطة المحددة...", "إلغاء", 0, total, self)
        progress.setWindowTitle("تصدير اللقطة")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)

        saved_frame = self.current_frame_idx
        canceled = False
        for i, f_idx in enumerate(range(start_f, end_f + 1)):
            if progress.wasCanceled():
                canceled = True
                break
            self.display_frame_at(f_idx)
            QApplication.processEvents()
            pixmap = self.canvas.grab()
            qimg = pixmap.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
            qw, qh = qimg.width(), qimg.height()
            ptr = qimg.bits()
            ptr.setsize(qh * qw * 4)
            arr = np.frombuffer(ptr, np.uint8).reshape((qh, qw, 4))
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            if (qw, qh) != (w, h):
                bgr = cv2.resize(bgr, (w, h))
            writer.write(bgr)
            progress.setValue(i + 1)

        writer.release()
        progress.close()
        self.display_frame_at(saved_frame)

        if canceled:
            if os.path.exists(out_path):
                os.remove(out_path)
            QMessageBox.information(self, "تم الإلغاء", "تم إلغاء عملية التصدير.")
        else:
            QMessageBox.information(self, "تم التصدير بنجاح", "تم حفظ اللقطة في:" + chr(10) + out_path)

    # --- إدارة المقاطع المتعددة (Multi-Clip) ---
    def save_active_clip_state(self):
        if 0 <= self.active_clip_idx < len(self.clips):
            clip = self.clips[self.active_clip_idx]
            clip["drawings"] = list(self.canvas.drawings)
            clip["cal_pts"] = list(self.canvas.calibration_pts)
            clip["last_frame"] = self.current_frame_idx

    def add_clips_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "اختر لقطة أو عدة لقطات", "", "Video Files (*.mp4 *.avi *.mkv *.mov)"
        )
        if not paths:
            return
        first_new_idx = len(self.clips)
        for p in paths:
            self.clips.append({
                "path": p,
                "name": os.path.basename(p),
                "drawings": [],
                "cal_pts": [],
                "markers": [],
                "last_frame": 0
            })
            self.clips_list.addItem(os.path.basename(p))
        if self.active_clip_idx == -1:
            self.clips_list.setCurrentRow(first_new_idx)

    def switch_to_clip(self, idx):
        if idx < 0 or idx >= len(self.clips):
            return
        if self.is_playing:
            self.toggle_play()
        self.save_active_clip_state()

        self.active_clip_idx = idx
        clip = self.clips[idx]
        if not os.path.exists(clip["path"]):
            QMessageBox.warning(self, "خطأ", "ملف الفيديو غير موجود.")
            return

        if self.cap:
            self.cap.release()
        self.video_path = clip["path"]
        self.cap = cv2.VideoCapture(self.video_path)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.video_fps = fps if (fps and fps > 1) else 30.0
        self.slider.setRange(0, max(0, self.total_frames - 1))

        self.canvas.reset_zoom()
        self.canvas.drawings = list(clip["drawings"])
        self.canvas.calibration_pts = list(clip["cal_pts"])
        self.canvas.homography_matrix = None
        if len(self.canvas.calibration_pts) == 4:
            self.canvas.compute_homography()

        self.refresh_markers_list()
        self.loop_a = None
        self.loop_b = None
        self.btn_loop_toggle.setChecked(False)
        self.reset_clip_range()
        self.display_frame_at(clip.get("last_frame", 0))

    def remove_selected_clip(self):
        row = self.clips_list.currentRow()
        if row < 0:
            return
        self.clips_list.takeItem(row)
        self.clips.pop(row)
        if not self.clips:
            self.active_clip_idx = -1
            if self.cap:
                self.cap.release()
                self.cap = None
            self.canvas.clear_all()
            self.markers_list.clear()
            self.reset_clip_range()
        else:
            self.active_clip_idx = -1
            self.clips_list.setCurrentRow(min(row, len(self.clips) - 1))

    # --- علامات لمسات الكرة والتوقف التلقائي ---
    def add_marker(self, tag):
        if self.active_clip_idx < 0 or not self.cap:
            return
        clip = self.clips[self.active_clip_idx]
        frame = self.current_frame_idx
        sec = frame / max(1.0, self.video_fps)
        clip["markers"].append({"frame": frame, "tag": tag, "time": sec})
        clip["markers"].sort(key=lambda m: m["frame"])
        self.refresh_markers_list()

    def refresh_markers_list(self):
        self.markers_list.clear()
        if self.active_clip_idx < 0:
            return
        for m in self.clips[self.active_clip_idx]["markers"]:
            item = QListWidgetItem(f"[{m['time']:.2f}s | F:{m['frame']}]  {m['tag']}")
            item.setData(Qt.ItemDataRole.UserRole, m["frame"])
            self.markers_list.addItem(item)

    def jump_to_marker(self, item):
        frame = item.data(Qt.ItemDataRole.UserRole)
        if frame is not None:
            if self.is_playing:
                self.toggle_play()
            self.display_frame_at(int(frame))

    def remove_selected_marker(self):
        if self.active_clip_idx < 0:
            return
        row = self.markers_list.currentRow()
        if row >= 0:
            self.clips[self.active_clip_idx]["markers"].pop(row)
            self.refresh_markers_list()

    # --- حلقة التكرار A-B Loop ---
    def set_loop_a(self):
        self.loop_a = self.current_frame_idx
        self.btn_loop_a.setStyleSheet("background-color: #2e7d32;")

    def set_loop_b(self):
        self.loop_b = self.current_frame_idx
        self.btn_loop_b.setStyleSheet("background-color: #2e7d32;")

    def toggle_ab_loop(self, checked):
        if checked and (self.loop_a is None or self.loop_b is None or self.loop_b <= self.loop_a):
            self.btn_loop_toggle.setChecked(False)
            QMessageBox.information(self, "تنبيه", "حدد نقطة البداية (A) ثم نقطة النهاية (B) بعد (A) أولاً.")
            return
        self.loop_enabled = checked

    def toggle_sharpen(self, checked):
        self.canvas.sharpen_enabled = checked
        if self.cap:
            self.display_frame_at(self.current_frame_idx)

    # --- مسجل الفيديو المباشر MP4 ---
    def toggle_recording(self):
        if not self.is_recording:
            self.start_recording()
        else:
            self.stop_recording()

    def start_recording(self):
        if not self.canvas.raw_pixmap:
            QMessageBox.warning(self, "تنبيه", "يرجى فتح فيديو أولاً قبل بدء التسجيل.")
            return
        w = self.canvas.width() - (self.canvas.width() % 2)
        h = self.canvas.height() - (self.canvas.height() % 2)
        if w <= 0 or h <= 0:
            return
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.record_path = os.path.join(RECORDINGS_DIR, f"Tactical_Analysis_{timestamp}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.record_fps = 24
        self.record_size = (w, h)
        self.video_writer = cv2.VideoWriter(self.record_path, fourcc, self.record_fps, self.record_size)
        if not self.video_writer.isOpened():
            QMessageBox.critical(self, "خطأ", "تعذر بدء مسجل الفيديو.")
            return
        self.is_recording = True
        self.record_start_time = time.time()
        self.btn_record.setStyleSheet("background-color: #ff1744; border: 2px solid #ffffff;")
        self.btn_record.setText("⏹️ إيقاف (00:00)")
        self.record_timer.start(int(1000 / self.record_fps))

    def capture_record_frame(self):
        if not self.is_recording or not self.video_writer:
            return
        pixmap = self.canvas.grab()
        qimg = pixmap.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
        w, h = qimg.width(), qimg.height()
        ptr = qimg.bits()
        ptr.setsize(h * w * 4)
        arr = np.frombuffer(ptr, np.uint8).reshape((h, w, 4))
        bgr_frame = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        if (w, h) != self.record_size:
            bgr_frame = cv2.resize(bgr_frame, self.record_size)
        self.video_writer.write(bgr_frame)
        mins, secs = divmod(int(time.time() - self.record_start_time), 60)
        self.btn_record.setText(f"⏹️ إيقاف ({mins:02d}:{secs:02d})")

    def stop_recording(self, silent=False):
        if not self.is_recording:
            return
        self.record_timer.stop()
        self.is_recording = False
        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None
        self.btn_record.setStyleSheet("background-color: #b71c1c; border-color: #ff5252;")
        self.btn_record.setText("🔴 تسجيل فيديو")
        if not silent and os.path.exists(self.record_path):
            QMessageBox.information(self, "اكتمل التسجيل", "تم حفظ الفيديو في:" + chr(10) + self.record_path)

    # --- التحكم بالفيديو والسرعة ---
    def get_timer_interval_ms(self):
        fps = self.video_fps if (self.video_fps and self.video_fps > 0) else 30.0
        return max(5, int(1000.0 / (fps * max(0.05, self.playback_speed))))

    def change_playback_speed(self, index):
        self.playback_speed = self.speed_options[index][1]
        if self.is_playing:
            self.timer.start(self.get_timer_interval_ms())

    def quick_toggle_slow_motion(self):
        self.speed_combo.setCurrentIndex(1 if self.speed_combo.currentIndex() != 1 else 4)

    def sync_zoom_slider(self, zoom_factor):
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(int(zoom_factor * 100))
        self.zoom_slider.blockSignals(False)
        self.update_status()

    def update_status(self):
        cache_mb = self.ram_buffer.get_usage_mb()
        avail_gb = psutil.virtual_memory().available / (1024 ** 3)
        zoom_pct = int(self.canvas.zoom_factor * 100)
        rec_tag = " | 🔴 REC" if self.is_recording else ""
        self.lbl_status.setText(f"تكبير: {zoom_pct}% | كاش: {cache_mb:.0f} MB | متاح: {avail_gb:.1f} GB{rec_tag}")

    def display_frame_at(self, frame_idx):
        if not self.cap or not self.cap.isOpened():
            return
        frame_idx = max(0, min(self.total_frames - 1, frame_idx))
        self.current_frame_idx = frame_idx

        cached_frame = self.ram_buffer.get(self.video_path, frame_idx)
        if cached_frame is not None:
            self.canvas.set_frame(cached_frame)
        else:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = self.cap.read()
            if ret and frame is not None:
                self.ram_buffer.put(self.video_path, frame_idx, frame)
                self.canvas.set_frame(frame)
            else:
                self.timer.stop()
                self.is_playing = False
                return

        self.slider.setValue(frame_idx)
        self.lbl_frame_info.setText(f"{frame_idx} / {self.total_frames}")

    def toggle_play(self):
        if not self.cap:
            return
        if self.is_playing:
            self.timer.stop()
            self.is_playing = False
            self.btn_play.setText("▶️ تشغيل (Space)")
        else:
            if self.current_frame_idx >= self.total_frames - 1:
                self.current_frame_idx = 0
            self.timer.start(self.get_timer_interval_ms())
            self.is_playing = True
            self.btn_play.setText("⏸️ إيقاف (Space)")

    def next_frame(self):
        nxt = self.current_frame_idx + 1
        if self.loop_enabled and self.loop_a is not None and self.loop_b is not None and nxt > self.loop_b:
            nxt = self.loop_a
            self.last_paused_marker_frame = -1

        if nxt < self.total_frames:
            self.display_frame_at(nxt)
            if self.auto_pause_markers and 0 <= self.active_clip_idx < len(self.clips):
                for m in self.clips[self.active_clip_idx]["markers"]:
                    if m["frame"] == nxt and self.last_paused_marker_frame != nxt:
                        self.last_paused_marker_frame = nxt
                        self.toggle_play()
                        break
        else:
            self.timer.stop()
            self.is_playing = False
            self.btn_play.setText("▶️ تشغيل (Space)")

    def step_frame(self, delta):
        if not self.cap:
            return
        if self.is_playing:
            self.toggle_play()
        self.last_paused_marker_frame = -1
        self.display_frame_at(self.current_frame_idx + delta)

    def seek_video(self, position):
        if self.cap:
            self.last_paused_marker_frame = -1
            self.display_frame_at(position)

    def select_tool(self, mode):
        if self.is_playing and mode != "PAN":
            self.toggle_play()
        self.canvas.current_tool = mode
        self.canvas.setCursor(Qt.CursorShape.OpenHandCursor if mode == "PAN" else Qt.CursorShape.CrossCursor)

        if mode == "OFFSIDE_CAL":
            self.canvas.calibration_pts.clear()
            self.canvas.offside_players.clear()
            msg = chr(10).join([
                "انقر على زوايا منطقة الجزاء الأربع بالترتيب:",
                "1. أعلى يسار", "2. أعلى يمين", "3. أسفل يمين", "4. أسفل يسار"
            ])
            QMessageBox.information(self, "معايرة خط التسلل", msg)
        elif mode == "POLYGON":
            self.canvas.poly_points.clear()
            QMessageBox.information(self, "منطقة الضغط", "انقر بالزر الأيسر لتحديد النقاط، وبالزر الأيمن لإغلاق المضلع.")

    def undo_last(self):
        if self.canvas.drawings:
            self.canvas.drawings.pop()
            self.canvas.update()

    def clear_canvas(self):
        self.canvas.clear_all()
        for btn in self.tool_group.buttons():
            btn.setChecked(False)
        self.canvas.current_tool = "NONE"
        self.canvas.setCursor(Qt.CursorShape.ArrowCursor)

    def save_snapshot_auto(self):
        if not self.canvas.raw_pixmap:
            return
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(SNAPSHOTS_DIR, f"Analysis_Frame_{self.current_frame_idx}_{timestamp}.png")
        self.canvas.grab().save(save_path)
        QMessageBox.information(self, "تم الحفظ", "تم حفظ اللقطة في:" + chr(10) + save_path)

    def save_project_data(self):
        if not self.clips:
            return
        self.save_active_clip_state()
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        proj_file = os.path.join(PROJECTS_DIR, f"Session_{timestamp}.json")
        with open(proj_file, "w", encoding="utf-8") as f:
            json.dump({"clips": self.clips, "active_idx": self.active_clip_idx}, f, ensure_ascii=False, indent=4)
        QMessageBox.information(self, "تم حفظ الجلسة", "تم حفظ جميع اللقطات والعلامات في:" + chr(10) + proj_file)

    def load_project_data(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "اختر ملف جلسة محفوظة", PROJECTS_DIR, "JSON Files (*.json)")
        if not file_path:
            return
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "clips" in data:
            self.clips = data["clips"]
            self.clips_list.clear()
            for c in self.clips:
                self.clips_list.addItem(c["name"])
            if self.clips:
                self.clips_list.setCurrentRow(max(0, min(len(self.clips) - 1, data.get("active_idx", 0))))
        elif "video_path" in data and os.path.exists(data["video_path"]):
            self.clips = [{
                "path": data["video_path"],
                "name": os.path.basename(data["video_path"]),
                "drawings": data.get("drawings", []),
                "cal_pts": data.get("calibration_pts", []),
                "markers": [],
                "last_frame": data.get("frame_index", 0)
            }]
            self.clips_list.clear()
            self.clips_list.addItem(self.clips[0]["name"])
            self.clips_list.setCurrentRow(0)

    def closeEvent(self, event):
        if self.is_recording:
            self.stop_recording(silent=True)
        self.timer.stop()
        self.status_timer.stop()
        if self.cap:
            self.cap.release()
        self.ram_buffer.clear()
        super().closeEvent(event)


if __name__ == "__main__":
    sys.excepthook = global_exception_hook
    app = QApplication(sys.argv)
    window = TacticalStudioApp()
    window.show()
    sys.exit(app.exec())