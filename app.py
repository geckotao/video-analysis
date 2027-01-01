# -*- coding: utf-8 -*-
#更新日期: 2027-01-01

import sys
import os
import cv2
import time
import threading
import queue
import numpy as np
import configparser
import traceback
import datetime
import unicodedata
import re
import subprocess
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any

# ================= PySide6 GUI 依赖 =================
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QLineEdit, QPushButton,
    QCheckBox, QProgressBar, QTextEdit, QFileDialog, QMessageBox,
    QScrollArea, QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox, QDialog,
    QSizePolicy, QSplashScreen
)
from PySide6.QtGui import QPixmap, QImage, QIcon, QPen, QColor, QPainter, QFont
from PySide6.QtCore import Qt, QTimer, QPoint, Signal, QRect, Slot

# ================= 可选依赖导入 =================
try:
    import pynvml  # 用于监控 GPU 显存
    PYNVML_AVAILABLE = True
except ImportError:
    PYNVML_AVAILABLE = False

try:
    import av  # PyAV，用于高效解码视频（特别是 H265/HEVC）
    PYAV_AVAILABLE = True
except ImportError:
    PYAV_AVAILABLE = False


# ===================== 常量与默认配置 =====================
DEFAULT_MODEL_PATH = './models/yolo26x.pt'
DEFAULT_INFERENCE_SIZE = 640
DEFAULT_BATCH_SIZE = 8
DEFAULT_NMS_IOU_THRESHOLD = 0.35
DEFAULT_MOVEMENT_RELATIVE_THRESHOLD = 0.02  # 相对移动阈值（相对于目标宽高）
DEFAULT_MOVEMENT_STABLE_SECONDS = 5.0       # 静止后再次移动触发截图的冷却时间
DEFAULT_TRACK_IOU_THRESHOLD = 0.3           # 跟踪匹配 IoU 阈值
DEFAULT_TRACK_DIST_RATIO = 0.5              # 跟踪匹配距离容差比例
CONFIG_FILE_NAME = 'set.ini'
LOG_DIR_NAME = 'logs'
LOG_FILE_NAME = 'app_runtime.log'
VIEWER_EXE_NAME = 'viewer.exe'

# COCO 80 类中英文映射
COCO_CLASS_MAPPING = {
    'person': '人', 'bicycle': '自行车', 'car': '小车', 'motorcycle': '摩托车',
    'airplane': '飞机', 'bus': '客车', 'train': '火车', 'truck': '货车', 'boat': '船',
    'traffic light': '交通灯', 'fire hydrant': '消防栓', 'stop sign': '停车标志',
    'parking meter': '停车计时器', 'bench': '长椅', 'bird': '鸟', 'cat': '猫', 'dog': '狗',
    'horse': '马', 'sheep': '羊', 'cow': '牛', 'elephant': '大象', 'bear': '熊',
    'zebra': '斑马', 'giraffe': '长颈鹿', 'backpack': '背包', 'umbrella': '雨伞',
    'handbag': '手提包', 'tie': '领带', 'suitcase': '行李箱', 'frisbee': '飞盘',
    'skis': '滑雪板', 'snowboard': '滑雪板', 'sports ball': '球类', 'kite': '风筝',
    'baseball bat': '棒球棒', 'baseball glove': '棒球手套', 'skateboard': '滑板',
    'surfboard': '冲浪板', 'tennis racket': '网球拍', 'bottle': '瓶子',
    'wine glass': '酒杯', 'cup': '杯子', 'fork': '叉子', 'knife': '刀', 'spoon': '勺子',
    'bowl': '碗', 'banana': '香蕉', 'apple': '苹果', 'sandwich': '三明治', 'orange': '橙子',
    'broccoli': '西兰花', 'carrot': '胡萝卜', 'hot dog': '热狗', 'pizza': '披萨',
    'donut': '甜甜圈', 'cake': '蛋糕', 'chair': '椅子', 'couch': '沙发', 'potted plant': '盆栽',
    'bed': '床', 'dining table': '餐桌', 'toilet': '马桶', 'tv': '电视', 'laptop': '笔记本电脑',
    'mouse': '鼠标', 'remote': '遥控器', 'keyboard': '键盘', 'cell phone': '手机',
    'microwave': '微波炉', 'oven': '烤箱', 'toaster': '烤面包机', 'sink': '水槽',
    'refrigerator': '冰箱', 'book': '书', 'clock': '时钟', 'vase': '花瓶', 'scissors': '剪刀',
    'teddy bear': '泰迪熊', 'hair drier': '吹风机', 'toothbrush': '牙刷'
}
COCO_CLASSES = list(COCO_CLASS_MAPPING.keys())

# 绘制边框的颜色池
COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255),
    (128, 0, 0), (0, 128, 0), (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 255),
    (255, 128, 0), (255, 0, 128), (0, 255, 128), (128, 255, 0), (128, 0, 255), (0, 128, 255)
]

ULTRALYTICS_AVAILABLE: Optional[bool] = None


# ===================== PyAV 视频解码工具函数 =====================
def is_valid_frame(arr):
    """判断解码出的帧是否为有效图像（过滤纯黑、纯灰、纯色等无效帧）"""
    if arr is None or arr.size == 0: return False
    std_val = float(arr.std())
    if std_val <= 5.0: return False
    if std_val >= 18.0: return True
    if arr.ndim == 3 and arr.shape[2] == 3:
        r_mean, g_mean, b_mean = float(arr[:,:,0].mean()), float(arr[:,:,1].mean()), float(arr[:,:,2].mean())
        if (abs(r_mean - g_mean) < 3.0 and abs(g_mean - b_mean) < 3.0 and 90 < r_mean < 170):
            return False
    return True

def safe_to_bgr(frame):
    """安全地将 PyAV 帧转换为 BGR 格式的 numpy 数组，兼容多种像素格式"""
    if frame is None: return None
    for fmt, cvt_code in [("bgr24", None), ("yuv420p", cv2.COLOR_YUV2BGR_I420), ("rgb24", -1)]:
        try:
            arr = frame.to_ndarray(format=fmt)
            if arr is not None and arr.size > 0:
                if cvt_code is not None: return cv2.cvtColor(arr, cvt_code)
                elif cvt_code == -1: return arr[:, :, ::-1].copy()
                else: return arr
        except Exception: pass
    return None

def pyav_frames(container, stream):
    """生成器：逐帧解码视频流"""
    it = container.demux(stream)
    while True:
        try: packet = next(it)
        except StopIteration: break
        except Exception: break
        try: frames = packet.decode()
        except Exception: continue
        for f in frames: yield f

def get_thread_type(stream):
    """获取解码线程类型（HEVC/H265 在某些情况下不支持多线程解码，需设为 NONE）"""
    try:
        codec_name = stream.codec_context.codec.name.lower()
        if 'hevc' in codec_name or 'h265' in codec_name: return "NONE"
    except Exception: pass
    return "AUTO"

def read_first_frame(path, max_try=5000):
    """读取视频第一帧，优先使用 PyAV，失败则回退到 OpenCV"""
    if PYAV_AVAILABLE:
        c = None
        try:
            c = av.open(path)
            st = c.streams.video[0]
            st.thread_type = get_thread_type(st)
            is_hevc = 'hevc' in st.codec_context.codec.name.lower() or 'h265' in st.codec_context.codec.name.lower()
            preheat_frames = 15 if is_hevc else 0
            n = 0
            for f in pyav_frames(c, st):
                n += 1
                if n <= preheat_frames: continue
                arr = safe_to_bgr(f)
                if arr is not None and is_valid_frame(arr): return arr, 'PyAV'
                if n >= max_try + preheat_frames: break
        except Exception as e: print(f"[PyAV] 打开失败: {e}")
        finally:
            try:
                if c is not None: c.close()
            except: pass
    cap = cv2.VideoCapture(path)
    try:
        if cap.isOpened():
            for _ in range(max_try):
                ret, frame = cap.read()
                if ret and frame is not None and is_valid_frame(frame): return frame, 'OpenCV'
                if not cap.grab(): break
    finally:
        cap.release()
    return None, 'None'


# ===================== 通用工具函数 =====================
def get_base_path():
    """获取程序运行基础路径（兼容 PyInstaller 打包和源码运行）"""
    is_compiled = getattr(sys, 'frozen', False) or "compiled" in globals() or "compiled" in dir()
    if is_compiled: return Path(sys.executable).parent
    return Path(__file__).parent

def sanitize_filename(filename: str) -> str:
    """清理文件名，移除 Windows 非法字符并截断长度"""
    cleaned = "".join(c for c in filename if unicodedata.category(c) not in ("Cc", "Cf") and c not in r'<>:"/|?*')
    cleaned = re.sub(r'\s+', '_', cleaned.strip())
    return cleaned[:100] or "unnamed"

def cv2_to_qimage(cv_img: np.ndarray) -> QImage:
    """将 OpenCV 的 BGR numpy 数组转换为 PySide6 的 QImage"""
    if cv_img is None or cv_img.size == 0: return QImage()
    rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb_image.shape
    bytes_per_line = ch * w
    return QImage(rgb_image.data.tobytes(), w, h, bytes_per_line, QImage.Format_RGB888).copy()


# ===================== 自定义 GUI 控件 =====================
class ClickableLabel(QLabel):
    """支持左键和右键点击事件的 QLabel"""
    clicked = Signal(QPoint)
    right_clicked = Signal()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton: self.clicked.emit(event.position().toPoint())
        elif event.button() == Qt.RightButton: self.right_clicked.emit()


# ================= 检测区域（矩形裁剪）对话框 =================
class CropRectDialog(QDialog):
    """检测区域（矩形裁剪）选择对话框"""
    def __init__(self, parent: QWidget, frame: np.ndarray):
        super().__init__(parent)
        self.setWindowTitle("设置检测区域 - 放大局部画面提升小目标检测率")
        self.resize(800, 600)
        self.frame = frame.copy()
        self.h, self.w = self.frame.shape[:2]

        self.start_pt = None
        self.end_pt = None
        self.is_drawing = False

        self.scale = 1.0
        self.offset_x, self.offset_y = 0, 0
        self.pixmap = None

        self.image_label = ClickableLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("background-color: black;")
        self.image_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)

        self.image_label.mousePressEvent = self._on_mouse_press
        self.image_label.mouseMoveEvent = self._on_mouse_move
        self.image_label.mouseReleaseEvent = self._on_mouse_release

        self.setMinimumSize(400, 300)
        layout = QVBoxLayout(self)
        layout.addWidget(self.image_label)

        btn_layout = QHBoxLayout()
        self.confirm_btn = QPushButton("确认检测区域")
        self.reset_btn = QPushButton("重置")
        self.cancel_btn = QPushButton("取消")
        self.confirm_btn.clicked.connect(self.accept)
        self.reset_btn.clicked.connect(self.reset_rect)
        self.cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(self.confirm_btn)
        btn_layout.addWidget(self.reset_btn)
        btn_layout.addWidget(self.cancel_btn)
        layout.addLayout(btn_layout)

        self.update_display()  # 直接调用

    def update_display(self):
        label_rect = self.image_label.contentsRect()
        label_w, label_h = label_rect.width(), label_rect.height()
        if label_w <= 1 or label_h <= 1: return
        self.scale = min(label_w / self.w, label_h / self.h)
        new_w, new_h = int(self.w * self.scale), int(self.h * self.scale)
        resized = cv2.resize(self.frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        self.pixmap = QPixmap.fromImage(cv2_to_qimage(resized))
        self.offset_x, self.offset_y = (label_w - new_w) // 2, (label_h - new_h) // 2
        self.redraw_rect()

    def redraw_rect(self):
        if not hasattr(self, 'pixmap') or self.pixmap.isNull(): return
        label_rect = self.image_label.contentsRect()
        canvas = QPixmap(label_rect.width(), label_rect.height())
        canvas.fill(Qt.black)
        painter = QPainter(canvas)
        painter.drawPixmap(self.offset_x, self.offset_y, self.pixmap)
        if self.start_pt and self.end_pt:
            x1 = int(self.start_pt[0] * self.scale + self.offset_x)
            y1 = int(self.start_pt[1] * self.scale + self.offset_y)
            x2 = int(self.end_pt[0] * self.scale + self.offset_x)
            y2 = int(self.end_pt[1] * self.scale + self.offset_y)
            pen = QPen(QColor("cyan"), 3, Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(QColor(0, 255, 255, 40))
            painter.drawRect(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
            painter.setPen(QColor("yellow"))
            painter.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
            w_img = abs(self.end_pt[0] - self.start_pt[0])
            h_img = abs(self.end_pt[1] - self.start_pt[1])
            painter.drawText(min(x1, x2) + 5, min(y1, y2) - 5, f"检测区域: {int(w_img)}x{int(h_img)}")
        painter.end()
        self.image_label.setPixmap(canvas)

    def _get_img_coords(self, pos):
        return ((pos.x() - self.offset_x) / self.scale, (pos.y() - self.offset_y) / self.scale)

    def _on_mouse_press(self, event):
        if event.button() == Qt.LeftButton:
            self.start_pt = self._get_img_coords(event.position().toPoint())
            self.end_pt = self.start_pt
            self.is_drawing = True
        elif event.button() == Qt.RightButton:
            self.reset_rect()
        QLabel.mousePressEvent(self.image_label, event)

    def _on_mouse_move(self, event):
        if self.is_drawing:
            self.end_pt = self._get_img_coords(event.position().toPoint())
            self.redraw_rect()
        QLabel.mouseMoveEvent(self.image_label, event)

    def _on_mouse_release(self, event):
        if event.button() == Qt.LeftButton:
            self.is_drawing = False
        QLabel.mouseReleaseEvent(self.image_label, event)

    def reset_rect(self):
        self.start_pt = None
        self.end_pt = None
        self.redraw_rect()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        QTimer.singleShot(50, self.update_display)

    def get_crop_rect(self) -> Optional[Tuple[int, int, int, int]]:
        if not self.start_pt or not self.end_pt: return None
        x1 = int(min(self.start_pt[0], self.end_pt[0]))
        y1 = int(min(self.start_pt[1], self.end_pt[1]))
        x2 = int(max(self.start_pt[0], self.end_pt[0]))
        y2 = int(max(self.start_pt[1], self.end_pt[1]))
        if (x2 - x1) < 100 or (y2 - y1) < 100: return None
        return (x1, y1, x2, y2)

# ================= 更多设置 (set.ini) 修改对话框 =================
class SettingsDialog(QDialog):
    """set.ini 参数修改对话框：确认后写入配置文件并立即生效，取消则保持原参数"""
    def __init__(self, parent: QWidget, current: Dict[str, Any], allow_model_change: bool = True):
        super().__init__(parent)
        self.setWindowTitle("更多设置 - 修改 set.ini（保存后立即生效，无需重启）")
        self.setMinimumWidth(620)
        self._values: Optional[Dict[str, Any]] = None

        layout = QVBoxLayout(self)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)

        # 模型路径单独一行（带浏览按钮）
        self.model_path_edit = QLineEdit(str(current['model_path']))
        model_row = QHBoxLayout()
        model_row.addWidget(self.model_path_edit)
        browse_btn = QPushButton("浏览...")
        browse_btn.clicked.connect(self._browse_model)
        model_row.addWidget(browse_btn)
        grid.addWidget(QLabel("模型文件路径:"), 0, 0)
        grid.addLayout(model_row, 0, 1)
        model_hint = QLabel("model_path | .pt 模型文件，修改后自动重新加载")
        model_hint.setStyleSheet("color: gray;")
        grid.addWidget(model_hint, 0, 2)
        if not allow_model_change:
            self.model_path_edit.setEnabled(False)
            browse_btn.setEnabled(False)
            model_hint.setText("处理/加载进行中，暂不可修改模型路径")

        self.edits: Dict[str, QLineEdit] = {'model_path': self.model_path_edit}
        fields = [
            ('nms_iou_threshold', "NMS IoU 阈值:", "0.0-1.0 | 越小越容易合并重叠检测框"),
            ('inference_size', "推理尺寸:", "320-1280 | 建议 32 的倍数，越大小目标越准但越慢"),
            ('batch_size', "批处理大小:", "≥1 | CPU 模式开始处理时强制为 1"),
            ('movement_relative_threshold', "移动判定相对阈值:", ">0 | 相对目标宽高的比例，如 0.02 = 2%"),
            ('movement_stable_seconds', "静止冷却时间(秒):", "≥0 | 静止该时长后再次移动才触发新截图"),
            ('track_iou_threshold', "跟踪 IoU 阈值:", "0.0-1.0 | 相邻帧目标匹配的 IoU 阈值"),
            ('track_dist_ratio', "跟踪距离容差比例:", ">0 | IoU 匹配失败时的中心点距离容差"),
        ]
        for row, (key, label, hint) in enumerate(fields, start=1):
            edit = QLineEdit(str(current[key]))
            self.edits[key] = edit
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(edit, row, 1)
            hint_label = QLabel(hint)
            hint_label.setStyleSheet("color: gray;")
            grid.addWidget(hint_label, row, 2)
        layout.addLayout(grid)

        btn_layout = QHBoxLayout()
        confirm_btn = QPushButton("确认（保存并生效）")
        cancel_btn = QPushButton("取消")
        confirm_btn.clicked.connect(self._on_confirm)
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addStretch(1)
        btn_layout.addWidget(confirm_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)

    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择模型文件", self.model_path_edit.text(),
                                              "YOLO 模型 (*.pt);;所有文件 (*.*)")
        if path: self.model_path_edit.setText(path)

    def _on_confirm(self):
        """校验输入，全部合法才接受；否则提示并停留在对话框"""
        try:
            model_path = self.edits['model_path'].text().strip()
            if not model_path: raise ValueError("模型文件路径不能为空")
            nms = float(self.edits['nms_iou_threshold'].text())
            if not 0.0 <= nms <= 1.0: raise ValueError("NMS IoU 阈值必须在 0.0-1.0 之间")
            imgsz = int(self.edits['inference_size'].text())
            if not 320 <= imgsz <= 1280: raise ValueError("推理尺寸必须在 320-1280 之间")
            batch = int(self.edits['batch_size'].text())
            if batch < 1: raise ValueError("批处理大小必须 ≥1")
            move_rel = float(self.edits['movement_relative_threshold'].text())
            if move_rel <= 0: raise ValueError("移动判定相对阈值必须 >0")
            stable = float(self.edits['movement_stable_seconds'].text())
            if stable < 0: raise ValueError("静止冷却时间必须 ≥0")
            track_iou = float(self.edits['track_iou_threshold'].text())
            if not 0.0 <= track_iou <= 1.0: raise ValueError("跟踪 IoU 阈值必须在 0.0-1.0 之间")
            dist_ratio = float(self.edits['track_dist_ratio'].text())
            if dist_ratio <= 0: raise ValueError("跟踪距离容差比例必须 >0")
        except ValueError as e:
            QMessageBox.warning(self, "参数错误", f"请检查输入参数：\n{e}")
            return
        self._values = {
            'model_path': model_path, 'nms_iou_threshold': nms, 'inference_size': imgsz,
            'batch_size': batch, 'movement_relative_threshold': move_rel,
            'movement_stable_seconds': stable, 'track_iou_threshold': track_iou,
            'track_dist_ratio': dist_ratio
        }
        self.accept()

    def get_values(self) -> Optional[Dict[str, Any]]:
        return self._values

# ================= 关注区域 (ROI) 多边形选择对话框 =================
class ROIDialog(QDialog):
    """ROI (感兴趣区域) 多边形选择对话框"""
    def __init__(self, parent: QWidget, frame: np.ndarray, crop_rect=None):
        super().__init__(parent)
        self.setWindowTitle("选择关注区域 (ROI)")
        self.resize(800, 600)
        self.frame = frame.copy()
        self.h, self.w = self.frame.shape[:2]
        self.points_orig: List[Tuple[float, float]] = []
        self.scale = 1.0
        self.offset_x, self.offset_y = 0, 0
        self.pixmap = None
        self.crop_rect = crop_rect  # 保存检测区域用于参考显示

        self.image_label = ClickableLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("background-color: black;")
        self.image_label.clicked.connect(self._on_image_click)
        self.image_label.right_clicked.connect(self._on_image_right_click)
        self.image_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)

        layout = QVBoxLayout(self)
        layout.addWidget(self.image_label)

        btn_layout = QHBoxLayout()
        self.confirm_btn = QPushButton("确认")
        self.reset_btn = QPushButton("重置")
        self.cancel_btn = QPushButton("取消")
        self.confirm_btn.clicked.connect(self.accept)
        self.reset_btn.clicked.connect(self.reset)
        self.cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(self.confirm_btn)
        btn_layout.addWidget(self.reset_btn)
        btn_layout.addWidget(self.cancel_btn)
        layout.addLayout(btn_layout)

        self.update_display()  # 直接调用，不用延迟

    def update_display(self):
        label_rect = self.image_label.contentsRect()
        label_w, label_h = label_rect.width(), label_rect.height()
        if label_w <= 1 or label_h <= 1: return
        self.scale = min(label_w / self.w, label_h / self.h)
        new_w, new_h = int(self.w * self.scale), int(self.h * self.scale)
        resized = cv2.resize(self.frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        self.pixmap = QPixmap.fromImage(cv2_to_qimage(resized))
        self.offset_x, self.offset_y = (label_w - new_w) // 2, (label_h - new_h) // 2
        canvas = QPixmap(label_w, label_h)
        canvas.fill(Qt.black)
        painter = QPainter(canvas)
        painter.drawPixmap(self.offset_x, self.offset_y, self.pixmap)
        painter.end()
        self.image_label.setPixmap(canvas)
        self.redraw_roi()

    def redraw_roi(self):
        if not hasattr(self, 'pixmap') or self.pixmap.isNull(): return
        label_rect = self.image_label.contentsRect()
        canvas = QPixmap(label_rect.width(), label_rect.height())
        canvas.fill(Qt.black)
        painter = QPainter(canvas)
        painter.drawPixmap(self.offset_x, self.offset_y, self.pixmap)

        # 绘制检测区域（青色虚线矩形）作为参考
        if self.crop_rect is not None:
            x1, y1, x2, y2 = self.crop_rect
            lx1 = int(x1 * self.scale + self.offset_x)
            ly1 = int(y1 * self.scale + self.offset_y)
            lx2 = int(x2 * self.scale + self.offset_x)
            ly2 = int(y2 * self.scale + self.offset_y)
            pen = QPen(QColor("cyan"), 2, Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(QColor(0, 255, 255, 30))
            painter.drawRect(lx1, ly1, lx2 - lx1, ly2 - ly1)
            painter.setPen(QColor("cyan"))
            painter.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
            painter.drawText(lx1 + 5, ly1 - 5, "检测区域")

        if len(self.points_orig) >= 1:
            points_on_label = [QPoint(int(x * self.scale + self.offset_x), int(y * self.scale + self.offset_y)) for x, y in self.points_orig]
            pen = QPen(QColor("lime"), 2)
            painter.setPen(pen)
            for i in range(len(points_on_label) - 1):
                painter.drawLine(points_on_label[i], points_on_label[i + 1])
            if len(points_on_label) >= 3:
                pen.setStyle(Qt.DashLine)
                painter.setPen(pen)
                painter.drawLine(points_on_label[-1], points_on_label[0])
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("red"))
            for pt in points_on_label:
                painter.drawEllipse(pt, 4, 4)
        painter.end()
        self.image_label.setPixmap(canvas)

    def _on_image_click(self, pos: QPoint):
        x_img = (pos.x() - self.offset_x) / self.scale
        y_img = (pos.y() - self.offset_y) / self.scale
        if 0 <= x_img < self.w and 0 <= y_img < self.h:
            self.points_orig.append((x_img, y_img))
            self.redraw_roi()

    def _on_image_right_click(self):
        if self.points_orig:
            self.points_orig.pop()
            self.redraw_roi()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        QTimer.singleShot(50, self.update_display)

    def reset(self):
        self.points_orig.clear()
        self.redraw_roi()

    def get_roi(self) -> Optional[np.ndarray]:
        if len(self.points_orig) < 3: return None
        return np.array([(int(round(x)), int(round(y))) for x, y in self.points_orig], dtype=np.int32)

# ===================== 主窗口类 =====================
class MainWindow(QMainWindow):
    # 定义跨线程信号，确保 UI 更新在主线程进行
    log_signal = Signal(str)
    status_signal = Signal(str)
    button_state_signal = Signal(bool, bool, bool)
    processing_finished_signal = Signal(str)
    model_loaded_signal = Signal(bool)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("视频目标检测截图工具 V3.1 by geckotao")
        self.resize(1200, 800)
        icon_path = get_base_path() / "favicon.ico"
        if icon_path.exists(): self.setWindowIcon(QIcon(str(icon_path)))

        self.class_names = {i: name for i, name in enumerate(COCO_CLASSES)}
        self.CHINESE_TO_ENGLISH = {v: k for k, v in COCO_CLASS_MAPPING.items()}
        self.class_checkboxes: List[QCheckBox] = []

        # 日志系统
        self.log_dir_path = get_base_path() / LOG_DIR_NAME
        self.log_dir_path.mkdir(exist_ok=True)
        self.log_file_path = self.log_dir_path / LOG_FILE_NAME
        try:
            with open(self.log_file_path, "w", encoding="utf-8") as f: pass
        except Exception: pass

        # 核心状态变量
        self.model = None
        self._model_loaded = False
        self._preview_active = False
        self.paused = False
        self.stopped = False
        self.file_paths: List[str] = []
        self.save_folder = ""
        self.roi: Optional[np.ndarray] = None              # 关注区域 ROI（多边形）- 输出端过滤
        self.crop_rect: Optional[Tuple[int, int, int, int]] = None  # 检测区域（矩形）- 输入端裁剪放大
        self.current_frame = 0
        self.total_frames = 0
        self._current_file_idx = -1
        self._processing_finished_normally = False
        self._generated_screenshot_paths: List[str] = []

        # 线程锁
        self._stats_lock = threading.Lock()
        self._paths_lock = threading.Lock()
        self.stats = {'fps': 0.0, 'total_targets': 0, 'targets_by_class': {}, 'gpu_mem': 'N/A'}

        # 进度与批次管理
        self._progress_current = 0
        self._progress_total = 1
        self._processing_file_index = -1
        self._total_files = 1

        # GPU 监控相关
        self.gpu_handle = None
        self._nvml_initialized = False
        self._nvml_error_logged = False
        self.torch = None
        self.force_cpu_mode = False

        # 运行 ID，用于在停止/重启时废弃旧线程的任务
        self._current_run_id = 0

        # 队列系统
        self._preview_queue = queue.Queue(maxsize=10)
        self.save_queue = queue.Queue(maxsize=100)

        # 启动后台保存线程
        self.save_thread = threading.Thread(target=self._save_worker, daemon=True)
        self.save_thread.start()

        self.setup_ui()
        self.load_configuration()

        # 定时器
        self.stats_timer = QTimer(); self.stats_timer.setTimerType(Qt.PreciseTimer); self.stats_timer.timeout.connect(self.update_stats_periodically)
        self.preview_timer = QTimer(); self.preview_timer.setTimerType(Qt.PreciseTimer); self.preview_timer.timeout.connect(self._update_preview_display)
        self.progress_timer = QTimer(); self.progress_timer.setTimerType(Qt.PreciseTimer); self.progress_timer.timeout.connect(self._update_progress_bar)

        # 连接信号与槽
        self.model_loaded_signal.connect(self.on_model_loaded, Qt.QueuedConnection)
        self.processing_finished_signal.connect(self.on_processing_finished, Qt.QueuedConnection)
        self.log_signal.connect(self._update_log_ui, Qt.QueuedConnection)
        self.status_signal.connect(self._update_status_ui, Qt.QueuedConnection)
        self.button_state_signal.connect(self._update_button_state_ui, Qt.QueuedConnection)

        QTimer.singleShot(100, self._start_timers)

    def _start_timers(self):
        self.stats_timer.start(500)
        self.progress_timer.start(100)

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, '_model_load_triggered', False):
            self._model_load_triggered = True
            QTimer.singleShot(50, self.start_model_loading)

    @Slot()
    def start_model_loading(self):
        global ULTRALYTICS_AVAILABLE
        if ULTRALYTICS_AVAILABLE is False:
            self.update_status("环境错误：未安装 PyTorch 或 Ultralytics")
            self.button_state_signal.emit(False, False, False)
            return
        self.update_status("模型加载中...")
        self.button_state_signal.emit(False, False, False)
        self.log_message("开始加载模型...（首次启动约需 10-30 秒）")

        def _load_in_thread():
            success = self.load_model()
            self.model_loaded_signal.emit(success)

        threading.Thread(target=_load_in_thread, daemon=True).start()

    @Slot(bool)
    def on_model_loaded(self, success: bool):
        if success:
            self._model_loaded = True
            self.update_status("模型加载完成，可开始处理")
            self.button_state_signal.emit(True, False, False)
            self.log_message("程序初始化完成")
        else:
            self.update_status("模型加载失败，请检查配置或重启程序")
            error_details = []
            error_details.append(f"1. 模型文件{'存在' if os.path.exists(self.MODEL_PATH) else '不存在'}：{self.MODEL_PATH}")
            error_details.append(f"2. 环境依赖{'正常' if ULTRALYTICS_AVAILABLE else '缺少 PyTorch 或 Ultralytics 库'}")
            error_details.append(f"3. {'CUDA 可用' if hasattr(self, 'torch') and self.torch.cuda.is_available() else '使用 CPU 模式'}")
            QMessageBox.critical(self, "模型加载失败", "模型加载失败，请检查：\n\n" + "\n".join(error_details))
            self.button_state_signal.emit(False, False, False)

    # ===================== UI 构建 =====================
    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # 左侧控制面板
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setAlignment(Qt.AlignTop)
        self._setup_left_video_select(left_layout)
        self._setup_left_save_path(left_layout)
        self._setup_left_classes(left_layout)
        self._setup_left_options(left_layout)
        self._setup_left_controls(left_layout)
        self._setup_left_stats(left_layout)

        # 右侧显示面板
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(6)
        right_layout.setContentsMargins(8, 8, 8, 8)
        self.right_layout = right_layout
        self._view_results_button = None
        self._setup_right_status(right_layout)
        self._setup_right_log(right_layout)
        self._setup_right_preview(right_layout)

        main_layout.addWidget(left_widget, 1)
        main_layout.addWidget(right_widget, 2)

    def _setup_left_video_select(self, layout: QVBoxLayout):
        video_layout = QHBoxLayout()
        video_layout.addWidget(QLabel("选择视频文件:"))
        self.video_entry = QLineEdit()
        video_browse_btn = QPushButton("浏览")
        video_browse_btn.clicked.connect(self.select_video)
        video_layout.addWidget(self.video_entry)
        video_layout.addWidget(video_browse_btn)
        layout.addLayout(video_layout)

    def _setup_left_save_path(self, layout: QVBoxLayout):
        save_layout = QHBoxLayout()
        save_layout.addWidget(QLabel("截图保存路径:"))
        self.save_path_entry = QLineEdit()
        save_browse_btn = QPushButton("浏览")
        save_browse_btn.clicked.connect(self.select_save_path)
        save_layout.addWidget(self.save_path_entry)
        save_layout.addWidget(save_browse_btn)
        layout.addLayout(save_layout)

    def _setup_left_classes(self, layout: QVBoxLayout):
        classes_group = QGroupBox("选择目标类别")
        classes_layout = QVBoxLayout()
        btn_layout = QHBoxLayout()
        select_all_btn = QPushButton("全选")
        select_all_btn.clicked.connect(self.select_all_classes)
        deselect_btn = QPushButton("取消已选")
        deselect_btn.clicked.connect(self.deselect_all_classes)
        btn_layout.addWidget(select_all_btn)
        btn_layout.addWidget(deselect_btn)
        classes_layout.addLayout(btn_layout)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_content = QWidget()
        grid_layout = QGridLayout(scroll_content)
        self.class_checkboxes = []
        default_selected = {'person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck'}
        for i, (idx, name) in enumerate(self.class_names.items()):
            display = COCO_CLASS_MAPPING.get(name, name)
            cb = QCheckBox(display)
            cb.setChecked(name in default_selected)
            self.class_checkboxes.append(cb)
            row, col = divmod(i, 5)
            grid_layout.addWidget(cb, row, col)
        scroll_area.setWidget(scroll_content)
        classes_layout.addWidget(scroll_area)
        classes_group.setLayout(classes_layout)
        layout.addWidget(classes_group)

    def _setup_left_options(self, layout: QVBoxLayout):
        options_group = QGroupBox("处理选项")
        options_layout = QGridLayout()
        options_layout.addWidget(QLabel("跳帧数:"), 0, 0)
        self.speed_entry = QLineEdit("23")
        options_layout.addWidget(self.speed_entry, 0, 1)
        options_layout.addWidget(QLabel("(1=逐帧，值越大越快)"), 0, 2)
        options_layout.addWidget(QLabel("置信度阈值:"), 1, 0)
        self.confidence_entry = QLineEdit("0.1")
        options_layout.addWidget(self.confidence_entry, 1, 1)
        options_layout.addWidget(QLabel("(0.0-1.0)"), 1, 2)

        self.only_moving_var = QCheckBox("只对移动目标截图")
        self.only_moving_var.setChecked(True)
        self.annotate_var = QCheckBox("在截图中标注目标")
        self.annotate_var.setChecked(True)
        options_layout.addWidget(self.only_moving_var, 2, 0)
        options_layout.addWidget(self.annotate_var, 2, 1)

        # ===== 检测区域（矩形裁剪）- 输入端放大 =====
        crop_layout = QHBoxLayout()
        self.crop_button = QPushButton("设置检测区域")
        self.crop_button.setToolTip("裁剪画面局部送入模型，提升小目标检测率\n"
                                   "⚠️ 检测区域必须大于待检测目标")
        self.crop_button.clicked.connect(self.select_crop_rect)
        self.crop_label = QLabel("未设置(全图检测)")
        self.crop_label.setStyleSheet("color: gray;")
        crop_layout.addWidget(self.crop_button)
        crop_layout.addWidget(self.crop_label)
        crop_layout.addStretch(1)
        options_layout.addLayout(crop_layout, 3, 0)

        # ===== 更多设置（set.ini）- 与下方"开启实时预览"按钮同列对齐 =====
        settings_layout = QHBoxLayout()
        self.more_settings_button = QPushButton("更多参数设置")
        self.more_settings_button.setToolTip("修改 set.ini 高级参数（模型路径、NMS、推理尺寸、批大小、移动/跟踪阈值）\n"
                                             "确认保存后立即生效，无需重启程序")
        self.more_settings_button.clicked.connect(self.open_settings_dialog)
        settings_layout.addWidget(self.more_settings_button)
        settings_layout.addStretch(1)
        options_layout.addLayout(settings_layout, 3, 1)

        # ===== 关注区域 ROI（多边形）- 输出端过滤 =====
        roi_layout = QHBoxLayout()
        self.roi_button = QPushButton("选取关注区域")
        self.roi_button.setToolTip("只保留中心点在 ROI 多边形内的检测结果\n"
                                  "用于排除边缘干扰、不规则区域过滤")
        self.roi_button.clicked.connect(self.select_roi)
        self.roi_label = QLabel("未选取关注区域")
        self.roi_label.setStyleSheet("color: gray;")
        roi_layout.addWidget(self.roi_button)
        roi_layout.addWidget(self.roi_label)
        roi_layout.addStretch(1)
        options_layout.addLayout(roi_layout, 4, 0)

        preview_layout = QHBoxLayout()
        self.preview_button = QPushButton("开启实时预览")
        self.preview_button.clicked.connect(self.toggle_preview)
        self.preview_status = QLabel("预览：关闭")
        self.preview_status.setStyleSheet("color: gray;")
        preview_layout.addWidget(self.preview_button)
        preview_layout.addWidget(self.preview_status)
        preview_layout.addStretch(1)
        options_layout.addLayout(preview_layout, 4, 1)

        # 统一按钮宽度，保证两列按钮左右边缘对齐
        for btn in (self.crop_button, self.roi_button, self.more_settings_button, self.preview_button):
            btn.setMinimumWidth(120)

        options_group.setLayout(options_layout)
        layout.addWidget(options_group)

    def _setup_left_controls(self, layout: QVBoxLayout):
        ctrl_layout = QHBoxLayout()
        self.start_button = QPushButton("开始处理")
        self.start_button.setEnabled(False)
        self.start_button.clicked.connect(self.start_processing)
        self.pause_button = QPushButton("暂停处理")
        self.pause_button.clicked.connect(self.pause_processing)
        self.pause_button.setEnabled(False)
        self.stop_button = QPushButton("停止处理")
        self.stop_button.clicked.connect(self.stop_processing)
        self.stop_button.setEnabled(False)
        ctrl_layout.addWidget(self.start_button)
        ctrl_layout.addWidget(self.pause_button)
        ctrl_layout.addWidget(self.stop_button)
        layout.addLayout(ctrl_layout)

    def _setup_left_stats(self, layout: QVBoxLayout):
        stats_group = QGroupBox("实时统计")
        stats_layout = QVBoxLayout()
        self.fps_label = QLabel("FPS(每秒处理帧数): 0.0")
        self.targets_label = QLabel("截图总数（未去重）: 0")
        self.gpu_label = QLabel("已用 GPU 显存：N/A")
        stats_layout.addWidget(self.fps_label)
        stats_layout.addWidget(self.targets_label)
        stats_layout.addWidget(self.gpu_label)
        stats_group.setLayout(stats_layout)
        layout.addWidget(stats_group)

    def _setup_right_status(self, layout: QVBoxLayout):
        self.status_label = QLabel("模型加载中...（首次启动约需 10-30 秒）")
        self.status_label.setStyleSheet("color: #666; font-weight: bold;")
        layout.addWidget(self.status_label)
        self.progress_bar = QProgressBar()
        layout.addWidget(self.progress_bar)

    def _setup_right_log(self, layout: QVBoxLayout):
        log_group = QGroupBox("处理日志")
        log_group.setFixedHeight(150)
        log_layout = QVBoxLayout(log_group)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        log_layout.addWidget(self.log_text)
        layout.addWidget(log_group)

    def _setup_right_preview(self, layout: QVBoxLayout):
        preview_group = QGroupBox("实时预览（青色=检测区域 绿色=关注区域ROI）")
        preview_layout = QVBoxLayout(preview_group)
        self.preview_label = QLabel("无实时预览画面")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(600, 400)
        self.preview_label.setStyleSheet("background-color: black; color: white;")
        preview_layout.addWidget(self.preview_label)
        layout.addWidget(preview_group, stretch=1)

    # ===================== UI 更新槽函数 =====================
    @Slot(str)
    def _update_log_ui(self, message: str):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        formatted = f"[{timestamp}] {message}"
        print(formatted)
        try:
            with open(self.log_file_path, "a", encoding="utf-8") as f:
                f.write(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")
        except Exception: pass
        if hasattr(self, 'log_text'):
            self.log_text.append(formatted)
            self.log_text.verticalScrollBar().setValue(self.log_text.verticalScrollBar().maximum())

    @Slot(str)
    def _update_status_ui(self, text: str):
        if hasattr(self, 'status_label'): self.status_label.setText(text)

    @Slot(bool, bool, bool)
    def _update_button_state_ui(self, start_enabled: bool, pause_enabled: bool, stop_enabled: bool):
        if hasattr(self, 'start_button'): self.start_button.setEnabled(start_enabled)
        if hasattr(self, 'pause_button'): self.pause_button.setEnabled(pause_enabled)
        if hasattr(self, 'stop_button'): self.stop_button.setEnabled(stop_enabled)

    def log_message(self, message: str): self.log_signal.emit(message)
    def update_status(self, text: str): self.status_signal.emit(text)

    # ===================== 后台工作线程 =====================
    def _save_worker(self):
        """后台线程：从队列中获取图像并保存到磁盘，避免阻塞主处理流程"""
        while True:
            try:
                task = self.save_queue.get()
                if task is None: break
                image, save_path = task
                ext = os.path.splitext(save_path)[1]
                if not ext: ext = '.jpg'
                ret, buffer = cv2.imencode(ext, image)
                if ret:
                    with open(save_path, 'wb') as f: f.write(buffer)
                else: print(f"[Worker Error] 图像编码失败：{save_path}")
            except Exception as e: print(f"[Worker Error] 保存截图失败：{e}")
            finally:
                try: self.save_queue.task_done()
                except ValueError: pass

    def launch_result_viewer(self, task_file_path: str):
        """启动外部结果查看器"""
        try:
            base_dir = get_base_path()
            is_compiled = getattr(sys, 'frozen', False) or "__compiled__" in globals() or "__compiled__" in dir()
            if is_compiled:
                viewer_exe = base_dir / VIEWER_EXE_NAME
                if not viewer_exe.exists():
                    QMessageBox.critical(self, "错误", f"未找到 {VIEWER_EXE_NAME}！")
                    return
                cmd = [str(viewer_exe), "--task", task_file_path]
            else:
                viewer_py = base_dir / "View_results.py"
                if not viewer_py.exists():
                    QMessageBox.critical(self, "错误", f"未找到 View_results.py！")
                    return
                cmd = [sys.executable, str(viewer_py), "--task", task_file_path]
            subprocess.Popen(cmd)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"无法启动结果查看器：\n{str(e)}")

    # ===================== 配置与模型加载 =====================
    def load_configuration(self):
        """读取或创建 set.ini 配置文件"""
        config = configparser.ConfigParser()
        config_path = get_base_path() / CONFIG_FILE_NAME
        if not config_path.exists():
            config['Settings'] = {
                'model_path': DEFAULT_MODEL_PATH, 'nms_iou_threshold': str(DEFAULT_NMS_IOU_THRESHOLD),
                'inference_size': str(DEFAULT_INFERENCE_SIZE), 'batch_size': str(DEFAULT_BATCH_SIZE),
                'movement_relative_threshold': str(DEFAULT_MOVEMENT_RELATIVE_THRESHOLD),
                'movement_stable_seconds': str(DEFAULT_MOVEMENT_STABLE_SECONDS),
                'track_iou_threshold': str(DEFAULT_TRACK_IOU_THRESHOLD),
                'track_dist_ratio': str(DEFAULT_TRACK_DIST_RATIO)
            }
            try:
                with open(config_path, 'w', encoding='utf-8') as f: config.write(f)
                self.log_message(f"已创建默认配置文件 {config_path}")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"无法创建配置文件：{e}")
                return False
        else:
            config.read(config_path, encoding='utf-8')

        self.MODEL_PATH = config.get('Settings', 'model_path', fallback=DEFAULT_MODEL_PATH)
        try: self.NMS_IOU_THRESHOLD = max(0.0, min(1.0, float(config.get('Settings', 'nms_iou_threshold', fallback=str(DEFAULT_NMS_IOU_THRESHOLD)))))
        except ValueError: self.NMS_IOU_THRESHOLD = DEFAULT_NMS_IOU_THRESHOLD
        try: self.INFERENCE_SIZE = max(320, min(1280, int(config.get('Settings', 'inference_size', fallback=str(DEFAULT_INFERENCE_SIZE)))))
        except ValueError: self.INFERENCE_SIZE = DEFAULT_INFERENCE_SIZE
        try: self.BATCH_SIZE = max(1, int(config.get('Settings', 'batch_size', fallback=str(DEFAULT_BATCH_SIZE))))
        except ValueError: self.BATCH_SIZE = DEFAULT_BATCH_SIZE
        try: self.MOVEMENT_RELATIVE_THRESHOLD = float(config.get('Settings', 'movement_relative_threshold', fallback=str(DEFAULT_MOVEMENT_RELATIVE_THRESHOLD)))
        except ValueError: self.MOVEMENT_RELATIVE_THRESHOLD = DEFAULT_MOVEMENT_RELATIVE_THRESHOLD
        try: self.MOVEMENT_STABLE_SECONDS = float(config.get('Settings', 'movement_stable_seconds', fallback=str(DEFAULT_MOVEMENT_STABLE_SECONDS)))
        except ValueError: self.MOVEMENT_STABLE_SECONDS = DEFAULT_MOVEMENT_STABLE_SECONDS
        try: self.TRACK_IOU_THRESHOLD = float(config.get('Settings', 'track_iou_threshold', fallback=str(DEFAULT_TRACK_IOU_THRESHOLD)))
        except ValueError: self.TRACK_IOU_THRESHOLD = DEFAULT_TRACK_IOU_THRESHOLD
        try: self.TRACK_DIST_RATIO = float(config.get('Settings', 'track_dist_ratio', fallback=str(DEFAULT_TRACK_DIST_RATIO)))
        except ValueError: self.TRACK_DIST_RATIO = DEFAULT_TRACK_DIST_RATIO
        self.log_message(f"配置文件读取成功")
        return True

    def load_model(self) -> bool:
        """加载 YOLO 模型，检测 CUDA 环境并初始化 GPU 监控"""
        global ULTRALYTICS_AVAILABLE
        if ULTRALYTICS_AVAILABLE is None:
            try:
                import torch
                from ultralytics import YOLO
                ULTRALYTICS_AVAILABLE = True
                self.torch = torch
            except ImportError as e:
                ULTRALYTICS_AVAILABLE = False
                self.log_message(f"导入失败：{e}")
                return False
        if not ULTRALYTICS_AVAILABLE: return False

        self.force_cpu_mode = False
        if self.torch.cuda.is_available():
            try:
                major, minor = self.torch.cuda.get_device_capability(0)
                gpu_name = self.torch.cuda.get_device_name(0)
                total_vram_gb = self.torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                self.log_message(f"GPU 型号：{gpu_name} | 显存：{total_vram_gb:.1f} GB | 架构指令集版本：{major}.{minor}")
                if major < 5:
                    self.log_message(f"GPU 架构过低，强制使用 CPU")
                    self.force_cpu_mode = True
                else:
                    self.log_message(f"CUDA 环境检测正常，将使用 GPU 模式 | 编译版本：{self.torch.version.cuda}")
                    if PYNVML_AVAILABLE and not self._nvml_initialized:
                        try:
                            pynvml.nvmlInit()
                            self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                            self._nvml_initialized = True
                            self.log_message("GPU 显存监控已启用")
                        except Exception as e:
                            self.log_message(f"GPU 监控初始化失败：{e}")
            except Exception as e:
                self.log_message(f"CUDA 初始化失败：{e}，彻底回退 CPU 模式")
                self.force_cpu_mode = True
        else:
            self.log_message(f"未检测到 CUDA 显卡，使用 CPU 模式")
            self.force_cpu_mode = True

        try:
            if not os.path.exists(self.MODEL_PATH):
                self.log_message(f"模型文件不存在：{self.MODEL_PATH}")
                return False
            from ultralytics import YOLO
            device = 'cpu' if self.force_cpu_mode else 'cuda'
            self.model = YOLO(self.MODEL_PATH)
            self.log_message(f"模型【{os.path.basename(self.MODEL_PATH)}】加载成功 | 运行环境：{device.upper()}")
            return True
        except Exception as e:
            self.log_message(f"模型加载失败：{e}")
            return False

    def _auto_adjust_batch_size(self):
        """根据硬件环境自动调整 Batch Size"""
        if not hasattr(self, 'torch') or not self.torch.cuda.is_available() or self.force_cpu_mode:
            self.log_message("使用 CPU 推理，batch_size 强制设为 1")
            self.BATCH_SIZE = 1
            return
        self.log_message(f"使用配置 batch_size，设置为 {self.BATCH_SIZE}")

    # ===================== UI 交互事件 =====================
    def select_video(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "选择视频文件", "",
            "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm *.mpeg *.mpg *.m1v *.m2v *.vob *.ts *.m2ts *.mts *.ps);;所有文件 (*.*)")
        if paths:
            self.file_paths = list(paths)
            display = ", ".join(paths[:2]) + f", ... (+{len(paths) - 2})" if len(paths) > 3 else ", ".join(paths)
            self.video_entry.setText(display)
            self.log_message(f"已选择 {len(self.file_paths)} 个视频文件")

    def select_save_path(self):
        folder = QFileDialog.getExistingDirectory(self, "选择保存文件夹")
        if folder:
            self.save_folder = folder
            self.save_path_entry.setText(folder)
            try:
                test = os.path.join(folder, "test.tmp")
                open(test, 'w').close()
                os.remove(test)
                self.log_message("路径验证：具有写入权限，支持中文路径")
            except Exception as e:
                QMessageBox.warning(self, "权限警告", f"保存路径可能有问题：{e}")

    def select_all_classes(self):
        for cb in self.class_checkboxes: cb.setChecked(True)

    def deselect_all_classes(self):
        for cb in self.class_checkboxes: cb.setChecked(False)

    def toggle_preview(self):
        if not self.file_paths:
            self.log_message("请先选择视频文件")
            return
        if self._preview_active:
            self._preview_active = False
            self.preview_button.setText("开启实时预览")
            self.preview_status.setText("预览：关闭")
            self.preview_status.setStyleSheet("color: gray;")
            self.preview_label.setText("预览已关闭")
            self.preview_timer.stop()
        else:
            self._preview_active = True
            self.preview_button.setText("关闭实时预览")
            self.preview_status.setText("预览：开启")
            self.preview_status.setStyleSheet("color: orange;")
            self.preview_timer.start(100)

    def _update_preview_display(self):
        """从队列获取最新帧并绘制到预览 Label 上，同时绘制检测区域和 ROI"""
        if not self._preview_active: return
        try:
            item = None
            while True:
                try: item = self._preview_queue.get_nowait()
                except queue.Empty: break
            if item is None: return
            if isinstance(item, tuple) and len(item) == 3:
                frame, frame_idx, annotate_info = item
                if frame is not None:
                    frame_copy = frame.copy()

                    # ===== 绘制检测区域（青色矩形）=====
                    if self.crop_rect is not None:
                        x1, y1, x2, y2 = self.crop_rect
                        cv2.rectangle(frame_copy, (x1, y1), (x2, y2), (255, 255, 0), 2)
                        cv2.putText(frame_copy, "Detection Zone", (x1, y1 - 8),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

                    # ===== 绘制关注区域 ROI（绿色多边形）=====
                    if self.roi is not None:
                        cv2.polylines(frame_copy, [self.roi], isClosed=True, color=(0, 255, 0), thickness=2)

                    # 绘制检测框和状态
                    for (x1, y1, x2, y2, class_display, score, is_saved) in annotate_info:
                        color = (0, 0, 255) if is_saved else (150, 150, 150)
                        cv2.rectangle(frame_copy, (x1, y1), (x2, y2), color, 2)
                        class_en = self.CHINESE_TO_ENGLISH.get(class_display, class_display)
                        text = f"{class_en} {score:.2f}"
                        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                        text_x, text_y = x1, (y1 - 10 if y1 - 10 > 0 else y1 + text_h + 10)
                        bg_color = (0, 0, 255) if is_saved else (100, 100, 100)
                        cv2.rectangle(frame_copy, (text_x, text_y - text_h - 2), (text_x + text_w + 2, text_y + 2), bg_color, -1)
                        cv2.putText(frame_copy, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                    qimg = cv2_to_qimage(frame_copy)
                    pixmap = QPixmap.fromImage(qimg)
                    if not pixmap.isNull():
                        self.preview_label.setPixmap(pixmap.scaled(self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        except Exception as e: self.log_message(f"[预览错误] {e}")

    # ===================== 检测区域（矩形裁剪）相关方法 =====================
    def select_crop_rect(self):
        """打开检测区域选择对话框"""
        if not self.file_paths:
            self.log_message("错误：请先选择视频文件")
            return
        frame, backend = read_first_frame(self.file_paths[0])
        if frame is None:
            self.log_message("错误：无法读取视频有效首帧")
            return
        self.log_message(f"检测区域首帧读取成功（后端: {backend}）")

        dialog = CropRectDialog(self, frame)
        if dialog.exec():
            rect = dialog.get_crop_rect()
            if rect:
                self.crop_rect = rect
                x1, y1, x2, y2 = rect
                self.crop_label.setText(f"已设置: [{x1},{y1}]-[{x2},{y2}]")
                self.crop_label.setStyleSheet("color: cyan; font-weight: bold;")
                self.crop_button.setText("取消检测区域")
                try: self.crop_button.clicked.disconnect()
                except: pass
                self.crop_button.clicked.connect(self.cancel_crop_rect)
                self.log_message(f"已设置检测区域: {rect}，将局部放大送入模型，小目标检测率将提升！")
                self.log_message(f"   ⚠️ 请确保检测区域内包含完整的待检测目标")
            else:
                QMessageBox.warning(self, "无效", "检测区域太小（至少 100x100 像素）")
        else:
            self.log_message("检测区域选择已取消")

    def cancel_crop_rect(self):
        """取消检测区域"""
        self.crop_rect = None
        self.crop_label.setText("未设置(全图检测)")
        self.crop_label.setStyleSheet("color: gray;")
        self.crop_button.setText("设置检测区域")
        try: self.crop_button.clicked.disconnect()
        except: pass
        self.crop_button.clicked.connect(self.select_crop_rect)
        self.log_message("已取消检测区域，恢复全图检测")

    # ===================== 更多设置 (set.ini) 相关方法 =====================
    def open_settings_dialog(self):
        """打开 set.ini 参数修改对话框：确认则写入文件并热加载生效，取消则保持原参数"""
        current = {
            'model_path': self.MODEL_PATH,
            'nms_iou_threshold': self.NMS_IOU_THRESHOLD,
            'inference_size': self.INFERENCE_SIZE,
            'batch_size': self.BATCH_SIZE,
            'movement_relative_threshold': self.MOVEMENT_RELATIVE_THRESHOLD,
            'movement_stable_seconds': self.MOVEMENT_STABLE_SECONDS,
            'track_iou_threshold': self.TRACK_IOU_THRESHOLD,
            'track_dist_ratio': self.TRACK_DIST_RATIO,
        }
        # 处理/模型加载进行中（开始按钮被禁用）时不允许改模型路径，避免运行中换模型
        allow_model_change = self.start_button.isEnabled()
        dialog = SettingsDialog(self, current, allow_model_change=allow_model_change)
        if not dialog.exec():
            self.log_message("已取消更多设置，参数保持不变")
            return
        values = dialog.get_values()
        if values is None: return

        old_model_path = self.MODEL_PATH
        config = configparser.ConfigParser()
        config_path = get_base_path() / CONFIG_FILE_NAME
        if config_path.exists():
            try: config.read(config_path, encoding='utf-8')
            except Exception: pass
        if not config.has_section('Settings'): config.add_section('Settings')
        for key, value in values.items(): config.set('Settings', key, str(value))
        try:
            with open(config_path, 'w', encoding='utf-8') as f: config.write(f)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"无法保存配置文件：\n{e}")
            return

        # 重新读入运行参数：推理循环每帧/每批实时读取这些属性，立即生效
        self.load_configuration()
        self.log_message("set.ini 已保存，参数立即生效（无需重启程序）")

        if self.MODEL_PATH != old_model_path:
            self._model_loaded = False
            self.log_message("模型路径已变更，正在重新加载模型...")
            self.start_model_loading()

    # ===================== 关注区域 ROI 相关方法 =====================
    def select_roi(self):
        if not self.file_paths:
            self.log_message("错误：请先选择视频文件")
            return
        frame, backend = read_first_frame(self.file_paths[0])
        if frame is None:
            self.log_message("错误：无法读取视频有效首帧")
            return
        
        # 传入 crop_rect 用于显示检测区域参考
        dialog = ROIDialog(self, frame, crop_rect=self.crop_rect)
        
        if dialog.exec():
            roi = dialog.get_roi()
            if roi is not None and len(roi) >= 3:
                area = cv2.contourArea(roi)
                if area > 1.0:
                    self.roi = roi
                    self.roi_label.setText("关注区域已设置")
                    self.roi_label.setStyleSheet("color: orange;")
                    self.roi_button.setText("取消关注区域")
                    try: self.roi_button.clicked.disconnect()
                    except: pass
                    self.roi_button.clicked.connect(self.cancel_roi)
                    self.log_message(f"成功设置 ROI，面积：{area:.1f} 像素")
        else: 
            self.log_message("ROI 选择已取消")

    def cancel_roi(self):
        self.roi = None
        self.roi_label.setText("未选取关注区域")
        self.roi_label.setStyleSheet("color: gray;")
        self.roi_button.setText("选取关注区域")
        try: self.roi_button.clicked.disconnect()
        except: pass
        self.roi_button.clicked.connect(self.select_roi)
        self.log_message("已取消关注区域")

    # ===================== 核心跟踪与状态判断逻辑 =====================
    def _box_iou_simple(self, box1, box2) -> float:
        """计算两个边界框的 IoU"""
        x1, y1, x2, y2 = box1
        x1_p, y1_p, x2_p, y2_p = box2
        inter_x1, inter_y1 = max(x1, x1_p), max(y1, y1_p)
        inter_x2, inter_y2 = min(x2, x2_p), min(y2, y2_p)
        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1: return 0.0
        inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
        area1, area2 = (x2 - x1) * (y2 - y1), (x2_p - x1_p) * (y2_p - y1_p)
        union_area = area1 + area2 - inter_area
        return inter_area / union_area if union_area > 0 else 0.0

    def _is_point_in_roi(self, x, y) -> bool:
        """判断目标中心点是否在 ROI 多边形内"""
        if self.roi is None: return True
        try:
            pt = (int(round(x)), int(round(y)))
            return cv2.pointPolygonTest(self.roi, pt, measureDist=False) >= 0
        except Exception: return True

    def _match_tracks(self, current_boxes, prev_tracks, current_frame_idx, video_fps, skip_frames):
        """
        简易目标跟踪算法：
        1. 优先使用 IoU 匹配相邻帧的目标。
        2. 若 IoU 匹配失败，则使用中心点距离匹配（考虑跳帧带来的位移）。
        3. 为未匹配的新目标分配新的 Track ID。
        """
        MAX_FRAME_GAP = int(self.MOVEMENT_STABLE_SECONDS * video_fps) + 10
        expired_tids = [tid for tid, data in prev_tracks.items() if current_frame_idx - data.get('last_frame', 0) > MAX_FRAME_GAP]
        for tid in expired_tids: del prev_tracks[tid]

        assigned_tids = set()
        iou_matches = {}

        for i, box in enumerate(current_boxes):
            best_iou, best_tid = 0, None
            for tid, data in prev_tracks.items():
                if tid in assigned_tids: continue
                iou = self._box_iou_simple(box, data['box'])
                if iou > best_iou: best_iou, best_tid = iou, tid
            if best_iou >= self.TRACK_IOU_THRESHOLD and best_tid is not None:
                iou_matches[i] = (best_tid, best_iou)
                assigned_tids.add(best_tid)

        for i, box in enumerate(current_boxes):
            if i in iou_matches: continue
            cx_curr, cy_curr = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            best_dist, best_tid = float('inf'), None
            w, h = box[2] - box[0], box[3] - box[1]
            diag = (w**2 + h**2)**0.5
            max_allowed_dist = max(diag * skip_frames * self.TRACK_DIST_RATIO, 50.0)
            for tid, data in prev_tracks.items():
                if tid in assigned_tids: continue
                hist_box = data['box']
                cx_hist, cy_hist = (hist_box[0] + hist_box[2]) / 2, (hist_box[1] + hist_box[3]) / 2
                dist = ((cx_curr - cx_hist)**2 + (cy_curr - cy_hist)**2)**0.5
                if dist < max_allowed_dist and dist < best_dist: best_dist, best_tid = dist, tid
            if best_tid is not None:
                iou_matches[i] = (best_tid, 0.0)
                assigned_tids.add(best_tid)

        results = []
        for i, box in enumerate(current_boxes):
            if i in iou_matches:
                tid, _ = iou_matches[i]
                results.append((box, tid, False))
            else:
                new_tid = f"track_f{current_frame_idx}_{len(results)}"
                results.append((box, new_tid, True))
        return results

    def _is_target_moving_enhanced(self, track_id, current_box, current_frame_idx, prev_tracks) -> bool:
        """判断目标是否发生了实质性移动（相对于自身宽高的比例）"""
        prev_data = prev_tracks.get(track_id)
        if prev_data is None: return True
        last_cx, last_cy = prev_data.get('last_cx'), prev_data.get('last_cy')
        last_frame = prev_data.get('last_frame', current_frame_idx)
        if last_cx is None or last_cy is None: return True
        frame_diff = current_frame_idx - last_frame
        if frame_diff <= 0: return False
        cx2, cy2 = (current_box[0] + current_box[2]) / 2, (current_box[1] + current_box[3]) / 2
        dx, dy = abs(cx2 - last_cx), abs(cy2 - last_cy)
        w, h = (current_box[2] - current_box[0]) + 1e-6, (current_box[3] - current_box[1]) + 1e-6
        rel_dx, rel_dy = dx / w, dy / h
        return rel_dx > self.MOVEMENT_RELATIVE_THRESHOLD or rel_dy > self.MOVEMENT_RELATIVE_THRESHOLD

    # ===================== 处理流程控制 =====================
    def start_processing(self):
        if not self.file_paths: self.log_message("错误：未选择视频文件"); return
        if not self.save_folder: self.log_message("错误：未选择保存路径"); return
        try:
            test = os.path.join(self.save_folder, "test.tmp")
            open(test, 'w').close(); os.remove(test)
            os.makedirs(self.save_folder, exist_ok=True)
        except Exception as e:
            QMessageBox.critical(self, "路径错误", f"保存路径不可写：{e}"); return

        selected = [self.class_names[i] for i, cb in enumerate(self.class_checkboxes) if cb.isChecked()]
        if not selected: self.log_message("错误：未选择任何目标类"); return

        try: skip_frames = max(1, min(64, int(self.speed_entry.text())))
        except ValueError: skip_frames = 1
        try: conf = max(0.0, min(1.0, float(self.confidence_entry.text())))
        except ValueError: conf = 0.1

        only_moving = self.only_moving_var.isChecked()
        annotate = self.annotate_var.isChecked()

        self._auto_adjust_batch_size()
        self.paused = False; self.stopped = False
        self._processing_finished_normally = False
        self._current_run_id += 1
        current_run_id = self._current_run_id

        with self._paths_lock: self._generated_screenshot_paths.clear()
        self.button_state_signal.emit(False, True, True)
        self.log_message("开始处理...")

        threading.Thread(target=self.process_videos, args=(
            self.file_paths, self.save_folder, selected, skip_frames, only_moving, annotate, conf, current_run_id
        ), daemon=True).start()

    def pause_processing(self):
        self.paused = not self.paused
        if self.paused:
            self.pause_button.setText("继续处理")
            self.log_message("处理已暂停"); self.update_status("处理已暂停...")
        else:
            self.pause_button.setText("暂停处理")
            self.log_message("处理已继续"); self.update_status("处理中...")

    def stop_processing(self):
        if not self.stopped:
            self.stopped = True; self.paused = False
            self.log_message("正在停止处理..."); self.update_status("正在停止...")
            while not self.save_queue.empty():
                try: self.save_queue.get_nowait(); self.save_queue.task_done()
                except: break
            self.button_state_signal.emit(True, False, False)

    def process_videos(self, file_paths, save_folder, selected_classes, skip_frames, only_moving, annotate_objects, confidence_threshold, current_run_id):
        """核心视频处理主循环"""
        try:
            total_files = len(file_paths)
            self._total_files = total_files
            for file_idx, file_path in enumerate(file_paths):
                if self.stopped or current_run_id != self._current_run_id: break
                self._processing_file_index = file_idx
                self.current_frame = 0

                video_info = {'total_frames': 0, 'orig_w': 0, 'orig_h': 0}
                video_fps = 25.0
                if PYAV_AVAILABLE:
                    try:
                        c = av.open(file_path)
                        st = c.streams.video[0]
                        video_info['orig_w'] = int(st.codec_context.width or 0)
                        video_info['orig_h'] = int(st.codec_context.height or 0)
                        video_info['total_frames'] = int(st.frames or 0)
                        try:
                            if st.average_rate: video_fps = float(st.average_rate)
                            elif st.guessed_rate: video_fps = float(st.guessed_rate)
                        except Exception: pass
                        if video_info['total_frames'] <= 0 and c.duration:
                            fps = float(st.average_rate or st.guessed_rate or 25.0)
                            video_info['total_frames'] = int((c.duration / 1000000) * fps)
                        c.close()
                    except Exception as e: self.log_message(f"[Info] PyAV 获取信息失败: {e}")

                if video_info['orig_w'] == 0 or video_info['orig_h'] == 0:
                    cap_probe = cv2.VideoCapture(file_path, cv2.CAP_FFMPEG)
                    if cap_probe.isOpened():
                        video_info['orig_w'] = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
                        video_info['orig_h'] = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        if video_info['total_frames'] <= 0: video_info['total_frames'] = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT))
                        fps_cv = cap_probe.get(cv2.CAP_PROP_FPS)
                        if fps_cv > 0: video_fps = float(fps_cv)
                    cap_probe.release()

                if video_info['orig_w'] == 0 or video_info['orig_h'] == 0:
                    first_frame, _ = read_first_frame(file_path)
                    if first_frame is not None:
                        video_info['orig_h'], video_info['orig_w'] = first_frame.shape[:2]
                    else:
                        video_info['orig_w'], video_info['orig_h'] = 1920, 1080

                self.total_frames = video_info['total_frames']
                self._progress_total = video_info['total_frames'] if video_info['total_frames'] > 0 else 1
                prev_tracks = {}

                frame_queue = queue.Queue(maxsize=10)

                def read_frames():
                    frame_idx = 0
                    preheat_done = False
                    used_backend = None
                    try:
                        if PYAV_AVAILABLE:
                            try:
                                self.log_message(f"[ReadThread] 启动 PyAV 解码: {os.path.basename(file_path)}")
                                container = av.open(file_path)
                                stream = container.streams.video[0]
                                stream.thread_type = get_thread_type(stream)
                                is_hevc = 'hevc' in stream.codec_context.codec.name.lower() or 'h265' in stream.codec_context.codec.name.lower()
                                preheat_target = 15 if is_hevc else 0
                                for f in pyav_frames(container, stream):
                                    if self.stopped or current_run_id != self._current_run_id: break
                                    while self.paused and not self.stopped: time.sleep(0.01)
                                    frame_idx += 1
                                    arr = safe_to_bgr(f)
                                    if arr is None: continue
                                    if not preheat_done:
                                        if frame_idx <= preheat_target: continue
                                        preheat_done = True
                                    if (frame_idx - 1) % skip_frames == 0:
                                        self.current_frame = frame_idx
                                        while not self.stopped and current_run_id == self._current_run_id:
                                            try:
                                                frame_queue.put((arr.copy(), frame_idx), timeout=0.5)
                                                break
                                            except queue.Full: continue
                                container.close()
                                used_backend = "PyAV"
                            except Exception as pyav_err:
                                self.log_message(f"[ReadThread] PyAV 异常: {pyav_err}")
                                try: container.close()
                                except: pass
                                frame_idx = 0; preheat_done = False

                        if used_backend is None:
                            self.log_message(f"[ReadThread] 启动 OpenCV 解码")
                            cap = cv2.VideoCapture(file_path, cv2.CAP_FFMPEG)
                            if not cap.isOpened(): return
                            while cap.isOpened() and not self.stopped:
                                while self.paused and not self.stopped: time.sleep(0.01)
                                if self.stopped or current_run_id != self._current_run_id: break
                                ret = cap.grab()
                                if not ret: continue
                                ret, frame = cap.retrieve()
                                if not ret or frame is None: continue
                                frame_idx += 1
                                if (frame_idx - 1) % skip_frames == 0:
                                    self.current_frame = frame_idx
                                    while not self.stopped and current_run_id == self._current_run_id:
                                        try:
                                            frame_queue.put((frame.copy(), frame_idx), timeout=0.5)
                                            break
                                        except queue.Full: continue
                            cap.release()
                            used_backend = "OpenCV"
                    except Exception as global_err:
                        self.log_message(f"[ReadThread] 全局错误: {global_err}")
                    finally:
                        try: frame_queue.put(None, timeout=2)
                        except queue.Full: pass

                reader_thread = threading.Thread(target=read_frames, daemon=True)
                reader_thread.start()

                batch_original_frames = []
                batch_frame_counts = []
                last_inference_time = time.time()

                while True:
                    if self.stopped or current_run_id != self._current_run_id: break
                    while self.paused and not self.stopped: time.sleep(0.05)
                    try:
                        item = frame_queue.get(timeout=2)
                        if item is None: break
                    except queue.Empty:
                        if not reader_thread.is_alive(): break
                        continue

                    orig_frame, frame_count = item
                    batch_original_frames.append(orig_frame)
                    batch_frame_counts.append(frame_count)
                    self._progress_current = frame_count

                    if len(batch_original_frames) >= self.BATCH_SIZE:
                        self._run_batch_inference_optimized(
                            batch_original_frames, batch_frame_counts, selected_classes, only_moving, annotate_objects,
                            confidence_threshold, video_info['orig_w'], video_info['orig_h'],
                            save_folder, file_path, prev_tracks, video_fps, skip_frames
                        )
                        current_time = time.time()
                        if current_time > last_inference_time:
                            with self._stats_lock:
                                self.stats['fps'] = len(batch_frame_counts) / (current_time - last_inference_time)
                            last_inference_time = current_time
                        batch_original_frames.clear()
                        batch_frame_counts.clear()

                if batch_original_frames:
                    self._run_batch_inference_optimized(
                        batch_original_frames, batch_frame_counts, selected_classes, only_moving, annotate_objects,
                        confidence_threshold, video_info['orig_w'], video_info['orig_h'],
                        save_folder, file_path, prev_tracks, video_fps, skip_frames
                    )
                reader_thread.join(timeout=5)

        except Exception as e:
            self.log_message(f"处理出错：{e}\n{traceback.format_exc()}")
        finally:
            if current_run_id == self._current_run_id:
                self.button_state_signal.emit(True, False, False)
                task_file = self._generate_task_summary_file()
                if self.stopped:
                    self.update_status("处理已停止"); self.log_message("处理已停止")
                else:
                    self._processing_finished_normally = True
                    self.update_status("所有文件处理完成！")
                if task_file: self.processing_finished_signal.emit(task_file)
                else: self.processing_finished_signal.emit("")

    def _run_batch_inference_optimized(self, batch_original_frames, batch_frame_counts, selected_classes, only_moving, annotate_objects, confidence_threshold, orig_w, orig_h, save_folder, file_path, prev_tracks, video_fps, skip_frames):
        """
        执行批量推理，若失败则降级为单帧推理
        """
        device = 'cpu' if self.force_cpu_mode else 'cuda'

        # ================= 检测区域裁剪（输入端局部放大） =================
        # 准备推理用的帧（可能裁剪），但保留原帧用于截图保存
        frames_to_infer = []
        for frame in batch_original_frames:
            frame_for_infer = frame
            if self.crop_rect:
                x1, y1, x2, y2 = self.crop_rect
                h, w = frame.shape[:2]
                cx1, cy1 = max(0, x1), max(0, y1)
                cx2, cy2 = min(w, x2), min(h, y2)
                if cx2 > cx1 and cy2 > cy1:
                    frame_for_infer = frame[cy1:cy2, cx1:cx2]
            frames_to_infer.append(np.ascontiguousarray(frame_for_infer))
        # ==========================================================================

        try:
            results_list = self.model(
                frames_to_infer, conf=confidence_threshold, iou=self.NMS_IOU_THRESHOLD,
                imgsz=self.INFERENCE_SIZE, verbose=False, device=device, workers=0, stream=False
            )
            for idx, results in enumerate(results_list):
                self._process_single_result(
                    batch_original_frames[idx], batch_frame_counts[idx], results,
                    selected_classes, only_moving, annotate_objects,
                    save_folder, file_path, prev_tracks, video_fps, skip_frames,
                    self.crop_rect
                )
            current_time = time.time()
        except Exception as batch_err:
            self.log_message(f"[Warning] 批量推理失败，降级到单帧处理: {batch_err}")
            for idx, frame in enumerate(batch_original_frames):
                try:
                    frame_for_infer = frame
                    if self.crop_rect:
                        x1, y1, x2, y2 = self.crop_rect
                        h, w = frame.shape[:2]
                        cx1, cy1 = max(0, x1), max(0, y1)
                        cx2, cy2 = min(w, x2), min(h, y2)
                        if cx2 > cx1 and cy2 > cy1:
                            frame_for_infer = frame[cy1:cy2, cx1:cx2]
                    frame_cont = np.ascontiguousarray(frame_for_infer)
                    results = self.model([frame_cont], conf=confidence_threshold, iou=self.NMS_IOU_THRESHOLD, imgsz=self.INFERENCE_SIZE, verbose=False, device=device, workers=0)[0]
                    self._process_single_result(
                        frame, batch_frame_counts[idx], results, selected_classes, only_moving, annotate_objects,
                        save_folder, file_path, prev_tracks, video_fps, skip_frames,
                        self.crop_rect
                    )
                except Exception as single_err:
                    self.log_message(f"[Error] 单帧推理失败 (frame {batch_frame_counts[idx]}): {single_err}")

    def _process_single_result(self, frame, frame_count, results, selected_classes, only_moving, annotate_objects, save_folder, file_path, prev_tracks, video_fps, skip_frames, crop_rect=None):
        """
        处理单帧推理结果：过滤、跟踪、状态机判断、截图入队
        """
        if not (results and len(results.boxes) > 0):
            if self._preview_active:
                try:
                    if self._preview_queue.full(): self._preview_queue.get_nowait()
                    self._preview_queue.put_nowait((frame.copy(), frame_count, []))
                except queue.Full: pass
            return

        boxes = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()
        class_ids = results.boxes.cls.cpu().numpy().astype(int)

        # ================= 坐标还原（把裁剪偏移加回去，还原到原图坐标） =================
        if crop_rect is not None and len(boxes) > 0:
            cx1, cy1, _, _ = crop_rect
            boxes = boxes.copy()
            boxes[:, [0, 2]] += cx1
            boxes[:, [1, 3]] += cy1
        # ==========================================================================

        # 1. 基础过滤 (类别、ROI)
        filtered = []
        for box, score, cls_id in zip(boxes, scores, class_ids):
            if cls_id >= len(COCO_CLASSES): continue
            class_name = COCO_CLASSES[cls_id]
            if class_name not in selected_classes: continue
            x1, y1, x2, y2 = box.astype(int)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if self.roi is not None and not self._is_point_in_roi(cx, cy): continue
            filtered.append((box, score, cls_id))

        if not filtered:
            if self._preview_active:
                try:
                    if self._preview_queue.full(): self._preview_queue.get_nowait()
                    self._preview_queue.put_nowait((frame.copy(), frame_count, []))
                except queue.Full: pass
            return

        # 2. 目标跟踪匹配
        current_boxes = [d[0] for d in filtered]
        matched_results = self._match_tracks(current_boxes, prev_tracks, frame_count, video_fps, skip_frames)

        preview_annotate_info = []
        targets_to_save = []

        # 3. 状态机判断：是否应该触发截图
        for i, (box, track_id, is_new) in enumerate(matched_results):
            _, score, cls_id = filtered[i]
            x1, y1, x2, y2 = box.astype(int)
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            class_name = COCO_CLASSES[cls_id]
            class_display = COCO_CLASS_MAPPING.get(class_name, class_name)

            if track_id not in prev_tracks:
                prev_tracks[track_id] = {
                    'last_cx': cx, 'last_cy': cy, 'last_frame': frame_count,
                    'last_moved_frame': frame_count, 'box': [x1, y1, x2, y2],
                    'logged_entry': False, 'logged_still2move': False
                }

            track_state = prev_tracks[track_id]
            last_seen_frame = track_state.get('last_frame', frame_count)

            # 新目标第一次出现时，强制认为是"重新出现"，确保立即截图
            is_new_target = (track_state.get('last_frame') == frame_count and 
                            track_state.get('logged_entry') is False and
                            track_state.get('logged_still2move') is False)
            is_reappeared = is_new_target or ((frame_count - last_seen_frame) > (skip_frames + 1))

            is_in_roi = self._is_point_in_roi(cx, cy)
            is_moving = self._is_target_moving_enhanced(track_id, [x1, y1, x2, y2], frame_count, prev_tracks)
            is_active_trigger = is_moving or not only_moving or is_new_target  # 新目标强制触发

            should_save = False

            if is_reappeared:
                if is_active_trigger: should_save = True
                track_state['logged_still2move'] = False
                track_state['last_moved_frame'] = frame_count
                track_state['logged_entry'] = True if (is_in_roi and is_active_trigger) else False
            elif not is_in_roi:
                track_state['logged_entry'] = False
                track_state['logged_still2move'] = False
            else:
                if is_active_trigger and not track_state.get('logged_entry', False):
                    should_save = True
                    track_state['logged_entry'] = True
                elif is_moving and track_state.get('logged_entry', False):
                    stable_frames = frame_count - track_state.get('last_moved_frame', frame_count)
                    stable_seconds = stable_frames / max(1.0, video_fps)
                    if stable_seconds >= self.MOVEMENT_STABLE_SECONDS and not track_state.get('logged_still2move', False):
                        should_save = True
                        track_state['logged_still2move'] = True

            track_state['last_cx'], track_state['last_cy'] = cx, cy
            track_state['last_frame'] = frame_count
            track_state['box'] = [x1, y1, x2, y2]
            if is_moving: track_state['last_moved_frame'] = frame_count

            preview_annotate_info.append((x1, y1, x2, y2, class_display, float(score), should_save))
            if should_save: targets_to_save.append((x1, y1, x2, y2, class_display, score))

        # 4. 截图入队（注意：使用原图 frame，不是裁剪后的帧，保证截图高清）
        if targets_to_save:
            video_name = Path(file_path).stem
            for i, (x1, y1, x2, y2, class_display, score) in enumerate(targets_to_save):
                if annotate_objects:
                    annotated_frame = frame.copy()
                    color = COLORS[hash(class_display) % len(COLORS)]
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    class_en = self.CHINESE_TO_ENGLISH.get(class_display, class_display)
                    text = f"{class_en} {score:.2f}"
                    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    text_x, text_y = x1, (y1 - 10 if y1 - 10 > 0 else y1 + text_h + 10)
                    cv2.rectangle(annotated_frame, (text_x, text_y - text_h - 2), (text_x + text_w + 2, text_y + 2), color, -1)
                    cv2.putText(annotated_frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    image_to_save = annotated_frame
                else: image_to_save = frame.copy()

                safe_class = sanitize_filename(class_display)
                filename = f"{video_name}_frame{frame_count}_{safe_class}.jpg"
                save_path = os.path.join(save_folder, filename)
                try:
                    self.save_queue.put((image_to_save, save_path), timeout=None)
                    with self._stats_lock:
                        self.stats['total_targets'] += 1
                        self.stats['targets_by_class'][class_display] = self.stats['targets_by_class'].get(class_display, 0) + 1
                    with self._paths_lock:
                        self._generated_screenshot_paths.append(os.path.abspath(save_path))
                except Exception as e:
                    self.log_message(f"[严重错误] 截图入队失败: {e}")

        # 5. 推送到预览队列（使用原图 frame，便于绘制检测区域和 ROI）
        if self._preview_active:
            try:
                if self._preview_queue.full(): self._preview_queue.get_nowait()
                self._preview_queue.put_nowait((frame.copy(), frame_count, preview_annotate_info))
            except queue.Full: pass

    # ===================== 定时器与收尾工作 =====================
    def _update_progress_bar(self):
        if self._processing_finished_normally:
            self.progress_bar.setValue(100); self.status_label.setText("所有文件处理完成！"); return
        if self.stopped: status_text = "处理已停止"
        elif self._total_files <= 0: status_text = "准备中..."
        else:
            file_progress = self._progress_current / self._progress_total if self._progress_total > 0 else 0
            overall_progress = (self._processing_file_index + file_progress) / self._total_files
            progress_percent = min(99, int(overall_progress * 100 + 0.5))
            self.progress_bar.setValue(progress_percent)
            status_text = f"处理文件 {self._processing_file_index + 1}/{self._total_files} | 帧：{self._progress_current}/{self._progress_total}"
        if not self._processing_finished_normally: self.status_label.setText(status_text)

    def update_stats_periodically(self):
        self.fps_label.setText(f"FPS(每秒处理帧数): {self.stats['fps']:.1f}")
        self.targets_label.setText(f"截图数（未去重）: {self.stats['total_targets']}")

        if self.gpu_handle is None and PYNVML_AVAILABLE and not self._nvml_initialized:
            if self.torch is not None and hasattr(self.torch, 'cuda'):
                if self.torch.cuda.is_available() and not getattr(self, 'force_cpu_mode', False):
                    try:
                        pynvml.nvmlInit()
                        self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                        self._nvml_initialized = True
                    except Exception as e: self.gpu_handle = None

        if self.gpu_handle is not None:
            try:
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(self.gpu_handle)
                self.gpu_label.setText(f"已用 GPU 显存：{mem_info.used / (1024 ** 3):.1f} GB")
            except Exception: self.gpu_label.setText("已用 GPU 显存：错误")
        else: self.gpu_label.setText("已用 GPU 显存：N/A")

    def _generate_task_summary_file(self) -> str:
        """生成任务总结文件，供外部查看器使用"""
        if not self._generated_screenshot_paths: return ""
        with self._paths_lock: paths = list(self._generated_screenshot_paths)
        unique_paths = list(dict.fromkeys(paths))
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        task_filepath = os.path.join(self.save_folder, f"任务_{timestamp}.txt")
        try:
            with open(task_filepath, "w", encoding="utf-8") as f:
                f.write("[Processed Videos]\n")
                for video_path in self.file_paths: f.write(f"{os.path.abspath(video_path)}\n")
                f.write("\n[Generated Screenshots]\n")
                for img_path in unique_paths: f.write(f"{img_path}\n")
            return os.path.abspath(task_filepath)
        except Exception as e:
            QMessageBox.warning(self, "警告", f"无法创建任务记录文件：\n{e}")
            return ""

    def closeEvent(self, event):
        """优雅退出，释放资源"""
        self.stopped = True
        if hasattr(self, 'stats_timer'): self.stats_timer.stop()
        if hasattr(self, 'preview_timer'): self.preview_timer.stop()
        if hasattr(self, 'progress_timer'): self.progress_timer.stop()
        self.save_queue.put(None)
        if hasattr(self, 'save_thread') and self.save_thread.is_alive():
            self.save_thread.join(timeout=5.0)
        if PYNVML_AVAILABLE:
            try:
                if self._nvml_initialized: pynvml.nvmlShutdown()
            except Exception: pass
        event.accept()

    def on_processing_finished(self, task_file_path: str):
        """处理完成后，在 UI 上挂载"查看结果"按钮"""
        if hasattr(self, '_view_results_button') and self._view_results_button:
            self._view_results_button.deleteLater(); self._view_results_button = None
        if not task_file_path: return
        self._view_results_button = QPushButton("查看结果")
        self._view_results_button.clicked.connect(lambda: self.launch_result_viewer(task_file_path))
        if hasattr(self, 'right_layout') and self.right_layout:
            self.right_layout.insertWidget(2, self._view_results_button)


# ===================== 程序入口 =====================
def main():
    app = QApplication(sys.argv)

    # 绘制启动闪屏
    splash_pix = QPixmap(400, 200)
    splash_pix.fill(Qt.white)
    painter = QPainter(splash_pix)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(QPen(QColor(66, 133, 244), 3))
    painter.drawRect(10, 10, 380, 180)
    painter.setPen(QColor(33, 33, 33))
    painter.setFont(QFont("Microsoft YaHei", 16, QFont.Bold))
    painter.drawText(QRect(0, 40, 400, 40), Qt.AlignCenter, "视频目标检测截图工具")
    painter.setFont(QFont("Microsoft YaHei", 10))
    painter.drawText(QRect(0, 90, 400, 30), Qt.AlignCenter, "V3.1 by geckotao")
    painter.setPen(QColor(220, 50, 47))
    painter.drawText(QRect(0, 130, 400, 30), Qt.AlignCenter, "⏳ 程序初始化中...")
    painter.end()

    splash = QSplashScreen(splash_pix)
    splash.show()
    app.processEvents()

    window = MainWindow()
    window.showMaximized()
    splash.finish(window)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
