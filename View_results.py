import sys
import os
import re
import time
import numpy as np
import av
from collections import OrderedDict
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QLineEdit, QListWidget, QFileDialog,
    QMessageBox, QSpinBox, QSizePolicy, QScrollArea,
    QCheckBox, QListView, QStyledItemDelegate, QStyle, QSplitter
)
from PySide6.QtCore import (
    QTimer, Qt, QRect, QSize, QAbstractListModel, QModelIndex
)
from PySide6.QtGui import (
    QImage, QPixmap, QPainter, QPen, QColor, QFontMetrics, QIcon, QFont
)

#==================== 常量定义 ====================
DEFAULT_FPS = 30.0
DEFAULT_PLAYBACK_SPEEDS = [
    0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0,
    2.5, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0
]
IMG_EXTENSIONS = (".jpg", ".jpeg", ".png")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm", ".mpeg", ".mpg", ".m1v", ".m2v", ".vob", ".ts", ".m2ts", ".mts", ".ps")
CACHE_MAX_SIZE = 100

# 颜色与布局常量
COLOR_BG_DEFAULT = QColor(45, 45, 45)
COLOR_TEXT_DEFAULT = QColor(180, 180, 180)
COLOR_BG_ITEM = QColor(40, 40, 40)
COLOR_BG_ITEM_SELECTED = QColor(60, 60, 60)
COLOR_TEXT_ITEM = QColor(220, 220, 220)
COLOR_TEXT_ERROR = QColor(220, 50, 50)
COLOR_TIMELINE_BG = QColor(80, 80, 80)
COLOR_TIMELINE_PLAYED = QColor(70, 130, 180)
COLOR_TIMELINE_THUMB = QColor(220, 220, 220)
COLOR_TIMELINE_TICK = QColor(180, 180, 180)

LIST_ITEM_MIN_WIDTH = 320
LIST_ITEM_IMG_RATIO = 0.75
LIST_ITEM_TEXT_HEIGHT = 18
LIST_ITEM_PADDING = 6

TIMELINE_HEIGHT_MIN = 40
TIMELINE_HEIGHT_MAX = 100
TIMELINE_MARGIN = 20
TIMELINE_TRACK_HEIGHT = 4
TIMELINE_THUMB_RADIUS = 8

def get_resource_path(filename):
    """兼容 Nuitka onefile 和开发环境的资源路径获取"""
    if "__compiled__" in globals() or getattr(sys, 'frozen', False):
        # 打包后，onefile 会将数据文件解压到 sys.executable 所在的临时目录
        base_path = os.path.dirname(sys.executable)
    else:
        # 开发环境，使用当前脚本所在目录
        base_path = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_path, filename)


#==================== PyAV 精确视频读取器 ====================
def get_thread_type(stream):
    try:
        codec_name = stream.codec_context.codec.name.lower()
        if 'hevc' in codec_name or 'h265' in codec_name:
            return "NONE"
    except Exception:
        pass
    return "AUTO"

def safe_to_rgb(frame):
    if frame is None: return None
    try:
        rgb_frame = frame.reformat(format="rgb24")
        arr = rgb_frame.to_ndarray()
        if arr is not None and arr.size > 0: return arr
    except Exception: pass
    return None

def pyav_frames(container, stream):
    it = container.demux(stream)
    while True:
        try: packet = next(it)
        except StopIteration: break
        except Exception: break
        try: frames = packet.decode()
        except Exception: continue
        for f in frames: yield f

class PreciseVideoReader:
    def __init__(self, path):
        self.path = path
        self.container = av.open(path)
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = get_thread_type(self.stream)
        self.fps = float(self.stream.average_rate or self.stream.guessed_rate or 25.0)
        self.time_base = float(self.stream.time_base)
        self.total_frames = self.stream.frames
        if self.total_frames <= 0 and self.container.duration:
            self.total_frames = int((self.container.duration / 1_000_000) * self.fps)
        if self.total_frames <= 0: self.total_frames = 0
        
        self.base_pts = 0
        demux_gen = self.container.demux(self.stream)
        for packet in demux_gen:
            if packet.pts is not None:
                self.base_pts = packet.pts; break
            elif packet.dts is not None:
                self.base_pts = packet.dts; break
        demux_gen.close() 
        self.container.seek(self.base_pts, backward=True, any_frame=False, stream=self.stream)
        try: self.stream.codec_context.flush()
        except: pass
        
        self._last_no = -1
        self._gen = None

    def read(self, frame_no):
        frame_no = max(0, min(frame_no, self.total_frames - 1))
        if frame_no == self._last_no + 1 and self._gen is not None:
            while True: 
                try:
                    f = next(self._gen)
                    arr = safe_to_rgb(f)
                    if arr is not None:
                        self._last_no = frame_no
                        return arr
                except StopIteration:
                    self._gen = None; break
                except Exception:
                    self._gen = None; break
        
        if self._gen is not None:
            try: self._gen.close()
            except Exception: pass
            self._gen = None
            
        target_sec = frame_no / self.fps
        if frame_no == 0:
            preheat_sec, target_warmup = 0.0, 0
        else:
            preheat_sec = max(0.0, target_sec - 10.0)
            codec_name = self.stream.codec_context.codec.name.lower()
            target_warmup = 10 if ('hevc' in codec_name or 'h265' in codec_name) else 3
            
        preheat_pts = self.base_pts + int(preheat_sec / self.time_base)
        self.container.seek(preheat_pts, backward=True, any_frame=False, stream=self.stream)
        try: self.stream.codec_context.flush()
        except: pass
        
        self._gen = pyav_frames(self.container, self.stream)
        max_decode = max(2000, int(self.fps * 15))
        count, warmup_count = 0, 0
        for f in self._gen:
            count += 1
            if count > max_decode: break
            warmup_count += 1
            if warmup_count < target_warmup: continue
            
            raw_pts = getattr(f, 'pts', None) or getattr(f, 'dts', None)
            if raw_pts is None: continue
            current_pts_sec = (raw_pts - self.base_pts) * self.time_base
            if current_pts_sec < target_sec - 0.05: continue
            
            arr = safe_to_rgb(f)
            if arr is None: continue
            self._last_no = frame_no
            return arr
        return None

    def release(self):
        if self._gen is not None:
            try: self._gen.close()
            except Exception: pass
        if self.container:
            self.container.close()
            self.container = None
        self._gen = None

#==================== 自适应图片列表视图 ====================
class AdaptiveListView(QListView):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.setResizeMode(QListView.Fixed) 
        self.setWrapping(True)
        self.setWordWrap(False)
        self.setUniformItemSizes(True)
        self.setSpacing(10)
        self.setSelectionMode(QListView.NoSelection)
        self.setViewMode(QListView.IconMode)
        self.setStyleSheet("QListView { background: #282828; border: none; }")
        self.setContentsMargins(0, 0, 0, 0)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._delegate = None

    def setItemDelegate(self, delegate):
        super().setItemDelegate(delegate)
        self._delegate = delegate

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_grid_size()

    def _update_grid_size(self):
        viewport_width = self.viewport().width()
        spacing = self.spacing()
        if viewport_width <= 0: return
        
        num_columns = max(1, (viewport_width + spacing) // (LIST_ITEM_MIN_WIDTH + spacing))
        item_width = (viewport_width - (num_columns - 1) * spacing) // num_columns
        img_height = int(item_width * LIST_ITEM_IMG_RATIO)
        item_height = img_height + LIST_ITEM_TEXT_HEIGHT + LIST_ITEM_PADDING
        
        new_size = QSize(item_width, item_height)
        if self.gridSize() != new_size:
            self.setGridSize(new_size)
            if self._delegate and hasattr(self._delegate, '_set_item_size'):
                self._delegate._set_item_size(new_size)

#==================== 图片模型 ====================
class ImageListModel(QAbstractListModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._items = []
        self._visible_indices = []
        self._allowed_targets = set()

    def set_items(self, items):
        self.beginResetModel()
        self._items = items
        self._allowed_targets = set()
        self._update_visible()
        self.endResetModel()

    def set_allowed_targets(self, allowed_targets):
        self.beginResetModel()
        self._allowed_targets = set(allowed_targets) if allowed_targets else set()
        self._update_visible()
        self.endResetModel()

    def _update_visible(self):
        if not self._allowed_targets:
            self._visible_indices = list(range(len(self._items)))
        else:
            self._visible_indices = [i for i, item in enumerate(self._items) if item[3] in self._allowed_targets]

    def get_item(self, index):
        if not index.isValid(): return None
        real_row = self._visible_indices[index.row()]
        return self._items[real_row]

    def rowCount(self, parent=QModelIndex()):
        return len(self._visible_indices)

    def data(self, index, role=Qt.DisplayRole):
        if role == Qt.UserRole: return self.get_item(index)
        return None

#==================== 图像处理 ====================
class ImageItemDelegate(QStyledItemDelegate):
    def __init__(self, video_player, parent=None):
        super().__init__(parent)
        self.video_player = video_player
        self._pixmap_cache = OrderedDict()
        self._current_item_size = QSize(200, 260)
        self._pen_text = QPen(COLOR_TEXT_ITEM)
        self._pen_error = QPen(COLOR_TEXT_ERROR)
        self._font_text = QFont()
        self._font_text.setPointSize(14)

    def _set_item_size(self, size): self._current_item_size = size

    def paint(self, painter, option, index):
        item = index.data(Qt.UserRole)
        if not item: return
        img_path, video_name, frame_num, target_name = item
        bg_color = COLOR_BG_ITEM_SELECTED if option.state & QStyle.State_Selected else COLOR_BG_ITEM
        painter.fillRect(option.rect, bg_color)
        
        max_img_width = self._current_item_size.width() - 10
        pixmap = self._load_pixmap(img_path, max_img_width)
        painter.setFont(self._font_text)
        
        if pixmap:
            x = option.rect.left() + (option.rect.width() - pixmap.width()) // 2
            y = option.rect.top() + 4
            painter.drawPixmap(x, y, pixmap)
            text_rect = QRect(option.rect.left(), y + pixmap.height() + 2, option.rect.width(), LIST_ITEM_TEXT_HEIGHT)
            painter.setPen(self._pen_text)
            painter.drawText(text_rect, Qt.AlignCenter, target_name)
        else:
            painter.setPen(self._pen_error)
            painter.drawText(option.rect, Qt.AlignCenter, "加载失败")

    def sizeHint(self, option, index): return self._current_item_size

    def _load_pixmap(self, img_path, max_width):
        cache_key = (img_path, max_width)
        if cache_key in self._pixmap_cache:
            self._pixmap_cache.move_to_end(cache_key)
            return self._pixmap_cache[cache_key]
        try:
            qt_img = QImage(img_path)
            if qt_img.isNull(): raise ValueError("decode failed")
            new_w = max_width
            new_h = int(max_width * qt_img.height() / qt_img.width())
            scaled_img = qt_img.scaled(new_w, new_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            pixmap = QPixmap.fromImage(scaled_img)
            if len(self._pixmap_cache) >= CACHE_MAX_SIZE: self._pixmap_cache.popitem(last=False)
            self._pixmap_cache[cache_key] = pixmap
            return pixmap
        except Exception:
            if len(self._pixmap_cache) >= CACHE_MAX_SIZE: self._pixmap_cache.popitem(last=False)
            self._pixmap_cache[cache_key] = None
            return None

#==================== 时间轴 ====================
class TimelineWidget(QWidget):
    def __init__(self, video_player, parent=None):
        super().__init__(parent)
        self.video_player = video_player
        self.setMinimumHeight(TIMELINE_HEIGHT_MIN)
        self.setMaximumHeight(TIMELINE_HEIGHT_MAX)
        self._total_frames = 0
        self._current_frame = 0
        self._fps = DEFAULT_FPS
        self._is_dragging = False
        self._track_rect = QRect()
        self._thumb_radius = TIMELINE_THUMB_RADIUS
        self._pen_track = QPen(Qt.NoPen)
        self._brush_track = QColor(80, 80, 80)
        self._brush_played = QColor(70, 130, 180)
        self._brush_thumb = QColor(220, 220, 220)
        self._pen_tick = QPen(COLOR_TIMELINE_TICK)
        self._font_time = QFont()
        self._font_time.setPointSize(8)

    def set_total_frames(self, total): self._total_frames = max(1, total); self.update()
    def set_current_frame(self, frame): self._current_frame = max(0, min(frame, self._total_frames - 1)); self.update()
    def get_current_frame(self): return self._current_frame
    def set_fps(self, fps): self._fps = max(0.1, fps)

    def _frame_to_x(self, frame):
        if self._total_frames <= 1: return self._track_rect.left() + self._track_rect.width() // 2
        return self._track_rect.left() + int((frame / (self._total_frames - 1)) * self._track_rect.width())

    def _x_to_frame(self, x):
        if self._total_frames <= 1: return 0
        if x <= self._track_rect.left(): return 0
        if x >= self._track_rect.right(): return self._total_frames - 1
        return int(round(((x - self._track_rect.left()) / self._track_rect.width()) * (self._total_frames - 1)))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.video_player._save_play_state()
            self._is_dragging = True
            self._current_frame = self._x_to_frame(int(event.position().x()))
            self.update()
            self.video_player.timeline_changed(self._current_frame)
            event.accept()

    def mouseMoveEvent(self, event):
        if self._is_dragging:
            self._current_frame = self._x_to_frame(int(event.position().x()))
            self.update()
            self.video_player.timeline_changed(self._current_frame)
            event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._is_dragging:
            self._is_dragging = False
            self.video_player.timeline_released(self._current_frame)
            event.accept()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        margin = TIMELINE_MARGIN
        self._track_rect = QRect(margin, self.height() // 2 - TIMELINE_TRACK_HEIGHT // 2, self.width() - 2 * margin, TIMELINE_TRACK_HEIGHT)
        painter.setPen(self._pen_track)
        painter.setBrush(self._brush_track)
        painter.drawRect(self._track_rect)
        
        if self._total_frames > 0:
            played_width = int(self._track_rect.width() * (self._current_frame / self._total_frames))
            painter.setBrush(self._brush_played)
            painter.drawRect(QRect(self._track_rect.left(), self._track_rect.top(), played_width, TIMELINE_TRACK_HEIGHT))
            
            thumb_x = self._frame_to_x(self._current_frame)
            painter.setBrush(self._brush_thumb)
            painter.drawEllipse(thumb_x - self._thumb_radius, self.height() // 2 - self._thumb_radius, self._thumb_radius * 2, self._thumb_radius * 2)
            
            if self._total_frames > 0 and self._fps > 0:
                total_seconds = self._total_frames / self._fps
                if total_seconds >= 1:
                    num_ticks = 2 if total_seconds <= 10 else (3 if total_seconds <= 30 else (4 if total_seconds <= 60 else (5 if total_seconds <= 180 else 6)))
                    painter.setFont(self._font_time)
                    metrics = QFontMetrics(self._font_time)
                    painter.setPen(self._pen_tick)
                    for i in range(num_ticks):
                        t_sec = i * (total_seconds / (num_ticks - 1)) if num_ticks > 1 else 0
                        x = self._frame_to_x(int(t_sec * self._fps))
                        painter.drawLine(x, self._track_rect.bottom() + 2, x, self._track_rect.bottom() + 5)
                        time_str = self._format_time(t_sec)
                        text_x = x - metrics.horizontalAdvance(time_str) // 2
                        painter.drawText(text_x, self._track_rect.bottom() + 15, time_str)

    def _format_time(self, seconds):
        if seconds < 0: seconds = 0
        h, m, s = int(seconds // 3600), int((seconds % 3600) // 60), int(seconds % 60)
        return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"

#==================== 主窗口 ====================
class VideoPlayer(QMainWindow):
    def __init__(self):
        super().__init__()
        icon_path = get_resource_path("viewer.ico")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        self.setWindowTitle("目标检测结果查看工具 V3.0")
        self.setWindowFlags(Qt.Window | Qt.WindowMinimizeButtonHint | Qt.WindowMaximizeButtonHint | Qt.WindowCloseButtonHint | Qt.WindowSystemMenuHint)
        
        self.reader = None
        self.current_frame = 0
        self.total_frames = 0
        self.fps = DEFAULT_FPS
        self.is_playing = False
        self.playback_speed = 1.0
        self.video_files = []
        self.current_video_index = -1
        self.was_playing_before_slider = False
        self.current_rgb_frame = None
        self.target_checkboxes = {}
        self.filter_layout = None
        
        self.init_ui()
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(10, 10, 10, 10)
        
        self.main_splitter = QSplitter(Qt.Horizontal)
        self.main_splitter.setHandleWidth(6)
        
        # 左侧图片区
        img_widget = QWidget()
        img_layout = QVBoxLayout(img_widget)
        btn_load_imgs = QPushButton("选择图片文件夹")
        btn_load_imgs.clicked.connect(self.load_images_from_folder)
        img_layout.addWidget(btn_load_imgs)
        
        btn_load_task = QPushButton("加载任务文件 (.txt)")
        btn_load_task.clicked.connect(self.load_task_file)
        img_layout.addWidget(btn_load_task)
        
        self.filter_layout = QHBoxLayout()
        self.filter_layout.setSpacing(10)
        self.filter_layout.setContentsMargins(5, 5, 5, 5)
        filter_widget = QWidget()
        filter_widget.setLayout(self.filter_layout)
        filter_scroll = QScrollArea()
        filter_scroll.setWidgetResizable(True)
        filter_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        filter_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        filter_scroll.setMaximumHeight(40)
        filter_scroll.setWidget(filter_widget)
        img_layout.addWidget(filter_scroll)
        
        self.image_list_view = AdaptiveListView()
        self.image_list_view.clicked.connect(self.on_image_clicked)
        img_layout.addWidget(self.image_list_view, stretch=1)
        
        self.main_splitter.addWidget(img_widget)
        
        # 右侧复合区
        right_compound_widget = QWidget()
        right_compound_layout = QVBoxLayout(right_compound_widget)
        right_compound_layout.setSpacing(10)
        right_compound_layout.setContentsMargins(0, 0, 0, 0)
        
        video_widget = QWidget()
        video_layout = QVBoxLayout(video_widget)
        video_layout.setSpacing(8)
        video_layout.setContentsMargins(5, 5, 5, 5)
        
        self.video_label = VideoLabel()
        video_layout.addWidget(self.video_label, stretch=1)
        
        self.timeline = TimelineWidget(self)
        video_layout.addWidget(self.timeline)
        
        self.frame_info_label = QLabel("0 / 0    |    00:00 / 00:00")
        self.frame_info_label.setAlignment(Qt.AlignCenter)
        video_layout.addWidget(self.frame_info_label)
        
        ctrl_layout = QHBoxLayout()
        self.btn_jump_back = QPushButton("后退5秒")
        self.btn_prev = QPushButton("上一帧")
        self.btn_pause = QPushButton("暂停")
        self.btn_play = QPushButton("播放")
        self.btn_next = QPushButton("下一帧")
        self.btn_jump_forward = QPushButton("前进5秒")
        self.btn_screenshot = QPushButton("截图")
        
        self.btn_jump_back.clicked.connect(lambda: self.jump_seconds(-5))
        self.btn_prev.clicked.connect(self.step_backward)
        self.btn_pause.clicked.connect(self.pause)
        self.btn_play.clicked.connect(self.play_forward)
        self.btn_next.clicked.connect(self.step_forward)
        self.btn_jump_forward.clicked.connect(lambda: self.jump_seconds(5))
        self.btn_screenshot.clicked.connect(self.capture_screenshot)
        
        ctrl_layout.addWidget(self.btn_jump_back)
        ctrl_layout.addWidget(self.btn_prev)
        ctrl_layout.addWidget(self.btn_pause)
        ctrl_layout.addWidget(self.btn_play)
        ctrl_layout.addWidget(self.btn_next)
        ctrl_layout.addWidget(self.btn_jump_forward)
        ctrl_layout.addWidget(self.btn_screenshot)
        
        speed_layout = QHBoxLayout()
        self.btn_speed_down = QPushButton("减速")
        self.speed_label = QLabel("1x")
        self.speed_label.setAlignment(Qt.AlignCenter)
        self.speed_label.setMinimumWidth(50) 
        self.btn_speed_up = QPushButton("加速")
        self.btn_speed_down.setFixedWidth(45)
        self.btn_speed_up.setFixedWidth(45)
        self.btn_speed_down.clicked.connect(self.decrease_speed)
        self.btn_speed_up.clicked.connect(self.increase_speed)
        
        speed_layout.addWidget(self.btn_speed_down)
        speed_layout.addWidget(self.speed_label)
        speed_layout.addWidget(self.btn_speed_up)
        ctrl_layout.addLayout(speed_layout)
        video_layout.addLayout(ctrl_layout)
        
        jump_layout = QHBoxLayout()
        self.file_input = QLineEdit()
        self.file_input.setPlaceholderText("输入文件名（例如：demo.mp4）或双击视频列表选择文件名")
        self.frame_input = QSpinBox()
        self.frame_input.setRange(0, 999999)
        self.btn_jump = QPushButton("跳转到帧")
        self.btn_jump.clicked.connect(self.jump_to_frame)
        
        jump_layout.addWidget(QLabel("文件："))
        jump_layout.addWidget(self.file_input, stretch=1)
        jump_layout.addWidget(QLabel("帧："))
        jump_layout.addWidget(self.frame_input)
        jump_layout.addWidget(self.btn_jump)
        video_layout.addLayout(jump_layout)
        
        right_compound_layout.addWidget(video_widget, stretch=7.5)
        
        video_list_widget = QWidget()
        video_list_layout = QVBoxLayout(video_list_widget)
        video_list_layout.setSpacing(5)
        video_list_layout.setContentsMargins(5, 5, 5, 5)
        
        list_label = QLabel("视频列表")
        list_label.setAlignment(Qt.AlignCenter)
        video_list_layout.addWidget(list_label)
        
        self.list_widget = QListWidget()
        self.list_widget.itemDoubleClicked.connect(self.on_video_selected)
        video_list_layout.addWidget(self.list_widget, stretch=1)
        
        btn_add = QPushButton("添加视频")
        btn_add.clicked.connect(self.add_videos)
        video_list_layout.addWidget(btn_add)
        
        right_compound_layout.addWidget(video_list_widget, stretch=2.5)
        
        self.main_splitter.addWidget(right_compound_widget)
        
        self.main_splitter.setStretchFactor(0, 1)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([800, 800])
        
        main_layout.addWidget(self.main_splitter)
        
        self.set_playback_speed(1.0)
        self.image_model = ImageListModel()
        self.image_delegate = ImageItemDelegate(self)
        self.image_list_view.setModel(self.image_model)
        self.image_list_view.setItemDelegate(self.image_delegate)

    # ================= 核心播放与跳转逻辑 =================
    def jump_seconds(self, seconds):
        if not self.reader: return
        frames_to_jump = int(seconds * self.fps)
        self.current_frame += frames_to_jump
        self.current_frame = max(0, min(self.current_frame, self.total_frames - 1))
        self.show_current_frame()
        self.timeline.set_current_frame(self.current_frame)

    def step_forward(self):
        if not self.reader or self.current_frame >= self.total_frames - 1: return
        self.current_frame += 1
        self.show_current_frame()
        self.timeline.set_current_frame(self.current_frame)

    def step_backward(self):
        if not self.reader or self.current_frame <= 0: return
        self.current_frame -= 1
        self.show_current_frame()
        self.timeline.set_current_frame(self.current_frame)

    def play_forward(self):
        if not self.reader: return
        self.is_playing = True
        self.btn_play.setText("播放中")
        self.restart_timer()

    def pause(self):
        self.is_playing = False
        self.timer.stop()
        self.btn_play.setText("播放")

    def update_frame(self):
        if not self.reader or not self.is_playing: return
        if self.total_frames > 0 and self.current_frame >= self.total_frames - 1:
            self.pause(); return
        self.current_frame += 1
        rgb_frame = self.reader.read(self.current_frame)
        if rgb_frame is not None:
            self.display_frame(rgb_frame)
            self.timeline.set_current_frame(self.current_frame)
            self.update_frame_info()
        else:
            self.pause()

    def show_current_frame(self):
        if not self.reader: return
        rgb_frame = self.reader.read(self.current_frame)
        if rgb_frame is not None:
            self.display_frame(rgb_frame)
            self.frame_input.setValue(self.current_frame)
            self.update_frame_info()
        else:
            self.video_label.clear()

    def load_video(self, index):
        self.pause()
        if self.reader:
            self.reader.release()
            self.reader = None
        self.current_video_index = index
        path = self.video_files[index]
        try:
            self.reader = PreciseVideoReader(path)
            self.fps = self.reader.fps
            self.total_frames = self.reader.total_frames
        except Exception as e:
            QMessageBox.critical(self, "错误", f"PyAV 无法打开视频:\n{path}\n{str(e)}")
            return
            
        self.current_frame = 0
        self.frame_input.setMaximum(max(0, self.total_frames - 1))
        self.file_input.setText(os.path.basename(path))
        self.timeline.set_total_frames(self.total_frames)
        self.timeline.set_fps(self.fps)
        self.timeline.set_current_frame(0)
        self.update_frame_info()
        self.show_current_frame()

    def restart_timer(self):
        if self.is_playing:
            interval_ms = max(10, int(1000 / (self.fps * self.playback_speed)))
            self.timer.start(interval_ms)

    def display_frame(self, rgb_frame):
        self.current_rgb_frame = rgb_frame.copy() 
        h, w, ch = rgb_frame.shape
        qt_img = QImage(rgb_frame.data, w, h, w * ch, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img)
        self.video_label.setPixmap(pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def update_frame_info(self):
        total_time = self.total_frames / self.fps if self.fps > 0 else 0
        current_time = self.current_frame / self.fps if self.fps > 0 else 0
        frame_str = f"{self.current_frame} / {self.total_frames}"
        time_str = f"{self.format_time(current_time)} / {self.format_time(total_time)}"
        self.frame_info_label.setText(f"{frame_str}    |    {time_str}")

    def format_time(self, seconds):
        if seconds < 0: seconds = 0
        h, m, s = int(seconds // 3600), int((seconds % 3600) // 60), int(seconds % 60)
        return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"

    # ================= 任务文件与图片接口  =================
    def match_video_by_basename(self, base_name):
        for video_path in self.video_files:
            video_base = os.path.splitext(os.path.basename(video_path))[0]
            if video_base == base_name: return os.path.basename(video_path)
        return base_name

    def _parse_task_content(self, content):
        video_section = re.search(r'\[Processed Videos\]\s*(.*?)\s*(?:\[|$)', content, re.DOTALL)
        screenshot_section = re.search(r'\[Generated Screenshots\]\s*(.*?)\s*(?:\[|$)', content, re.DOTALL)
        video_paths, screenshot_paths = [], []
        if video_section:
            for line in video_section.group(1).strip().splitlines():
                line = line.strip()
                if line and os.path.isfile(line): video_paths.append(os.path.normpath(line))
        if screenshot_section:
            for line in screenshot_section.group(1).strip().splitlines():
                line = line.strip()
                if line and os.path.isfile(line) and line.lower().endswith(IMG_EXTENSIONS): screenshot_paths.append(os.path.normpath(line))
        return video_paths, screenshot_paths

    def _load_task_data(self, video_paths, screenshot_paths):
        if not video_paths and not screenshot_paths:
            QMessageBox.warning(self, "提示", "任务文件中未找到有效的视频或截图路径。"); return
            
        added_videos = 0
        for vp in video_paths:
            if vp not in self.video_files:
                self.video_files.append(vp)
                self.list_widget.addItem(os.path.basename(vp))
                added_videos += 1
                
        if added_videos > 0 and self.current_video_index == -1: self.load_video(0)
        
        if screenshot_paths:
            items, target_names = [], set()
            for img_path in screenshot_paths:
                filename = os.path.basename(img_path)
                match = re.search(r'^(.+)_frame(\d+)_(.+)\.(jpg|jpeg|png)$', filename, re.IGNORECASE)
                if match:
                    base_name, frame_num, target_name = match.group(1), int(match.group(2)), match.group(3)
                    video_name = self.match_video_by_basename(base_name)
                else:
                    frame_num, target_name, video_name = 0, "未知", "unknown"
                items.append((img_path, video_name, frame_num, target_name))
                target_names.add(target_name)
            self.image_model.set_items(items)
            self.create_filter_checkboxes(target_names)
            
        msg = f"已加载 {len(video_paths)} 个视频"
        if screenshot_paths: msg += f" 和 {len(screenshot_paths)} 张截图"
        QMessageBox.information(self, "成功", msg + "。")

    def load_task_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择任务文件", "", "任务文件 (*.txt)")
        if not file_path: return
        try:
            with open(file_path, 'r', encoding='utf-8') as f: content = f.read()
        except Exception as e:
            QMessageBox.critical(self, "错误", f"无法读取任务文件：{str(e)}"); return
        self._load_task_data(*self._parse_task_content(content))

    def load_task_file_from_path(self, file_path: str):
        try:
            with open(file_path, 'r', encoding='utf-8') as f: content = f.read()
        except Exception as e:
            QMessageBox.critical(self, "错误", f"无法读取任务文件：{str(e)}"); return
        self._load_task_data(*self._parse_task_content(content))

    def clear_filter_checkboxes(self):
        while self.filter_layout.count():
            child = self.filter_layout.takeAt(0)
            if child.widget(): child.widget().deleteLater()
        self.target_checkboxes.clear()

    def create_filter_checkboxes(self, target_names):
        self.clear_filter_checkboxes()
        for target in sorted(target_names):
            cb = QCheckBox(target)
            cb.setChecked(True)
            cb.stateChanged.connect(self.on_filter_changed)
            self.target_checkboxes[target] = cb
            self.filter_layout.addWidget(cb)

    def on_filter_changed(self):
        checked_targets = [t for t, cb in self.target_checkboxes.items() if cb.isChecked()]
        self.image_model.set_allowed_targets(checked_targets)

    def load_images_from_folder(self, folder_path=None):
        if not folder_path: folder_path = QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if not folder_path: return
        
        file_list, target_names = [], set()
        for filename in os.listdir(folder_path):
            if filename.lower().endswith(IMG_EXTENSIONS):
                file_path = os.path.normpath(os.path.join(folder_path, filename))
                if not os.path.isfile(file_path): continue
                
                frame_match = re.search(r"_frame(\d+)_", filename)
                frame_num = int(frame_match.group(1)) if frame_match else 0
                base_match = re.search(r'^(.+)_frame\d+_', filename)
                video_name = self.match_video_by_basename(base_match.group(1)) if base_match else "unknown"
                target_match = re.search(r"_frame\d+_(.+)\.(jpg|jpeg|png)$", filename, re.IGNORECASE)
                target_name = target_match.group(1) if target_match else "未知"
                
                file_list.append((filename, file_path, video_name, frame_num, target_name))
                target_names.add(target_name)
                
        if not file_list:
            QMessageBox.information(self, "提示", "文件夹中未找到图片文件"); return
            
        def natural_sort_key(item):
            parts = re.split(r'(\d+)', item[0].lower())
            return [int(p) if p.isdigit() else p for p in parts]
            
        file_list.sort(key=natural_sort_key)
        self.image_model.set_items([(fp, vn, fn, tn) for _, fp, vn, fn, tn in file_list])
        self.create_filter_checkboxes(target_names)

    def on_image_clicked(self, index):
        item = self.image_model.get_item(index)
        if not item: return
        img_path, video_name, frame_num, target_name = item
        
        start_frame = max(0, frame_num - 30)
        video_idx = -1
        for i, path in enumerate(self.video_files):
            if os.path.basename(path) == video_name: video_idx = i; break
            
        if video_idx == -1:
            video_base = os.path.splitext(video_name)[0]
            for i, path in enumerate(self.video_files):
                if os.path.splitext(os.path.basename(path))[0] == video_base: video_idx = i; break
                
        if video_idx == -1:
            QMessageBox.warning(self, "视频未找到", f"未找到与截图关联的视频：'{video_name}'"); return
            
        self.load_video(video_idx)
        self.current_frame = start_frame
        self.show_current_frame()
        self.timeline.set_current_frame(start_frame)
        self.play_forward()

    def capture_screenshot(self):
        if self.current_rgb_frame is None or self.current_video_index == -1:
            QMessageBox.warning(self, "提示", "当前无可用视频帧，无法截图"); return
            
        screenshot_dir = os.path.join(os.getcwd(), "screenshots")
        os.makedirs(screenshot_dir, exist_ok=True)
        video_basename = os.path.splitext(os.path.basename(self.video_files[self.current_video_index]))[0]
        timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        screenshot_path = os.path.normpath(os.path.join(screenshot_dir, f"{video_basename}_frame{self.current_frame}_{timestamp}.jpg"))
        
        try:
            h, w, ch = self.current_rgb_frame.shape
            qt_img = QImage(self.current_rgb_frame.data, w, h, w * ch, QImage.Format_RGB888)
            if qt_img.save(screenshot_path, 'JPG', 95):
                QMessageBox.information(self, "截图成功", f"截图已保存至：\n{screenshot_path}")
            else:
                QMessageBox.warning(self, "提示", "图片保存失败，请检查路径或权限")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"保存截图失败：{str(e)[:50]}")

    # ================= 辅助控制 =================
    def _save_play_state(self):
        self.was_playing_before_slider = self.is_playing
        if self.is_playing: self.pause()

    def timeline_changed(self, frame):
        self.current_frame = frame
        self.show_current_frame()

    def timeline_released(self, frame):
        self.current_frame = frame
        self.show_current_frame()
        if self.was_playing_before_slider:
            self.is_playing = True
            self.restart_timer()

    def get_next_speed(self, current, direction):
        if direction == "up":
            for s in DEFAULT_PLAYBACK_SPEEDS:
                if s > current: return s
            return DEFAULT_PLAYBACK_SPEEDS[-1]
        else:
            for s in reversed(DEFAULT_PLAYBACK_SPEEDS):
                if s < current: return s
            return DEFAULT_PLAYBACK_SPEEDS[0]

    def set_playback_speed(self, speed):
        self.playback_speed = speed
        self.speed_label.setText(f"{int(speed)}x" if speed == int(speed) else f"{speed:.2g}x")
        if self.is_playing: self.restart_timer()

    def increase_speed(self): self.set_playback_speed(self.get_next_speed(self.playback_speed, "up"))
    def decrease_speed(self): self.set_playback_speed(self.get_next_speed(self.playback_speed, "down"))

    def add_videos(self):
        files, _ = QFileDialog.getOpenFileNames(self, "选择视频文件", "", f"视频文件 (*{' *'.join(VIDEO_EXTENSIONS)});;所有文件 (*.*)")
        for f in files:
            if f not in self.video_files:
                self.video_files.append(f)
                self.list_widget.addItem(os.path.basename(f))
        if self.video_files and self.current_video_index == -1: self.load_video(0)

    def on_video_selected(self, item): self.load_video(self.list_widget.row(item))

    def jump_to_frame(self):
        target_file = self.file_input.text().strip()
        target_frame = self.frame_input.value()
        idx = -1
        for i, path in enumerate(self.video_files):
            if os.path.basename(path) == target_file: idx = i; break
            
        if idx == -1:
            QMessageBox.warning(self, "未找到", f"视频列表中没有文件：{target_file}"); return
            
        if idx != self.current_video_index: self.load_video(idx)
        
        if 0 <= target_frame < self.total_frames:
            self.current_frame = target_frame
            self.show_current_frame()
            self.timeline.set_current_frame(self.current_frame)
            self.pause()
        else:
            QMessageBox.warning(self, "帧号无效", f"帧号必须在 0 到 {self.total_frames - 1} 之间")

    def closeEvent(self, event):
        if self.reader:
            self.reader.release()
            self.reader = None
        event.accept()

class VideoLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._default_text = "请加载视频"
        self._pen_default = QPen(COLOR_TEXT_DEFAULT)
        self._font_default = QFont()
        self._font_default.setPointSize(14)

    def sizeHint(self): return QSize(800, 600)
    def minimumSizeHint(self): return QSize(100, 80)

    def paintEvent(self, event):
        if not self.pixmap():
            painter = QPainter(self)
            painter.fillRect(self.rect(), COLOR_BG_DEFAULT)
            painter.setPen(self._pen_default)
            painter.setFont(self._font_default)
            painter.drawText(self.rect(), Qt.AlignCenter, self._default_text)
        else:
            super().paintEvent(event)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, help="任务文件路径 (.txt)")
    args = parser.parse_args()
    
    app = QApplication(sys.argv)
    player = VideoPlayer()
    player.showMaximized()
    
    if args.task and os.path.isfile(args.task):
        QTimer.singleShot(100, lambda: player.load_task_file_from_path(args.task))
        
    sys.exit(app.exec())