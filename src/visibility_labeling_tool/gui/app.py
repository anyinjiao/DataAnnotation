import json, os, cv2, numpy as np
import time
from datetime import datetime
from PyQt5 import QtCore, QtGui, QtWidgets
from skimage.segmentation import mark_boundaries
from visibility_labeling_tool.gui.qimage import ndarray_to_qimage
# from visibility_labeling_tool.core.sp_labels import generate_sp_labels, PerceptualMergeConfig
# from visibility_labeling_tool.core.superpixel import HybridConfig
# from visibility_labeling_tool.core.yolo_superpixel_hybrid import (
#     HybridMin as YOLO_SP_HybridMin,
#     SuperpixelOptions as SPOptions,
#     YOLOOptions as YoloSPOptions,
# )
try:
    from ultralytics import YOLO
    from visibility_labeling_tool.core.yolo_superpixel_hybrid import YOLOHybridSegmenter, YOLOOptions, HybridOptions, SnapOptions
    _HAS_YOLO = True
except Exception:
    YOLO = None
    _HAS_YOLO = False

# -----------------------------
# Constants and Utility Functions
# -----------------------------
SUPPORTED_IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
SP_SUFFIX = "_sp.npy"           # Unified superpixel cache file suffix
SP_META_SUFFIX = "_sp_meta.json"  # Optional meta information file
# === Output directory (relative to the project root or the directory where the image is located) ===
OUTPUT_ROOT = "outputs"
SP_CACHE_DIR = os.path.join(OUTPUT_ROOT, "sp_cache")
LABELS_DIR   = os.path.join(OUTPUT_ROOT, "labels")
MAPS_DIR     = os.path.join(OUTPUT_ROOT, "maps")
PREVIEWS_DIR = os.path.join(OUTPUT_ROOT, "previews")
COLORMAPS_DIR = os.path.join(OUTPUT_ROOT, "colormaps")
LOGS_DIR     = os.path.join(OUTPUT_ROOT, "logs")
DEFAULT_YOLO_CLASSES = ["person","bicycle","car","motorcycle","bus","truck","traffic light","stop sign"]

# Create a directory (automatically generated when running for the first time)
for d in [SP_CACHE_DIR, LABELS_DIR, MAPS_DIR, PREVIEWS_DIR, COLORMAPS_DIR, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def draw_sp_boundaries_on_bgr(image_bgr: np.ndarray,
                              labels: np.ndarray,
                              color=(0, 255, 255)) -> np.ndarray:
    if image_bgr.dtype not in (np.float32, np.float64):
        img = image_bgr.astype(np.float32) / 255.0
    else:
        img = image_bgr
    marked = mark_boundaries(img[..., ::-1], labels, color=(color[2]/255, color[1]/255, color[0]/255))
    marked_bgr = (marked[..., ::-1] * 255).astype(np.uint8)
    return marked_bgr


def value_to_color_bgr(v: float) -> tuple:
    """
    0-1 夜间可见度（0=极差，1=很好）
    颜色风格参考德国气象/安全预警色：
    0.00 -> 紫 (extrem schlecht)
    0.25 -> 红 (sehr schlecht)
    0.50 -> 橙 (schlecht)
    0.75 -> 黄 (mäßig)
    1.00 -> 绿 (gut)
    返回 BGR 元组，用于 OpenCV / Qt。
    """
    v = float(np.clip(v, 0.0, 1.0))

    # 定义锚点 (value, BGR)
    anchors = [
        (0.00, (128,   0, 128)),  # 紫  (BGR)
        (0.25, (  0,   0, 255)),  # 红
        (0.50, (  0, 165, 255)),  # 橙 (OpenCV 里常用的橙色)
        (0.75, (  0, 255, 255)),  # 黄
        (1.00, (  0, 255,   0)),  # 绿
    ]

    # 找到 v 所在的区间 [v_i, v_j] ，做线性插值
    for i in range(len(anchors) - 1):
        v_i, c_i = anchors[i]
        v_j, c_j = anchors[i + 1]
        if v <= v_j:
            # 在 c_i 和 c_j 之间插值
            t = 0.0 if v_j == v_i else (v - v_i) / (v_j - v_i)
            b = int(c_i[0] + (c_j[0] - c_i[0]) * t)
            g = int(c_i[1] + (c_j[1] - c_i[1]) * t)
            r = int(c_i[2] + (c_j[2] - c_i[2]) * t)
            return (b, g, r)

    # 理论上不会走到这里，兜底返回绿色
    return anchors[-1][1]



def composite_preview(preview: np.ndarray, overlay: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    只在 overlay 有非零颜色的像素上做混合；其它像素保持原图亮度。
    这样不会出现“没标注的时候整幅图被压暗”的情况。
    """
    if preview is None:
        return overlay
    if overlay is None:
        return preview

    if preview.shape[:2] != overlay.shape[:2]:
        overlay = cv2.resize(overlay, (preview.shape[1], preview.shape[0]))

    # 掩码：overlay 有任何通道非 0 的地方才混合
    mask = (overlay[..., 0] != 0) | (overlay[..., 1] != 0) | (overlay[..., 2] != 0)

    result = preview.copy().astype(np.float32)

    if np.any(mask):
        p = preview.astype(np.float32)
        o = overlay.astype(np.float32)
        blended = cv2.addWeighted(p, 1 - alpha, o, alpha, 0)

        # 只把有标注的像素替换进去
        result[mask] = blended[mask]

    return result.astype(np.uint8)



def build_overlay_from_values(labels: np.ndarray, value_map: dict) -> np.ndarray:
    h, w = labels.shape[:2]
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    if not value_map:
        return overlay
    for sp_id, v in value_map.items():
        mask = (labels == int(sp_id))
        overlay[mask] = value_to_color_bgr(float(v))
    return overlay


def is_image_file(path: str) -> bool:
    ext = os.path.splitext(path)[1].lower()
    return ext in SUPPORTED_IMG_EXTS


def sp_cache_path_for_image(img_path: str) -> str:
    base, _ = os.path.splitext(img_path)
    return base + SP_SUFFIX


def sp_meta_path_for_image(img_path: str) -> str:
    base, _ = os.path.splitext(img_path)
    return base + SP_META_SUFFIX

def unique_path(base_path: str) -> str:
    """
    If the file already exists, _1, _2, ... will be automatically appended to the file name until it is unique.
    The original extension will be retained.
    """
    if not os.path.exists(base_path):
        return base_path
    root, ext = os.path.splitext(base_path)
    i = 1
    while True:
        new_path = f"{root}_{i}{ext}"
        if not os.path.exists(new_path):
            return new_path
        i += 1

# -----------------------------
# Vertical "Logit Axis" Controls
# -----------------------------
class LogitAxis(QtWidgets.QWidget):
    valueChanged = QtCore.pyqtSignal(float, float)  # (z, v)

    def __init__(self, z_min=-4.0, z_max=4.0, z_step=0.1, anchors=None, parent=None):
        super().__init__(parent)
        self.setFixedWidth(96)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.z_min, self.z_max = z_min, z_max
        self.z = 0.0
        self.z_step = z_step
        self.anchors = anchors or [-2.5, -1.67, -0.83, 0.0, 0.83, 1.67, 2.5]
        self.update()

    def current_v(self) -> float:
        return float(sigmoid(self.z))

    def wheelEvent(self, ev: QtGui.QWheelEvent):
        delta = ev.angleDelta().y()
        step = self.z_step
        mods = ev.modifiers()
        if mods & QtCore.Qt.ShiftModifier:
            step *= 2.5
        if mods & QtCore.Qt.ControlModifier:
            step *= 0.5
        if delta < 0:
            self.z = np.clip(self.z - step, self.z_min, self.z_max)
        elif delta > 0:
            self.z = np.clip(self.z + step, self.z_min, self.z_max)
        self.valueChanged.emit(self.z, self.current_v())
        self.update()

    def keyPressEvent(self, ev: QtGui.QKeyEvent):
        if ev.key() in (QtCore.Qt.Key_Up, QtCore.Qt.Key_W):
            self.z = np.clip(self.z + self.z_step, self.z_min, self.z_max)
        elif ev.key() in (QtCore.Qt.Key_Down, QtCore.Qt.Key_S):
            self.z = np.clip(self.z - self.z_step, self.z_min, self.z_max)
        elif ev.key() == QtCore.Qt.Key_Space:
            self.z = min(self.anchors, key=lambda a: abs(a - self.z))
        self.valueChanged.emit(self.z, self.current_v())
        self.update()

    def mousePressEvent(self, ev: QtGui.QMouseEvent):
        y = ev.y(); H = max(1, self.height()-1)
        frac = 1.0 - np.clip(y / H, 0.0, 1.0)
        self.z = self.z_min + frac * (self.z_max - self.z_min)
        self.valueChanged.emit(self.z, self.current_v())
        self.update()

    def paintEvent(self, ev: QtGui.QPaintEvent):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = self.rect().adjusted(20, 8, -20, -8)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(30, 30, 30))
        p.drawRoundedRect(rect, 8, 8)

        grad = QtGui.QLinearGradient(rect.topLeft(), rect.bottomLeft())
        for i in range(11):
            t = i / 10.0
            c = value_to_color_bgr(t)
            grad.setColorAt(1.0 - t, QtGui.QColor(c[2], c[1], c[0]))
        p.setBrush(QtGui.QBrush(grad))
        p.drawRoundedRect(rect.adjusted(10, 6, -10, -6), 6, 6)

        H = rect.height()-12
        frac = (self.z - self.z_min) / (self.z_max - self.z_min)
        y = rect.bottom() - 6 - int(frac * H)
        p.setPen(QtGui.QPen(QtGui.QColor(240, 240, 240), 2))
        p.drawLine(rect.left()+4, y, rect.right()-4, y)

        p.setPen(QtGui.QPen(QtGui.QColor(200, 200, 200, 160), 1))
        for a in self.anchors:
            frac = (a - self.z_min) / (self.z_max - self.z_min)
            yk = rect.bottom() - 6 - int(frac * H)
            p.drawLine(rect.left()+2, yk, rect.right()-2, yk)

        v = self.current_v()
        txt = f"z={self.z:.2f}\nv={v:.3f}"
        p.setPen(QtGui.QColor(230,230,230))
        p.drawText(4, 16, txt)
        p.end()

class ImagePreviewWindow(QtWidgets.QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("原图预览")

        self.label = QtWidgets.QLabel(alignment=QtCore.Qt.AlignCenter)
        self.label.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored,
            QtWidgets.QSizePolicy.Ignored
        )
        self.setCentralWidget(self.label)

        self._orig_pixmap = None  # 保存原始大小的 pixmap

    def set_image(self, img_bgr):
        if img_bgr is None:
            self._orig_pixmap = None
            self.label.clear()
            return

        # 注意：ndarray_to_qimage 里已经处理好颜色了，这里不要再 cvtColor
        qimg = ndarray_to_qimage(img_bgr)
        self._orig_pixmap = QtGui.QPixmap.fromImage(qimg)
        self._update_scaled_pixmap()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_scaled_pixmap()

    def _update_scaled_pixmap(self):
        """根据当前窗口高度，把图片按高度等比缩放，让上下尽量贴边"""
        if self._orig_pixmap is None:
            return

        avail = self.centralWidget().size()
        if avail.height() <= 0:
            return

        # 只按高度缩放，保证高度贴边，保持比例
        scaled = self._orig_pixmap.scaledToHeight(
            avail.height(),
            QtCore.Qt.SmoothTransformation
        )
        self.label.setPixmap(scaled)


# -----------------------------
# Main Window: Added "Batch Calculate Superpixels" and "Auto-Load Cache"
# -----------------------------
class Annotator(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.image_bgr = None
        self.sp_labels = None
        self.alpha = 0.45
        self.show_boundaries = True
        self.value_map = {}  # {sp_id: v in [0,1]}
        self._qimg_cache = None
        self._last_img_path = None
        self._annot_start_time = None
        self._annot_start_dt = None
        self._annot_current_img = None
        self.zoom = 1.0
        self.raw_preview_window = None  # 用来保存原图预览窗口
        self._is_drawing = False

        self.min_zoom = 0.1
        self.max_zoom = 8.0

        self.raw_preview_window = None

        self.setStyleSheet("""
            /* 整体背景 */
            QWidget {
                background-color: #000000;
                color: #e0e0e0;
                font-size: 14px;
            }

            /* 主窗口黑边框 */
            QMainWindow {
                border: 2px solid #000000;
            }

            /* 工具栏 */
            QToolBar {
                background: #111111;
                border-bottom: 1px solid #000000;
            }

            /* 按钮 */
            QPushButton, QToolButton {
                background-color: #1a1a1a;
                border: 1px solid #333333;
                padding: 4px 8px;
                border-radius: 4px;
            }
            QPushButton:hover, QToolButton:hover {
                background-color: #222222;
                border: 1px solid #555555;
            }

            /* 下拉菜单 */
            QMenu {
                background-color: #1a1a1a;
                border: 1px solid #333333;
            }
            QMenu::item:selected {
                background-color: #333333;
            }

            /* 滚动区域 */
            QScrollArea {
                border: 2px solid #000000;
                background-color: #000000;
            }

            /* 图片 QLabel */
            QLabel {
                background-color: #000000;
                border: 2px solid #000000;
            }

            /* 滚动条 */
            QScrollBar:vertical, QScrollBar:horizontal {
                background: #111111;
                width: 12px;
                height: 12px;
                margin: 0px;
                border: 1px solid #000000;
            }
            QScrollBar::handle {
                background: #444444;
                border-radius: 4px;
            }
            QScrollBar::handle:hover {
                background: #555555;
            }

            /* 状态栏 */
            QStatusBar {
                background-color: #111111;
                color: #dddddd;
                border-top: 1px solid #000000;
            }
        """)

        QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Left), self, activated=self._prev_image)
        QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Right), self, activated=self._next_image)
        # --- Toolbar: Open / Save / Export ---
        open_act = QtWidgets.QAction("Open image", self)
        open_act.triggered.connect(self.open_image)

        save_act = QtWidgets.QAction("Save JSON", self)
        save_act.triggered.connect(self.save_json)

        export_map_act = QtWidgets.QAction("Export Map", self)
        export_map_act.triggered.connect(self.export_visibility_maps)

        export_sp_act = QtWidgets.QAction("Export SP", self)
        export_sp_act.triggered.connect(self.export_sp_labels)

        onekey_export_act = QtWidgets.QAction("One-Click Export", self)
        onekey_export_act.triggered.connect(self.export_all_now)

        export_menu = QtWidgets.QMenu("Export", self)
        export_menu.addAction(save_act)
        export_menu.addAction(export_map_act)
        export_menu.addAction(export_sp_act)
        export_menu.addSeparator()
        export_menu.addAction(onekey_export_act)

        export_menu_btn = QtWidgets.QToolButton()
        export_menu_btn.setText("Export ▼")
        export_menu_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        export_menu_btn.setMenu(export_menu)

        toggle_bd_act = QtWidgets.QAction("Boundaries", self, checkable=True)
        toggle_bd_act.setChecked(True)
        toggle_bd_act.toggled.connect(self.on_toggle_boundaries)

        #batch_sp_act = QtWidgets.QAction("Batch SP", self)
        #batch_sp_act.triggered.connect(self.batch_compute_superpixels)

        tb = self.addToolBar("Main")
        tb.addAction(open_act)
        tb.addWidget(export_menu_btn)
        tb.addAction(toggle_bd_act)
        #tb.addAction(batch_sp_act)

        # Left: image; right: logit axis
        central = QtWidgets.QWidget(); self.setCentralWidget(central)
        lay = QtWidgets.QHBoxLayout(central); lay.setContentsMargins(6,6,6,6)

        self.view = QtWidgets.QLabel(alignment=QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        self.view.setMinimumSize(640, 480)
        self.view.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.view.setBackgroundRole(QtGui.QPalette.Base)
        self.view.setAutoFillBackground(True)

        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(False)
        self.scroll.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        self.scroll.setWidget(self.view)
        lay.addWidget(self.scroll, 1)
        self.axis = LogitAxis(parent=self)
        self.axis.valueChanged.connect(self.on_axis_changed)
        lay.addWidget(self.axis)

        self.scroll.viewport().installEventFilter(self)

        # 绑定滚轮缩放/调轴
        self.view.wheelEvent = self.on_view_wheel

        # === 按住左键拖动涂色 ===
        self.view.mousePressEvent = self.on_mouse_press
        self.view.mouseMoveEvent = self.on_mouse_move
        self.view.mouseReleaseEvent = self.on_mouse_release

        self.statusBar().showMessage("Ready. Open the image and start annotating. Use the mouse wheel (↑↓) to adjust z; use Space to snap to the nearest anchor point; and click on the image to assign superpixels.")

        # 新增：根据“图片名+方法+labels”规则寻找 npy

    def show_raw_image_window(self):
        """弹出/更新一个只显示原图的新窗口，并最大化"""
        if self.image_bgr is None:
            return

        if self.raw_preview_window is None:
            self.raw_preview_window = ImagePreviewWindow(self)

        self.raw_preview_window.set_image(self.image_bgr)
        self.raw_preview_window.showMaximized()  # 默认全屏
        self.raw_preview_window.raise_()
        self.raw_preview_window.activateWindow()

    def find_precomputed_sp_labels(self, img_path: str) -> str:
        """
        在图片所在目录中查找：以图片名开头、以 '_labels.npy' 结尾的文件。
        例：
          17_color_rgb_clip.png
          -> 17_color_rgb_clip_yolo_sam_keep_superpixels_labels.npy
        """
        folder = os.path.dirname(img_path)
        base = os.path.splitext(os.path.basename(img_path))[0]  # 17_color_rgb_clip

        candidates = []
        for name in os.listdir(folder):
            if not name.endswith("_labels.npy"):
                continue
            if not name.startswith(base + "_"):
                continue
            candidates.append(os.path.join(folder, name))

        if not candidates:
            return None

        # 如果有多个，就按名字排序选第一个（你一般一个图片只会有一个）
        candidates.sort()
        return candidates[0]
    # ---------- Superpixel calculation (single image/batch) and caching ----------
    def compute_superpixels(self, image_bgr: np.ndarray):
        # """接入 yolo_superpixel：先全图超像素，再做实例分割，保留实例内部超像素并确保与外部不连通。
        #    上色(value_map->overlay)沿用原逻辑，sp_labels 只更换来源。
        # """
        # # --- 优先：使用你提供的 HybridMin（sp_first + preserve_inst_sp） ---
        # if _HAS_YOLO:
        #     try:
        #         # 你现有的 YOLO 权重文件名；可按需改成 yolov8/11 等
        #         yolo_weights = "yolo11x-seg.pt"  # 与原来保持一致的默认路径
        #         sp_opt = SPOptions(
        #             mode="slic0",  # 速度&稳定性优先；如需更“感知一致”可换 "ms-ssim"
        #             n_segments=1200,
        #             compactness=6.0,
        #             sigma=1.8,
        #             ssim_resize=0.9
        #         )
        #         yopt = YoloSPOptions(
        #             weights=yolo_weights,
        #             conf=0.25,
        #             iou=0.7,  # 与你原 YOLOHybridSegmenter 配置相近
        #             retina_masks=True
        #         )
        #         seg = YOLO_SP_HybridMin(yopt=yopt, sp_opt=sp_opt)
        #
        #         img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        #         # 关键：先超像素，再实例分割；实例内部保留超像素并“改名”成不与外部连通的新ID
        #         labels, meta = seg.merge_spfirst(img_rgb, preserve_inst_sp=True)
        #
        #         # 接回 GUI：刷新 sp_labels 与视图；上色逻辑保持 value_map→overlay 不变
        #         self.sp_labels = labels.astype(np.int32)
        #         self.value_map.clear()
        #         self.refresh_view()
        #
        #         # 打印信息更友好一些
        #         n_inst = len(meta.get("instances", []))
        #         n_lab = int(meta.get("n_labels", int(labels.max() + 1)))
        #         print(f"[YOLO-SP] sp_first=True, preserve_inst_sp=True | instances={n_inst} | labels={n_lab}")
        #
        #         return self.sp_labels, meta
        #     except Exception as e:
        #         print("[YOLO-SP] 失败，回退到普通超像素：", e)
        raise RuntimeError("Superpixel computation is disabled. Only precomputed label npy files are supported.")


        # # --- 回退路径：沿用你原本的纯超像素（不依赖YOLO） ---
        # cfg = PerceptualMergeConfig(grad_weight=0.5, k_weber=0.02, ppd=60.0)
        # hcfg = HybridConfig(grad_weight=0.5, easy_ratio=0.5, ssim_eps=1e-4, crop_margin=8, resize_factor=1.0)
        # sp_labels, meta = generate_sp_labels(
        #     image_bgr, mode="ssim", n_segments=1200, compactness=15.0,
        #     cfg=cfg, hcfg=hcfg, ssim_fast=True
        # )
        # return sp_labels, meta

    def compute_and_cache_sp_for_image_path(self, img_path: str, overwrite: bool = False):
        sp_path = sp_cache_path_for_image(img_path)
        meta_path = sp_meta_path_for_image(img_path)
        if (not overwrite) and os.path.exists(sp_path):
            try:
                labels = np.load(sp_path)
                return labels, {"cached": True}
            except Exception:
                pass  # Recalculate if cache is corrupted
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to load image: {img_path}")
        labels, meta = self.compute_superpixels(img)
        try:
            np.save(sp_path, labels.astype(np.int32))
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump({"n_segments": int(meta.get("n_segments", int(labels.max()+1))),
                           "image_shape": list(img.shape),
                           "algo": "ssim",
                           "params": {"n_segments": 600, "compactness": 10.0},
                           }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print("Warning: failed to save SP cache:", e)
        return labels, meta

    def batch_compute_superpixels(self):
        """Select a folder, batch calculate superpixels for all images in it and cache them in *_sp.npy files with the same name."""
        dir_path = QtWidgets.QFileDialog.getExistingDirectory(self, "Select folder for batch SP", "")
        if not dir_path:
            return

        img_list = []
        for name in sorted(os.listdir(dir_path)):
            path = os.path.join(dir_path, name)
            if os.path.isfile(path) and is_image_file(path):
                img_list.append(path)
        if not img_list:
            QtWidgets.QMessageBox.information(self, "Batch SP", "There are no images that can be processed in this folder。")
            return


        prog = QtWidgets.QProgressDialog("Batch computing superpixels...", "Cancel", 0, len(img_list), self)
        prog.setWindowModality(QtCore.Qt.WindowModal)
        prog.setAutoClose(True)
        prog.setMinimumDuration(0)

        skipped, done, failed = 0, 0, 0
        for i, img_path in enumerate(img_list, 1):
            QtWidgets.QApplication.processEvents()
            if prog.wasCanceled():
                break
            prog.setValue(i-1)
            sp_path = sp_cache_path_for_image(img_path)
            if os.path.exists(sp_path):
                skipped += 1
                continue
            try:
                _labels, _meta = self.compute_and_cache_sp_for_image_path(img_path, overwrite=False)
                done += 1
            except Exception as e:
                print("Batch SP error for", img_path, e)
                failed += 1
        prog.setValue(len(img_list))
        self.statusBar().showMessage(f"Batch SP finish：Newly generated {done}，Skip already exists {skipped}，Failed {failed}。")
        QtWidgets.QMessageBox.information(self, "Batch SP", f"finish：Newly generated {done}\nSkip already exists {skipped}\nFailed {failed}")

    # -------------- Data flow --------------
    # -------------- Data flow --------------
    def open_image(self):
        self._stop_and_log_timer()

        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select picture", "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)"
        )
        if not path:
            return

        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            QtWidgets.QMessageBox.warning(self, "Error", "Failed to load image.")
            return

        # 先保存当前图片
        self.image_bgr = img
        self._last_img_path = path
        self.fit_image_to_window_height()

        self.show_raw_image_window()

        # 只从预计算好的 *_labels.npy 加载超像素
        sp_path = self.find_precomputed_sp_labels(path)
        if sp_path is None:
            QtWidgets.QMessageBox.warning(
                self,
                "Error",
                "未找到对应的超像素标签文件（格式：图片名_方法_labels.npy），并且已禁用自动计算。"
            )
            self.sp_labels = None
            self.value_map.clear()
            self.refresh_view()
            return

        try:
            self.sp_labels = np.load(sp_path)
            n_segments = int(self.sp_labels.max() + 1)
            self.statusBar().showMessage(
                f"Loaded {os.path.basename(path)} | segments≈{n_segments} "
                f"(from {os.path.basename(sp_path)})"
            )

            # ✅ 成功加载之后：清空旧标注、重置缩放并刷新界面 + 开始计时
            self.value_map.clear()
            self.zoom = 1.0
            self.refresh_view()
            self._start_annot_timer(path)

        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self,
                "Error",
                f"load label failed：\n{sp_path}\n\n{e}"
            )
            self.sp_labels = None
            self.value_map.clear()
            self.refresh_view()
            return

    def _load_image_and_sp(self, path):
        self._stop_and_log_timer()

        self.image_bgr = cv2.imread(path)
        if self.image_bgr is None:
            return
        self._last_img_path = path
        self.fit_image_to_window_height()

        self.show_raw_image_window()

        sp_path = self.find_precomputed_sp_labels(path)
        if sp_path is None:
            QtWidgets.QMessageBox.warning(
                self,
                "Error",
                f"未找到对应的超像素标签文件（格式：图片名_方法_labels.npy）：\n{os.path.basename(path)}"
            )
            self.sp_labels = None
            self.value_map.clear()
            self.refresh_view()
            return

        try:
            self.sp_labels = np.load(sp_path)
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self,
                "Error",
                f"加载超像素标签失败：\n{sp_path}\n\n{e}"
            )
            self.sp_labels = None
            self.value_map.clear()
            self.refresh_view()
            return

        self.value_map.clear()
        self.refresh_view()
        self.statusBar().showMessage(
            f"Loaded {os.path.basename(path)} (SP from {os.path.basename(sp_path)})"
        )

        self._start_annot_timer(path)


    def _prev_image(self):
        if not self._last_img_path:
            return
        folder = os.path.dirname(self._last_img_path)
        files = [f for f in sorted(os.listdir(folder)) if is_image_file(f)]
        if not files:
            return
        current = os.path.basename(self._last_img_path)
        try:
            idx = files.index(current)
        except ValueError:
            return
        idx = (idx - 1) % len(files)
        next_path = os.path.join(folder, files[idx])
        self._load_image_and_sp(next_path)

    def _next_image(self):
        if not self._last_img_path:
            return
        folder = os.path.dirname(self._last_img_path)
        files = [f for f in sorted(os.listdir(folder)) if is_image_file(f)]
        if not files:
            return
        current = os.path.basename(self._last_img_path)
        try:
            idx = files.index(current)
        except ValueError:
            return
        idx = (idx + 1) % len(files)
        next_path = os.path.join(folder, files[idx])
        self._load_image_and_sp(next_path)

    def fit_image_to_window_height(self):
        """根据 ScrollArea 的可见高度，把 zoom 调整到刚好让图片高度贴近上下边框"""
        if self.image_bgr is None:
            return
        img_h = self.image_bgr.shape[0]
        vp_h = self.scroll.viewport().height()  # ScrollArea 可见区域高度
        if img_h <= 0 or vp_h <= 0:
            return

        zoom = vp_h / img_h
        # 限制在 [min_zoom, max_zoom] 范围内
        zoom = max(self.min_zoom, min(self.max_zoom, zoom))
        self.zoom = zoom

    def refresh_view(self):
        # 没有图片就啥也不画
        if self.image_bgr is None:
            self.view.clear()
            self._qimg_cache = None
            return

        preview = self.image_bgr.copy()

        # 只有在有超像素标签时才去做上色和边界
        if self.sp_labels is not None:
            # 有标注值才画 overlay，没有就直接原图即可
            if self.value_map:
                overlay = build_overlay_from_values(self.sp_labels, self.value_map)
                preview = composite_preview(preview, overlay, alpha=self.alpha)

            if self.show_boundaries:
                preview = draw_sp_boundaries_on_bgr(preview, self.sp_labels, color=(0, 255, 255))

        qimg = ndarray_to_qimage(preview)
        self._qimg_cache = qimg

        if abs(self.zoom - 1.0) < 1e-6:
            pix = QtGui.QPixmap.fromImage(qimg)
        else:
            scaled = qimg.scaled(
                int(qimg.width() * self.zoom),
                int(qimg.height() * self.zoom),
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation
            )
            pix = QtGui.QPixmap.fromImage(scaled)

        self.view.setPixmap(pix)
        self.view.resize(pix.size())

    def _start_annot_timer(self, img_path: str):
        """Called after loading/switching to an image: start timing and record the start time."""
        self._annot_current_img = os.path.basename(img_path)
        self._annot_start_time = time.time()
        self._annot_start_dt = datetime.now()

    def _stop_and_log_timer(self):
        """Call before leaving the current image: stop timing and write to the log in the format."""
        if self._annot_start_time is None or self._annot_current_img is None:
            return
        elapsed = time.time() - self._annot_start_time
        date_str = self._annot_start_dt.strftime("%Y/%m/%d %H:%M:%S")
        line = f"{self._annot_current_img} time: {elapsed:.2f} s date: {date_str}\n"
        log_path = os.path.join(LOGS_DIR, "annot_time_log.txt")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line)

        self._annot_start_time = None
        self._annot_start_dt = None
        self._annot_current_img = None

    # -------------- Interaction --------------
    def on_axis_changed(self, z: float, v: float):
        self.statusBar().showMessage(f"z={z:.2f}, v={v:.3f}  | Mouse click image properties；Shift×2.5 / Ctrl×0.5 step size")

    def on_view_wheel(self, ev: QtGui.QWheelEvent):
        mods = ev.modifiers()

        if mods & QtCore.Qt.ControlModifier:
            self._zoom_by_wheel(ev)
            ev.accept()
            return

        if mods & QtCore.Qt.ShiftModifier:
            self._pan_by_wheel(ev)
            ev.accept()
            return
        try:

            self.axis.wheelEvent(ev)
        finally:
            ev.accept()

    def _pan_by_wheel(self, ev: QtGui.QWheelEvent):
        hbar = self.scroll.horizontalScrollBar()
        vbar = self.scroll.verticalScrollBar()

        pd = ev.pixelDelta()
        if not pd.isNull():
            dx, dy = pd.x(), pd.y()

            vbar.setValue(vbar.value() - dy)
            hbar.setValue(hbar.value() - dx)
            return

        ad = ev.angleDelta()
        steps_x = ad.x() / 120.0
        steps_y = ad.y() / 120.0

        px_step = 60
        if steps_y:
            vbar.setValue(vbar.value() - int(steps_y * px_step))
        if steps_x:
            hbar.setValue(hbar.value() - int(steps_x * px_step))

    def eventFilter(self, obj, ev):
        # 把滚轮事件从 viewport 拦下，交给我们自己的 on_view_wheel
        if obj is self.scroll.viewport() and ev.type() == QtCore.QEvent.Wheel:
            self.on_view_wheel(ev)
            return True  # 已处理，阻止 ScrollArea 默认滚动
        return super().eventFilter(obj, ev)

    def _event_pos_to_qpoint(self, ev: QtGui.QWheelEvent) -> QtCore.QPoint:
        pos_method = getattr(ev, "position", None)
        if callable(pos_method):
            return pos_method().toPoint()

        # 老版本：pos() 可能是 QPoint，也可能是 QPointF（不同打包/平台会有差异）
        p = ev.pos()
        if isinstance(p, QtCore.QPointF):
            return QtCore.QPoint(int(p.x()), int(p.y()))
        return p  # 已经是 QPoint

    def _zoom_by_wheel(self, ev: QtGui.QWheelEvent):
        if self._qimg_cache is None:
            return

        delta = ev.angleDelta().y()
        step_up, step_down = 1.25, 0.8
        factor = step_up if delta > 0 else step_down

        old_zoom = self.zoom
        new_zoom = np.clip(old_zoom * factor, self.min_zoom, self.max_zoom)
        if abs(new_zoom - old_zoom) < 1e-6:
            return

        vp = self.scroll.viewport()
        cursor_pt = self._event_pos_to_qpoint(ev)
        vp_pos = self.view.mapTo(vp, cursor_pt)

        hbar = self.scroll.horizontalScrollBar()
        vbar = self.scroll.verticalScrollBar()

        img_w, img_h = self._qimg_cache.width(), self._qimg_cache.height()
        old_disp_w = int(img_w * old_zoom)
        old_disp_h = int(img_h * old_zoom)

        anchor_x = (hbar.value() + vp_pos.x()) / max(1, old_disp_w)
        anchor_y = (vbar.value() + vp_pos.y()) / max(1, old_disp_h)

        self.zoom = float(new_zoom)
        self.refresh_view()


        new_disp_w = int(img_w * self.zoom)
        new_disp_h = int(img_h * self.zoom)
        hbar.setValue(int(anchor_x * new_disp_w - vp_pos.x()))
        vbar.setValue(int(anchor_y * new_disp_h - vp_pos.y()))

    def img_coords(self, pos):
        pix = self.view.pixmap()
        if pix is None or self._qimg_cache is None:
            return None

        x = int(pos.x() / max(1e-6, self.zoom))
        y = int(pos.y() / max(1e-6, self.zoom))

        W, H = self._qimg_cache.width(), self._qimg_cache.height()
        if x < 0 or y < 0 or x >= W or y >= H:
            return None
        return x, y

    def _paint_at_pos(self, pos: QtCore.QPoint):
        """在当前鼠标位置对应的超像素上色（或取消上色）"""
        if self.image_bgr is None or self.sp_labels is None:
            return

        xy = self.img_coords(pos)
        if xy is None:
            return
        x, y = xy

        sp_id = int(self.sp_labels[y, x])
        v = float(self.axis.current_v())
        prev = self.value_map.get(sp_id, None)

        # 与原来点击逻辑保持一致：同一个值再次涂就相当于“取消”
        if prev is not None and abs(prev - v) < 1e-3:
            self.value_map.pop(sp_id, None)
        else:
            self.value_map[sp_id] = v

        self.refresh_view()

    def on_click(self, ev: QtGui.QMouseEvent):
        """如果你还想保留单击涂色，也可以继续用这个（现在没直接绑定了）"""
        if ev.button() == QtCore.Qt.LeftButton:
            self._paint_at_pos(ev.pos())

    def on_mouse_press(self, ev: QtGui.QMouseEvent):
        # 只在左键按下时开始“涂色模式”
        if ev.button() == QtCore.Qt.LeftButton:
            self._is_drawing = True
            self._paint_at_pos(ev.pos())

    def on_mouse_move(self, ev: QtGui.QMouseEvent):
        # 鼠标在按下状态移动时，经过的每个超像素都会被赋值
        if self._is_drawing:
            self._paint_at_pos(ev.pos())

    def on_mouse_release(self, ev: QtGui.QMouseEvent):
        if ev.button() == QtCore.Qt.LeftButton:
            self._is_drawing = False
    def on_toggle_boundaries(self, checked: bool):
        self.show_boundaries = bool(checked)
        self.refresh_view()

    # -------------- Export --------------
    def save_json(self):
        if self.sp_labels is None:
            return
        basename = os.path.splitext(os.path.basename(self._last_img_path))[0]
        path = unique_path(os.path.join(LABELS_DIR, f"{basename}_labels.json"))

        data = {"value_map": {int(k): float(v) for k, v in self.value_map.items()}}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        # self.statusBar().showMessage(f"Saved: {path}")

    def export_visibility_maps(self):
        if self.sp_labels is None:
            return
        h, w = self.sp_labels.shape[:2]
        vmap = np.zeros((h, w), dtype=np.float32)
        for sp_id, v in self.value_map.items():
            vmap[self.sp_labels == int(sp_id)] = float(v)
        base, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export visibility map (choose base name)", "", "NumPy (*.npy)")
        if not base:
            return
        base_noext = os.path.splitext(base)[0]
        basename = os.path.splitext(os.path.basename(self._last_img_path))[0]
        np.save(unique_path(os.path.join(MAPS_DIR, f"{basename}_visibility.npy")), vmap)
        preview8 = (np.clip(vmap, 0, 1) * 255.0 + 0.5).astype(np.uint8)
        colormap = cv2.applyColorMap(preview8, cv2.COLORMAP_TURBO)  # cv2.COLORMAP_JET
        cv2.imwrite(unique_path(os.path.join(COLORMAPS_DIR, f"{basename}_colormap.png")), colormap)

    def export_sp_labels(self):
        if self.sp_labels is None:
            QtWidgets.QMessageBox.information(self, "Export SP", "No superpixels to export yet.")
            return
        basename = os.path.splitext(os.path.basename(self._last_img_path))[0]
        path = unique_path(os.path.join(SP_CACHE_DIR, f"{basename}_sp.npy"))
        np.save(path, self.sp_labels.astype(np.int32))

    def keyPressEvent(self, ev: QtGui.QKeyEvent):
        if not self._last_img_path:
            return
        key = ev.key()
        if key not in (QtCore.Qt.Key_Left, QtCore.Qt.Key_Right):
            return

        folder = os.path.dirname(self._last_img_path)
        files = [f for f in sorted(os.listdir(folder)) if is_image_file(f)]
        if not files:
            return
        current = os.path.basename(self._last_img_path)
        try:
            idx = files.index(current)
        except ValueError:
            return

        if key == QtCore.Qt.Key_Left:
            idx = (idx - 1) % len(files)
        elif key == QtCore.Qt.Key_Right:
            idx = (idx + 1) % len(files)

        next_path = os.path.join(folder, files[idx])
        self._load_image_and_sp(next_path)

    def closeEvent(self, event: QtGui.QCloseEvent):
        # 退出前为当前图片补一笔日志
        try:
            self._stop_and_log_timer()
        finally:
            super().closeEvent(event)

    def export_all_now(self):
        if self.image_bgr is None or self.sp_labels is None or not self._last_img_path:
            QtWidgets.QMessageBox.information(self, "Export", "There is currently no content to export")
            return

        # 1) Base name and directory (use Plan A constants; if not defined, create them in place)
        basename = os.path.splitext(os.path.basename(self._last_img_path))[0]
        try:
            _ = [SP_CACHE_DIR, LABELS_DIR, MAPS_DIR, PREVIEWS_DIR, COLORMAPS_DIR]  # 仅用于检测是否已定义
        except NameError:
            # Fallback: Create outputs/ structure nearby
            output_root = os.path.join(os.path.dirname(self._last_img_path), "outputs")
            sp_dir = os.path.join(output_root, "sp_cache")
            labels_dir = os.path.join(output_root, "labels")
            maps_dir = os.path.join(output_root, "maps")
            previews_dir = os.path.join(output_root, "previews")
            colormaps_dir = os.path.join(output_root, "colormaps")
            for d in [sp_dir, labels_dir, maps_dir, previews_dir, colormaps_dir]:
                os.makedirs(d, exist_ok=True)
        else:
            sp_dir, labels_dir, maps_dir, previews_dir, colormaps_dir = (
                SP_CACHE_DIR, LABELS_DIR, MAPS_DIR, PREVIEWS_DIR, COLORMAPS_DIR
            )

        # 2) Superpixel cache (make sure there is also a copy on disk)
        sp_path = unique_path(os.path.join(sp_dir, f"{basename}_sp.npy"))
        np.save(sp_path, self.sp_labels.astype(np.int32))
        meta = {
            "n_segments": int(self.sp_labels.max() + 1),
            "image_shape": list(self.image_bgr.shape),
            "algo": "ssim",
            "params": {"n_segments": 600, "compactness": 10.0},
        }
        with open(unique_path(os.path.join(sp_dir, f"{basename}_sp_meta.json")), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        # 3) Annotating JSON (value_map)
        labels_path = unique_path(os.path.join(labels_dir, f"{basename}_labels.json"))
        with open(labels_path, "w", encoding="utf-8") as f:
            json.dump({"value_map": {int(k): float(v) for k, v in self.value_map.items()}}, f, ensure_ascii=False,
                      indent=2)

        # 4) Visibility Map + Preview + Pseudo Color
        h, w = self.sp_labels.shape[:2]
        vmap = np.zeros((h, w), dtype=np.float32)
        for sp_id, v in self.value_map.items():
            vmap[self.sp_labels == int(sp_id)] = float(v)
        np.save(unique_path(os.path.join(maps_dir, f"{basename}_visibility.npy")), vmap)

        preview8 = (np.clip(vmap, 0, 1) * 255.0 + 0.5).astype(np.uint8)
        cv2.imwrite(unique_path(os.path.join(previews_dir, f"{basename}_preview.png")), preview8)

        color = build_overlay_from_values(self.sp_labels, {int(k): float(v) for k, v in self.value_map.items()})
        cv2.imwrite(unique_path(os.path.join(colormaps_dir, f"{basename}_colormap.png")), color)

        self.statusBar().showMessage(f"One-click export completed：{basename}")
        QtWidgets.QMessageBox.information(self, "Export", "One-click export completed！")


if __name__ == "__main__":
    app = QtWidgets.QApplication([])
    w = Annotator()
    w.setWindowTitle("Night Visibility Annotator (logit axis + batch SP)")
    w.showMaximized()  # 启动就是最大化
    app.exec_()

