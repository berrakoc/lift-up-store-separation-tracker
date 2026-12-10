"""Analysis sekmesi: çalıştırma, ilerleme ve frame görüntüleyici (marker takibi + frame bilgisi)."""

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import (QCheckBox, QGraphicsScene, QGraphicsView, QHBoxLayout, QHeaderView,
                               QPlainTextEdit, QProgressBar, QPushButton, QSlider, QSplitter, QStyle,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from sst.detect.video import draw_marker
from sst.gui.model import AXIS_LABELS, STATUS_TEXT
from sst.gui.theme import BAD, MUTED, OK, Card, fit_table, label

CYAN = (255, 255, 0)


class ImageView(QGraphicsView):
    """Tekerlek: yakınlaştır. Sürükle: kaydır. Çift tık: sığdır."""

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.item = self.scene().addPixmap(QPixmap())
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setBackgroundBrush(QColor("#10151c"))
        self.setToolTip("Mouse wheel: zoom  ·  Drag: pan  ·  Double click: fit")
        self.auto_fit = True
        self.has_image = False

    def drawForeground(self, painter, rect):
        if not self.has_image:                              # boş durum: ne yapılacağı yazsın
            painter.resetTransform()
            painter.setPen(QColor("#8b99ad"))
            painter.drawText(self.viewport().rect(), Qt.AlignCenter,
                             "No results yet.\nSet the inputs, then press “Run analysis”.")

    def clear(self):
        self.has_image = False
        self.item.setPixmap(QPixmap())
        self.viewport().update()

    def show_image(self, bgr):
        h, w = bgr.shape[:2]
        image = QImage(np.ascontiguousarray(bgr).data, w, h, 3 * w, QImage.Format_BGR888).copy()
        self.item.setPixmap(QPixmap.fromImage(image))
        self.has_image = True
        self.scene().setSceneRect(0, 0, w, h)
        if self.auto_fit:
            self.fit()

    def fit(self):
        self.auto_fit = True
        self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)

    def wheelEvent(self, event):
        self.auto_fit = False
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)

    def mouseDoubleClickEvent(self, event):
        self.fit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.auto_fit:
            self.fit()


class AnalysisTab(QWidget):
    run_requested = Signal()
    cancel_requested = Signal()
    results_requested = Signal()
    frame_changed = Signal(int)             # satır indeksi

    def __init__(self):
        super().__init__()
        self.results = None

        self.run_button = QPushButton("▶  Run analysis")
        self.run_button.setObjectName("primary")
        self.run_button.setEnabled(False)
        self.run_button.clicked.connect(self.run_requested.emit)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_requested.emit)
        self.video_check = QCheckBox("Also create presentation video")
        self.bar = QProgressBar()
        self.stage = label("Ready")
        self.stage.setMinimumWidth(230)
        self.results_button = QPushButton("View results  →")
        self.results_button.setEnabled(False)
        self.results_button.clicked.connect(self.results_requested.emit)
        run_card = Card()
        top = QHBoxLayout()
        for widget in (self.run_button, self.cancel_button, self.video_check, self.bar, self.stage,
                       self.results_button):
            top.addWidget(widget, 1 if widget is self.bar else 0)
        run_card.body.addLayout(top)

        self.view = ImageView()
        self.show_detections = QCheckBox("Detected markers (green, with ID)")
        self.show_reprojection = QCheckBox("Corners reprojected from the pose (cyan +)")
        self.show_reprojection.setToolTip("Visual consistency check. Overlap alone does not prove the pose is correct.")
        for box in (self.show_detections, self.show_reprojection):
            box.setChecked(True)
            box.toggled.connect(self.redraw)

        self.play_button = QPushButton()
        self.play_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.play_button.setToolTip("Play / pause (Space)")
        self.play_button.clicked.connect(self.toggle_play)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setToolTip("Previous / next frame: ← →")
        self.slider.valueChanged.connect(self._on_slider)
        self.position = label("–")
        self.position.setMinimumWidth(190)
        controls = QHBoxLayout()
        controls.addWidget(self.play_button)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.position)
        self.timer = QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self._advance)
        for key, action in ((Qt.Key_Space, self.toggle_play), (Qt.Key_Left, lambda: self._step(-1)),
                            (Qt.Key_Right, lambda: self._step(1))):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(action)

        viewer_card = Card()
        viewer_card.body.addWidget(self.view, 1)
        viewer_card.body.addLayout(controls)
        toggles = QHBoxLayout()
        toggles.addWidget(self.show_detections)
        toggles.addWidget(self.show_reprojection)
        toggles.addStretch(1)
        viewer_card.body.addLayout(toggles)

        frame_card = Card("Current frame")
        self.status = label("No results yet", wrap=True)
        self.quality = label("", "hint", wrap=True)
        self.table = QTableWidget(6, 3)
        self.table.setHorizontalHeaderLabels(["Measured", "Reference", "Error"])
        self.table.setVerticalHeaderLabels(AXIS_LABELS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        fit_table(self.table)
        for widget in (self.status, self.quality, self.table):
            frame_card.body.addWidget(widget)
        log_card = Card("Log")
        self.log = QPlainTextEdit(readOnly=True)
        log_card.body.addWidget(self.log)

        side = QWidget()
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.setSpacing(12)
        side_layout.addWidget(frame_card)
        side_layout.addWidget(log_card, 1)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(viewer_card)
        splitter.addWidget(side)
        splitter.setSizes([1040, 440])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)
        layout.addWidget(run_card)
        layout.addWidget(splitter, 1)
        self.set_results(None)

    def set_results(self, results):
        self.stop()
        self.results = results
        has = results is not None
        for widget in (self.slider, self.play_button, self.results_button):
            widget.setEnabled(has)
        if not has:
            self.view.clear()
            self.status.setText(f"<span style='color:{MUTED}'>No results yet</span>")
            self.quality.setText("")
            self.position.setText("–")
            self.table.clearContents()
            return
        self.view.auto_fit = True
        self.slider.blockSignals(True)
        self.slider.setRange(0, len(results.frames) - 1)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._on_slider(0)

    def set_frame(self, index):
        self.slider.setValue(index)

    def _step(self, delta):
        if self.results is not None:
            self.slider.setValue(self.slider.value() + delta)

    def _on_slider(self, index):
        self.redraw()
        self.frame_changed.emit(index)

    def redraw(self):
        r = self.results
        if r is None:
            return
        k = self.slider.value()
        frame = int(r.frames[k])
        path = r.image_paths.get(frame)
        image = cv2.imread(str(path)) if path else None
        if image is None:
            image = np.zeros((r_height(r), r_width(r), 3), np.uint8)
            cv2.putText(image, "image not found", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        if self.show_detections.isChecked():
            for marker_id, points in r.detections.get(frame, {}).items():
                draw_marker(image, marker_id, points)
        if self.show_reprojection.isChecked():
            for points in r.reprojection(k).values():
                for u, v in points:
                    cv2.drawMarker(image, (round(u), round(v)), CYAN, cv2.MARKER_CROSS, 9, 1)
        self.view.show_image(image)

        t = r.table
        self.position.setText(f"Frame {frame}  ·  t = {t['t_s'][k]:.4f} s")
        color = OK if t["status"][k] == "ok" else BAD
        self.status.setText(f"<b style='color:{color}'>● {STATUS_TEXT.get(t['status'][k], t['status'][k])}</b>")
        reproj = t["reproj_rms_px"][k]
        self.quality.setText(f"Detected markers: {t['n_markers'][k]}  ·  inlier points: {t['n_inliers'][k]}"
                             f"  ·  reprojection RMS: {'–' if np.isnan(reproj) else f'{reproj:.3f} px'}")
        columns = [t["estimate"], t["reference"], t["error"]]
        for row in range(6):
            for column, values in enumerate(columns):
                value = np.nan if values is None else values[k, row]
                item = QTableWidgetItem("–" if np.isnan(value) else f"{value:.3f}")
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(row, column, item)

    def toggle_play(self):
        if self.timer.isActive():
            self.stop()
        elif self.results is not None:
            if self.slider.value() == self.slider.maximum():
                self.slider.setValue(0)
            self.play_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPause))
            self.timer.start()

    def stop(self):
        self.timer.stop()
        self.play_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))

    def _advance(self):
        if self.slider.value() >= self.slider.maximum():
            self.stop()
        else:
            self.slider.setValue(self.slider.value() + 1)


def r_width(results):
    return int(round(2 * results.camera.K[0, 2] + 1))


def r_height(results):
    return int(round(2 * results.camera.K[1, 2] + 1))
