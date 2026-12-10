"""Results sekmesi: özet kartları, 6DoF zaman serileri, referans karşılaştırması, hata özeti ve dışa aktarma."""

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QMessageBox, QPushButton,
                               QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from sst.gui.model import AXIS_LABELS
from sst.gui.theme import (BAD, ERROR, MEASUREMENT, OK, PRIMARY, REFERENCE, TEXT, WARN, Card, Kpi, fit_table,
                           label)
from sst.pose_eval import AXES
from sst.session import export_results

SERIES, ERRORS = "Measurement vs reference", "Error (measurement − reference)"


class ResultsTab(QWidget):
    frame_selected = Signal(int)            # grafikte tıklanan satır indeksi

    def __init__(self):
        super().__init__()
        self.results, self.plots, self.cursors = None, [], []
        pg.setConfigOptions(background="w", foreground=TEXT, antialias=True)

        self.kpi_pose = Kpi("Frames with a pose")
        self.kpi_continuous = Kpi("Continuous pose from t = 0")
        self.kpi_reprojection = Kpi("Mean reprojection RMS (not a measure of accuracy by itself)")
        self.kpi_reference = Kpi("Reference data")
        kpis = QHBoxLayout()
        kpis.setSpacing(12)
        for card in (self.kpi_pose, self.kpi_continuous, self.kpi_reprojection, self.kpi_reference):
            kpis.addWidget(card, 1)

        self.mode = QComboBox()
        self.mode.addItems([SERIES, ERRORS])
        self.mode.currentTextChanged.connect(self.draw)
        self.export_button = QPushButton("Export results…")
        self.export_button.setObjectName("primary")
        self.export_button.clicked.connect(self.export)
        self.open_button = QPushButton("Open report folder")
        self.open_button.clicked.connect(self.open_report)

        chart_card = Card()
        toolbar = QHBoxLayout()
        toolbar.addWidget(label("Chart"))
        toolbar.addWidget(self.mode)
        toolbar.addStretch(1)
        toolbar.addWidget(label("Click a chart to jump to that frame  ·  gray = no pose", "hint"))
        chart_card.body.addLayout(toolbar)
        self.canvas = pg.GraphicsLayoutWidget()
        self.canvas.scene().sigMouseClicked.connect(self._clicked)
        chart_card.body.addWidget(self.canvas, 1)

        table_card = Card("Error summary")
        self.window_box = QComboBox()
        self.window_box.currentIndexChanged.connect(self._fill_table)
        self.table = QTableWidget(6, 4)
        self.table.setHorizontalHeaderLabels(["RMSE", "p95", "Max |e|", "Bias"])
        self.table.setVerticalHeaderLabels(AXIS_LABELS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        fit_table(self.table)
        self.summary = label("", wrap=True)
        for widget in (self.window_box, self.table, self.summary,
                       label("RMSE is computed only from frames with a pose. Error = measurement − reference.",
                             "hint", wrap=True)):
            table_card.body.addWidget(widget)
        table_card.body.addStretch(1)
        table_card.body.addWidget(self.open_button)
        table_card.body.addWidget(self.export_button)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(chart_card)
        splitter.addWidget(table_card)
        splitter.setSizes([1040, 440])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)
        layout.addLayout(kpis)
        layout.addWidget(splitter, 1)
        self.set_results(None)

    def set_results(self, results):
        self.results = results
        for widget in (self.export_button, self.open_button):
            widget.setEnabled(results is not None)
        has_ref = results is not None and results.metrics is not None
        self.mode.blockSignals(True)
        self.mode.setCurrentText(SERIES)
        self.mode.setEnabled(has_ref)
        self.mode.blockSignals(False)
        self.window_box.clear()
        self.window_box.setEnabled(has_ref)
        self.table.clearContents()
        self.canvas.clear()
        self.plots, self.cursors = [], []
        if results is None:
            for card in (self.kpi_pose, self.kpi_continuous, self.kpi_reprojection, self.kpi_reference):
                card.set("–")
            self.summary.setText("No results yet. Run an analysis first.")
            return
        s = results.stats
        ratio = s["pose_ratio"]
        self.kpi_pose.set(f"{s['frames_with_pose']} / {s['frames']}  ({100 * ratio:.1f}%)",
                          OK if ratio == 1 else WARN if ratio > 0.5 else BAD)
        reproj = s["mean_reproj_rms_px"]
        self.kpi_reprojection.set("–" if np.isnan(reproj) else f"{reproj:.3f} px")
        if has_ref:
            until = results.metrics["continuous_pose_until_s"]
            self.kpi_continuous.set("none" if until is None else f"{until:.4f} s")
            self.kpi_reference.set("Available", OK)
            for m in results.metrics["windows"]:
                self.window_box.addItem(f"0 – {m['t_max_s']:.2f} s  (pose in {m['frames_with_pose']}/{m['frames']})")
            self.summary.setText("")
        else:
            self.kpi_continuous.set("–")
            self.kpi_reference.set("Not provided", WARN)
            self.summary.setText("No reference data: only the measurement is shown; no error is computed.")
        self.draw()

    def draw(self):
        self.canvas.clear()
        self.plots, self.cursors = [], []
        r = self.results
        if r is None:
            return
        t = r.table["t_s"]
        missing = np.isnan(r.table["estimate"][:, 0])
        error_mode = self.mode.currentText() == ERRORS
        gaps = np.flatnonzero(np.diff(np.r_[0, missing.astype(int), 0]))
        half = np.median(np.diff(t)) / 2 if len(t) > 1 else 0.0
        for k in range(6):
            plot = self.canvas.addPlot(row=k % 3, col=k // 3, title=f"<b>{AXIS_LABELS[k]}</b>")
            plot.showGrid(x=True, y=True, alpha=0.15)
            for side in ("bottom", "left"):
                plot.getAxis(side).enableAutoSIPrefix(False)     # eksenler dosyalardaki birimlerle aynı kalsın
            plot.getAxis("left").setWidth(52)
            if self.plots:
                plot.setXLink(self.plots[0])
            if k % 3 == 2:
                plot.setLabel("bottom", "Time [s]")
            if k == 0 and not error_mode:
                plot.addLegend(offset=(10, 10))
            if error_mode:
                plot.plot(t, r.table["error"][:, k], pen=pg.mkPen(ERROR, width=1), connect="finite")
                plot.addItem(pg.InfiniteLine(0, angle=0, pen=pg.mkPen(TEXT, width=1)))
            else:
                if r.table["reference"] is not None:
                    plot.plot(t, r.table["reference"][:, k], pen=pg.mkPen(REFERENCE, width=2.5), name="Reference")
                plot.plot(t, r.table["estimate"][:, k], pen=pg.mkPen(MEASUREMENT, width=1.2), connect="finite",
                          name="Measurement (PnP)")
            for start, stop in zip(gaps[::2], gaps[1::2]):
                region = pg.LinearRegionItem((t[start] - half, t[stop - 1] + half), movable=False,
                                             brush=(128, 128, 128, 45), pen=pg.mkPen(None))
                plot.addItem(region, ignoreBounds=True)
            cursor = pg.InfiniteLine(t[0], angle=90, pen=pg.mkPen(PRIMARY, width=1, style=Qt.DashLine))
            plot.addItem(cursor, ignoreBounds=True)
            self.plots.append(plot)
            self.cursors.append(cursor)

    def set_cursor(self, index):
        if self.results is not None:
            for cursor in self.cursors:
                cursor.setValue(self.results.table["t_s"][index])

    def _clicked(self, event):
        if self.results is None:
            return
        for plot in self.plots:
            if plot.vb.sceneBoundingRect().contains(event.scenePos()):
                x = plot.vb.mapSceneToView(event.scenePos()).x()
                self.frame_selected.emit(int(np.abs(self.results.table["t_s"] - x).argmin()))
                return

    def _fill_table(self, index):
        if self.results is None or self.results.metrics is None or index < 0:
            return
        window = self.results.metrics["windows"][index]
        for row, axis in enumerate(AXES):
            for column, key in enumerate(("rmse", "p95_abs", "max_abs", "bias")):
                text = f"{window[axis][key]:.3f}" if window[axis] else "–"
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(row, column, item)

    def export(self):
        destination = QFileDialog.getExistingDirectory(self, "Export to", str(self.results.folder.parent))
        if destination:
            try:
                target = export_results(self.results.folder, destination)
            except OSError as e:
                QMessageBox.warning(self, "Export failed", str(e))
                return
            QMessageBox.information(self, "Export complete", f"Results saved to:\n{target}")

    def open_report(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.results.folder / "report")))
