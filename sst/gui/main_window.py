"""Ana pencere: üç sekme ve aralarındaki bağlantılar."""

import shutil
from pathlib import Path

from PySide6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QMainWindow, QMessageBox, QTabWidget, QVBoxLayout,
                               QWidget)

from sst.gui.inputs_tab import ROOT, InputsTab
from sst.gui.model import Results
from sst.gui.results_tab import ResultsTab
from sst.gui.theme import label
from sst.gui.viewer import AnalysisTab
from sst.gui.worker import AnalysisWorker

STAGES = {"video": "Extracting video frames", "detection": "Detecting markers", "pose": "Estimating pose (PnP)"}


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Store Separation Tracker")
        self.resize(1480, 920)
        self.worker = None
        self.inputs, self.analysis, self.results_tab = InputsTab(), AnalysisTab(), ResultsTab()
        self.tabs = QTabWidget()
        for widget, title in ((self.inputs, "1  ·  Inputs"), (self.analysis, "2  ·  Analysis"),
                              (self.results_tab, "3  ·  Results")):
            self.tabs.addTab(widget, title)
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._header())
        layout.addWidget(self.tabs, 1)
        self.setCentralWidget(central)

        menu = self.menuBar().addMenu("File")
        menu.addAction("Open existing results…", self.choose_results)
        menu.addAction("Quit", self.close)
        self.inputs.continue_requested.connect(lambda: self.tabs.setCurrentWidget(self.analysis))
        self.analysis.results_requested.connect(lambda: self.tabs.setCurrentWidget(self.results_tab))

        self.inputs.validated.connect(lambda ok: self.analysis.run_button.setEnabled(ok and not self.busy()))
        self.analysis.run_requested.connect(self.start)
        self.analysis.cancel_requested.connect(self.cancel)
        self.analysis.frame_changed.connect(self.results_tab.set_cursor)
        self.results_tab.frame_selected.connect(self.analysis.set_frame)
        if not shutil.which("ffmpeg"):
            self.analysis.video_check.setEnabled(False)
            self.analysis.video_check.setToolTip("ffmpeg is required to create the video (not needed for analysis).")

    def _header(self):
        header = QFrame()
        header.setObjectName("header")
        row = QHBoxLayout(header)
        row.setContentsMargins(18, 10, 18, 10)
        titles = QVBoxLayout()
        titles.setSpacing(0)
        titles.addWidget(label("Store Separation Tracker", "headerTitle"))
        titles.addWidget(label("Image-based 6DoF motion measurement and reference comparison", "headerSubtitle"))
        row.addLayout(titles)
        row.addStretch(1)
        self.session_chip = label("No results loaded", "sessionChip")
        row.addWidget(self.session_chip)
        return header

    def busy(self):
        return self.worker is not None and self.worker.isRunning()

    def open_folder(self, folder):
        """Girdileri bir veri klasöründen doldurur."""
        self.inputs.fill_from_folder(folder)

    # --- çalıştırma ------------------------------------------------------------------------
    def start(self):
        if self.busy() or not self.inputs.run_validation():
            return
        self.show_results(None)                         # eski sonuç yeni analizinkiymiş gibi görünmesin
        self.tabs.setCurrentWidget(self.analysis)
        self.analysis.log.clear()
        self.worker = AnalysisWorker(self.inputs.session(), self.analysis.video_check.isChecked(), self)
        self.worker.progress.connect(self._progress)
        self.worker.log.connect(self.analysis.log.appendPlainText)
        self.worker.succeeded.connect(self._succeeded)
        self.worker.failed.connect(self._failed)
        self.worker.cancelled.connect(lambda: self.analysis.stage.setText("Cancelled"))
        self.worker.finished.connect(self._finished)
        self._set_running(True)
        self.worker.start()

    def cancel(self):
        if self.busy():
            self.analysis.stage.setText("Cancelling…")
            self.worker.cancel()

    def _set_running(self, running):
        self.inputs.setEnabled(not running)
        self.analysis.run_button.setEnabled(not running)
        self.analysis.cancel_button.setEnabled(running)
        if running:
            self.analysis.bar.setRange(0, 0)
            self.analysis.stage.setText("Starting…")

    def _progress(self, stage, done, total):
        self.analysis.bar.setRange(0, total)
        self.analysis.bar.setValue(done)
        self.analysis.stage.setText(f"{STAGES.get(stage, stage)}: {done}/{total}")

    def _succeeded(self, folder):
        self.analysis.stage.setText("Completed")
        self.load_results(folder)

    def _failed(self, message):
        self.analysis.stage.setText("Failed")
        QMessageBox.warning(self, "Analysis failed", message)

    def _finished(self):
        self._set_running(False)
        self.analysis.bar.setRange(0, 1)
        self.analysis.bar.setValue(1 if self.analysis.stage.text() == "Completed" else 0)

    # --- sonuçlar ----------------------------------------------------------------------------
    def show_results(self, results):
        self.analysis.set_results(results)
        self.results_tab.set_results(results)
        self.setWindowTitle("Store Separation Tracker" + (f"  ·  {results.folder.name}" if results else ""))
        self.session_chip.setText(f"Results: {results.folder.name}" if results else "No results loaded")

    def load_results(self, folder):
        try:
            self.show_results(Results(folder))
        except (OSError, ValueError, KeyError) as e:
            QMessageBox.warning(self, "Cannot open results",
                                f"{Path(folder).name}: required result files could not be read.\n{e}")

    def choose_results(self):
        folder = QFileDialog.getExistingDirectory(self, "Select results folder", str(ROOT / "data"))
        if folder:
            self.load_results(folder)

    def closeEvent(self, event):
        if self.busy():
            self.worker.cancel()
            self.worker.wait()
        event.accept()
