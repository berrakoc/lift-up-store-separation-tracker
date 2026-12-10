"""Inputs sekmesi: görüntü kaynağı, kamera, marker tanımları, referans ve çıktı klasörü; doğrulama."""

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLineEdit, QMessageBox,
                               QPushButton, QTextBrowser, QVBoxLayout, QWidget)

from sst.gui.theme import BAD, OK, WARN, Card, label
from sst.session import Session, validate

ROOT = Path(__file__).resolve().parents[2]
VIDEO_FILTER = "Video (*.mp4 *.mkv *.mov *.avi)"
INFO_NAMES = {"frames": "frames", "width": "width (px)", "height": "height (px)", "markers": "defined markers",
              "reference_frames": "frames matched with reference"}


class PathRow(QWidget):
    changed = Signal()

    def __init__(self, placeholder, buttons, tooltip):
        """buttons: [(yazı, fonksiyon(başlangıç yolu) -> seçilen yol)]"""
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit(placeholderText=placeholder)
        self.edit.setToolTip(tooltip)
        self.edit.editingFinished.connect(self.changed.emit)
        layout.addWidget(self.edit, 1)
        for text, chooser in buttons:
            button = QPushButton(text)
            button.clicked.connect(lambda _=False, c=chooser: self._choose(c))
            layout.addWidget(button)

    def _choose(self, chooser):
        path = chooser(self.text() or str(ROOT / "data"))
        if path:
            self.setText(path)
            self.changed.emit()

    def text(self):
        return self.edit.text().strip()

    def setText(self, value):
        self.edit.setText(value)
        self.edit.setCursorPosition(len(value))          # uzun yolun sonu (dosya adı) görünsün


class InputsTab(QWidget):
    validated = Signal(bool)                # analiz başlatılabilir mi?
    continue_requested = Signal()

    def __init__(self):
        super().__init__()

        def folder(start):
            return QFileDialog.getExistingDirectory(self, "Select folder", start)

        def file(pattern):
            return lambda start: QFileDialog.getOpenFileName(self, "Select file", start, pattern)[0]

        self.source = PathRow("Folder with images, or a video file",
                              [("Folder…", folder), ("Video…", file(VIDEO_FILTER))],
                              "Lossless image sequence (PNG / TIFF) is recommended. Video is also accepted.")
        self.camera = PathRow("camera.json", [("Browse…", file("JSON (*.json)"))],
                              "Intrinsics K, lens distortion and the camera pose on the platform (T_PC).")
        self.markers = PathRow("markers_3d.json", [("Browse…", file("JSON (*.json)"))],
                               "Marker IDs and their 3D corner coordinates in the store body frame (mm).")
        self.reference = PathRow("Optional", [("Browse…", file("CSV (*.csv)"))],
                                 "CSV columns: frame, t_s, X_mm, Y_mm, Z_mm, roll_deg, pitch_deg, yaw_deg")
        self.output = PathRow("Empty folder, or a previous session folder", [("Browse…", folder)],
                              "All results are written here. Input files are never modified.")
        self.fps = QDoubleSpinBox(maximum=100000, value=800, decimals=2, suffix=" fps")
        self.fps.setToolTip("CAPTURE rate of the camera (not the playback rate of a video file).\n"
                            "If reference data is given, time is taken from it.")

        quick = QHBoxLayout()
        self.folder_button = QPushButton("Load dataset folder…")
        self.folder_button.setObjectName("primary")
        self.folder_button.setToolTip("Fills all fields from a folder with frames/, camera.json, markers_3d.json "
                                      "and optionally ground_truth.csv")
        self.folder_button.clicked.connect(self.choose_data_folder)
        quick.addWidget(self.folder_button)
        for text, slot in (("Open session…", self.load_session), ("Save inputs…", self.save_session)):
            button = QPushButton(text)
            button.clicked.connect(slot)
            quick.addWidget(button)
        quick.addStretch(1)

        def form_card(title, rows):
            card = Card(title)
            form = QFormLayout()
            form.setHorizontalSpacing(16)
            form.setVerticalSpacing(8)
            for name, widget in rows:
                caption = label(name)
                caption.setMinimumWidth(130)
                form.addRow(caption, widget)
            card.body.addLayout(form)
            return card

        required = form_card("Required inputs", [("Image source", self.source), ("Camera", self.camera),
                                                 ("3D marker definitions", self.markers)])
        optional = form_card("Reference and output", [("Reference data", self.reference),
                                                      ("Capture rate", self.fps), ("Output folder", self.output)])

        check_card = Card("Input check")
        self.report = QTextBrowser()
        self.report.setPlaceholderText("Select the inputs. They are checked automatically.")
        check_card.body.addWidget(self.report)

        bottom = QHBoxLayout()
        bottom.addWidget(label("Platform frame: x forward, y right wing, z down  ·  mm, degrees  ·  "
                               "rotation order ZYX (yaw, pitch, roll)", "hint", wrap=True), 1)
        self.next_button = QPushButton("Continue to analysis  →")
        self.next_button.setObjectName("primary")
        self.next_button.setEnabled(False)
        self.next_button.clicked.connect(self.continue_requested.emit)
        bottom.addWidget(self.next_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)
        layout.addLayout(quick)
        layout.addWidget(required)
        layout.addWidget(optional)
        layout.addWidget(check_card, 1)
        layout.addLayout(bottom)
        for row in (self.source, self.camera, self.markers, self.reference, self.output):
            row.changed.connect(self.run_validation)
        self.fps.valueChanged.connect(self.run_validation)

    # --- oturum ----------------------------------------------------------------------------
    def session(self):
        return Session(self.source.text(), self.camera.text(), self.markers.text(), self.output.text(),
                       self.reference.text(), self.fps.value())

    def set_session(self, s):
        for row, value in ((self.source, s.source), (self.camera, s.camera), (self.markers, s.markers),
                           (self.reference, s.reference), (self.output, s.output)):
            row.setText(value)
        self.fps.setValue(s.capture_fps)
        self.run_validation()

    def fill_from_folder(self, folder):
        """data/<senaryo> gibi bir klasör: frames/, camera.json, markers_3d.json, varsa ground_truth.csv."""
        d = Path(folder).resolve()
        reference = d / "ground_truth.csv"
        self.set_session(Session(source=str(d / "frames"), camera=str(d / "camera.json"),
                                 markers=str(d / "markers_3d.json"),
                                 output=str(ROOT / "data" / "sessions" / d.name),
                                 reference=str(reference) if reference.exists() else "",
                                 capture_fps=self.fps.value()))

    def choose_data_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select dataset folder", str(ROOT / "data"))
        if folder:
            self.fill_from_folder(folder)

    def load_session(self):
        path = QFileDialog.getOpenFileName(self, "Open session", str(ROOT / "data"), "Session (*.json)")[0]
        if path:
            try:
                self.set_session(Session.load(path))
            except (ValueError, TypeError, OSError) as e:
                QMessageBox.warning(self, "Cannot open session", str(e))

    def save_session(self):
        path = QFileDialog.getSaveFileName(self, "Save inputs", str(ROOT / "data" / "session.json"),
                                           "Session (*.json)")[0]
        if path:
            self.session().save(path)

    # --- doğrulama -------------------------------------------------------------------------
    def run_validation(self):
        errors, warnings, info = validate(self.session())
        html = []
        if errors:
            html.append(f"<p style='color:{BAD}'><b>✖ Analysis cannot start</b></p><ul>"
                        + "".join(f"<li>{_escape(e)}</li>" for e in errors) + "</ul>")
        else:
            html.append(f"<p style='color:{OK}'><b>✔ Inputs are valid. Ready to run.</b></p>")
        if info:
            html.append("<p>" + "&nbsp;&nbsp;·&nbsp;&nbsp;".join(f"{INFO_NAMES[k]}: <b>{v}</b>"
                                                                  for k, v in info.items()) + "</p>")
        if warnings:
            html.append(f"<p style='color:{WARN}'><b>⚠ Warnings</b></p><ul>"
                        + "".join(f"<li>{_escape(w)}</li>" for w in warnings) + "</ul>")
        self.report.setHtml("".join(html))
        self.next_button.setEnabled(not errors)
        self.validated.emit(not errors)
        return not errors


def _escape(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
