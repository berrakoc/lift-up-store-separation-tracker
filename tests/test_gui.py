"""Arayüz duman testi (ekransız): doğrula -> çalıştır -> sonuçları göster. PySide6 yoksa atlanır."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtCore = pytest.importorskip("PySide6.QtCore")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from sst.gui.main_window import MainWindow  # noqa: E402
from test_analysis import make_scenario  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait_for(window, app, timeout_ms=60000):
    loop = QtCore.QEventLoop()
    window.worker.finished.connect(loop.quit)
    QtCore.QTimer.singleShot(timeout_ms, loop.quit)
    if window.worker.isRunning():
        loop.exec()
    for _ in range(20):
        app.processEvents()


def test_full_flow_through_the_window(app, tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: messages.append(a[1:]))
    source = tmp_path / "girdi"
    source.mkdir()
    make_scenario(source, with_reference=True)
    window = MainWindow()
    assert not window.analysis.run_button.isEnabled()          # girdi yokken çalıştırılamaz
    window.open_folder(source)
    window.inputs.output.setText(str(tmp_path / "oturum"))
    assert window.inputs.run_validation() and window.analysis.run_button.isEnabled()

    window.start()
    wait_for(window, app)
    assert messages == [] and window.analysis.stage.text() == "Completed"
    assert window.analysis.table.item(0, 0).text() != "–"
    assert window.results_tab.table.item(0, 0).text() != "–"
    window.results_tab.frame_selected.emit(2)
    assert window.analysis.slider.value() == 2
    window.results_tab.mode.setCurrentIndex(1)                 # error görünümü
    assert len(window.results_tab.plots) == 6
    window.analysis.redraw()
    assert window.analysis.results.reprojection(2)             # pose'dan geri projection var
    assert np.isfinite(window.analysis.results.table["error"]).all()
    window.close()


def test_cancel_stops_without_results(app, tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: messages.append(a[1:]))
    source = tmp_path / "girdi"
    source.mkdir()
    make_scenario(source, with_reference=True)
    window = MainWindow()
    window.open_folder(source)
    window.inputs.output.setText(str(tmp_path / "oturum"))
    window.start()
    window.cancel()
    wait_for(window, app)
    assert window.analysis.stage.text() == "Cancelled" and window.analysis.results is None and messages == []
    window.close()
