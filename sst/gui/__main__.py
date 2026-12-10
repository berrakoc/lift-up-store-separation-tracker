"""Arayüzü başlatır.

    python -m sst.gui                      (kısa yol: make gui)
    python -m sst.gui data/trajectory_1      girdileri bu veri klasöründen doldurarak
"""

import sys

from PySide6.QtCore import QLocale
from PySide6.QtWidgets import QApplication

from sst.gui.main_window import MainWindow
from sst.gui.theme import apply_theme


def main():
    QLocale.setDefault(QLocale(QLocale.English, QLocale.UnitedStates))      # arayüz İngilizce: 800.00, "Open"
    app = QApplication(sys.argv)
    app.setApplicationName("Store Separation Tracker")
    apply_theme(app)
    window = MainWindow()
    if len(sys.argv) > 1:
        window.open_folder(sys.argv[1])
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
