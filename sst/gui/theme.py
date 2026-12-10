"""Arayüzün görünümü tek yerde: renkler, stil sayfası ve küçük ortak bileşenler.

Sistemin açık/koyu temasından bağımsız, sabit bir açık tema kullanılır (her bilgisayarda aynı görünsün).
"""

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QFrame, QHeaderView, QLabel, QVBoxLayout

PRIMARY, PRIMARY_DARK = "#1f5fa8", "#17497f"
TEXT, MUTED = "#1c2430", "#5f6b7a"
BG, CARD, BORDER = "#f3f5f8", "#ffffff", "#d8dee7"
OK, WARN, BAD = "#1e7d46", "#8a5a00", "#b3261e"
HEADER = "#14263d"
MEASUREMENT, REFERENCE, ERROR = "#e8710a", "#1c2430", "#c62828"      # grafik renkleri

STYLE = f"""
QWidget {{ color: {TEXT}; font-size: 10pt; }}
QMainWindow, QTabWidget::pane, QScrollArea {{ background: {BG}; border: none; }}
#header {{ background: {HEADER}; }}
#header QLabel {{ color: white; background: transparent; }}
#headerTitle {{ font-size: 15pt; font-weight: 600; }}
#headerSubtitle {{ color: #b9c6d8; }}
#sessionChip {{ background: #24405f; border-radius: 10px; padding: 4px 12px; }}
QMenuBar {{ background: {CARD}; border-bottom: 1px solid {BORDER}; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 10px 22px; border: none;
                border-bottom: 3px solid transparent; font-weight: 600; }}
QTabBar::tab:selected {{ color: {PRIMARY}; border-bottom: 3px solid {PRIMARY}; }}
QTabBar::tab:hover:!selected {{ color: {TEXT}; }}
QFrame#card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; }}
QLabel#cardTitle {{ font-size: 11pt; font-weight: 600; }}
QLabel#hint, QLabel#kpiCaption {{ color: {MUTED}; font-size: 9pt; }}
QLabel#kpiValue {{ font-size: 16pt; font-weight: 600; }}
QLineEdit {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 6px; padding: 6px 8px;
             selection-background-color: {PRIMARY}; }}
QLineEdit:focus {{ border: 1px solid {PRIMARY}; }}
/* QComboBox ve QDoubleSpinBox'a kenarlık stili verilmez: Fusion'un ok düğmeleri bozuluyor. */
QDoubleSpinBox, QComboBox {{ min-height: 28px; }}
QPushButton {{ background: {CARD}; border: 1px solid #c3ccd8; border-radius: 6px; padding: 7px 14px; }}
QPushButton:hover {{ border-color: {PRIMARY}; color: {PRIMARY}; }}
QPushButton:pressed {{ background: #e8eef6; }}
QPushButton:disabled {{ color: #9aa4b1; background: #eef1f5; border-color: {BORDER}; }}
QPushButton#primary {{ background: {PRIMARY}; border-color: {PRIMARY}; color: white; font-weight: 600;
                       padding: 8px 20px; }}
QPushButton#primary:hover {{ background: {PRIMARY_DARK}; color: white; }}
QPushButton#primary:disabled {{ background: #a9bdd8; border-color: #a9bdd8; color: white; }}
QProgressBar {{ background: #e4e9f0; border: none; border-radius: 6px; text-align: center; min-height: 16px; }}
QProgressBar::chunk {{ background: #7fb0e8; border-radius: 6px; }}
QTableWidget {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 6px; gridline-color: #e8ecf2; }}
QHeaderView::section {{ background: #f6f8fb; color: {MUTED}; border: none; border-bottom: 1px solid {BORDER};
                        padding: 5px 8px; font-weight: 600; }}
QPlainTextEdit, QTextBrowser {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 6px; }}
QPlainTextEdit {{ font-family: monospace; font-size: 9pt; color: {MUTED}; }}
QSplitter::handle {{ background: transparent; width: 8px; }}
QToolTip {{ background: {HEADER}; color: white; border: none; padding: 6px; }}
"""


def apply_theme(app):
    app.setStyle("Fusion")
    palette = QPalette()
    for role, color in ((QPalette.Window, BG), (QPalette.WindowText, TEXT), (QPalette.Base, CARD),
                        (QPalette.AlternateBase, "#f6f8fb"), (QPalette.Text, TEXT), (QPalette.Button, CARD),
                        (QPalette.ButtonText, TEXT), (QPalette.Highlight, PRIMARY),
                        (QPalette.HighlightedText, "#ffffff"), (QPalette.PlaceholderText, "#8b95a3")):
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)


def label(text, name=None, wrap=False):
    widget = QLabel(text)
    if name:
        widget.setObjectName(name)
    widget.setWordWrap(wrap)
    return widget


def fit_table(table):
    """6 satırlık tablo kaydırma çubuğu olmadan tam görünsün."""
    table.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
    table.verticalHeader().setDefaultSectionSize(30)
    table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    table.horizontalHeader().setFixedHeight(32)
    table.setFixedHeight(table.rowCount() * 30 + 32 + 2 * table.frameWidth() + 2)


class Card(QFrame):
    """Başlıklı beyaz kutu. İçerik self.body'ye eklenir."""

    def __init__(self, title=None):
        super().__init__()
        self.setObjectName("card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(14, 12, 14, 12)
        self.body.setSpacing(8)
        if title:
            self.body.addWidget(label(title, "cardTitle"))


class Kpi(Card):
    """Tek bir öne çıkan değer."""

    def __init__(self, caption):
        super().__init__()
        self.body.setSpacing(2)
        self.value = label("–", "kpiValue")
        self.value.setAlignment(Qt.AlignLeft)
        self.body.addWidget(self.value)
        self.body.addWidget(label(caption, "kpiCaption", wrap=True))

    def set(self, text, color=TEXT):
        self.value.setText(text)
        self.value.setStyleSheet(f"color: {color};")
