"""Analizi arka planda çalıştırır: pencere donmaz, ilerleme gösterilir, iptal edilebilir."""

import contextlib
import io
import traceback

from PySide6.QtCore import QThread, Signal

from sst.cli import analyze
from sst.session import prepare


class Cancelled(Exception):
    pass


class _Log(io.TextIOBase):
    """Zincirin konsol çıktısını satır satır arayüze iletir."""

    def __init__(self, emit):
        self.emit, self.buffer = emit, ""

    def write(self, text):
        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            self.emit(line)
        return len(text)


class AnalysisWorker(QThread):
    progress = Signal(str, int, int)        # aşama, tamamlanan, toplam
    log = Signal(str)
    succeeded = Signal(str)                 # oturum klasörü
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, session, make_video, parent=None):
        super().__init__(parent)
        self.session, self.make_video, self._cancel = session, make_video, False

    def cancel(self):
        self._cancel = True

    def _report(self, stage, done, total):
        if self._cancel:
            raise Cancelled
        if done == total or done % 5 == 0:
            self.progress.emit(stage, done, total)

    def run(self):
        try:
            with contextlib.redirect_stdout(_Log(self.log.emit)):
                folder = prepare(self.session, self._report)
                analyze(folder, video=self.make_video, capture_fps=self.session.capture_fps, log=print,
                        progress=self._report)
            self.succeeded.emit(str(folder))
        except Cancelled:
            self.cancelled.emit()
        except ValueError as e:                     # beklenen kullanıcı/girdi hataları
            self.failed.emit(str(e))
        except Exception:                           # beklenmeyen hata: ayrıntı günlüğe
            self.log.emit(traceback.format_exc())
            self.failed.emit("An unexpected error occurred. See the log for details.")
