"""Bir analiz klasörünün frame'leri: hangi dosya hangi frame numarası?

Varsayılan: <dir>/frames/. Oturum (sst/session.py) başka bir klasörü gösterebilir: <dir>/session.json
içindeki "frames_dir". Böylece kullanıcının görüntü klasörü kopyalanmaz ve değiştirilmez.

Frame numarası: bütün dosya adları sayıysa (0001.png) o sayı; değilse doğal sıralamadaki yeri (1'den).
"""

import json
import re
from pathlib import Path

LOSSLESS_SUFFIXES = (".png", ".tif", ".tiff", ".bmp")
IMAGE_SUFFIXES = LOSSLESS_SUFFIXES + (".jpg", ".jpeg")


def image_files(folder):
    files = [p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    natural = lambda p: [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", p.name)]  # noqa: E731
    return sorted(files, key=natural)                       # img_2, img_10 doğru sıralansın


def number_frames(files):
    """[(frame, path)]"""
    if files and all(p.stem.isdigit() for p in files):
        numbered = [(int(p.stem), p) for p in files]
        if len({n for n, _ in numbered}) != len(numbered):
            raise ValueError("more than one image has the same frame number")
        return sorted(numbered)
    return list(enumerate(files, start=1))


def frames_dir(scenario_dir):
    d = Path(scenario_dir)
    session = d / "session.json"
    if session.exists():
        configured = json.loads(session.read_text()).get("frames_dir")
        if configured:
            return Path(configured)
    return d / "frames"


def list_frames(scenario_dir):
    """[(frame, path)]; frame klasörü yoksa boş liste."""
    folder = frames_dir(scenario_dir)
    return number_frames(image_files(folder)) if folder.is_dir() else []
