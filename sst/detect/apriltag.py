"""AprilTag 36h11 detector (OpenCV aruco).

Detector yalnızca görüntüyü ve layout'taki ID listesini görür. Ground truth KULLANMAZ: gerçek test
görüntüsünde de aynen çalışmalıdır. Ground truth ile ölçüm sst/detect/evaluate.py'dedir.
"""

import cv2
import numpy as np


def srgb_to_linear_lut():
    """8-bit sRGB -> 8-bit lineer lookup table (IEC 61966-2-1)."""
    x = np.arange(256) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return np.clip(np.round(lin * 255), 0, 255).astype(np.uint8)


def _make_detector():
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX    # sub-pixel corner refinement
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), params)


def detect_apriltags(gray, linearize=True):
    """Döndürür: {id: 4×2 corner (TL, TR, BR, BL)}.

    linearize: Render (ve gerçek kamera) görüntüsü sRGB gamma'lıdır. Anti-aliasing lineer ışıkta olduğu için
    gamma'lı görüntüde siyah kare olduğundan ince görünür ve corner'lar içe kayar. Adım 5 bulgusu:
    gamma'lı 0,76 px -> lineerleştirilmiş 0,41 px ortalama corner farkı. Ayrıntılı karşılaştırma Adım 12'de.

    Aynı ID bir frame'de iki kez bulunursa hangisinin doğru olduğu bilinemez: ikisi de atılır.
    """
    if linearize:
        gray = cv2.LUT(gray, srgb_to_linear_lut())
    corners, ids, _ = _make_detector().detectMarkers(gray)
    if ids is None:
        return {}
    ids = [int(i) for i in ids.ravel()]
    return {i: c.reshape(4, 2) for i, c in zip(ids, corners) if ids.count(i) == 1}


def split_by_layout(detections, known_ids):
    """ID whitelist: (layout'ta olan detection'lar, layout dışı ID listesi). Layout dışı ID kesin yanlıştır."""
    kept = {i: c for i, c in detections.items() if i in known_ids}
    return kept, sorted(set(detections) - set(kept))
