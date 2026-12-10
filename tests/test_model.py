"""assets/eglin_body_mm.obj'nin body frame'de (B) doğru durduğunu FreeCAD'den bağımsız olarak doğrular.

Mesh yoksa testler atlanır. Üretmek için: freecadcmd freecad/prepare_model.py
"""

from pathlib import Path

import numpy as np
import pytest

OBJ_PATH = Path(__file__).resolve().parents[1] / "assets" / "eglin_body_mm.obj"
D = 508.1                       # gövde çapı (mm), eglin_store.py
CG_FROM_NOSE = 1417.3           # DTIC Tablo 2
LENGTH = 5.941 * D              # 3018,6 mm

pytestmark = pytest.mark.skipif(not OBJ_PATH.exists(), reason="mesh yok: freecadcmd freecad/prepare_model.py")


@pytest.fixture(scope="module")
def vertices():
    """OBJ'deki 'v x y z' satırlarını N×3 dizi olarak okur (yalnızca vertex'ler gerekli)."""
    with OBJ_PATH.open() as f:
        return np.array([line.split()[1:4] for line in f if line.startswith("v ")], dtype=float)


def test_nose_and_tail_positions(vertices):
    assert np.isclose(vertices[:, 0].max(), CG_FROM_NOSE, atol=0.01)           # burun ucu +x'te, CG'den 1417,3 mm önde
    assert np.isclose(vertices[:, 0].min(), CG_FROM_NOSE - LENGTH, atol=0.01)  # kuyruk tabanı -x'te


def test_nose_tip_on_axis(vertices):
    tip = vertices[vertices[:, 0].argmax()]
    assert np.allclose(tip[1:], 0, atol=0.01)


def test_cylinder_has_no_interior_vertices_and_rings_at_exact_radius(vertices):
    """Silindir M frame'de x = 5/3·D .. 5·D arasında; B'de x_B = 1417,3 - x_M.

    Düz bir silindirde boy yönünde eğrilik olmadığı için tessellation iki uç ring'i uzun ince üçgenlerle
    birleştirir: silindirin İÇİNDE vertex yoktur. Vertex'ler uç ring'lerde ve tam R uzaklıktadır.
    Bu yüzden marker koordinatları mesh'ten değil, analitik silindirden hesaplanacak (Adım 5).
    """
    x_front, x_back = CG_FROM_NOSE - 5 / 3 * D, CG_FROM_NOSE - 5 * D
    inner = vertices[(vertices[:, 0] < x_front - 1) & (vertices[:, 0] > x_back + 1)]
    inner_body = inner[np.hypot(inner[:, 1], inner[:, 2]) < D / 2 + 1]     # fin vertex'lerini ayıkla
    assert len(inner_body) == 0

    for x_ring in (x_front, x_back):
        ring = vertices[np.abs(vertices[:, 0] - x_ring) < 0.01]
        r = np.hypot(ring[:, 1], ring[:, 2])
        r = r[r < D / 2 + 1]
        assert len(r) > 50                                                  # ring yeterince ince bölünmüş
        assert np.allclose(r, D / 2, atol=0.01)


def test_fins_in_x_configuration(vertices):
    """Fin uçları y ve z eksenlerinin arasında (45°'de) olmalı: eksenlerin üstünde fin yok."""
    far = vertices[np.hypot(vertices[:, 1], vertices[:, 2]) > D / 2 + 50]   # yalnızca fin vertex'leri
    angle = np.degrees(np.arctan2(far[:, 2], far[:, 1])) % 90
    assert np.all(np.abs(angle - 45) < 10)
