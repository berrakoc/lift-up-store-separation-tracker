"""sst.markers testleri: corner geometrisi, tag orientation'ı, layout."""

from pathlib import Path

import numpy as np
import pytest

from sst.markers import load_layout, outward_normal, patch_mesh, surface_radius, tag_corners_B

CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "markers.toml"


@pytest.fixture(scope="module")
def layout():
    return load_layout(CFG_PATH)


def test_ids_unique_and_within_cylinder_region(layout):
    cfg, tags = layout
    assert len({t.id for t in tags}) == len(tags) == 32
    half_patch = cfg["tag_size_mm"] / 2 * (1 + cfg["margin_cells"] * 2 / 8)
    for t in tags:                                   # silindir bölgesi: x_B -1123,2 … +570,5
        assert -1123.2 < t.x_mm - half_patch and t.x_mm + half_patch < 570.5


def test_corners_lie_on_cylinder_and_are_coplanar(layout):
    cfg, tags = layout
    for t in tags:
        c = tag_corners_B(cfg, t)
        assert np.allclose(np.hypot(c[:, 1], c[:, 2]), surface_radius(cfg))
        # 4 nokta aynı düzlemde: 4. nokta, ilk üçünün tanımladığı düzlemde (eksene paralel iki doğru)
        n = np.cross(c[1] - c[0], c[3] - c[0])
        assert abs(n @ (c[2] - c[0])) / np.linalg.norm(n) < 1e-9


def test_tag_is_wrapped_without_stretching(layout):
    """Eksen boyunca kenar s; çevre boyunca yay uzunluğu da s (kâğıt gerilmez, kiriş s'den kısa olur)."""
    cfg, tags = layout
    s, R = cfg["tag_size_mm"], surface_radius(cfg)
    c = tag_corners_B(cfg, tags[0])
    assert np.isclose(np.linalg.norm(c[1] - c[0]), s)                     # top edge, eksene paralel
    chord = np.linalg.norm(c[3] - c[0])                                     # left edge, yay
    assert np.isclose(chord, 2 * R * np.sin(s / (2 * R)))
    assert chord < s


def test_tag_orientation_is_not_mirrored_from_outside(layout):
    """OpenCV camera frame'i x sağ, y aşağı, z ileri: tag'e dışarıdan bakan kamerada right × down = -n olmalı."""
    cfg, tags = layout
    for t in tags:
        c = tag_corners_B(cfg, t)
        right, down = c[1] - c[0], c[3] - c[0]
        n = outward_normal(np.radians(t.phi_deg))
        assert np.cross(right, down) @ n < 0


def test_patches_in_a_ring_do_not_overlap(layout):
    cfg, tags = layout
    R = surface_radius(cfg)
    half_patch_rad = cfg["tag_size_mm"] / 2 * (1 + cfg["margin_cells"] * 2 / 8) / R
    ring0 = [t for t in tags if t.x_mm == tags[0].x_mm]
    spacing = np.radians(360 / len(ring0))
    assert 2 * half_patch_rad < spacing


def test_patch_mesh_uv_corners(layout):
    cfg, tags = layout
    verts, faces, uvs = patch_mesh(cfg, tags[0], n_arc=8)
    assert len(verts) == 18 and len(faces) == 8
    assert uvs[0] == (0.0, 1.0) and uvs[-1] == (1.0, 0.0)                  # sol üst ve sağ alt
