"""Silindirik gövde üzerindeki AprilTag'ler: layout, corner'ların 3D koordinatları, patch geometrisi, texture, visibility.

Geometri fonksiyonları yalnızca numpy kullanır (Blender'da da import edilir). Texture üretimi OpenCV ister
ve yalnızca .venv'de çalışır.

Tag'in yüzeydeki kendi eksenleri (görüntüdeki tag'i düz okuyan bir gözlemciye göre):
    right r = +x_B (buruna doğru)        down d = artan φ yönündeki teğet
    r × d = -n (n: dışa bakan normal)  ->  dışarıdan bakan kamerada tag ayna görüntüsü olmaz.
Corner sırası OpenCV aruco ile aynı: 0 top-left, 1 top-right, 2 bottom-right, 3 bottom-left.

Çalıştırma (.venv, proje kökünden):
    python -m sst.markers configs/markers.toml          # texture'ları üretir (assets/markers/) + visibility raporu
"""

import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEXTURE_DIR = ROOT / "assets" / "markers"


@dataclass(frozen=True)
class Tag:
    id: int
    x_mm: float          # tag merkezinin body frame'deki x'i
    phi_deg: float       # tag merkezinin çevresel açısı


def load_layout(path):
    cfg = tomllib.loads(Path(path).read_text())
    tags, next_id = [], 0
    for ring in cfg["rings"]:
        for k in range(ring["count"]):
            phi = (ring["phase_deg"] + 360.0 * k / ring["count"]) % 360.0
            tags.append(Tag(next_id, ring["x_mm"], phi))
            next_id += 1
    return cfg, tags


def surface_radius(cfg):
    return cfg["body_radius_mm"] + cfg["surface_offset_mm"]


def surface_point(x, phi_rad, radius):
    """Silindir yüzeyindeki nokta(lar): (x, R·cos φ, R·sin φ)."""
    x, phi_rad = np.broadcast_arrays(np.asarray(x, float), np.asarray(phi_rad, float))
    return np.stack([x, radius * np.cos(phi_rad), radius * np.sin(phi_rad)], axis=-1)


def outward_normal(phi_rad):
    phi_rad = np.asarray(phi_rad, float)
    return np.stack([np.zeros_like(phi_rad), np.cos(phi_rad), np.sin(phi_rad)], axis=-1)


def tag_corners_B(cfg, tag):
    """Siyah karenin 4 corner'ı (4×3, mm, body frame), OpenCV sırasıyla.

    Tag kâğıt gibi sarılır (gerilmez): eksen boyunca s, çevre boyunca da yay uzunluğu s.
    """
    R = surface_radius(cfg)
    half = cfg["tag_size_mm"] / 2
    dphi = half / R                                   # yay uzunluğu = R · Δφ
    phi = np.radians(tag.phi_deg)
    #            left/right (x)                   top/bottom (φ: top = -d = küçük φ)
    xs = np.array([tag.x_mm - half, tag.x_mm + half, tag.x_mm + half, tag.x_mm - half])
    ps = np.array([phi - dphi, phi - dphi, phi + dphi, phi + dphi])
    return surface_point(xs, ps, R)


def patch_mesh(cfg, tag, n_arc=24):
    """Beyaz margin dahil curved patch: vertex'ler (mm, body frame), quad face'ler ve UV'ler.

    UV: u soldan sağa (x artar), v alttan üste (Blender convention: v = 1 görüntünün üst satırı = küçük φ).
    """
    R = surface_radius(cfg)
    half = cfg["tag_size_mm"] / 2 * (1 + cfg["margin_cells"] * 2 / 8)    # 8 hücre + 2·margin
    dphi = half / R
    phi0 = np.radians(tag.phi_deg)
    verts, uvs = [], []
    for j in range(n_arc + 1):                        # çevre boyunca: j = 0 üst kenar
        s = j / n_arc
        phi = phi0 - dphi + 2 * dphi * s
        for i, u in enumerate((0.0, 1.0)):            # eksen boyunca: sol, sağ
            x = tag.x_mm - half + 2 * half * u
            verts.append(surface_point(x, phi, R))
            uvs.append((u, 1.0 - s))
    faces = [(2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2) for j in range(n_arc)]
    return np.array(verts), faces, uvs


def texture_path(tag_id):
    return TEXTURE_DIR / f"tag36h11_{tag_id:03d}.png"


def make_textures(cfg, tags, white=235, black=20):
    """AprilTag görüntüleri: 8×8 hücre (siyah çerçeve dahil) + beyaz margin. Saf 0/255 yerine 20/235:
    render'da beyaz patlamasın, siyah tam sıfır olmasın (gerçek boya/kâğıt da böyledir)."""
    import cv2                                        # yalnızca .venv'de
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    ppc, m = cfg["texture_px_per_cell"], cfg["margin_cells"]
    TEXTURE_DIR.mkdir(parents=True, exist_ok=True)
    for tag in tags:
        img = cv2.aruco.generateImageMarker(dictionary, tag.id, 8 * ppc, borderBits=1)
        img = cv2.copyMakeBorder(img, m * ppc, m * ppc, m * ppc, m * ppc, cv2.BORDER_CONSTANT, value=255)
        img = np.where(img > 127, white, black).astype(np.uint8)
        cv2.imwrite(str(texture_path(tag.id)), img)


def readable_tags(cfg, tags, T_PB, camera_pos_P, max_angle_deg=60.0):
    """Kameraya yeterince dönük tag'lerin id'leri: dış normal ile kameraya bakış arasındaki açı < max_angle.

    Silindir dışbükey olduğu için kameraya dönük bir tag gövde tarafından örtülmez (fin örtmesi ihmal).
    """
    R_PB, t_PB = T_PB[:3, :3], T_PB[:3, 3]
    ids = []
    for tag in tags:
        phi = np.radians(tag.phi_deg)
        c = R_PB @ surface_point(tag.x_mm, phi, surface_radius(cfg)) + t_PB
        n = R_PB @ outward_normal(phi)
        to_cam = np.asarray(camera_pos_P, float) - c
        if n @ to_cam / np.linalg.norm(to_cam) > np.cos(np.radians(max_angle_deg)):
            ids.append(tag.id)
    return ids


def markers_3d(cfg, tags):
    """markers_3d.json içeriği (docs/DATA_CONTRACT.md bölüm 5)."""
    return {
        "frame": "B (body): origin CG, x buruna, y sağa, z aşağı; mm",
        "family": cfg["family"],
        "tag_size_mm": cfg["tag_size_mm"],
        "corner_order": ["top-left", "top-right", "bottom-right", "bottom-left"],
        "tags": [{"id": t.id, "x_mm": t.x_mm, "phi_deg": t.phi_deg,
                  "corners_mm": np.round(tag_corners_B(cfg, t), 4).tolist()} for t in tags],
    }


def main():
    from sst.geometry import Rx, make_T

    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "configs/markers.toml"
    cfg, tags = load_layout(ROOT / cfg_path)
    make_textures(cfg, tags)
    print(f"[markers] {len(tags)} tag, texture -> {TEXTURE_DIR}")

    scene = tomllib.loads((ROOT / "configs" / "scene.toml").read_text())
    cam = scene["camera"]["position_mm"]
    for label, z in (("t = 0 (bırakılma)", 0.0), ("t ≈ 0,5 s", 2700.0)):
        counts = [len(readable_tags(cfg, tags, make_T(Rx(roll), [0, 0, z]), cam)) for roll in range(0, 360, 5)]
        print(f"[markers] {label}: roll 0…360° boyunca okunabilir tag sayısı min {min(counts)}, max {max(counts)}")


if __name__ == "__main__":
    main()
