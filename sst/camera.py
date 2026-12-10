"""Camera model: intrinsics (K), look-at ile camera pose ve Blender <-> OpenCV / platform frame dönüşümleri.

Bu modül yalnızca numpy kullanır. Hem .venv'de hem Blender'ın Python'unda import edilebilir.

Frame'ler (docs/DATA_CONTRACT.md):
    P   platform frame        x ileri, y sağ kanat, z AŞAĞI           (mm)
    W   Blender world frame   x ileri, y sol kanat, z YUKARI          (Blender'da metre)
    C   OpenCV camera frame   x görüntüde sağa, y görüntüde aşağı, z optical axis boyunca ileri
    Cb  Blender camera frame  x görüntüde sağa, y görüntüde YUKARI, kamera -z yönüne bakar
"""

import numpy as np

from sst.geometry import Rx, make_T

# --- Sabit frame dönüşümleri --------------------------------------------------------------------

# W <- P: x aynı kalır, y ve z işaret değiştirir. Bu, x ekseni etrafında 180° rotation'dır (det = +1).
# Böylece Blender'da z yukarı bakarken bizim platform frame'imizde z aşağı bakmaya devam eder.
R_WP = Rx(180)

# Cb <- C: OpenCV kamerasının eksenlerini Blender kamerasının eksenlerine çevirir.
# x aynı; y (aşağı -> yukarı) ve z (ileri -> geri) işaret değiştirir.
R_CbC = np.diag([1.0, -1.0, -1.0])

MM_PER_M = 1000.0


# --- Intrinsics -------------------------------------------------------------------------------

def intrinsics_from_blender(lens_mm, sensor_width_mm, width_px, height_px):
    """Blender kamera ayarlarından OpenCV convention'ında K matrisi.

    Varsayımlar (build_scene.py bunları zorunlu kılar): sensor_fit = HORIZONTAL, lens shift = 0,
    pixel aspect = 1, lens distortion yok (Blender kamerası ideal bir pinhole camera'dır).

    fx = fy = lens · W / sensor_width.
    Principal point: Blender görüntü merkezini pixel KENARLARINA göre W/2'de tanımlar. OpenCV'de ise
    pixel (0, 0) sol üst pixel'in MERKEZİDİR. Bu yüzden OpenCV'de cx = W/2 - 0,5 ve cy = H/2 - 0,5.
    (Adım 7'deki projection consistency testi bu yarım pixel'i doğrulayacak.)
    """
    f_px = lens_mm * width_px / sensor_width_mm
    return np.array([[f_px, 0.0, width_px / 2 - 0.5],
                     [0.0, f_px, height_px / 2 - 0.5],
                     [0.0, 0.0, 1.0]])


def fov_deg(K, width_px, height_px):
    """Yatay ve dikey field of view (derece)."""
    fx, fy = K[0, 0], K[1, 1]
    return (np.degrees(2 * np.arctan(width_px / (2 * fx))),
            np.degrees(2 * np.arctan(height_px / (2 * fy))))


# --- Extrinsics: look-at ----------------------------------------------------------------------

def look_at_R(position, target, image_down_hint):
    """OpenCV camera'nın platform frame'indeki orientation'ı (R_PC): sütunları x_C, y_C, z_C.

    position, target    : P frame'inde (mm). Kamera position'dan target'a bakar (z_C).
    image_down_hint     : P frame'inde, görüntüde "aşağı" görünmesini istediğimiz kaba bir yön.
                          z_C'ye dik olan bileşeni y_C olur.

    Right-handed olması için x_C = y_C × z_C.
    """
    z = np.asarray(target, float) - np.asarray(position, float)
    z /= np.linalg.norm(z)
    hint = np.asarray(image_down_hint, float)
    y = hint - (hint @ z) * z                       # hint'in z_C'ye dik bileşeni (Gram-Schmidt)
    n = np.linalg.norm(y)
    if n < 1e-9:
        raise ValueError("image_down_hint optical axis'e paralel olamaz")
    y /= n
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def look_at_T(position, target, image_down_hint):
    """T_PC (4x4, mm): OpenCV camera frame'inden platform frame'ine."""
    return make_T(look_at_R(position, target, image_down_hint), position)


# --- Blender'a aktarım ------------------------------------------------------------------------

def blender_matrix_from_T_P(T_P_X):
    """Bir object'in platform frame'indeki pose'u (T_PX, mm) -> Blender matrix_world (W frame, metre).

    matrix_world = T_WP · T_PX, translation mm'den metreye çevrilir.
    """
    M = np.eye(4)
    M[:3, :3] = R_WP @ T_P_X[:3, :3]
    M[:3, 3] = R_WP @ T_P_X[:3, 3] / MM_PER_M
    return M


def blender_camera_matrix(T_PC):
    """OpenCV camera pose (T_PC, mm) -> Blender camera object'inin matrix_world'ü.

    Blender kamerası kendi -z'sine bakar, y'si yukarıdır. Bu yüzden rotation sağdan R_CbC'nin tersiyle
    (kendisi de bir rotation olduğu için tersi kendisidir) çarpılır: R_W,Cb = R_WP · R_PC · R_CbC.
    """
    M = blender_matrix_from_T_P(T_PC)
    M[:3, :3] = M[:3, :3] @ R_CbC
    return M


# --- Projection -------------------------------------------------------------------------------

def project(K, T_PC, points_P):
    """P frame'indeki N×3 noktayı (mm) pixel'e project eder (OpenCV convention, distortion yok).

    Döndürür: (uv: N×2, depth: N). depth <= 0 ise nokta kameranın arkasındadır.
    """
    R, t = T_PC[:3, :3], T_PC[:3, 3]
    p_C = (np.asarray(points_P, float) - t) @ R          # = Rᵀ (p - t), satır satır
    depth = p_C[:, 2]
    uv = (p_C @ K.T)[:, :2] / depth[:, None]
    return uv, depth
