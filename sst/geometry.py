"""Rotation'lar ve frame'ler arası transformation'lar.

Projenin tüm modülleri position ve orientation'ı bu dosyadaki fonksiyonlarla hesaplar.
Convention'lar (ayrıntı: docs/DATA_CONTRACT.md):

- Açılar dışarıdan DERECE olarak gelir ve döner. Radyan yalnızca fonksiyonların içinde kullanılır.
- Euler sırası ZYX: R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
- T_AB ile gösterilen 4x4 homogeneous transformation, B frame'indeki bir noktayı A frame'ine taşır:
      p_A = T_AB @ p_B
  Zincirleme: T_PB = T_PC @ T_CB (indisler ortada birbirini götürür).
"""

import numpy as np


# --- Elementary rotation'lar ------------------------------------------------------------------
# Right-hand rule: başparmak eksen yönünü gösterirken diğer parmakların kıvrıldığı yön pozitiftir.
# z aşağı bakan frame'lerde anlamı: +yaw burun sağa, +pitch burun yukarı, +roll sağ kanat aşağı.

def Rx(deg):
    """x ekseni etrafında rotation (roll)."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1, 0, 0],
                     [0, c, -s],
                     [0, s, c]])


def Ry(deg):
    """y ekseni etrafında rotation (pitch)."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s],
                     [0, 1, 0],
                     [-s, 0, c]])


def Rz(deg):
    """z ekseni etrafında rotation (yaw)."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0],
                     [s, c, 0],
                     [0, 0, 1]])


# --- Euler angles <-> rotation matrix ---------------------------------------------------------

def euler_zyx_to_R(roll, pitch, yaw):
    """(roll, pitch, yaw) [derece] -> 3x3 rotation matrix R_PB.

    Okunuşu: önce yaw, sonra dönmüş y etrafında pitch, en son iki kez dönmüş x etrafında roll.
    R'nin sütunları, body frame'in x, y, z eksenlerinin platform frame'indeki yönleridir.
    """
    return Rz(yaw) @ Ry(pitch) @ Rx(roll)


def R_to_euler_zyx(R):
    """3x3 rotation matrix -> (roll, pitch, yaw) [derece].

    R = Rz Ry Rx açılınca:
        3. satır  = [-sθ,   cθ·sφ, cθ·cφ]   -> θ (pitch) ve φ (roll)
        1. sütun  = [cψ·cθ, sψ·cθ, -sθ]ᵀ    -> ψ (yaw)
    atan2(sin, cos) dört bölgeyi de doğru ayırt eder. cθ > 0 (|pitch| < 90°) olduğu sürece
    cθ çarpanı atan2'de sadeleşir. pitch = ±90° iken cθ = 0 olur ve roll ile yaw ayrılamaz
    (gimbal lock). Bu durumda cevap tek değildir.
    """
    R = np.asarray(R, dtype=float)
    pitch = np.degrees(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0)))   # clip: floating-point taşmasına karşı (1.0000001 gibi)
    roll = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return roll, pitch, yaw


# --- Homogeneous transformation (4x4) ---------------------------------------------------------

def make_T(R, t):
    """R (3x3) ve t (3,) -> 4x4 homogeneous matrix [[R, t], [0, 0, 0, 1]]."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def invert_T(T):
    """T_AB -> T_BA.

    p_A = R p_B + t  =>  p_B = Rᵀ (p_A - t) = Rᵀ p_A - Rᵀ t.
    Rotation matrix'in tersi transpozudur. Genel matris tersi (np.linalg.inv) hem daha yavaş
    hem de numerical olarak daha gürültülüdür.
    """
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def transform(T, points):
    """N×3 noktaları (ya da tek bir 3'lü noktayı) T ile dönüştürür.

    Her noktaya ayrı ayrı R p + t uygulamak yerine tüm noktalar tek matris çarpımıyla
    dönüştürülür: (N×3) @ Rᵀ, her satıra R uygulanmış halidir.
    """
    points = np.asarray(points, dtype=float)
    return points @ T[:3, :3].T + T[:3, 3]


# --- Angle wrapping ---------------------------------------------------------------------------

def wrap_deg(a):
    """Açıyı [-180, 180) aralığına getirir. Açı farkı alınırken her zaman kullanılır.

    Örnek: 179° ile -179° arasındaki fark 358° değil, -2°'dir (ya da tersinden +2°).
    """
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


# --- Quaternion ---------------------------------------------------------------------------------

def R_to_quat(R):
    """Rotation matrix -> unit quaternion (w, x, y, z), w >= 0.

    Euler angle'lardan farklı olarak gimbal lock yoktur; ground truth'ta Euler'in yanında saklanır.
    Sayısal olarak kararlı yöntem: köşegenin en büyük elemanına göre dal seçilir (Shepperd).
    """
    R = np.asarray(R, dtype=float)
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q if q[0] >= 0 else -q


def quat_to_R(q):
    """Unit quaternion (w, x, y, z) -> rotation matrix."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
