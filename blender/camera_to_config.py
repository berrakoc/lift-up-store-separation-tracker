"""GUI'de ayarlanan kamerayı configs/scene*.toml'a yazılacak satırlara çevirir.

Kullanım: Blender GUI'de kamerayı istediğin açıya getir (Numpad 0 + N paneli → View → Camera to View),
sonra Scripting sekmesi → Text → Open → bu dosya → Run Script (Alt+P).
Sonuç PANOYA kopyalanır (doğrudan Ctrl+V ile [camera] bölümüne yapıştırılır). Ayrıca Text Editor'da
"camera_config" adlı bir metin olarak açılır ve terminale yazılır.

Dönüşüm: Blender camera matrix_world (W frame, metre, kamera -z'ye bakar) -> OpenCV camera (C) ->
platform frame (P, mm). sst.camera'daki dönüşümlerin tersi: R_PC = R_WPᵀ · R_W,Cb · R_CbC.
"""

import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(bpy.data.filepath).resolve().parents[2] if bpy.data.filepath else Path.cwd()
sys.path.insert(0, str(ROOT))

from sst.camera import R_CbC, R_WP  # noqa: E402

cam = bpy.context.scene.camera
M = np.array(cam.matrix_world)
R_PC = R_WP.T @ M[:3, :3] @ R_CbC
pos = R_WP.T @ M[:3, 3] * 1000.0
z, y = R_PC[:, 2], R_PC[:, 1]
target = pos + z * (-pos @ z)                    # optical axis üzerinde, store'un release CG'sine en yakın nokta

lines = [
    f"lens_mm = {cam.data.lens:.1f}",
    f"position_mm = [{pos[0]:.0f}, {pos[1]:.0f}, {pos[2]:.0f}]",
    f"target_mm = [{target[0]:.0f}, {target[1]:.0f}, {target[2]:.0f}]",
    f"image_down_hint = [{y[0]:.4f}, {y[1]:.4f}, {y[2]:.4f}]",
]
text = "\n".join(lines) + "\n"
print("\n# --- configs/scene*.toml [camera] bölümüne kopyala ---\n" + text)
bpy.context.window_manager.clipboard = text                     # Ctrl+V ile yapıştırılabilir

block = bpy.data.texts.get("camera_config") or bpy.data.texts.new("camera_config")
block.from_string("# configs/scene*.toml [camera] bölümüne yapıştır (panoya da kopyalandı)\n" + text)
for area in bpy.context.screen.areas:                           # Text Editor'da göster
    if area.type == "TEXT_EDITOR":
        area.spaces.active.text = block
        break
