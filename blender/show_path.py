"""Kamera açısı seçerken store'un düşüş yolunu gösterir: trajectory boyunca birkaç anda store'un "hayalet"
kopyalarını (wireframe) koyar. Hayaletler render'a girmez (hide_render) ve dosya kaydedilmemelidir.

Kullanım (Blender GUI'de, scene.blend açıkken):
    Scripting sekmesi → Text → Open → bu dosya → aşağıdaki TRAJECTORY satırını kontrol et → Run Script (Alt+P)
Tekrar çalıştırınca eski hayaletler silinip yenileri konur. Kaldırmak için SHOW = False yapıp tekrar çalıştır.
"""

import sys
from pathlib import Path

import bpy
from mathutils import Matrix

TRAJECTORY = "configs/trajectory_eglin.toml"     # proje köküne göre
TIMES_S = (0.1, 0.2, 0.3, 0.4, 0.5)               # hayalet konacak anlar (trajectory süresini aşanlar atlanır)
SHOW = True

ROOT = Path(bpy.data.filepath).resolve().parents[2] if bpy.data.filepath else Path.cwd()
sys.path.insert(0, str(ROOT))

from sst.camera import blender_matrix_from_T_P  # noqa: E402
from sst.trajectory import Trajectory  # noqa: E402

for obj in [o for o in bpy.data.objects if o.name.startswith("ghost_")]:
    bpy.data.objects.remove(obj, do_unlink=True)

if SHOW:
    traj = Trajectory.from_toml(ROOT / TRAJECTORY)
    store = bpy.data.objects["store"]
    for t in [t for t in TIMES_S if t <= traj.duration_s + 1e-9]:
        ghost = bpy.data.objects.new(f"ghost_{t:.2f}s", store.data)     # aynı mesh, ayrı object
        bpy.context.scene.collection.objects.link(ghost)
        ghost.matrix_world = Matrix(blender_matrix_from_T_P(traj.pose(t)).tolist())
        ghost.display_type = "WIRE"
        ghost.hide_render = True
        ghost.hide_select = True
    print(f"[show_path] {traj.name}: hayaletler {', '.join(f'{t:.1f}' for t in TIMES_S if t <= traj.duration_s)} s")
