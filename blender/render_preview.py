"""Hızlı preview: bir reference trajectory'yi düşük resolution ve düşük fps ile render edip video yapar.
Yalnızca Blender içinde çalışır.

Amaç hareketi ve kadrajı gözle görmek. Ground truth ÜRETMEZ (asıl render ve GT: Adım 7, blender/render.py).
Hareket sst/trajectory.py'den gelir: projede hareketi tanımlayan tek yer orası.

Çalıştırma (proje kökünden, önce build_scene.py çalışmış olmalı):
    blender-nv -b data/preview/scene.blend -P blender/render_preview.py -- \
        configs/scene.toml configs/trajectory_1.toml data/preview

Çıktılar (data/preview/):  frames/0001.png ...   preview.mp4
"""

import subprocess
import sys
import tomllib
from pathlib import Path

import bpy
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sst.camera import blender_matrix_from_T_P  # noqa: E402
from sst.trajectory import Trajectory  # noqa: E402


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    cfg = tomllib.loads((ROOT / argv[0]).read_text())
    traj = Trajectory.from_toml(ROOT / argv[1])
    out_dir = ROOT / argv[2]
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.png"):                 # önceki çalıştırmanın frame'leri karışmasın
        old.unlink()

    p = cfg["preview"]
    n = round(traj.duration_s * p["fps"]) + 1           # t = 0 ve t = duration dahil

    # Her frame'e bir keyframe: pose trajectory'den matrix_world olarak gelir (Blender Euler'i kullanılmaz).
    scene = bpy.context.scene
    store = bpy.data.objects["store"]
    store.rotation_mode = "QUATERNION"
    for i in range(n):
        store.matrix_world = Matrix(blender_matrix_from_T_P(traj.pose(i / p["fps"])).tolist())
        store.keyframe_insert("location", frame=i + 1)
        store.keyframe_insert("rotation_quaternion", frame=i + 1)

    scene.frame_start, scene.frame_end = 1, n
    scene.render.fps = p["fps"]
    scene.render.resolution_percentage = p["resolution_percentage"]
    scene.render.filepath = str(frames_dir / "####")
    bpy.ops.render.render(animation=True)

    video = out_dir / "preview.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(p["fps"]),
                    "-i", str(frames_dir / "%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(video)], check=True)
    bpy.context.preferences.filepaths.save_version = 0        # .blend1 yedeği bırakma
    bpy.ops.wm.save_mainfile()                           # animasyonlu scene: GUI'de timeline'da izlenebilir
    print(f"[preview] {traj.name}: {n} frame -> {video}")


if __name__ == "__main__":
    main()
