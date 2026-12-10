"""Asıl veri üretimi: reference trajectory'yi tam resolution'da render eder ve ground truth'u yazar.
Yalnızca Blender içinde çalışır. Analizin kullandığı veri paketini üretir.

Çalıştırma (proje kökünden; önce build_scene.py aynı out_dir'e çalışmış olmalı):
    blender-nv -b --factory-startup -P blender/build_scene.py -- configs/scene.toml data/trajectory_1
    blender-nv -b data/trajectory_1/scene.blend -P blender/render.py -- \
        configs/scene.toml configs/trajectory_1.toml data/trajectory_1
(Kısa yol: make dataset TRAJ=trajectory_1)

Yalnızca animasyonu hazırlamak (render'ı GUI'den kendin almak için):
    ... render.py -- <scene.toml> <trajectory.toml> <out_dir> --animate-only
    -> keyframe'li scene.blend + ground_truth.csv; frame ve video üretmez.  (make animate ...)

Çıktılar (data/<trajectory>/), build_scene'in camera.json ve markers_3d.json'ının yanına:
    frames/0001.png …     frame 1 = t 0, frame i = t (i-1)/fps
    ground_truth.csv      aynı frame numaralarıyla, sst.trajectory'den analitik (docs/DATA_CONTRACT.md 5.3)
    video.mp4             frame'lerden, slow motion (video_fps)
    scene.blend           animasyonlu scene (GUI'de timeline ile izlenebilir)

Görüntü ile ground truth AYNI fonksiyondan (Trajectory.pose / ground_truth_rows) ve AYNI zaman tabanından gelir.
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
from sst.trajectory import Trajectory, ground_truth_rows, write_ground_truth_csv  # noqa: E402


def animate_store(store, traj, fps):
    """Her frame'e bir keyframe. LINEAR interpolation: motion blur'un subframe'lerinde Blender'ın Bezier
    eğrisi bizim formülümüzde olmayan bir hareket eklemesin (frame aralığı 1,25 ms, doğrusal yaklaşım yeterli)."""
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    store.animation_data_clear()
    store.rotation_mode = "QUATERNION"
    n = round(traj.duration_s * fps) + 1
    for i in range(n):
        store.matrix_world = Matrix(blender_matrix_from_T_P(traj.pose(i / fps)).tolist())
        store.keyframe_insert("location", frame=i + 1)
        store.keyframe_insert("rotation_quaternion", frame=i + 1)
    return n


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    animate_only = "--animate-only" in argv
    argv = [a for a in argv if a != "--animate-only"]
    cfg = tomllib.loads((ROOT / argv[0]).read_text())
    traj = Trajectory.from_toml(ROOT / argv[1])
    out_dir = ROOT / argv[2]
    ds = cfg["dataset"]
    fps = ds["fps"]

    frames_dir = out_dir / "frames"
    if not animate_only:
        frames_dir.mkdir(parents=True, exist_ok=True)
        for old in frames_dir.glob("*.png"):
            old.unlink()

    scene = bpy.context.scene
    n = animate_store(bpy.data.objects["store"], traj, fps)
    scene.frame_start, scene.frame_end = 1, n
    scene.render.fps, scene.render.fps_base = fps, 1.0
    scene.render.resolution_percentage = 100
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = ds["motion_blur_shutter"]
    scene.render.motion_blur_position = "CENTER"         # pozlama frame zamanının ortasında: GT ile aynı an
    scene.render.filepath = str(frames_dir / "####")

    write_ground_truth_csv(out_dir / "ground_truth.csv", ground_truth_rows(traj, fps))
    if animate_only:
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_mainfile()
        print(f"[render] {traj.name}: {n} keyframe hazır (render yok) -> {out_dir / 'scene.blend'}")
        return
    bpy.ops.render.render(animation=True)

    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(ds["video_fps"]),
                    "-i", str(frames_dir / "%04d.png"), "-c:v", "libx264", "-crf", "18",
                    "-pix_fmt", "yuv420p", str(out_dir / "video.mp4")], check=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_mainfile()
    print(f"[render] {traj.name}: {n} frame @ {fps} fps -> {out_dir}")


if __name__ == "__main__":
    main()
