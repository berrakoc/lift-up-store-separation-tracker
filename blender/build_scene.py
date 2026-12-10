"""Scene'i configs/scene.toml'dan sıfırdan kurar ve kaydeder. Yalnızca Blender içinde çalışır.

Çalıştırma (proje kökünden):
    blender-nv -b --factory-startup -P blender/build_scene.py -- configs/scene.toml data/<scenario>

Çıktılar (data/<scenario>/):
    scene.blend      kurulan scene (GUI'de açıp bakılabilir)
    camera.json      K (OpenCV convention), resolution, T_PC (kameranın platform frame'indeki pose'u, mm)
    markers_3d.json  her tag corner'ının body frame'deki 3D koordinatı (mm)

Önkoşul: tag texture'ları üretilmiş olmalı:  .venv/bin/python -m sst.markers configs/markers.toml

Kurallar:
    - Her çalıştırma boş bir scene ile başlar. Dosyada önceki denemelerden kalan data block olmaz.
    - Object'lere açık adlar verilir (store, camera, sun) ve hep adlarıyla erişilir.
    - Bütün pose hesapları sst/camera.py'de yapılır. Burada yalnızca Blender'a aktarılır.
"""

import json
import sys
import tomllib
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                          # sst paketini Blender'ın Python'unda görünür yap

from bpy_extras.object_utils import world_to_camera_view  # noqa: E402

from sst.camera import (R_WP, blender_camera_matrix, blender_matrix_from_T_P,  # noqa: E402
                        intrinsics_from_blender, fov_deg, look_at_T, project)
from sst.markers import load_layout, markers_3d, patch_mesh, texture_path  # noqa: E402


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) != 2:
        sys.exit("Kullanım: blender -b --factory-startup -P blender/build_scene.py -- <config.toml> <out_dir>")
    return ROOT / argv[0], ROOT / argv[1]


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    return scene


def add_store(cfg):
    bpy.ops.wm.obj_import(filepath=str(ROOT / cfg["mesh"]), global_scale=0.001,   # mm -> m
                          forward_axis="Y", up_axis="Z")                         # koordinatlara dokunma
    store = bpy.context.selected_objects[0]
    store.name = store.data.name = "store"
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)   # Adım 3'teki scale tuzağı
    assert np.allclose(np.array(store.matrix_world), np.eye(4)), "store matrix_world identity olmalı"

    mat = bpy.data.materials.new("store_gray")
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*cfg["color"], 1.0)
    bsdf.inputs["Roughness"].default_value = 0.5
    store.data.materials.append(mat)
    for poly in store.data.polygons:                    # gövdede faceting görünmesin
        poly.use_smooth = True
    return store


def add_markers(scene, store, layout_path):
    """Her tag için silindire oturan bir curved patch. Patch'ler store'un child'ı: store hareket edince onlar da gider.

    Vertex'ler body frame'de (mm) sst.markers.patch_mesh'ten gelir; markers_3d.json ile aynı fonksiyon ailesi.
    store'un matrix_world'ü burada identity olduğu için child'ın local koordinatı = body frame (metre).
    """
    cfg, tags = load_layout(layout_path)
    for tag in tags:
        img_path = texture_path(tag.id)
        assert img_path.exists(), f"texture yok: {img_path} (önce: python -m sst.markers)"
        verts, faces, uvs = patch_mesh(cfg, tag)
        mesh = bpy.data.meshes.new(f"tag_{tag.id:03d}")
        mesh.from_pydata((verts / 1000.0).tolist(), [], faces)
        uv_layer = mesh.uv_layers.new(name="UVMap")
        for loop in mesh.loops:
            uv_layer.data[loop.index].uv = uvs[loop.vertex_index]
        for poly in mesh.polygons:
            poly.use_smooth = True

        mat = bpy.data.materials.new(f"tag_{tag.id:03d}")
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(img_path))
        tex.interpolation = "Linear"
        bsdf = nodes["Principled BSDF"]
        bsdf.inputs["Roughness"].default_value = 0.8          # mat kâğıt/boya: parlama yapmasın
        links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        mesh.materials.append(mat)

        obj = bpy.data.objects.new(f"tag_{tag.id:03d}", mesh)
        scene.collection.objects.link(obj)
        obj.parent = store
    return cfg, tags


def add_camera(scene, cfg, width, height):
    data = bpy.data.cameras.new("camera")
    data.lens = cfg["lens_mm"]
    data.sensor_width = cfg["sensor_width_mm"]
    data.sensor_fit = "HORIZONTAL"                      # AUTO'nun belirsizliğini kaldır
    data.shift_x = data.shift_y = 0.0                   # principal point görüntü merkezinde
    data.clip_start, data.clip_end = 0.1, 100.0
    cam = bpy.data.objects.new("camera", data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    T_PC = look_at_T(cfg["position_mm"], cfg["target_mm"], cfg["image_down_hint"])
    cam.matrix_world = Matrix(blender_camera_matrix(T_PC).tolist())
    K = intrinsics_from_blender(data.lens, data.sensor_width, width, height)
    return cam, K, T_PC


def add_sun(scene, cfg):
    data = bpy.data.lights.new("sun", type="SUN")
    data.energy = cfg["strength"]
    sun = bpy.data.objects.new("sun", data)
    scene.collection.objects.link(sun)
    # Sun, kamera gibi kendi -z'si yönünde ışık verir: aynı look-at dönüşümü kullanılabilir. Konumu önemsiz.
    T = look_at_T([0, 0, 0], cfg["direction"], image_down_hint=[1, 0, 0])
    sun.matrix_world = Matrix(blender_camera_matrix(T).tolist())
    return sun


HDRI_DIR = Path(bpy.utils.resource_path("LOCAL")) / "datafiles" / "studiolights" / "world"


def set_world(scene, cfg):
    """Arka plan (World). cfg["type"]:
        "color" : düz renk                                   -> color
        "sky"   : fiziksel gökyüzü (Sky Texture, multiple scattering)
                  -> altitude_m, sun_elevation_deg, sun_rotation_deg, strength
        "hdri"  : Blender ile gelen 360° ortam görüntüsü     -> hdri (ör. "sunrise.exr"), strength, rotation_deg
    Gökyüzündeki güneş diski kapalıdır: doğrudan ışığı [light] Sun'ı verir, iki güneş olmasın.
    World hem arka planı hem de ortam ışığını (ambient) belirler; marker kontrastını etkiler.
    """
    world = bpy.data.worlds.new("world")
    scene.world = world
    nodes, links = world.node_tree.nodes, world.node_tree.links
    bg = nodes["Background"]
    kind = cfg.get("type", "color")
    if kind == "color":
        bg.inputs["Color"].default_value = (*cfg["color"], 1.0)
        return
    if kind == "sky":
        tex = nodes.new("ShaderNodeTexSky")
        tex.sky_type = "MULTIPLE_SCATTERING"
        tex.altitude = cfg["altitude_m"]
        tex.sun_elevation = np.radians(cfg["sun_elevation_deg"])
        tex.sun_rotation = np.radians(cfg["sun_rotation_deg"])
        tex.sun_disc = False
    elif kind == "hdri":
        tex = nodes.new("ShaderNodeTexEnvironment")
        tex.image = bpy.data.images.load(str(HDRI_DIR / cfg["hdri"]))
        mapping, coords = nodes.new("ShaderNodeMapping"), nodes.new("ShaderNodeTexCoord")
        mapping.inputs["Rotation"].default_value[2] = np.radians(cfg.get("rotation_deg", 0.0))
        links.new(coords.outputs["Generated"], mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
    else:
        raise ValueError(f"bilinmeyen world type: {kind}")
    links.new(tex.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = cfg.get("strength", 1.0)


def set_render(scene, cfg):
    r = scene.render
    r.engine = cfg["engine"]
    r.resolution_x, r.resolution_y, r.resolution_percentage = cfg["width"], cfg["height"], 100
    r.pixel_aspect_x = r.pixel_aspect_y = 1.0
    r.film_transparent = False
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"                 # alpha kanalı yok: OpenCV doğrudan okur
    scene.eevee.taa_render_samples = cfg["samples"]
    scene.view_settings.view_transform = cfg["view_transform"]
    scene.view_settings.look = "None"


def verify_against_blender(scene, cam, K, T_PC, width, height, tol_px=1e-3):
    """Self-check: bizim project() fonksiyonumuz ile Blender'ın kendi kamera projection'ı aynı pixel'i vermeli.

    Bu tek kontrol R_WP, R_CbC (diag(1,-1,-1)), K ve yarım pixel convention'ını birlikte doğrular.
    world_to_camera_view normalize koordinat verir: x sağa 0..1, y YUKARI 0..1 (alttan). Pixel kenarına göre
    u = x·W, v = (1 - y)·H; OpenCV'nin pixel merkezi convention'ı için 0,5 çıkarılır.
    """
    rng = np.random.default_rng(0)
    target = np.array(T_PC[:3, 3]) + 5000 * T_PC[:3, 2]                  # optical axis üzerinde 5 m ileri
    pts_P = target + rng.uniform(-1500, 1500, size=(20, 3))              # etrafında rastgele 20 nokta
    uv_ours, _ = project(K, T_PC, pts_P)
    uv_blender = []
    for p in pts_P:
        x, y, _ = world_to_camera_view(scene, cam, Vector((R_WP @ p) / 1000))
        uv_blender.append([x * width - 0.5, (1 - y) * height - 0.5])
    err = np.abs(uv_ours - np.array(uv_blender)).max()
    assert err < tol_px, f"projection uyuşmuyor: max fark {err:.4f} px"
    return err


def write_camera_json(path, cam, K, T_PC, width, height):
    fx_deg, fy_deg = fov_deg(K, width, height)
    info = {
        "convention": "OpenCV pinhole: x sağ, y aşağı, z ileri; pixel (0,0) = sol üst pixel'in merkezi",
        "width": width, "height": height,
        "K": K.tolist(),
        "dist": [0.0, 0.0, 0.0, 0.0, 0.0],              # Blender kamerasında lens distortion yok
        "T_PC_mm": T_PC.tolist(),                       # OpenCV camera frame -> platform frame
        "fov_deg": [round(fx_deg, 4), round(fy_deg, 4)],
        "blender": {"lens_mm": cam.data.lens, "sensor_width_mm": cam.data.sensor_width,
                    "sensor_fit": cam.data.sensor_fit},
    }
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False))


def main():
    config_path, out_dir = parse_args()
    cfg = tomllib.loads(config_path.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = clear_scene()
    width, height = cfg["render"]["width"], cfg["render"]["height"]
    store = add_store(cfg["store"])
    marker_cfg, tags = add_markers(scene, store, ROOT / cfg["store"]["markers"])
    # Store'u release pose'una koy: T_PB = I. Blender'da bu identity DEĞİL, R_WP'dir (W ile P arasında Rx 180°).
    # (Adım 5'te consistency testi bunu yakaladı: identity bırakınca store y/z'de ayna gibi duruyordu.)
    store.matrix_world = Matrix(blender_matrix_from_T_P(np.eye(4)).tolist())
    cam, K, T_PC = add_camera(scene, cfg["camera"], width, height)
    add_sun(scene, cfg["light"])
    set_world(scene, cfg["world"])
    set_render(scene, cfg["render"])

    bpy.context.view_layer.update()                     # matrix_world'lerin hesaplandığından emin ol
    err = verify_against_blender(scene, cam, K, T_PC, width, height)
    write_camera_json(out_dir / "camera.json", cam, K, T_PC, width, height)
    (out_dir / "markers_3d.json").write_text(json.dumps(markers_3d(marker_cfg, tags), indent=1, ensure_ascii=False))
    bpy.context.preferences.filepaths.save_version = 0        # .blend1 yedeği bırakma
    bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "scene.blend"))
    print(f"[build_scene] K: fx={K[0, 0]:.2f} cx={K[0, 2]:.2f} cy={K[1, 2]:.2f}  "
          f"Blender projection farkı: {err:.2e} px  -> {out_dir}")


if __name__ == "__main__":
    main()
