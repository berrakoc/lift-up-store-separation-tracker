"""Eglin STEP modelini, Blender'ın açabileceği ve body frame'de duran bir mesh'e (OBJ) çevirir.

Çalıştırma (proje kökünden):
    freecadcmd freecad/prepare_model.py

Girdi : kaynaklar/eglin_store_full_scale_mm.step   (model frame M: origin burun ucu, x kuyruğa, mm)
Çıktı : assets/eglin_body_mm.obj                            (body frame B: origin CG, x buruna, mm)

M -> B transformation (docs/DATA_CONTRACT.md, bölüm 2.1):
    p_B = Rz(180°) · (p_M - CG_M)   =>   x_B = 1417,3 - x_M,  y_B = -y_M,  z_B = z_M
Yalnızca x'in işaretini çevirmek bir reflection olurdu (det = -1). Rz(180°) gerçek bir rotation'dır (det = +1).

Mesh neden body frame'de kaydediliyor? Blender'da object origin CG'ye denk gelirse, her karede object'e
doğrudan T_PB (yükün platforma göre pose'u) verilebilir. Araya başka bir offset girmez.
"""

import os

import FreeCAD as App
import MeshPart
import Part

# --- Ayarlar -------------------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEP_PATH = os.path.join(ROOT, "kaynaklar", "eglin_store_full_scale_mm.step")
OBJ_PATH = os.path.join(ROOT, "assets", "eglin_body_mm.obj")

CG_M = App.Vector(1417.3, 0, 0)   # DTIC raporu Tablo 2: XCG = 4,65 ft burundan geride. FreeCAD'in CenterOfMass'ı DEĞİL.

# Tessellation hassasiyeti. LINEAR deflection: mesh yüzeyinin gerçek yüzeyden en fazla ne kadar
# uzaklaşabileceği (mm). Bu ayarlarla gövde çevresi 159 segment'e bölündü (ölçüldü). Gerçek sapma
# ~0,05 mm, birkaç metre uzaktaki bir kamerada sub-pixel düzeyindedir.
# ANGULAR deflection: komşu iki üçgenin normal'leri arasındaki en büyük açı (radyan).
LINEAR_DEFLECTION_MM = 0.1
ANGULAR_DEFLECTION_RAD = 0.087   # yaklaşık 5°


# --- 1. STEP'i oku ve kontrol et -----------------------------------------------------------------
shape = Part.Shape()
shape.read(STEP_PATH)
assert shape.isValid() and len(shape.Solids) == 1, "STEP tek ve geçerli bir solid içermeli"
bb = shape.BoundBox
print(f"Model frame bounding box: x {bb.XMin:.2f}..{bb.XMax:.2f}  y ±{bb.YMax:.2f}  z ±{bb.ZMax:.2f} mm")

# --- 2. M -> B: önce CG'yi origin'e taşı (translation), sonra z etrafında 180° döndür (rotation) ---
# Sıra önemli: önce döndürüp sonra ötelersek CG origin'e gelmez.
shape.translate(-CG_M)
shape.rotate(App.Vector(0, 0, 0), App.Vector(0, 0, 1), 180)
bb = shape.BoundBox
print(f"Body frame bounding box:  x {bb.XMin:.2f}..{bb.XMax:.2f}  y ±{bb.YMax:.2f}  z ±{bb.ZMax:.2f} mm")

# --- 3. Tessellation ve kayıt --------------------------------------------------------------------
mesh = MeshPart.meshFromShape(Shape=shape, LinearDeflection=LINEAR_DEFLECTION_MM,
                              AngularDeflection=ANGULAR_DEFLECTION_RAD, Relative=False)
assert mesh.isSolid(), "Mesh kapalı (watertight) olmalı"
os.makedirs(os.path.dirname(OBJ_PATH), exist_ok=True)
mesh.write(OBJ_PATH)

print(f"Triangle: {mesh.CountFacets}  vertex: {mesh.CountPoints}")
print(f"Volume  STEP: {shape.Volume:.0f}  mesh: {mesh.Volume:.0f} mm³  (fark %{100 * (mesh.Volume / shape.Volume - 1):+.3f})")
print(f"Yazıldı: {OBJ_PATH}  ({os.path.getsize(OBJ_PATH) / 1e6:.1f} MB)")
