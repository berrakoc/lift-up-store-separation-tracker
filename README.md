# Store Separation Tracker

Üzerinde AprilTag bulunan bir store'un görüntülerden 6DoF pose'unu (X, Y, Z, roll, pitch, yaw) ölçer ve referans trajectory ile karşılaştırır. Geliştirme ve doğrulama, Blender'da üretilen sentetik veri üzerinde yapılmıştır.

## Gereksinimler

- Python 3.12
- Veri üretimi için: Blender 5.2, FreeCAD 1.1 (`freecadcmd`), `make`
- Store modeli: `kaynaklar/eglin_store_full_scale_mm.step` (repoda yoktur, ayrıca eklenmelidir)

## Kurulum

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
make test
```

STEP dosyası ve üretilen model olmadan model testleri atlanır.

## Veri üretimi

```bash
make dataset TRAJ=trajectory_1 BLENDER=blender
```

Model, marker texture'ları, sahne, görüntüler ve ground truth sırasıyla üretilir. Çıktı `data/trajectory_1/` klasörüne yazılır. `TRAJ`, `configs/` altındaki bir trajectory ya da senaryo dosyasının adıdır (`trajectory_eglin`, `scenario_6dof`, `scenario_roll` vb.).

`BLENDER` verilmezse `Makefile` içindeki `blender-nv` komutu kullanılır.

## Analiz

```bash
make analyze NAME=trajectory_1
```

Detection, PnP, karşılaştırma ve rapor tek komutta çalışır. Rapor `data/trajectory_1/report/` altındadır.

## Arayüz

```bash
make gui
```

## Hazır veri setleri

`data/` altında altı veri setinin girdileri ve sonuçları bulunur: kamera, marker koordinatları, ground truth, detection ve pose çıktıları. Görüntüler repoda yoktur.

| Klasör | Hareket | Süre |
|---|---|---|
| `trajectory_1`, `trajectory_2` | Test trajectory'leri | 1 s |
| `scenario_6dof` | Altı eksen hareketli | 0,5 s |
| `scenario_roll` | Düşüş ve 180° roll | 0,5 s |
| `scenario_xz_drop`, `scenario_xz_drop_rear` | X-Z düşüşü, iki farklı kamera | 0,5 s |

Pose estimation ve karşılaştırma, Blender ve görüntü olmadan bir kopya üzerinde çalıştırılabilir:

```bash
cp -r data/trajectory_1 /tmp/trajectory_1
.venv/bin/python -m sst.pose /tmp/trajectory_1
.venv/bin/python -m sst.pose_eval /tmp/trajectory_1
```

Görüntüler olmadığı için hiç marker bulunmayan kareler yeniden üretilen `pose_estimates.csv` dosyasında yer almaz. `make dataset`, aynı adlı klasördeki dosyaların üzerine yazar.

## Klasörler

| Klasör | İçerik |
|---|---|
| `sst/` | Detection, pose estimation, analiz ve arayüz |
| `blender/`, `freecad/` | Sentetik veri ve model üretimi |
| `configs/` | Sahne, marker ve trajectory ayarları |
| `tests/` | Otomatik testler |
| `data/` | Hazır veri setleri |
| `docs/` | [Data contract](docs/DATA_CONTRACT.md), [ilerleme özeti](docs/PROJE_OZETI.md) |
