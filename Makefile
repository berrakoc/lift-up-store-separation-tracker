# Veri üretim zinciri. Kullanım (proje kökünden):
#   make dataset TRAJ=trajectory_1      # model + texture + scene + render + consistency
#   make dataset TRAJ=trajectory_1 SCENE=configs/scene.toml NAME=run_1   # seçilen scene ile ayrı klasöre
#   make preview TRAJ=trajectory_1 SCENE=configs/scene.toml NAME=run_1   # hızlı göz kontrolü (düşük res/fps)
#   make animate TRAJ=trajectory_1 SCENE=configs/scene.toml NAME=run_1   # keyframe'li scene.blend, render'ı GUI'den al
#   make analyze NAME=trajectory_1         # detection -> PnP -> karşılaştırma -> data/<NAME>/report/
#   make gui                              # arayüz
#   make verify                         # data/ altındaki videolar camera.json + CSV ile uyumlu mu?
#   make test                           # pytest
# Her hedef yalnızca kendi girdileri değiştiyse yeniden çalışır (make'in zaman damgası kontrolü).

TRAJ    ?= trajectory_1
SCENE   ?= configs/scene.toml
NAME    ?= $(TRAJ)
PY      := .venv/bin/python
BLENDER := blender-nv
OUT     := data/$(NAME)

.PHONY: dataset model textures scene render check preview animate analyze gui verify test clean-data

dataset: check

model: assets/eglin_body_mm.obj
assets/eglin_body_mm.obj: freecad/prepare_model.py kaynaklar/eglin_store_full_scale_mm.step
	freecadcmd freecad/prepare_model.py

textures: assets/markers/.done
assets/markers/.done: configs/markers.toml sst/markers.py
	$(PY) -m sst.markers configs/markers.toml && touch $@

scene: $(OUT)/camera.json
$(OUT)/camera.json: $(SCENE) configs/markers.toml blender/build_scene.py sst/camera.py sst/markers.py \
                    assets/eglin_body_mm.obj assets/markers/.done
	$(BLENDER) -b --factory-startup -P blender/build_scene.py -- $(SCENE) $(OUT)

# Hedef video.mp4: yalnızca TAM render üretir. ground_truth.csv'yi 'make animate' de yazdığı için
# render'ın yapıldığını göstermez (hedef o iken animate sonrası dataset render'ı atlıyordu).
render: $(OUT)/video.mp4
$(OUT)/video.mp4: $(OUT)/camera.json configs/$(TRAJ).toml blender/render.py sst/trajectory.py
	$(BLENDER) -b $(OUT)/scene.blend -P blender/render.py -- $(SCENE) configs/$(TRAJ).toml $(OUT)

check: $(OUT)/consistency.csv
$(OUT)/consistency.csv: $(OUT)/video.mp4 sst/consistency.py sst/detect/apriltag.py
	$(PY) -m sst.trajectory configs/$(TRAJ).toml $(OUT) $(SCENE)
	$(PY) -m sst.consistency $(OUT)

preview: $(OUT)/camera.json
	$(PY) -m sst.trajectory configs/$(TRAJ).toml $(OUT) $(SCENE)
	$(BLENDER) -b --factory-startup -P blender/build_scene.py -- $(SCENE) $(OUT)/preview
	$(BLENDER) -b $(OUT)/preview/scene.blend -P blender/render_preview.py -- $(SCENE) configs/$(TRAJ).toml $(OUT)/preview

animate: $(OUT)/camera.json
	$(BLENDER) -b $(OUT)/scene.blend -P blender/render.py -- $(SCENE) configs/$(TRAJ).toml $(OUT) --animate-only

analyze:
	$(PY) -m sst.cli analyze $(OUT)

gui:
	$(PY) -m sst.gui

verify:
	$(PY) -m sst.verify

test:
	$(PY) -m pytest -q

clean-data:
	rm -rf $(OUT)
