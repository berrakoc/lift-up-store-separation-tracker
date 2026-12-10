"""Bir oturum klasörünün sonuçları (görüntüleme için). Dosyaları sst modülleriyle okur, hesap yapmaz."""

import json
from pathlib import Path

import numpy as np

from sst.analysis import load_results, summary_stats
from sst.detect import read_detections_csv
from sst.frames import list_frames
from sst.geometry import euler_zyx_to_R, make_T
from sst.pose import load_camera, load_markers_3d, reproject_markers

STATUS_TEXT = {"ok": "Pose estimated",
               "too_few_points": "No pose: not enough points",
               "single_marker": "No pose: only one marker (pose would be ambiguous)",
               "pnp_failed": "No pose: PnP found no solution",
               "high_reprojection": "No pose: reprojection error too high"}
AXIS_LABELS = ["X [mm]", "Y [mm]", "Z [mm]", "Roll [°]", "Pitch [°]", "Yaw [°]"]


class Results:
    def __init__(self, folder):
        self.folder = Path(folder)
        session = self.folder / "session.json"
        self.capture_fps = json.loads(session.read_text()).get("capture_fps", 800.0) if session.exists() else 800.0
        self.table = load_results(self.folder, self.capture_fps)
        self.detections = read_detections_csv(self.folder / "detections.csv")
        self.camera = load_camera(self.folder / "camera.json")
        self.markers = load_markers_3d(self.folder / "markers_3d.json")
        self.image_paths = dict(list_frames(self.folder))
        has_ref = self.table["reference"] is not None
        self.metrics = json.loads((self.folder / "pose_metrics.json").read_text()) if has_ref else None
        self.stats = summary_stats(self.table)

    @property
    def frames(self):
        return self.table["frame"]

    def reprojection(self, index):
        """Bu frame'in pose'u ile detect edilen marker'ların 3D noktalarının görüntüdeki yeri (ya da {})."""
        pose = self.table["estimate"][index]
        if np.isnan(pose[0]):
            return {}
        T_PB = make_T(euler_zyx_to_R(*pose[3:]), pose[:3])
        return reproject_markers(self.camera, self.markers, T_PB, self.detections.get(int(self.frames[index]), {}))
