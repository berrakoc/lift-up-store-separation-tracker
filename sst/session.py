"""Analiz oturumu: kullanıcının verdiği girdiler, doğrulaması ve çalışma klasörünün hazırlanması.

Arayüzden bağımsızdır (Qt kullanmaz). Kaynak dosyalara DOKUNULMAZ: her oturum kendi çıktı klasöründe çalışır.
  - kamera, marker ve referans dosyaları çıktı klasörüne kopyalanır (oturum kendi girdilerini saklar)
  - görüntü klasörü kopyalanmaz, session.json'da yolu tutulur
  - video verilirse frame'ler çıktı klasörüne kayıpsız PNG olarak açılır
"""

import csv
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from sst.frames import LOSSLESS_SUFFIXES, image_files, number_frames
from sst.pose_eval import AXES

VIDEO_SUFFIXES = (".mp4", ".mkv", ".mov", ".avi")
REFERENCE_COLUMNS = ["frame", "t_s"] + AXES
SUPPORTED_FAMILY = "tag36h11"
# Oturum klasöründe bu modülün ve zincirin ürettiği her şey. Yeniden hazırlarken yalnızca bunlar silinir.
GENERATED = ["camera.json", "markers_3d.json", "ground_truth.csv", "detections.csv", "detection_eval.csv",
             "pose_estimates.csv", "pose_errors.csv", "pose_metrics.json", "detection_video.mp4"]


@dataclass
class Session:
    source: str                 # görüntü klasörü ya da video dosyası
    camera: str                 # camera.json
    markers: str                # markers_3d.json
    output: str                 # oturum (çıktı) klasörü
    reference: str = ""         # ground_truth.csv biçiminde referans; boş olabilir
    capture_fps: float = 800.0  # referans yoksa zaman hesabı için

    @property
    def is_video(self):
        return Path(self.source).suffix.lower() in VIDEO_SUFFIXES

    def save(self, path, extra=None):
        Path(path).write_text(json.dumps({**asdict(self), **(extra or {})}, indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


def check_camera(path):
    """-> (width, height). Hatalıysa ValueError (kullanıcıya gösterilecek metin)."""
    c = json.loads(Path(path).read_text())
    missing = [k for k in ("width", "height", "K", "dist", "T_PC_mm") if k not in c]
    if missing:
        raise ValueError(f"missing field: {', '.join(missing)}")
    K, T = np.array(c["K"], float), np.array(c["T_PC_mm"], float)
    if K.shape != (3, 3) or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("K must be 3x3 with positive fx, fy")
    if np.array(c["dist"]).size not in (4, 5, 8, 12, 14):
        raise ValueError("dist must have 4, 5, 8, 12 or 14 coefficients (OpenCV format)")
    if T.shape != (4, 4) or not np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-5) \
            or not np.isclose(np.linalg.det(T[:3, :3]), 1, atol=1e-5):
        raise ValueError("T_PC_mm must be 4x4 with a valid rotation matrix")
    return int(c["width"]), int(c["height"])


def check_markers(path):
    """-> marker sayısı."""
    m = json.loads(Path(path).read_text())
    if m.get("family") != SUPPORTED_FAMILY:
        raise ValueError(f"this version supports only {SUPPORTED_FAMILY} AprilTags (family: {m.get('family')})")
    tags = m.get("tags") or []
    ids = [t.get("id") for t in tags]
    if not tags or len(set(ids)) != len(ids):
        raise ValueError("tags must not be empty and IDs must be unique")
    for t in tags:
        if np.array(t.get("corners_mm"), float).shape != (4, 3):
            raise ValueError(f"tag {t.get('id')}: corners_mm must be 4x3 (body frame, mm)")
    return len(tags)


def check_reference(path):
    """-> frame numaraları."""
    with open(path) as f:
        reader = csv.DictReader(f)
        missing = [c for c in REFERENCE_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"missing column: {', '.join(missing)}")
        frames = []
        for line, row in enumerate(reader, start=2):
            try:
                frames.append(int(row["frame"]))
                [float(row[c]) for c in REFERENCE_COLUMNS[1:]]
            except (TypeError, ValueError):
                raise ValueError(f"non-numeric value on line {line}") from None
    if not frames or len(set(frames)) != len(frames):
        raise ValueError("reference must not be empty and frame numbers must be unique")
    return frames


def probe_source(s):
    """-> (frame numaraları, (width, height), uyarılar)."""
    source, warnings = Path(s.source), []
    if s.is_video:
        cap = cv2.VideoCapture(str(source))
        ok, first = cap.read()
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if not ok or count <= 0:
            raise ValueError("cannot read video")
        warnings.append("Video may be compressed: prefer a lossless image sequence (PNG/TIFF) for accuracy. "
                        "Video frame k is matched to reference frame k.")
        return list(range(1, count + 1)), (first.shape[1], first.shape[0]), warnings
    if not source.is_dir():
        raise ValueError("select an image folder or a video file")
    files = image_files(source)
    if not files:
        raise ValueError("no images (PNG, TIFF, BMP, JPG) in this folder")
    first = cv2.imread(str(files[0]))
    if first is None:
        raise ValueError(f"cannot read image: {files[0].name}")
    if any(p.suffix.lower() not in LOSSLESS_SUFFIXES for p in files):
        warnings.append("JPG is lossy: corner accuracy may be affected.")
    if not all(p.stem.isdigit() for p in files):
        warnings.append("File names are not numeric: frames are numbered from 1 in natural sort order.")
    return [n for n, _ in number_frames(files)], (first.shape[1], first.shape[0]), warnings


def validate(s):
    """-> (hatalar, uyarılar, bilgiler). Hata varsa analiz başlatılmaz."""
    errors, warnings, info = [], [], {}

    def run(label, path, fn):
        if not path or not Path(path).exists():
            errors.append(f"{label}: file not found")
            return None
        try:
            return fn(path)
        except (ValueError, KeyError, TypeError, OSError, UnicodeDecodeError) as e:     # json hatası ValueError'dır
            errors.append(f"{label}: {e}")
            return None

    camera_size = run("Camera", s.camera, check_camera)
    n_markers = run("Markers", s.markers, check_markers)
    source = run("Image source", s.source, lambda _: probe_source(s))
    reference = run("Reference", s.reference, check_reference) if s.reference else None
    if s.capture_fps <= 0:
        errors.append("Capture rate must be positive")

    if n_markers:
        info["markers"] = n_markers
    if source:
        frames, size, source_warnings = source
        warnings += source_warnings
        info.update(frames=len(frames), width=size[0], height=size[1])
        if camera_size and size != camera_size:
            errors.append(f"Image size is {size[0]}x{size[1]} but the camera file is for {camera_size[0]}x{camera_size[1]}. "
                          "Intrinsics (K) are only valid at the calibrated resolution.")
    if reference is not None and source:
        common = set(reference) & set(source[0])
        info["reference_frames"] = len(common)
        if not common:
            errors.append("Reference and images share no frame numbers")
        elif len(common) < len(source[0]):
            warnings.append(f"Reference covers only {len(common)}/{len(source[0])} frames.")
    elif not s.reference:
        warnings.append("No reference data: measurement only, no error or RMSE.")

    out = Path(s.output).resolve() if s.output else None
    if out is None:
        errors.append("Select an output folder")
    else:
        protected = {Path(p).resolve().parent for p in (s.camera, s.markers, s.reference) if p}
        if s.source:
            protected |= {Path(s.source).resolve(), Path(s.source).resolve().parent}
        if out in protected:
            errors.append("Output folder cannot be a folder that holds input files (source data is protected)")
        elif out.exists() and (not out.is_dir() or (any(out.iterdir()) and not (out / "session.json").exists())):
            errors.append("Output folder must be empty or a session folder created by this application")
    return errors, warnings, info


def extract_video(video, out_dir, progress=None):
    cap = cv2.VideoCapture(str(video))
    total, index = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0
    out_dir.mkdir(parents=True, exist_ok=True)
    while True:
        ok, img = cap.read()
        if not ok:
            break
        index += 1
        if not cv2.imwrite(str(out_dir / f"{index:04d}.png"), img):
            raise ValueError(f"cannot write frame: {out_dir}")
        if progress:
            progress("video", index, max(total, index))
    cap.release()
    if not index:
        raise ValueError("no frames could be read from the video")
    return index


EXPORT_ITEMS = ["report", "pose_estimates.csv", "detections.csv", "pose_metrics.json", "camera.json",
                "markers_3d.json", "session.json", "detection_video.mp4"]


def export_results(session_dir, destination):
    """Sonuçları destination altında yeni bir klasöre kopyalar. Var olan hiçbir dosyanın üzerine yazmaz."""
    source, base = Path(session_dir).resolve(), Path(destination).resolve() / f"{Path(session_dir).name}_results"
    target, k = base, 2
    while target.exists():
        target, k = base.with_name(f"{base.name}_{k}"), k + 1
    target.mkdir(parents=True)
    for name in EXPORT_ITEMS:
        item = source / name
        if item.is_dir():
            shutil.copytree(item, target / name)
        elif item.is_file():
            shutil.copyfile(item, target / name)
    return target


def prepare(s, progress=None):
    """Oturum klasörünü hazırlar ve döndürür. Önce validate() hatasız olmalı."""
    errors, _, _ = validate(s)
    if errors:
        raise ValueError("\n".join(errors))
    out = Path(s.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in GENERATED:                                  # validate: klasör boş ya da bizim oturumumuz
        (out / name).unlink(missing_ok=True)
    for folder in ("report", "frames"):
        shutil.rmtree(out / folder, ignore_errors=True)

    shutil.copyfile(s.camera, out / "camera.json")
    shutil.copyfile(s.markers, out / "markers_3d.json")
    if s.reference:
        shutil.copyfile(s.reference, out / "ground_truth.csv")
    absolute = Session(source=str(Path(s.source).resolve()), camera=str(Path(s.camera).resolve()),
                       markers=str(Path(s.markers).resolve()), output=str(out),
                       reference=str(Path(s.reference).resolve()) if s.reference else "", capture_fps=s.capture_fps)
    absolute.save(out / "session.json", extra={} if s.is_video else {"frames_dir": absolute.source})
    if s.is_video:
        extract_video(s.source, out / "frames", progress)
    return out
