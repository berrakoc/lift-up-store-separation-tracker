"""sst.session: girdi doğrulama, kaynak veriyi koruma, video girdisi, dışa aktarma. Qt gerektirmez."""

import json
import shutil

import cv2
import pytest

from sst.cli import analyze
from sst.frames import list_frames, number_frames
from sst.session import Session, export_results, prepare, validate
from test_analysis import make_scenario


@pytest.fixture
def source(tmp_path):
    d = tmp_path / "girdi"
    d.mkdir()
    make_scenario(d, with_reference=True)
    return d


def session_for(folder, output, **changes):
    values = dict(source=str(folder / "frames"), camera=str(folder / "camera.json"),
                  markers=str(folder / "markers_3d.json"), output=str(output),
                  reference=str(folder / "ground_truth.csv"))
    values.update(changes)
    return Session(**values)


def snapshot(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def errors_of(s):
    return " | ".join(validate(s)[0])


def test_valid_session_runs_and_leaves_sources_untouched(source, tmp_path):
    before = snapshot(source)
    s = session_for(source, tmp_path / "oturum")
    assert validate(s)[0] == []
    out = prepare(s)
    analyze(out, log=lambda *_: None)
    assert (out / "report" / "report.md").exists() and not (out / "frames").exists()   # görüntüler kopyalanmaz
    assert snapshot(source) == before
    assert Session.load(out / "session.json") == Session.load(out / "session.json")
    assert len(list_frames(out)) == 3
    prepare(s)                                              # aynı oturum yeniden hazırlanabilir
    assert not (out / "report").exists()                    # eski sonuçlar temizlenir


def test_resolution_mismatch_is_rejected(source, tmp_path):
    camera = json.loads((source / "camera.json").read_text())
    camera["width"] = 1280
    (tmp_path / "cam.json").write_text(json.dumps(camera))
    assert "resolution" in errors_of(session_for(source, tmp_path / "o", camera=str(tmp_path / "cam.json")))


def test_bad_files_give_readable_errors(source, tmp_path):
    (tmp_path / "bozuk.json").write_text("{ bu json değil")
    (tmp_path / "eksik.csv").write_text("frame,t_s,X_mm\n1,0,0\n")
    text = errors_of(session_for(source, tmp_path / "o", camera=str(tmp_path / "bozuk.json"),
                                 reference=str(tmp_path / "eksik.csv"), markers=str(tmp_path / "yok.json")))
    assert "Camera" in text and "missing column" in text and "Markers: file not found" in text
    with pytest.raises(ValueError):
        prepare(session_for(source, tmp_path / "o", markers=str(tmp_path / "yok.json")))


def test_unsupported_marker_family_is_rejected(source, tmp_path):
    markers = json.loads((source / "markers_3d.json").read_text())
    markers["family"] = "circular"
    (tmp_path / "m.json").write_text(json.dumps(markers))
    assert "tag36h11" in errors_of(session_for(source, tmp_path / "o", markers=str(tmp_path / "m.json")))


def test_output_cannot_overwrite_sources_or_foreign_folders(source, tmp_path):
    for output in (source, source / "frames"):
        assert "source data is protected" in errors_of(session_for(source, output))
    foreign = tmp_path / "baska"
    foreign.mkdir()
    (foreign / "onemli.txt").write_text("silinmemeli")
    assert "must be empty or a session folder" in errors_of(session_for(source, foreign))


def test_video_input_and_no_reference(source, tmp_path):
    frames = list_frames(source)
    height, width = cv2.imread(str(frames[0][1])).shape[:2]
    video = tmp_path / "kayit.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (width, height))
    for _, path in frames:
        writer.write(cv2.imread(str(path)))
    writer.release()
    s = session_for(source, tmp_path / "o", source=str(video), reference="")
    errors, warnings, info = validate(s)
    assert errors == [] and info["frames"] == 3 and any("No reference data" in w for w in warnings)
    out = prepare(s)
    analyze(out, log=lambda *_: None)
    assert len(list_frames(out)) == 3 and not (out / "ground_truth.csv").exists()
    assert "No reference data" in (out / "report" / "report.md").read_text()


def test_arbitrary_image_names_are_numbered_naturally(tmp_path):
    for name in ("img_10.png", "img_2.png", "img_1.png"):
        (tmp_path / name).touch()
    from sst.frames import image_files
    numbered = number_frames(image_files(tmp_path))
    assert [(n, p.name) for n, p in numbered] == [(1, "img_1.png"), (2, "img_2.png"), (3, "img_10.png")]


def test_export_never_overwrites(source, tmp_path):
    out = prepare(session_for(source, tmp_path / "oturum"))
    analyze(out, log=lambda *_: None)
    first, second = export_results(out, tmp_path / "aktar"), export_results(out, tmp_path / "aktar")
    assert first != second and (first / "report" / "results.csv").exists() and (second / "session.json").exists()
    shutil.rmtree(first)
