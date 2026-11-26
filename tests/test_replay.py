import json
import shutil
import struct
import subprocess
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import imageio_ffmpeg
import numpy as np
import pytest

from robohand.replay.overlays import calibration_signature
from robohand.replay.reconstruction import DepthSequence, MultiSequence, camera_rays
from robohand.replay.web import Replay, ReplayServer, ReplayStore


@pytest.fixture
def recording(tmp_path):
    folder = tmp_path / "recordings" / "session"
    folder.mkdir(parents=True)
    devices, tracks = {}, {}
    for i, key in enumerate(("d405", "d405_2")):
        devices[key] = {"serial": f"serial{i}", "depth_scale_m": .0001,
                        "color_intrinsics": {"width": 8, "height": 6, "fx": 6., "fy": 6.,
                                             "ppx": 4., "ppy": 3., "model": "distortion.none", "coeffs": [0.]*5}}
        depth = np.stack([np.full((6, 8), 1000+index*100+i*10, dtype="<u2") for index in range(4)])
        depth[:, 0, 0], depth[:, 0, 1] = 0, 65535
        rgb = np.zeros((4, 6, 8, 3), np.uint8)
        rgb[:] = [31+i, 117, 219]
        for suffix, frames, pix_fmt in (("depth_raw", depth, "gray16le"), ("color", rgb, "rgb24")):
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo",
                            "-pix_fmt", pix_fmt, "-s", "8x6", "-r", "30", "-i", "pipe:0", "-c:v",
                            "ffv1", "-g", "1", str(folder / f"{key}_{suffix}.mkv")],
                           input=frames.tobytes(), check=True, capture_output=True)
        tracks[f"{key}_depth"] = {"file": f"{key}_depth.mp4", "raw_depth_file": f"{key}_depth_raw.mkv", "fps": 30, "frames": 4}
        tracks[f"{key}_color"] = {"file": f"{key}_color.mkv", "fps": 30, "frames": 4}
    (folder / "session.json").write_text(json.dumps({"status": "complete", "started_at": "2026-11-17T10:00:00+09:00",
        "devices": devices, "tracks": tracks, "depth_display_range_m": [.07, .5]}))
    # Deliberately reverse the calibration slot names: serial numbers must decide.
    calibration = {"created_at": "2026-11-17T09:00:00+09:00", "cameras": {}}
    for i, key in enumerate(("d405_2", "d405")):
        transform = np.eye(4)
        transform[0, 3] = i+1
        calibration["cameras"][key] = {"serial": f"serial{i}", "T_board_from_camera": transform.tolist()}
    (folder / "calibration.json").write_text(json.dumps(calibration))
    return folder


def test_raw_depth_random_seek_and_color(recording):
    seq = DepthSequence(recording)
    try:
        for index in (3, 0, 2, 1):
            frame = seq.load(index, stride=1, near=.07, far=.5, clean=False)
            assert not frame.approximate
            assert len(frame.points) == 46  # 0 and 65535 rejected
            np.testing.assert_allclose(frame.points[:, 2], .1+index*.01, atol=1e-7)
            np.testing.assert_array_equal(frame.color_image[0, 0], [31, 117, 219])
            np.testing.assert_array_equal(np.rint(frame.rgb_colors[0]*255), [31, 117, 219])
        with pytest.raises(ValueError):
            seq.load(0, near=.5, far=.1)
        with pytest.raises(ValueError):
            seq.load(0, stride=0)
    finally:
        seq.close()


def test_serial_calibration_and_historical_selection(recording):
    seq = MultiSequence(recording)
    try:
        assert seq.calibration_origin == "session"
        assert seq.transforms["d405"][0, 3] == 1
        assert seq.transforms["d405_2"][0, 3] == 2
    finally:
        seq.close()
    old = json.loads((recording / "calibration.json").read_text())
    history = recording.parent.parent / "calibrations" / "old"
    history.mkdir(parents=True)
    (history / "calibration.json").write_text(json.dumps(old))
    (recording / "calibration.json").unlink()
    future = dict(old, created_at="2026-11-17T11:00:00+09:00")
    (history.parent.parent / "calibration.json").write_text(json.dumps(future))
    seq = MultiSequence(recording)
    try:
        assert seq.calibration_origin == "inferred"
        assert seq.calibration_path == history / "calibration.json"
    finally:
        seq.close()


def test_pinhole_and_unsupported_distortion():
    intr = {"width": 3, "height": 2, "fx": 2., "fy": 4., "ppx": 1., "ppy": 1.}
    rays = camera_rays(intr)
    np.testing.assert_array_equal(rays[0, 0], [-.5, -.25, 1])
    with pytest.raises(ValueError):
        camera_rays(dict(intr, model="distortion.modified_brown_conrady"))


def test_sdk_distortion_reference():
    # Real D405 coefficients; compare against the installed SDK when available.
    intr = {"width": 640, "height": 480, "fx": 393.2737121582031, "fy": 392.45208740234375,
            "ppx": 319.2228698730469, "ppy": 237.94070434570312,
            "model": "distortion.inverse_brown_conrady",
            "coeffs": [-.05223287642002106, .05403878539800644, -.000632781011518091,
                       .00045663179480470717, -.018173998221755028]}
    # Captured from librealsense 2.59.2.11152, independent of the NumPy implementation.
    expected = {
        "none": [[-.8117066025733948, -.6062923669815063, 1], [.8131159543991089, .6142387986183167, 1],
                 [-.000566704198718071, .00015109017840586603, 1], [-.7633941769599915, .4307768940925598, 1],
                 [.7648035287857056, -.5502345561981201, 1]],
        "inverse_brown_conrady": [[-.8256232738494873, -.6156372427940369, 1], [.826104998588562, .6251175999641418, 1],
                 [-.0005667047807946801, .00015109049854800105, 1], [-.7775433659553528, .4390656352043152, 1],
                 [.7761095762252808, -.5580863356590271, 1]],
        "brown_conrady": [[-.8256226181983948, -.6156367063522339, 1], [.8261059522628784, .6251183748245239, 1],
                 [-.0005667047807946801, .00015109049854800105, 1], [-.777576208114624, .4390842616558075, 1],
                 [.7760732769966125, -.5580602884292603, 1]],
    }
    for model, references in expected.items():
        rays = camera_rays(dict(intr, model=f"distortion.{model}"))
        actual = [rays[y, x] for x, y in ((0, 0), (639, 479), (319, 238), (19, 407), (620, 22))]
        np.testing.assert_allclose(actual, references, atol=2e-7, rtol=2e-7)


def test_http_binary_frame_and_validation(recording):
    grouped = recording.parent / "01_suturing" / recording.name
    shutil.copytree(recording, grouped)
    run = grouped / "analysis" / "fit"
    frames = run / "frames"
    frames.mkdir(parents=True)
    snapshot = grouped / "calibration.json"
    calibration = json.loads(snapshot.read_text())
    history = recording.parent.parent / "calibrations" / "old"
    history.mkdir(parents=True)
    snapshot.rename(history / snapshot.name)
    (run / "run.json").write_text(json.dumps({
        "format_version": 1, "coordinates": "board", "units": "meters",
        "calibration_signature": calibration_signature(calibration), "available_frames": [2],
        "targets": [{"id": "right_hand", "kind": "hand"}],
        "stages": {"fit": {"status": "complete"}},
    }))
    (frames / "000002.json").write_text(json.dumps({
        "meshes": [{"id": "right_hand", "kind": "hand"}], "metrics": {},
    }))
    vertices = np.array([[0, 0, .1], [.01, 0, .1], [0, .01, .1]], dtype="<f4")
    np.savez(frames / "000002.npz", right_hand_vertices=vertices,
             right_hand_faces=np.array([[0, 1, 2]], dtype="<u4"),
             right_hand_colors=np.zeros((3, 3), np.uint8))
    server = ReplayServer(("127.0.0.1", 0), ReplayStore(recording.parent))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base + "/api/sessions") as r:
            assert set(json.load(r)["sessions"]) == {"session", "01_suturing/session"}
        with urlopen(base + "/api/frame?session=session&index=2&stride=1&clean=0") as r:
            data = r.read()
        size, = struct.unpack("<I", data[:4])
        meta = json.loads(data[4:4+size])
        assert meta["index"] == 2
        assert len(meta["cameras"]) == 2
        for i, camera in enumerate(meta["cameras"]):
            points = np.frombuffer(data, dtype="<f4", count=camera["count"]*3, offset=4+size+camera["positions"]).reshape(-1, 3)
            np.testing.assert_allclose(points[:, 2], .12+i*.001, atol=1e-7)
            assert points[:, 0].min() > i+.9  # correct serial-matched transform
        grouped_query = "session=01_suturing%2Fsession&analysis=fit"
        with urlopen(base + "/api/session?" + grouped_query) as r:
            session = json.load(r)
            assert session["analysis"]["frame_indices"] == [2]
            assert session["calibration_origin"] == "inferred"
        with urlopen(base + "/api/frame?" + grouped_query + "&index=2&cameras=") as r:
            data = r.read()
        size, = struct.unpack_from("<I", data)
        meta = json.loads(data[4:4+size])
        assert meta["cameras"] == []
        model, = meta["models"]
        assert model["id"] == "right_hand"
        positions = np.frombuffer(data, dtype="<f4", count=9, offset=4+size+model["positions"])
        faces = np.frombuffer(data, dtype="<u4", count=3, offset=4+size+model["faces"])
        np.testing.assert_array_equal(positions.reshape(3, 3), vertices)
        np.testing.assert_array_equal(faces, [0, 1, 2])
        for query in ("stride=0", "cameras=&near=nan", "near=1&far=.1", "index=10", "cameras=unknown", "cameras=d405,d405"):
            with pytest.raises(HTTPError) as error:
                urlopen(base + "/api/frame?session=session&" + query)
            assert error.value.code == 400
        with pytest.raises(HTTPError) as error:
            urlopen(base + "/api/session?session=../../etc")
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_glove_nearest_timestamp_and_missing_samples(recording):
    records = [{"type": "header", "glove_sides": {"1": "left", "2": "right"}}]
    for t in (0., .2):
        records.append({"stream": "skeleton", "t_host_s": t, "publish_utc_ms": 123,
                        "gloves": [{"id": glove_id, "nodes": [[0, 1, 2, 3, 1, 0, 0, 0],
                            [1, 1+t, 2, 3.1, 1, 0, 0, 0]]} for glove_id in (1, 2)]})
    (recording / "manus.jsonl").write_text("\n".join(json.dumps(row, separators=(",", ":")) for row in records))
    replay = Replay(recording)
    try:
        hands = replay.hands_at(.19)
        assert len(hands) == 2
        assert [h["side"] for h in hands] == ["left", "right"]
        for hand in hands:
            assert hand["gap_ms"] == pytest.approx(10)
            np.testing.assert_array_equal(hand["points"][0], [0, 0, 0])
            assert hand["points"][1][0] == pytest.approx(.2)
        assert replay.hands_at(1.) == []
    finally:
        replay.close()
