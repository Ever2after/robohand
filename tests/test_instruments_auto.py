import json

import numpy as np

from robohand.recon import instrument_fusion, vlm
from robohand.recon.instrument_catalog import INSTRUMENTS, TASKS, detection_prompt
from collections import Counter

from robohand.recon.instrument_masks import WINDOW, follow_back, name_objects, overlap
from robohand.recon.tool_silhouettes import instrument_geometry


def candidate(loss, *points):
    return (None, loss, [], np.asarray(points, float))


def test_viterbi_rejects_a_single_flipped_frame():
    # the flip fits a little better but would move both ends by 18 cm and back
    right = lambda x: candidate(.70, [x, 0, 0], [x + .18, 0, 0])
    flipped = lambda x: candidate(.60, [x + .18, 0, 0], [x, 0, 0])
    nodes = [(k, k, [right(.001 * k)] + ([flipped(.001 * k)] if k == 2 else [])) for k in range(5)]
    picks = instrument_fusion.viterbi(nodes)
    assert all(c[1] == .70 for c in picks.values())


def test_viterbi_rejects_a_single_turn_about_the_axis():
    # same ends, but the rings 4 cm off the axis swap sides for one sample
    pose = lambda side, loss: candidate(loss, [0, 0, 0], [.18, 0, 0], [-.02, side * .04, 0], [-.02, -side * .04, 0.01])
    nodes = [(k, k, [pose(1, .70)] + ([pose(-1, .62)] if k == 2 else [])) for k in range(5)]
    assert all(c[1] == .70 for c in instrument_fusion.viterbi(nodes).values())


def test_keypoints_see_a_turn_about_the_axis():
    from scipy.spatial.transform import Rotation
    from robohand.recon.tool_silhouettes import Pose
    name = "needle_holder"
    a = instrument_fusion.keypoints(name, Pose(np.zeros(3), Rotation.identity(), 0.))
    b = instrument_fusion.keypoints(name, Pose(np.zeros(3), Rotation.from_euler("x", 180, degrees=True), 0.))
    assert len(a) == instrument_fusion.KEYPOINTS
    assert np.linalg.norm(a - b, axis=1).mean() > 2 * instrument_fusion.SAME_M


def test_overlap_is_relative_to_the_smaller_mask():
    a = np.zeros((10, 10), bool); a[:, :5] = True
    b = np.zeros((10, 10), bool); b[:2, :2] = True
    assert overlap(a, b) == 1.
    assert overlap(a, ~a) == 0.


def _names(votes, lives, n_windows=12, names=("needle_holder", "forceps", "scalpel_handle")):
    windows = list(range(0, n_windows * WINDOW, WINDOW))
    n = n_windows * WINDOW + 1
    present = {(o, k) for o, (a, b) in lives.items() for k in range(a * WINDOW, (b + 1) * WINDOW)}
    votes = {(o, w): Counter({x: 1}) for o, x, ws in votes for w in ws}
    return name_objects(sorted(lives), present, votes, windows, n, list(names))


def test_naming_ignores_a_short_swap_of_the_vlm():
    # objects 1 and 2 lie still the whole take; the VLM swaps their names in windows 7-8
    labels = _names([(1, "scalpel_handle", [0, 2, 4, 6, 10]), (1, "forceps", [7, 8]),
                     (2, "forceps", [1, 3, 5, 6, 9, 11]), (2, "scalpel_handle", [7, 8])], {1: (0, 11), 2: (0, 11)})
    assert all(l["scalpel_handle"] == 1 and l["forceps"] == 2 for l in labels)


def test_naming_follows_an_object_that_turned_into_another_instrument():
    # the tracker's object 1 is the forceps, then jumps onto the needle holder; object 2 picks up the forceps
    labels = _names([(1, "forceps", [0, 1, 2, 3]), (1, "needle_holder", [5, 6, 7, 8, 9, 10]),
                     (2, "forceps", [6, 8, 10])], {1: (0, 11), 2: (5, 11)})
    assert labels[1] == {"forceps": 1}
    assert labels[9] == {"needle_holder": 1, "forceps": 2}


def test_naming_with_a_single_instrument():
    labels = _names([(1, "forceps", [0, 3]), (2, "forceps", [5, 6, 7])], {1: (0, 4), 2: (5, 11)}, names=("forceps",))
    assert labels[2] == {"forceps": 1} and labels[8] == {"forceps": 2}


class _StillTracker:
    """Stands in for SAM 3.1: the prompted mask stays put on every sample."""
    shape, min_px = (8, 16), 4

    def track(self, samples, prompts):
        return {o: [m] * len(list(samples)) for o, m in prompts.items()}


def test_follow_back_stops_at_an_object_already_tracked():
    m = np.zeros(_StillTracker.shape, bool)
    m[2:5, 3:12] = True
    history = {(9, 20): np.packbits(m, axis=-1)}           # another object holds this spot on sample 20
    follow_back(_StillTracker(), history, 1, 2 * WINDOW, m)
    assert sorted(k for o, k in history if o == 1) == list(range(21, 2 * WINDOW))


def test_follow_back_reaches_the_start_of_the_take():
    m = np.zeros(_StillTracker.shape, bool)
    m[2:5, 3:12] = True
    history = {}
    follow_back(_StillTracker(), history, 1, 2 * WINDOW, m)
    assert sorted(k for _, k in history) == list(range(0, 2 * WINDOW))


def test_vlm_answer_parsing(monkeypatch):
    answer = '```json\n[{"label": "needle_holder", "bbox_2d": [100, 200, 300, 400]},' \
             ' {"label": "board", "bbox_2d": [0, 0, 10, 10]}, {"label": "forceps", "bbox_2d": [5, 5, 1, 1]}]\n```'
    monkeypatch.setattr(vlm, "ask", lambda images, prompt, max_tokens=1500: answer)
    found = vlm.find_instruments(np.zeros((10, 10, 3), np.uint8), ["needle_holder", "forceps"])
    assert found == {"needle_holder": (.1, .2, .3, .4)}       # unknown labels and empty boxes are dropped


def test_catalog_prompt_and_tasks():
    prompt = detection_prompt(TASKS["06_retraction"])
    assert '"retractor"' in prompt and '"forceps"' in prompt and "needle_holder" not in prompt
    for names in TASKS.values():
        for name in names:
            model = instrument_geometry(name, INSTRUMENTS[name].length_m)
            assert len(model.vertices) > 0


def test_retractor_replays():
    from robohand.sim.tool_replay import tool_workspace
    from robohand.recon.instrument_catalog import PAD
    tracks = {"pad": PAD, "tools": {"retractor": {"anchors": [{"index": 0}], "length_m": .163}}}
    spec = tool_workspace(tracks)
    assert spec.compile().body("retractor_retractor") is not None


def _pad_tracks(pad):
    return {"pad": pad, "frames": 9, "tools": {"retractor": {"anchors": [{"index": 0}], "length_m": .163}}}


def test_pad_follows_its_anchors_in_the_replay():
    import mujoco
    from robohand.sim.tool_replay import ToolAnimator, tool_workspace
    from robohand.recon.instrument_catalog import PAD
    rows = [{"index": 0, "center_m": [.10, -.08], "yaw_rad": 1.5}, {"index": 8, "center_m": [.12, -.08], "yaw_rad": -1.5}]
    tracks = _pad_tracks({**PAD, "anchors": rows})
    tracks["tools"] = {}
    model = tool_workspace(tracks).compile()
    data = mujoco.MjData(model)
    ToolAnimator(model, tracks, 9).apply(data, 4)
    mocap = model.body("pad").mocapid[0]
    assert np.allclose(data.mocap_pos[mocap], [.11, -.08, 0])
    # 1.5 and -1.5 rad are 0.14 rad apart for a box that looks the same turned by 180 degrees: halfway is pi / 2
    yaw = 2 * np.arctan2(data.mocap_quat[mocap][3], data.mocap_quat[mocap][0])
    assert abs(np.cos(2 * yaw) + 1) < 1e-3


def test_absent_pad_is_not_drawn():
    from robohand.sim.tool_replay import tool_workspace
    model = tool_workspace({"pad": {"absent": True}, "tools": {}}).compile()
    assert not any(model.geom(i).name in ("pad", "tray_floor") for i in range(model.ngeom))


def test_pad_smoothing_unwraps_the_half_turn():
    from robohand.recon import pad_track
    rows = {k: ([0., 0., 89. if k % 2 else -89.], .5, 4) for k in range(10)}
    yaw = pad_track.smooth(rows, 10)[:, 2] % 180
    assert np.all(np.abs(yaw - 90) < 2)
