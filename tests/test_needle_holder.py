from pathlib import Path

import numpy as np
import pytest


def test_box_lock_tongue_clears_cheeks_and_pin_during_opening():
    mj = pytest.importorskip("mujoco")
    from robohand.sim.needle_holder import mjcf

    model = mj.MjModel.from_xml_string(mjcf())
    data = mj.MjData(model)
    hinge = model.joint("boxlock").qposadr[0]
    fork_and_pin = [i for i in range(model.ngeom)
                    if model.geom(i).name.startswith("box_lock_") or model.geom(i).name == "pivot_pin"]
    hub = [i for i in range(model.ngeom) if model.geom(i).name.startswith("pivot_tongue_b")]
    assert hub
    mj.mj_kinematics(model, data)
    closed = data.site("tip_b").xpos.copy()
    for angle in (0, 15, 35):
        data.qpos[hinge] = np.radians(angle)
        mj.mj_kinematics(model, data)
        distances = [mj.mj_geomDistance(model, data, a, b, .002, None)
                     for a in fork_and_pin for b in hub]
        assert min(distances) > .0001
    assert data.site("tip_b").xpos[1] < closed[1] - .01


def test_detailed_model_projection_preserves_ring_apertures():
    pytest.importorskip("mujoco")
    from scipy.spatial.transform import Rotation

    from robohand.recon.session import Camera
    from robohand.recon.tool_silhouettes import NeedleHolderGeometry, Pose

    camera = Camera("top", "webcam", 900, 640,
                    np.array([[1000., 0., 450.], [0., 1000., 320.], [0., 0., 1.]]),
                    np.zeros(5), np.eye(4), Path("video"), np.array([0]), np.array([0.]))
    geometry = NeedleHolderGeometry()
    pose = Pose(np.array([0., 0., .36]), Rotation.identity(), 0.)
    mask = geometry.silhouette(camera, geometry.world_vertices(pose), np.zeros(2), np.ones(2), (640, 900))
    rings = geometry.data.site_xpos[geometry.ring_sites].copy()
    for ring in rings:
        wall = ring + np.array([0., np.copysign(.012, ring[1]), 0.])
        (u, v), (a, b) = np.rint(camera.project(np.stack((ring, wall)))).astype(int)
        assert not mask[v, u]
        assert mask[b, a]
