import cv2
import numpy as np
import pytest

pytest.importorskip('scipy')
torch = pytest.importorskip('torch')
from scipy.spatial.transform import Rotation

from robohand.motion.capture_pose import NeedleHolderProfile, rotate_pose
from robohand.motion.geometry import Camera, fit_rgb_pose, rigid_alignment, se3, transform, triangulate
from robohand.motion.hand_vision import project_torch
from robohand.motion.objects import Mesh, fit_depth_pose
from robohand.motion.render import compare, rasterize, reprojection_pairs
from robohand.motion.sam3d_compat import check_tensor
from robohand.replay.reconstruction import camera_rays


@pytest.fixture
def cameras():
    intr = dict(width=640, height=480, fx=500., fy=500., ppx=320., ppy=240., model='distortion.none', coeffs=[0.]*5)
    result = {}
    for i, x in enumerate((-.12, 0., .12)):
        matrix = np.eye(4)
        matrix[0, 3] = x
        key = f'camera{i}'
        result[key] = Camera(key, intr, matrix, camera_rays(intr))
    return result


def test_projection_matches_deprojection_and_autograd(cameras):
    camera = cameras['camera0']
    camera.intrinsics = dict(camera.intrinsics, model='distortion.inverse_brown_conrady',
                             coeffs=[-.05, .05, -.0006, .0004, -.018])
    camera.rays = camera_rays(camera.intrinsics)
    pixels = np.array([[10, 10], [630, 470], [290, 220]], np.float32)
    world = camera.unproject(pixels, [.2, .4, .6])
    projected, z = camera.project(world)
    np.testing.assert_allclose(projected, pixels, atol=1e-3)
    tensor = torch.tensor(world, dtype=torch.float64, requires_grad=True)
    actual, _ = project_torch(camera, tensor)
    np.testing.assert_allclose(actual.detach(), projected, atol=1e-8)
    actual.sum().backward()
    assert torch.isfinite(tensor.grad).all()


def test_multiview_pose_recovers_metric_se3(cameras):
    rng = np.random.default_rng(123)
    canonical = rng.uniform(-.05, .05, (40, 3))
    expected = se3([.2, -.1, .05, .02, -.03, .65])
    correspondences = {}
    for key, camera in cameras.items():
        pixels, _ = camera.project(transform(canonical, expected))
        pixels += rng.normal(0, .05, pixels.shape)
        correspondences[key] = (canonical, pixels, np.ones(len(canonical)))
    fitted, quality = fit_rgb_pose(cameras, correspondences, se3([0, 0, 0, 0, 0, .7]))
    assert quality['status'] == 'rgb_fitted'
    assert quality['rgb_views'] == 3
    assert quality['reprojection_rmse_px'] < .15
    np.testing.assert_allclose(fitted[:3, 3], expected[:3, 3], atol=.0002)
    assert Rotation.from_matrix(fitted[:3, :3] @ expected[:3, :3].T).magnitude() < .003


def test_single_view_is_not_reported_as_multiview_fit(cameras):
    xyz = np.random.default_rng(1).normal(0, .01, (12, 3))
    initial = se3([0, 0, 0, 0, 0, .5])
    uv, _ = cameras['camera0'].project(transform(xyz, initial))
    result, quality = fit_rgb_pose(cameras, {'camera0': (xyz, uv, np.ones(12))}, initial)
    assert quality['status'] == 'insufficient_rgb_views'
    np.testing.assert_array_equal(result, initial)


def test_triangulation_rejects_occlusion_outlier_and_single_view(cameras):
    expected = np.random.default_rng(4).uniform(-.05, .05, (21, 3))
    expected[:, 2] += .6
    observations = {}
    for key, camera in cameras.items():
        uv, _ = camera.project(expected)
        observations[key] = np.column_stack((uv, np.ones(21)))
    observations['camera0'][0, :2] += 150
    observations['camera1'][1, 2] = observations['camera2'][1, 2] = 0
    result, confidence = triangulate(cameras, observations)
    assert confidence[0] > 0
    assert confidence[1] == 0 and np.isnan(result[1]).all()
    np.testing.assert_allclose(result[np.arange(21) != 1], expected[np.arange(21) != 1], atol=1e-4)


def test_alignment_preserves_handedness():
    xyz = np.random.default_rng(3).normal(size=(30, 3))
    expected = se3([.2, .1, -.2, .3, .5, .7])
    result = rigid_alignment(xyz, transform(xyz, expected))
    assert np.linalg.det(result[:3, :3]) == pytest.approx(1.)
    np.testing.assert_allclose(result, expected, atol=1e-10)


def test_needle_holder_profile_keeps_tip_fixed_and_recognizes_reversed_grip():
    stations = np.linspace(-.06, .06, 25)
    vertices = np.array([[x, sign*(.026 if y > .022 else .003), y]
                         for y in stations for x in [-.002, .002] for sign in [-1, 1]])
    mesh = Mesh(vertices, np.array([[0, 1, 4]]), np.zeros_like(vertices, dtype=np.uint8), 'synthetic')
    profile = NeedleHolderProfile(mesh)
    open_coordinates = mesh.vertices @ profile.basis
    closed = profile.model_at(-20.)
    np.testing.assert_allclose(closed.vertices[vertices[:, 2] < 0], vertices[vertices[:, 2] < 0], atol=1e-9)
    assert np.ptp((closed.vertices @ profile.basis)[:, 1]) < np.ptp(open_coordinates[:, 1])
    wrist = np.array([0., 0., .12])
    correct = np.eye(4)
    reversed_pose = rotate_pose(correct, profile.basis[:, 0], 180)
    assert profile.direction_cost(correct, wrist) == 0.
    assert profile.direction_cost(reversed_pose, wrist) > 1.


def test_depth_fallback_recovers_large_object_translation():
    vertices = np.random.default_rng(3).uniform(-.04, .05, (900, 3))
    mesh = Mesh(vertices, np.empty((0, 3), np.int32), np.zeros((len(vertices), 3), np.uint8), 'test')
    previous = np.eye(4)
    expected = se3([0, 0, 0, .15, -.05, .1])
    pose, quality = fit_depth_pose(mesh, transform(vertices, expected), previous, previous)
    assert quality['status'] == 'depth_fallback_low_rgb_confidence'
    np.testing.assert_allclose(pose, expected, atol=1e-8)


def test_cpu_rasterizer_metric_depth_and_occlusion(cameras):
    camera = cameras['camera1']
    vertices = np.array([[-.05, -.05, .5], [.05, -.05, .5], [0., .05, .5]])
    faces = np.array([[0, 1, 2]])
    depth, _ = rasterize(camera, vertices, faces)
    mask = depth > 0
    assert mask.sum() > 1000
    np.testing.assert_allclose(depth[mask], .5, atol=1e-6)
    observed = depth.copy()
    foreground = np.zeros_like(mask)
    foreground[200:240, 300:340] = mask[200:240, 300:340]
    observed[foreground] = .3
    view = {'camera': camera, 'rgb': np.zeros((480, 640, 3), np.uint8), 'depth': observed}
    quality, overlay, residual = compare(view, mask & ~foreground, vertices, faces)
    assert quality['silhouette_iou'] == pytest.approx(1.)
    assert quality['depth_median_mm'] < 1e-3
    assert not residual[foreground].any() or np.all(residual[foreground] == 12)
    quality, _, _ = compare(view, mask, vertices, faces)
    assert quality['depth_rmse_mm'] > 50


def test_view_diagnostics_report_image_residuals_and_missing_observations(cameras):
    camera = cameras['camera1']
    vertices = np.array([[-.05, -.05, .5], [.05, -.05, .5], [0., .05, .5]])
    faces = np.array([[0, 1, 2]])
    depth, _ = rasterize(camera, vertices, faces)
    mask = depth > 0
    view = {'camera': camera, 'rgb': np.zeros((480, 640, 3), np.uint8), 'depth': depth}
    uv, _ = camera.project(vertices)
    observed = uv+np.array([3, 4])
    observed[-1] = [-1, -1]
    pairs = reprojection_pairs(camera, vertices, observed, np.ones(len(uv)))
    quality, _, _ = compare(view, mask, vertices, faces, reprojection=pairs)
    assert quality['reprojection_count'] == 2
    assert quality['reprojection_rmse_px'] == pytest.approx(5.)
    assert quality['reprojection_p95_px'] == pytest.approx(5.)
    assert quality['contour_mean_px'] == pytest.approx(0.)
    shifted = np.roll(mask, 10, axis=1)
    quality, _, _ = compare(view, shifted, vertices, faces)
    assert 0 < quality['silhouette_iou'] < 1
    assert quality['contour_p95_px'] > 5.
    assert quality['reprojection_count'] == 0 and quality['reprojection_rmse_px'] is None
    quality, _, _ = compare(view, np.zeros_like(mask), vertices, faces)
    assert quality['contour_mean_px'] is None and quality['depth_median_mm'] is None


def test_rgbd_refinement_reduces_shifted_pose_residual(cameras):
    pytest.importorskip('numba')
    from robohand.motion.surface_fit import SurfaceFit, raster_correspondences, refine_object

    vertices = np.array([[-.06, -.035, 0], [.06, -.035, .01], [.04, .04, 0], [-.05, .027, 0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    mesh = Mesh(vertices, faces, np.zeros((len(vertices), 3), np.uint8), 'test')
    truth = se3([.10, -.08, .14, .012, -.03, .54])
    world = transform(vertices, truth)
    views, masks = {}, {}
    for key, camera in cameras.items():
        uv, z = camera.project(world)
        depth, index, weights = raster_correspondences(uv, z, faces, 480, 640)
        y, x = np.nonzero(index >= 0)
        rebuilt = (world[faces[index[y, x]]]*weights[y, x, :, None]).sum(axis=1)
        projected, measured = camera.project(rebuilt)
        np.testing.assert_allclose(projected, np.column_stack((x, y)), atol=2e-4)
        np.testing.assert_allclose(measured, depth[y, x], atol=1e-6)
        depth[index < 0] = 0.
        views[key] = {'camera': camera, 'depth': depth}
        masks[key] = index >= 0
    seed = truth.copy()
    seed[:3, 3] += [.018, -.012, .015]
    _, fitted, result = refine_object(SurfaceFit(views, masks), mesh, [seed], {}, cameras)
    assert result['surface_score_after'] < .45*result['surface_score_before']
    np.testing.assert_allclose(fitted[:3, 3], truth[:3, 3], atol=.004)


def test_tool_depth_rejects_background_in_mask(cameras):
    pytest.importorskip('numba')
    from robohand.motion.add_tool import consistent_depth

    world = np.array([[.02, .01, .5], [.03, -.01, .5]])
    views, masks, pixels = {}, {}, {}
    for key, camera in cameras.items():
        shape = camera.intrinsics['height'], camera.intrinsics['width']
        uv, z = camera.project(world)
        xy = np.rint(uv).astype(int)
        depth, mask = np.zeros(shape, np.float32), np.zeros(shape, np.uint8)
        for (x, y), value in zip(xy, z):
            depth[y, x] = value
            cv2.circle(mask, (x, y), 5, 1, -1)
        pixels[key], masks[key] = xy, mask.astype(bool)
        views[key] = {'camera': camera, 'depth': depth}
    (x, y), (bad_x, bad_y) = pixels['camera0']
    views['camera0']['depth'][bad_y, bad_x] = .8
    filtered = consistent_depth(views, masks)
    assert filtered['camera0']['depth'][y, x] == pytest.approx(.5)
    assert filtered['camera0']['depth'][bad_y, bad_x] == 0
    assert views['camera0']['depth'][bad_y, bad_x] == pytest.approx(.8)


def test_lightweight_flexicubes_validation():
    assert check_tensor(torch.zeros(12, 3), (None, 3), throw=False)
    assert not check_tensor(torch.zeros(12, 2), (None, 3), throw=False)
    assert not check_tensor(np.zeros((12, 3)), (None, 3), throw=False)
    with pytest.raises(ValueError):
        check_tensor(torch.zeros(3), (3, 3))
