"""Video-only hand observations and fitting of the open Momentum Human Rig hand."""
from pathlib import Path

import cv2
import numpy as np
import torch

from .geometry import rigid_alignment, triangulate


def project_torch(camera, points):
    matrix = torch.as_tensor(camera.camera_from_world, device=points.device, dtype=points.dtype)
    xyz = points @ matrix[:3, :3].T+matrix[:3, 3]
    x, y = (xyz[:, :2]/xyz[:, 2:3].clamp(min=1e-6)).unbind(-1)
    model = camera.intrinsics.get('model', 'none').split('.')[-1]
    k = camera.intrinsics.get('coeffs', [0.]*5)
    if model != 'none':
        r2 = x*x+y*y
        radial = 1+k[0]*r2+k[1]*r2**2+k[4]*r2**3
        xq, yq = (x*radial, y*radial) if model == 'inverse_brown_conrady' else (x, y)
        x, y = x*radial+2*k[2]*xq*yq+k[3]*(r2+2*xq*xq), y*radial+2*k[3]*xq*yq+k[2]*(r2+2*yq*yq)
    return torch.stack((x*camera.intrinsics['fx']+camera.intrinsics['ppx'],
                        y*camera.intrinsics['fy']+camera.intrinsics['ppy']), -1), xyz[:, 2]


class HandLandmarker:
    def __init__(self, checkpoint, swap_handedness=False):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        self.mp = mp
        self.swap = swap_handedness
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(checkpoint), delegate=python.BaseOptions.Delegate.CPU),
            num_hands=2, min_hand_detection_confidence=.3, min_hand_presence_confidence=.3,
            min_tracking_confidence=.3)
        self.model = vision.HandLandmarker.create_from_options(options)

    def predict(self, rgb, mask=None):
        images = [(rgb, 0, 0, 1.)]
        if mask is not None and mask.any():
            count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
            for x, y, w, h, area in stats[1:]:
                if area < 100:
                    continue
                margin = int(max(w, h)*.35)
                x0, y0 = max(0, x-margin), max(0, y-margin)
                x1, y1 = min(rgb.shape[1], x+w+margin), min(rgb.shape[0], y+h+margin)
                crop = rgb[y0:y1, x0:x1]
                scale = max(1., 320/max(crop.shape[:2]))
                if scale > 1:
                    crop = cv2.resize(crop, None, fx=scale, fy=scale)
                images.append((crop, x0, y0, scale))
        result = {}
        for image, x0, y0, scale in images:
            output = self.model.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                                     data=np.ascontiguousarray(image)))
            for joints, handedness in zip(output.hand_landmarks, output.handedness):
                side = handedness[0].category_name.lower()
                if self.swap:
                    side = 'left' if side == 'right' else 'right'
                score = float(handedness[0].score)
                if side in result and result[side]['score'] >= score:
                    continue
                pixels = np.array([[j.x*image.shape[1]/scale+x0, j.y*image.shape[0]/scale+y0, score] for j in joints])
                if mask is not None:
                    gate = cv2.dilate(mask.astype(np.uint8), np.ones((11, 11), np.uint8))
                    xy = np.rint(pixels[:, :2]).astype(int)
                    inside = (xy[:, 0] >= 0) & (xy[:, 0] < mask.shape[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < mask.shape[0])
                    supported = np.zeros(21, bool)
                    supported[inside] = gate[xy[inside, 1], xy[inside, 0]] > 0
                    pixels[~supported, 2] = 0
                result[side] = {'keypoints': pixels.tolist(), 'score': score}
        return result

    def close(self):
        self.model.close()


def rotation6d(value):
    a = torch.nn.functional.normalize(value[:3], dim=0)
    b = torch.nn.functional.normalize(value[3:]-a*torch.dot(a, value[3:]), dim=0)
    return torch.stack((a, b, torch.linalg.cross(a, b)), dim=1)


class MHRFitter:
    """Fit articulated MHR joints to calibrated RGB observations; no MANO file needed."""
    def __init__(self, asset_path, side, device='cpu'):
        from fah.mhr_fit import MHRHand
        self.device = torch.device(device)
        self.asset = torch.load(asset_path, map_location='cpu', weights_only=True)
        self.rig = MHRHand(self.asset, device=self.device)
        self.buffers = self.rig.bufs()
        self.side = side
        self.mirror = torch.tensor([-1 if side == 'left' else 1, 1, 1], device=self.device)
        self.n = self.rig.npose+self.rig.ns+self.rig.nb
        self.previous = None
        self.shape = None
        self.faces = np.asarray(self.asset['faces'], np.int32)
        if side == 'left':
            self.faces = self.faces[:, ::-1].copy()

    def tensor(self, value):
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    def joints(self, x):
        vertices, _ = self.rig.verts(x[None], self.buffers, 'f')
        return self.rig.regress(vertices, self.buffers, 'Wj')[0]*self.mirror

    def fit(self, views, keypoints, iterations=100):
        if not keypoints:
            raise ValueError('No image hand keypoints')
        target, confidence = triangulate({k: v['camera'] for k, v in views.items()}, keypoints)
        valid = (confidence > .1) & np.isfinite(target).all(axis=1)
        if valid.sum() < 6:
            raise ValueError('Fewer than six triangulated hand joints')
        x = torch.nn.Parameter(self.tensor(self.previous['x'] if self.previous else np.zeros(self.n)))
        with torch.no_grad():
            reference = self.joints(x).cpu().numpy()
        initial = rigid_alignment(reference[valid], target[valid], confidence[valid])
        rotation = torch.nn.Parameter(self.tensor(np.r_[initial[:3, 0], initial[:3, 1]]))
        translation = torch.nn.Parameter(self.tensor(initial[:3, 3]))
        optimizer = torch.optim.Adam([x, rotation, translation], lr=.015)
        weights = self.tensor(confidence*valid)
        truth = self.tensor(np.nan_to_num(target))
        before = self.tensor(self.previous['x']) if self.previous else None
        for _ in range(iterations):
            optimizer.zero_grad(set_to_none=True)
            joints = self.joints(x) @ rotation6d(rotation).T+translation
            error = torch.nn.functional.smooth_l1_loss(joints/.01, truth/.01, reduction='none').sum(-1)
            loss = (error*weights).sum()/weights.sum()
            for key, data in keypoints.items():
                observed = self.tensor(data)
                uv, z = project_torch(views[key]['camera'], joints)
                w = observed[:, 2]*(z > .005)
                error_2d = torch.nn.functional.smooth_l1_loss(uv/5, observed[:, :2]/5, reduction='none').sum(-1)
                loss += .1*(error_2d*w).sum()/w.sum().clamp(min=1)
            loss += .001*x[:27].square().mean()+.002*x[27:].square().mean()
            if before is not None:
                loss += .002*(x-before).square().mean()
            if self.shape is not None:
                loss += .1*(x[27:]-self.tensor(self.shape)).square().mean()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                x[:27].clamp_(-2.5, 2.5)
                x[27:].clamp_(-3., 3.)
        with torch.no_grad():
            rot = rotation6d(rotation)
            local, _ = self.rig.verts(x[None], self.buffers, 'o')
            vertices = (local[0]*self.mirror) @ rot.T+translation
            joints = self.joints(x) @ rot.T+translation
        vertices, joints = vertices.cpu().numpy(), joints.cpu().numpy()
        self.previous = {'x': x.detach().cpu().numpy()}
        self.shape = self.previous['x'][27:].copy()
        return {'vertices': vertices, 'faces': self.faces, 'joints': joints,
                'parameters': {'model': 'MHR', 'hand_pose': self.previous['x'][:27].tolist(),
                               'scale_shape': self.shape.tolist(), 'rotation_matrix': rot.cpu().numpy().tolist(),
                               'translation_m': translation.detach().cpu().numpy().tolist(), 'side': self.side},
                'metrics': {'source': 'MHR_multiview_RGB_fit', 'observed_joints': int(valid.sum()),
                            'registration_median_mm': float(np.median(np.linalg.norm(joints[valid]-target[valid], axis=1))*1000)}}

    def fit_surface(self, surface, views, keypoints, initial):
        """Refine the saved articulated fit against rendered depth and silhouettes."""
        base = self.tensor(initial['hand_pose']+initial['scale_shape'])
        x = torch.nn.Parameter(base.clone())
        root = self.tensor(initial['rotation_matrix'])
        rotation = torch.nn.Parameter(torch.cat((root[:, 0], root[:, 1])))
        translation = torch.nn.Parameter(self.tensor(initial['translation_m']))
        optimizer = torch.optim.Adam([{'params': [x, rotation], 'lr': .013},
                                      {'params': [translation], 'lr': .0018}])
        smooth = torch.nn.functional.smooth_l1_loss

        def world_mesh():
            local, _ = self.rig.verts(x[None], self.buffers, 'o')
            return (local[0]*self.mirror) @ rotation6d(rotation).T+translation

        def world_joints():
            return self.joints(x) @ rotation6d(rotation).T+translation

        observations = []
        with torch.no_grad():
            before_joints = world_joints()
            for key, data in keypoints.items():
                observed = self.tensor(data)
                valid = (observed[:, 2] > .1) & torch.isfinite(observed).all(dim=1)
                camera = views[key]['camera']
                projected, _ = project_torch(camera, before_joints[valid])
                if valid.sum() >= 6 and torch.linalg.vector_norm(projected-observed[valid, :2], dim=1).median() < 42:
                    observations.append((camera, valid, observed[valid, :2]))

        def joint_loss(joints):
            residuals = []
            for camera, valid, pixels in observations:
                uv, _ = project_torch(camera, joints[valid])
                residuals.append(smooth(uv/6, pixels/6))
            return torch.stack(residuals).mean() if residuals else joints.new_zeros(())

        @torch.no_grad()
        def solution():
            vertices, joints = world_mesh(), world_joints()
            outline_and_depth = surface.score(vertices.cpu().numpy(), self.faces)
            score = outline_and_depth+.08*float(joint_loss(joints))
            return score, outline_and_depth, vertices.cpu().numpy(), joints.cpu().numpy(), {
                **initial, 'hand_pose': x[:self.rig.npose].cpu().tolist(),
                'scale_shape': x[self.rig.npose:].cpu().tolist(),
                'rotation_matrix': rotation6d(rotation).cpu().tolist(),
                'translation_m': translation.cpu().tolist()}

        best = solution()
        before = best[1]
        for _ in range(7):
            with torch.no_grad():
                pairs = surface.pairs(world_mesh().cpu().numpy(), self.faces, hand=True)
            if not pairs:
                break
            samples = [(pair, torch.as_tensor(pair.vertices, device=self.device), self.tensor(pair.weights),
                        self.tensor(pair.observed)) for pair in pairs]
            for _ in range(9):
                optimizer.zero_grad(set_to_none=True)
                vertices = world_mesh()
                errors = []
                for pair, indices, weights, observed in samples:
                    points = (vertices[indices]*weights[..., None]).sum(dim=1)
                    uv, depth = project_torch(pair.camera, points)
                    if pair.kind == 'depth':
                        errors.append(smooth(depth/.006, observed/.006))
                    else:
                        errors.append(smooth(uv/5., observed/5.))
                delta = x-base
                loss = torch.stack(errors).mean()+.30*joint_loss(world_joints())
                loss += .16*delta[:self.rig.npose].square().mean()+.7*delta[self.rig.npose:].square().mean()
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    x[:self.rig.npose].clamp_(-2.5, 2.5)
                    x[self.rig.npose:].clamp_(-3., 3.)
            candidate = solution()
            if candidate[0] < best[0]:
                best = candidate
        _, after, vertices, joints, parameters = best
        return vertices, joints, parameters, {'surface_score_before': before, 'surface_score_after': after}
