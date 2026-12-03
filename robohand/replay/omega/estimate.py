"""Run official VGGT-Omega on synchronized color frames."""

import hashlib
import subprocess
import sys

import numpy as np
from PIL import Image

from .recording import CAMERAS, color_path, frame_folders, read_json, write_json


def image_transforms(paths, side, input_shape, target_shape):
    """Map original pixel centers through Omega's max-size resize and padding."""
    height, width = input_shape
    transforms = []
    for path in paths:
        with Image.open(path) as image:
            original_width, original_height = image.size
        aspect = original_height / original_width
        if not .5 <= aspect <= 2:
            raise ValueError(f'{path}: unsupported aspect ratio for uncropped camera intrinsics')
        h, w = target_shape(aspect, side, 16)
        sx, sy = w / original_width, h / original_height
        transforms.append([[sx, 0, (width - w) // 2 + (sx - 1) / 2],
                           [0, sy, (height - h) // 2 + (sy - 1) / 2], [0, 0, 1]])
    return np.asarray(transforms)


def estimate(frames, output, source, checkpoint, samples, device):
    if samples < 1:
        raise ValueError('Use at least one inference sample per take')
    if not (source / 'vggt_omega').is_dir():
        raise ValueError(f'{source}: expected the official VGGT-Omega checkout')
    sys.path.insert(0, str(source.resolve()))
    import torch
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import _max_size_target_shape, load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera

    torch.set_num_threads(4)
    model = VGGTOmega(enable_depth=False)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict({key: value for key, value in state.items() if not key.startswith('dense_head.')}, assign=True)
    model.eval().to(device)
    del state
    output.mkdir(parents=True, exist_ok=True)
    side = 512
    with checkpoint.open('rb') as file:
        checksum = hashlib.file_digest(file, 'sha256').hexdigest()
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    predictions = []
    for folder in frame_folders(frames):
        timeline = read_json(folder / 'timeline.json')
        groups = timeline['frames']
        targets = np.unique(np.rint(np.linspace(.03, .92, samples) * (len(groups) - 1)).astype(int))
        for index in targets:
            group = groups[index]
            paths = [color_path(folder, group, camera) for camera in CAMERAS]
            images = load_and_preprocess_images(paths, mode='max_size', image_resolution=side).to(device)
            transforms = image_transforms(paths, side, images.shape[-2:], _max_size_target_shape)
            with torch.inference_mode():
                result = model(images)
                e, k = encoding_to_camera(result['pose_enc'], images.shape[-2:])
            poses = e[0].float().cpu().numpy()
            intrinsics = np.linalg.inv(transforms) @ k[0].float().cpu().numpy()
            name = f'{folder.name}-{index:04}.npz'
            temp = output / f'{name}.tmp'
            with temp.open('wb') as handle:
                np.savez_compressed(handle, extrinsics=poses, intrinsics=intrinsics, time=group['time'])
            temp.replace(output / name)
            predictions.append(name)
            print(f'{folder.name}: VGGT-Omega at {group["time"]:.2f}s', flush=True)
    write_json(output / 'model.json', {'id': 'facebook/VGGT-Omega', 'checkpoint': checkpoint.name,
                                       'sha256': checksum, 'source_commit': commit,
                                       'preprocess_side': side, 'preprocess_mode': 'max_size',
                                       'predictions': predictions})
