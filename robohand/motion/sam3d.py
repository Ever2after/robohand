"""Shared SAM 3D Objects initialization and pointmap conventions."""

import os
from pathlib import Path
import sys

import numpy as np

from ..paths import DATA_ROOT


def load_generator(repo, config_path):
    sys.path.insert(0, str(Path(repo).resolve()))
    os.environ.update(LIDRA_SKIP_INIT='true', ATTN_BACKEND='sdpa', SPARSE_ATTN_BACKEND='sdpa',
                      TORCH_FORCE_WEIGHTS_ONLY_LOAD='1')
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import torch

    torch.set_num_threads(4)
    hub = DATA_ROOT/'models/torch/hub'
    cached_source = hub/'facebookresearch_dinov2_main/hubconf.py'
    if not os.environ.get('TORCH_HOME') and cached_source.is_file():
        torch.hub.set_dir(str(hub))
    config = OmegaConf.load(config_path)
    config.workspace_dir = str(Path(config_path).resolve().parent)
    config.compile_model = False
    config.depth_model = None
    config.rendering_engine = 'pytorch3d'
    return instantiate(config)


def generate(pipeline, images, masks, pointmaps, *, multiview=False, steps=None):
    """Return a colored triangle mesh from OpenCV camera-coordinate pointmaps."""
    if len(images) == 0 or (not multiview and len(images) != 1):
        raise ValueError('Single-view generation requires exactly one image')
    for image, mask, points in zip(images, masks, pointmaps, strict=True):
        if image.shape[:2] != mask.shape or points.shape != (*mask.shape, 3):
            raise ValueError('Image, mask and pointmap must share a resolution')
        if not np.any(mask):
            raise ValueError('SAM 3D reference mask has no segmented pixels')
    options = dict(seed=42, with_mesh_postprocess=False, with_texture_baking=False, use_vertex_color=True)
    if steps is not None:
        options.update(stage1_inference_steps=steps, stage2_inference_steps=steps)
    if multiview:
        from sam3d_objects.utils.latent_weighting import WeightingConfig

        # MV-SAM3D accepts channel-first OpenCV coordinates and converts them internally.
        result = pipeline.run_multi_view(images, masks, [p.transpose(2, 0, 1) for p in pointmaps],
            **options, decode_formats=['mesh', 'gaussian'], ss_weighting=True, ss_entropy_alpha=30.,
            weighting_config=WeightingConfig(weight_source='entropy', min_weight=.001))
    else:
        import torch

        # Meta's single-view pipeline expects PyTorch3D axes for an external pointmap.
        points = pointmaps[0].astype(np.float32) * np.array([-1, -1, 1], np.float32)
        result = pipeline.run(images[0], masks[0], pointmap=torch.from_numpy(points).cuda(),
                              with_layout_postprocess=False, **options)
    mesh = result.get('glb')
    if mesh is None:
        raise RuntimeError('SAM 3D returned no triangle mesh')
    return mesh
