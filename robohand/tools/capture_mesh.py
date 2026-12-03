"""Generate comparable SAM 3D / MV-SAM3D meshes in the isolated GPU environment."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..motion.sam3d import generate, load_generator


def capture_inputs(path, masks):
    with np.load(path, allow_pickle=False) as data:
        rgb, depths, intrinsics, numbers = (data[key] for key in ('rgb', 'depth', 'intrinsics', 'numbers'))
    images, silhouettes, maps = [], [], []
    for image, depth, camera, number in zip(rgb, depths, intrinsics, numbers, strict=True):
        h, w = depth.shape
        y, x = np.indices((h, w), dtype=np.float32)
        points = np.stack(((x-camera[0, 2])*depth/camera[0, 0], (y-camera[1, 2])*depth/camera[1, 1], depth), axis=-1)
        with Image.open(masks/f'IMG_{number}.png') as source:
            mask = source.convert('L').resize((w, h), Image.Resampling.NEAREST)
        if not np.asarray(mask).any():
            raise ValueError(f'IMG_{number} has an empty target silhouette')
        images.append(image)
        silhouettes.append(np.asarray(mask))
        maps.append(points.astype(np.float32))
    return images, silhouettes, maps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    parser.add_argument('mode', choices=('single', 'multi'))
    parser.add_argument('--group', action='append')
    parser.add_argument('--all-views', action='store_true', help='Generate a multi-view mesh using all photos, including the validation view')
    parser.add_argument('--config', type=Path, default=Path('data/models/sam3d/checkpoints/pipeline.yaml'))
    args = parser.parse_args()
    if args.all_views and args.mode != 'multi':
        parser.error('--all-views requires multi mode')
    repo = Path('third_party', 'MV-SAM3D' if args.mode == 'multi' else 'sam-3d-objects')
    import torch

    spec = json.loads(args.spec.read_text())
    output = Path(spec['output_directory'])
    pipeline = None
    for group in spec['capture_groups']:
        if (args.group and group['id'] not in args.group) or (args.mode == 'multi' and group['validation'] is None):
            continue
        root = output/group['id']
        file = root/f'{"multi_all" if args.all_views else args.mode}.glb'
        if file.exists() and file.stat().st_size > 1024:
            continue
        split = 'evaluation' if args.all_views else args.mode
        images, masks, pointmaps = capture_inputs(root/f'{split}_depth.npz', output/'masks')
        print(f'Generating {group["id"]} with {args.mode} ({len(images)} input views)', flush=True)
        if pipeline is None:
            pipeline = load_generator(repo, args.config)
        mesh = generate(pipeline, images, masks, pointmaps, multiview=args.mode == 'multi', steps=25)
        temporary = file.with_suffix('.tmp.glb')
        mesh.export(temporary)
        temporary.replace(file)
        print(f'Wrote {file} ({file.stat().st_size} bytes)', flush=True)
        del mesh
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
