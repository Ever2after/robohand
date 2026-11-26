"""Run in the official SAM 3D Objects environment, isolated from replay/SAM 3."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .sam3d import generate, load_generator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--image', required=True, type=Path)
    parser.add_argument('--mask', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--pointmap', required=True, type=Path)
    args = parser.parse_args()
    with Image.open(args.image) as source:
        image = np.asarray(source.convert('RGB'))
    with Image.open(args.mask) as source:
        mask = np.asarray(source.convert('L'))
    pointmap = np.load(args.pointmap, allow_pickle=False)
    model = generate(load_generator(args.repo, args.config), [image], [mask], [pointmap])
    import trimesh
    if isinstance(model, trimesh.Scene):
        model = model.to_mesh()
    visual = model.visual.to_color() if hasattr(model.visual, 'to_color') else model.visual
    colors = np.asarray(visual.vertex_colors)[:, :3]
    temporary = args.output.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, vertices=np.asarray(model.vertices, np.float32), faces=np.asarray(model.faces, np.int32),
                        colors=colors.astype(np.uint8), source=np.array('SAM_3D_Objects'))
    temporary.replace(args.output)


if __name__ == '__main__':
    main()
