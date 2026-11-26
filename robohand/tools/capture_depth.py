"""Estimate train-only pointmaps and independent evaluation cameras for photo sets."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    parser.add_argument('--repo', type=Path, default=Path('third_party/Depth-Anything-3'))
    parser.add_argument('--weights', type=Path, default=Path('data/models/da3-large'))
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()/'src'))
    import torch
    from depth_anything_3.api import DepthAnything3

    torch.set_num_threads(4)
    spec = json.loads(args.spec.read_text())
    output = Path(spec['output_directory'])
    model = DepthAnything3.from_pretrained(str(args.weights)).to('cuda').eval()
    for group in spec['capture_groups']:
        root = output/group['id']
        root.mkdir(parents=True, exist_ok=True)
        splits = {'single': [group['anchor']]}
        if group['validation'] is not None:
            splits['multi'] = group['generation']
            splits['evaluation'] = [*group['generation'], group['validation']]
        for split, numbers in splits.items():
            path = root/f'{split}_depth.npz'
            if path.is_file():
                continue
            files = [str(output/'previews'/f'IMG_{number}.jpg') for number in numbers]
            prediction = model.inference(files, process_res=504)
            np.savez_compressed(path, numbers=numbers, depth=prediction.depth, rgb=prediction.processed_images,
                                intrinsics=prediction.intrinsics, extrinsics=prediction.extrinsics,
                                confidence=prediction.conf)
            print(group['id'], split, numbers, prediction.depth.shape, flush=True)


if __name__ == '__main__':
    main()
