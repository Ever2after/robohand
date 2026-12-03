"""Decode HEIC captures and segment the object in each configured photo."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..motion.segmentation import Sam3Segmenter


def prepare_photo(model, photo, group):
    height, width = photo.shape[:2]
    if group.get('whole_image'):
        box = (0, 0, width, height)
    else:
        box = (round(.035*width), round(.23*height), round(.96*width), round(.81*height))
    x0, y0, x1, y1 = box
    crop = photo[y0:y1, x0:x1]
    targets = [{'id': str(i), 'prompt': prompt} for i, prompt in enumerate(group['prompts'])]
    matches = model.predict(crop, targets)
    candidates = []
    for match in matches.values():
        mask = match['mask']
        if not .001 < mask.mean() < .9:
            continue
        y, x = np.nonzero(mask)
        offset = np.linalg.norm([np.median(x)/mask.shape[1]-.5, np.median(y)/mask.shape[0]-.5])
        candidates.append((match['score']-.6*offset, mask))
    if not candidates:
        raise ValueError('SAM 3 did not find the target in this photo')
    mask = np.zeros((height, width), np.uint8)
    mask[y0:y1, x0:x1] = max(candidates, key=lambda row: row[0])[1].astype(np.uint8)*255
    return mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    parser.add_argument('--device', default='cuda:7')
    parser.add_argument('--checkpoint', default='data/models/sam3/sam3.pt')
    args = parser.parse_args()
    from pillow_heif import register_heif_opener
    import torch

    register_heif_opener()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    spec = json.loads(args.spec.read_text())
    photo_root = Path(spec['input_directory'])
    input_files = {file.stem: file for file in photo_root.iterdir() if file.suffix.lower() in {'.heic', '.heif', '.jpg', '.png'}}
    root = Path(spec['output_directory'])
    (root/'previews').mkdir(parents=True, exist_ok=True)
    (root/'masks').mkdir(exist_ok=True)
    model = None
    for group in spec['capture_groups']:
        views = list(group['generation'])
        if group['validation'] is not None:
            views.append(group['validation'])
        for number in views:
            key = f'IMG_{number}'
            preview = root/'previews'/f'{key}.jpg'
            if not preview.exists():
                with Image.open(input_files[key]) as raw:
                    image = ImageOps.exif_transpose(raw).convert('RGB')
                    image.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
                    image.save(preview, quality=94)
            mask = root/'masks'/f'{key}.png'
            if mask.exists():
                continue
            if model is None:
                model = Sam3Segmenter(args.checkpoint, args.device, .2)
            with Image.open(preview) as image:
                measured = prepare_photo(model, np.array(image), group)
            if not cv2.imwrite(str(mask), measured):
                raise OSError(f'Could not save {mask}')
            print(key, group['id'], np.count_nonzero(measured), flush=True)


if __name__ == '__main__':
    main()
