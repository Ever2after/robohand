"""Extract the synchronized RGB crops recorded in a seven-view fitting layout."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2

from .session import Session, iter_frames


def extract(camera, view, indices, into):
    mapped = {}
    for index in indices:
        source_frame = view["frames"][str(index)]
        mapped.setdefault(int(source_frame), []).append(index)
    x0, y0, x1, y1 = view["native_roi"]
    folder = into / camera.name
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    for frame_id, image in iter_frames(camera, mapped):
        patch = cv2.resize(image[y0:y1, x0:x1], tuple(view["image_size"]), interpolation=cv2.INTER_AREA)
        for index in mapped[frame_id]:
            if not cv2.imwrite(str(folder / f"{index:04}.jpg"), patch, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"Could not save RGB frame {index} for {camera.name}")
            count += 1
    if count != len(indices):
        raise OSError(f"Decoded {count} of {len(indices)} requested frames for {camera.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("layout", type=Path)
    parser.add_argument("--cameras", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    session = Session(args.session)
    text = args.layout.read_text()
    layout = json.loads(text)
    indices = layout["sampled_indices"]
    names = args.cameras or list(layout["cameras"])
    if not indices or not set(names).issubset(session.cameras.keys() & layout["cameras"].keys()):
        parser.error("The layout must select frames and include each requested camera")

    def extract_one(name):
        extract(session.cameras[name], layout["cameras"][name], indices, args.out)

    with ThreadPoolExecutor(max_workers=min(4, len(names))) as pool:
        list(pool.map(extract_one, names))
    (args.out / "layout.json").write_text(text)
    print(f"Extracted {len(indices)} synchronized frames across {len(names)} cameras", flush=True)


if __name__ == "__main__":
    main()
