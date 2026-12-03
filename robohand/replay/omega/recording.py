"""Read recorded host timestamps and extract the corresponding video frames."""

from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np


DEPTH_CAMERAS = ('d405', 'd405_2', 'd405_3')
RGB_CAMERAS = tuple(f'rgb4k_{i}' for i in range(1, 5))
CAMERAS = DEPTH_CAMERAS + RGB_CAMERAS
RGB_SIZE = (1280, 720)
DEMO_TAKES = (
    '01_suturing/20261120_131813_212182',
    '02_incision/20261120_132331_273600',
    '03_needle_holder/20261120_132631_612320',
)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def read_timestamps(session, track):
    with (session / f'{track}_timestamps.csv').open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def available(rows):
    return (row for row in rows if row['repeated_frame'] == '0' and row['source_unavailable'] == '0')


def d405_samples(session, camera, start):
    color = {row['source_frame']: int(row['output_frame'])
             for row in available(read_timestamps(session, f'{camera}_color'))}
    return [{'index': int(row['output_frame']), 'color_index': color[row['source_frame']],
             'arrival_s': float(row['source_received_monotonic_s']) - start}
            for row in available(read_timestamps(session, f'{camera}_depth'))
            if row['source_frame'] in color]


def rgb_samples(rows):
    return [{'index': int(row['frame']), 'arrival_s': float(row['t_host_s'])} for row in rows]


def synchronized_frames(streams, fps):
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Sampling rate must be positive')
    if any(not samples for samples in streams.values()):
        raise ValueError('Every camera must have at least one valid sample')
    times = {camera: np.array([row['arrival_s'] for row in samples]) for camera, samples in streams.items()}
    if any(not np.isfinite(t).all() or np.any(np.diff(t) < 0) for t in times.values()):
        raise ValueError('Camera timestamps must be finite and chronological')
    first = max(0., max(t[0] for t in times.values()))
    last = min(t[-1] for t in times.values())
    steps = np.arange(int(np.ceil(first * fps)), int(np.floor(last * fps + 1e-6)) + 1) / fps
    if not len(steps):
        raise ValueError('Camera timelines have no common sampling time')
    selections = {}
    for camera, t in times.items():
        after = np.minimum(np.searchsorted(t, steps), len(t) - 1)
        before = np.maximum(after - 1, 0)
        nearest = np.where(abs(t[before] - steps) <= abs(t[after] - steps), before, after)
        selections[camera] = [streams[camera][index] for index in nearest]
    return [{'time': round(float(t), 6), 'cameras': {camera: rows[n].copy() for camera, rows in selections.items()}}
            for n, t in enumerate(steps)]


def color_index(camera, sample):
    return sample['color_index'] if camera in DEPTH_CAMERAS and 'color_index' in sample else sample['index']


def color_path(folder, frame, camera):
    return folder / camera / f'{color_index(camera, frame["cameras"][camera]):05}.jpg'


def save_color(path, image):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(f'Could not write {path}')


def extract_rgb(source, directory, rows, selected):
    """Decode selected MJPEG packets after validating the recorded byte counts."""
    ffmpeg = [imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-loglevel', 'error', '-i', str(source),
              '-map', '0:v:0', '-c:v', 'copy', '-f', 'image2pipe', '-']
    pending, replacements = [], {}
    with subprocess.Popen(ffmpeg, stdout=subprocess.PIPE) as process:
        for index, row in enumerate(rows):
            size = int(row['bytes'])
            packet = process.stdout.read(size)
            if int(row['frame']) != index or len(packet) != size or not packet.startswith(b'\xff\xd8'):
                raise ValueError(f'{source.name}: stream does not match CSV at packet {index}')
            if index not in selected and not pending:
                continue
            image = cv2.imdecode(np.frombuffer(packet, dtype=np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
            if image is None:
                if index in selected:
                    pending.append(index)
                continue
            save_color(directory / f'{index:05}.jpg', cv2.resize(image, RGB_SIZE, interpolation=cv2.INTER_AREA))
            for missing in pending:
                arrival = float(row['t_host_s'])
                if arrival - float(rows[missing]['t_host_s']) > .12:
                    raise ValueError(f'{source.name}: no valid replacement near packet {missing}')
                replacements[missing] = {'index': index, 'arrival_s': arrival, 'replaces_damaged_index': missing}
            pending.clear()
        if process.stdout.read(1) or process.wait() or pending:
            raise ValueError(f'{source.name}: incomplete MJPEG extraction')
    return replacements


def extract_d405(source, directory, selected, raw):
    options = [cv2.CAP_PROP_N_THREADS, 1]
    if raw:
        options += [cv2.CAP_PROP_CONVERT_RGB, 0]
    capture = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG, options)
    try:
        for index in range(max(selected) + 1):
            if not capture.grab():
                raise ValueError(f'{source.name}: missing frame {index}')
            if index not in selected:
                continue
            ok, image = capture.retrieve()
            if not ok or (raw and (image.ndim != 2 or image.dtype != np.uint16)):
                raise ValueError(f'{source.name}: invalid decoded frame {index}')
            if raw:
                np.save(directory / f'{index:05}.npy', image, allow_pickle=False)
            else:
                save_color(directory / f'{index:05}.jpg', image)
    finally:
        capture.release()


def extract_take(session, output, fps):
    manifest = read_json(session / 'session.json')
    calibration = read_json(session / 'calibration.json')
    if manifest.get('status') != 'complete':
        raise ValueError(f'{session}: expected a completed recording')
    rows = {camera: read_timestamps(session, camera) for camera in RGB_CAMERAS}
    streams = {camera: d405_samples(session, camera, manifest['start_monotonic_s']) for camera in DEPTH_CAMERAS}
    streams.update({camera: rgb_samples(rows[camera]) for camera in RGB_CAMERAS})
    frames = synchronized_frames(streams, fps)
    for camera in CAMERAS:
        (output / camera).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=7) as pool:
        depth_jobs = []
        for camera in DEPTH_CAMERAS:
            samples = [frame['cameras'][camera] for frame in frames]
            for track, raw, key in ((f'{camera}_depth', True, 'index'), (f'{camera}_color', False, 'color_index')):
                info = manifest['tracks'][track]
                filename = info['raw_depth_file' if raw else 'file']
                indices = {sample[key] for sample in samples}
                depth_jobs.append(pool.submit(extract_d405, session / Path(filename).name, output / camera, indices, raw))
        webcam_jobs = {camera: pool.submit(extract_rgb, session / f'{camera}.mkv', output / camera,
                                           rows[camera], {frame['cameras'][camera]['index'] for frame in frames})
                       for camera in RGB_CAMERAS}
        for job in depth_jobs:
            job.result()
        for camera, job in webcam_jobs.items():
            replacements = job.result()
            for frame in frames:
                sample = frame['cameras'][camera]
                frame['cameras'][camera] = replacements.get(sample['index'], sample)
    write_json(output / 'session.json', manifest)
    write_json(output / 'calibration.json', calibration)
    write_json(output / 'timeline.json', {'task': session.parent.name, 'take': session.name, 'fps': fps, 'frames': frames})
    print(f'{session.parent.name}/{session.name}: {len(frames)} frames at {fps:g} Hz', flush=True)


def extract(recordings, output, fps, takes):
    cv2.setNumThreads(1)
    paths = [Path(take) for take in takes]
    if any(path.is_absolute() or len(path.parts) != 2 or '..' in path.parts for path in paths):
        raise ValueError('Use relative task/take names')
    if len({path.parts[0] for path in paths}) != len(paths):
        raise ValueError('Select one take per task')
    for path in paths:
        extract_take(recordings / path, output / path.parts[0], fps)
    write_json(output / 'takes.json', [path.parts[0] for path in paths])


def frame_folders(root):
    index = root / 'takes.json'
    if index.is_file():
        folders = [root / name for name in read_json(index)]
    else:
        folders = sorted(path.parent for path in root.glob('*/timeline.json'))
    if not folders:
        raise ValueError(f'No extracted timelines in {root}')
    return folders
