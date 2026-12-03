"""Export a buildless web replay from synchronized frames and camera calibration."""

import base64
import gzip
from html import escape
import json
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np

from ...calibration.geometry import camera_matrix
from ...paths import REPO_ROOT
from ..geometry import camera_rays
from .preview import THUMB, render, rgb_pixels, write_clip
from .recording import DEPTH_CAMERAS, RGB_CAMERAS, color_path, frame_folders, read_json, write_json


CHUNK_SIZE = 8
WORLD_MIN = np.array([-.20, -.38, -.045])
WORLD_MAX = np.array([.40, .22, .34])
TASKS = {'01_suturing': '봉합 · Suturing', '02_incision': '절개 · Incision', '03_needle_holder': '니들 홀더 · Needle holder'}
TEMPLATES = Path(__file__).with_name('web')


def color_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'Could not read {path}')
    return image


def resize_intrinsics(intrinsics, old_size, new_size):
    k = np.asarray(intrinsics, dtype=float).copy()
    factors = np.asarray(new_size) / np.asarray(old_size)
    k[:2] *= factors[:, None]
    k[:2, 2] += (factors - 1) / 2
    return k.tolist()


def rgb_specs(poses):
    def spec(view):
        return {'pose': view['T_board_from_camera'], 'size': THUMB,
                'k': resize_intrinsics(view['K'], poses['rgb_image_size'], THUMB)}

    result = {}
    for name in RGB_CAMERAS:
        entry = poses['rgb'][name]
        result[name] = {**spec(entry['projection']), 'initial': spec(entry['vggt']), 'method': entry['method'],
                        'validation': entry.get('board_validation')}
    return result


def depth_specs(folder, poses):
    devices = read_json(folder / 'session.json')['devices']
    specs, rays = {}, {}
    for name in DEPTH_CAMERAS:
        intrinsics = devices[name]['color_intrinsics']
        specs[name] = {'pose': poses['depth'][name], 'size': [intrinsics['width'], intrinsics['height']],
                       'k': camera_matrix(intrinsics).tolist()}
        rays[name] = camera_rays(intrinsics) * devices[name]['depth_scale_m']
    return specs, rays


def reconstruct(folder, frame, depth, rays, stride):
    points, colors = [], []
    step = np.s_[::stride, ::stride]
    for name, spec in depth.items():
        index = frame['cameras'][name]['index']
        raw = np.load(folder / name / f'{index:05}.npy', allow_pickle=False)
        color = color_image(color_path(folder, frame, name))
        if raw.dtype != np.uint16 or color.shape[:2] != raw.shape or rays[name].shape[:2] != raw.shape:
            raise ValueError(f'{name}/{index}: depth, color and intrinsics must share a resolution')
        # The color-aligned RealSense ray has a constant axial component.
        z = raw * rays[name][0, 0, 2]
        valid = (raw != 65535) & (z >= .08) & (z <= .8)
        valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8))[step].astype(bool)
        camera = (rays[name][step] * raw[step][:, :, None])[valid]
        pose = np.asarray(spec['pose'])
        world = camera @ pose[:3, :3].T + pose[:3, 3]
        keep = np.all((WORLD_MIN <= world) & (world <= WORLD_MAX), axis=1)
        points.append(world[keep])
        colors.append(color[step][valid][keep])
    return np.concatenate(points), np.concatenate(colors)


def visibility(points, spec):
    width, height = spec['size']
    x, y, depth, valid = rgb_pixels(points, spec)
    indices = x[valid] + width * y[valid]
    front = np.full(width * height, 100., np.float32)
    np.minimum.at(front, indices, depth[valid])
    local = cv2.erode(front.reshape(height, width), np.ones((3, 3), np.uint8)).ravel()
    visible = np.zeros(len(points), bool)
    visible[valid] = depth[valid] <= local[indices] + .016
    return visible


def b64(data):
    return base64.b64encode(data).decode('ascii')


def encode_jpeg(image):
    ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 73])
    if not ok:
        raise OSError('Could not encode RGB thumbnail')
    return b64(data.tobytes())


def encode(points, colors, images, masks, initial, sample):
    # Browser payload: millimeter XYZ, final and initial visibility, and RGB.
    raw = b''.join((np.rint(points * 1000).astype('<i2').tobytes(), masks.tobytes(),
                    initial.tobytes(), colors[:, ::-1].tobytes()))
    arrivals = [frame['arrival_s'] for frame in sample['cameras'].values()]
    return {'time': sample['time'], 'count': len(points),
            'data': b64(gzip.compress(raw, compresslevel=3, mtime=0)),
            'images': [encode_jpeg(image) for image in images],
            'host_spread_ms': round((max(arrivals) - min(arrivals)) * 1000, 1)}


def frames_and_video(folder, timeline, depth, rays, rgb, stride, frames):
    for sample in timeline['frames']:
        points, colors = reconstruct(folder, sample, depth, rays, stride)
        if not len(points):
            raise ValueError(f'{folder.name}: empty point cloud at {sample["time"]}s')
        masks, initial = np.zeros(len(points), np.uint8), np.zeros(len(points), np.uint8)
        images = []
        for i, name in enumerate(RGB_CAMERAS):
            images.append(cv2.resize(color_image(color_path(folder, sample, name)), THUMB, interpolation=cv2.INTER_AREA))
            spec = rgb[name]
            masks |= visibility(points, spec).astype(np.uint8) << i
            initial |= visibility(points, spec['initial']).astype(np.uint8) << i
        frames.append(encode(points, colors, images, masks, initial, sample))
        yield render(sample['time'], points, colors, images, masks, depth, rgb)


def copy_web_assets(output):
    vendor = REPO_ROOT / 'tracker_studio/web/vendor/three'
    target = output / 'vendor'
    target.mkdir(exist_ok=True)
    for name in ('LICENSE', 'three.core.js', 'three.module.js'):
        copyfile(vendor / name, target / name)
    controls = (vendor / 'OrbitControls.js').read_text(encoding='utf-8')
    (target / 'OrbitControls.js').write_text(controls.replace("from 'three';", "from './three.module.js';"), encoding='utf-8')
    copyfile(TEMPLATES / 'viewer.js', output / 'viewer.js')


def video_card(task, filename):
    key, title = escape(task['id'], quote=True), escape(TASKS.get(task['id'], task['id']))
    duration = len(task['times']) / task['fps']
    return f'''<section aria-labelledby="{key}">
  <div class="clip-header"><h2 id="{key}">{title}</h2>
    <span>{duration:.1f}초 · <a href="previews/{filename}.webm">영상 파일</a></span></div>
  <video controls playsinline preload="metadata" aria-label="{title}" poster="previews/{filename}.jpg">
    <source src="previews/{filename}.webm" type="video/webm">
    <a href="previews/{filename}.webm">{title} 영상 열기</a>
  </video>
</section>'''


def export(frames, camera_poses, output, stride):
    if not 1 <= stride <= 16:
        raise ValueError('Set point stride between 1 and 16')
    cv2.setNumThreads(1)
    poses = read_json(camera_poses)
    rgb = rgb_specs(poses)
    for directory in ('previews', 'data'):
        (output / directory).mkdir(parents=True, exist_ok=True)
    copy_web_assets(output)
    tasks, cards, diagnostics = [], [], {}
    reference_depth = None
    for number, folder in enumerate(frame_folders(frames), 1):
        timeline = read_json(folder / 'timeline.json')
        depth, rays = depth_specs(folder, poses)
        if reference_depth is None:
            reference_depth = depth
        elif depth != reference_depth:
            raise ValueError('Selected takes must share D405 intrinsics and extrinsics')
        records = []
        images = frames_and_video(folder, timeline, depth, rays, rgb, stride, records)
        filename = f'take-{number}'
        write_clip(output / 'previews' / f'{filename}.webm', images, timeline['fps'], round((len(timeline['frames'])-1)*.45))
        chunks = []
        for start in range(0, len(records), CHUNK_SIZE):
            name = f'{filename}-{start // CHUNK_SIZE:02}.json'
            (output / 'data' / name).write_text(json.dumps(records[start:start+CHUNK_SIZE], separators=(',', ':')), encoding='utf-8')
            chunks.append(f'./data/{name}')
        task = {'id': timeline['task'], 'take': timeline['take'], 'fps': timeline['fps'],
                'times': [record['time'] for record in records], 'chunks': chunks}
        tasks.append(task)
        cards.append(video_card(task, filename))
        diagnostics[task['id']] = {'take': task['take'], 'fps': task['fps'], 'encoded_frames': len(records),
                                   'point_counts': [frame['count'] for frame in records], 'sync': timeline['frames']}
        print(f'{task["id"]}: exported {len(records)} frames', flush=True)
    manifest = {'tasks': tasks, 'rgb': rgb, 'depth': reference_depth, 'board': poses['board_size_m'], 'chunkSize': CHUNK_SIZE}
    encoded = json.dumps(manifest, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    for name, marker, value in (('viewer-3d.html', '__CAPTURE_DATA__', encoded), ('index.html', '__VIDEOS__', '\n'.join(cards))):
        template = (TEMPLATES / name).read_text(encoding='utf-8')
        (output / name).write_text(template.replace(marker, value), encoding='utf-8')
    write_json(output / 'camera_poses.json', poses)
    write_json(output / 'replay_metrics.json', diagnostics)
