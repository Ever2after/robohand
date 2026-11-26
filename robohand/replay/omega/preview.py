"""Render a native WebM preview of the point cloud and four reprojections."""

import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

from .registration import project


THUMB = (320, 180)
SIZE = (1112, 424)
SCENE_WIDTH = 448
RGB_COLORS = ((209, 230, 114), (255, 187, 151), (120, 187, 240), (240, 168, 232))
DEPTH_COLOR = (212, 196, 182)


def scene_pixels(points):
    sy, cy, sp, cp = np.sin(-.91), np.cos(-.91), np.sin(.54), np.cos(.54)
    basis = np.array([[-sy, cy, 0], [sp*cy, sp*sy, -cp], [cp*cy, cp*sy, sp]])
    result = (points - [.10, -.07, .43]) @ basis.T
    result[:, :2] = result[:, :2] * 226 + [SCENE_WIDTH / 2, SIZE[1] / 2 + 7]
    return result


def line(image, start, stop, color):
    uv = np.rint(scene_pixels(np.asarray([start, stop]))[:, :2]).astype(int)
    cv2.line(image, tuple(uv[0]), tuple(uv[1]), color, 1, cv2.LINE_AA)


def draw_cloud(image, points, colors):
    for i in range(13):
        offset = i * .05
        line(image, [-.2+offset, -.38, -.018], [-.2+offset, .22, -.018], (53, 42, 32))
        line(image, [-.2, -.38+offset, -.018], [.4, -.38+offset, -.018], (53, 42, 32))
    projection = scene_pixels(points)
    x, y = np.rint(projection[:, :2]).astype(int).T
    inside = np.flatnonzero((x >= 0) & (x < image.shape[1]) & (y >= 0) & (y < image.shape[0]))
    ordered = inside[np.argsort(-projection[inside, 2])]
    _, unique = np.unique(x[ordered] + image.shape[1] * y[ordered], return_index=True)
    front = ordered[unique]
    image[y[front], x[front]] = colors[front]


def draw_frustum(image, spec, title, color, distance, occupied):
    width, height = spec['size']
    pose = np.asarray(spec['pose'])
    center = pose[:3, 3]
    corners = np.array([[0, 0, 1], [width-1, 0, 1], [width-1, height-1, 1], [0, height-1, 1]])
    endpoints = (corners @ np.linalg.inv(spec['k']).T * distance) @ pose[:3, :3].T + center
    for i, endpoint in enumerate(endpoints):
        line(image, center, endpoint, color)
        line(image, endpoint, endpoints[(i+1) % 4], color)
    x, y = np.rint(scene_pixels(center[None])[0, :2]).astype(int)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), baseline = cv2.getTextSize(title, font, .36, 1)
    left = min(max(x + 4, 2), image.shape[1] - width - 2)
    for offset in (0, -12, 12, -24, 24):
        row = min(max(y - 3 + offset, height + 2), image.shape[0] - baseline - 2)
        top, right, bottom = row - height, left + width, row + baseline
        if not any(left < r+2 and right+2 > l and top < b and bottom > t for l, t, r, b in occupied):
            occupied.append((left, top, right, bottom))
            cv2.putText(image, title, (left, row), font, .36, color, 1, cv2.LINE_AA)
            break


def rgb_pixels(points, spec):
    uv, depth = project(points, np.asarray(spec['pose']), np.asarray(spec['k']))
    x, y = np.rint(uv).astype(int).T
    width, height = spec['size']
    valid = (depth > 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    return x, y, depth, valid


def render(time, points, colors, images, masks, depth, rgb):
    width, height = SIZE
    canvas = np.full((height, width, 3), (26, 21, 15), np.uint8)
    scene = canvas[:, :SCENE_WIDTH]
    draw_cloud(scene, points, colors)
    labels = []
    for i, spec in enumerate(depth.values(), 1):
        draw_frustum(scene, spec, f'D405 {i}', DEPTH_COLOR, .084, labels)
    tw, th = THUMB
    for i, (image, spec) in enumerate(zip(images, rgb.values())):
        color = RGB_COLORS[i]
        draw_frustum(scene, spec, f'RGB {i+1}', color, .125, labels)
        x, y, _, valid = rgb_pixels(points[(masks & (1 << i)) != 0][::2], spec)
        x, y = x[valid], y[valid]
        image = image.copy()
        image[y, x] = np.rint(.44 * image[y, x] + .56 * np.asarray(color)).astype(np.uint8)
        left, top = SCENE_WIDTH + 8 + i % 2 * (tw + 8), 24 + i // 2 * (th + 24)
        canvas[top:top+th, left:left+tw] = image
        cv2.putText(canvas, f'RGB {i+1}', (left, top-6), cv2.FONT_HERSHEY_SIMPLEX, .43, color, 1, cv2.LINE_AA)
    cv2.putText(canvas, 'D405 3D / VGGT-Omega', (14, 25), cv2.FONT_HERSHEY_SIMPLEX, .52, (242, 234, 222), 1, cv2.LINE_AA)
    cv2.putText(canvas, f'{time:05.1f} s', (14, height-15), cv2.FONT_HERSHEY_SIMPLEX, .44, DEPTH_COLOR, 1, cv2.LINE_AA)
    return canvas


def write_clip(path, images, fps, poster_index):
    temporary = path.with_suffix('.tmp.webm')
    width, height = SIZE
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-y',
               '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', f'{width}x{height}',
               '-framerate', str(fps), '-i', '-', '-an', '-threads', '4', '-c:v', 'libvpx-vp9',
               '-deadline', 'good', '-cpu-used', '5', '-row-mt', '1', '-crf', '33', '-b:v', '0',
               '-pix_fmt', 'yuv420p', str(temporary)]
    poster = path.with_suffix('.jpg')
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            for i, image in enumerate(images):
                if i == poster_index and not cv2.imwrite(str(poster), image, [cv2.IMWRITE_JPEG_QUALITY, 80]):
                    raise OSError(f'Could not save {poster}')
                process.stdin.write(image.tobytes())
            process.stdin.close()
            if process.wait():
                raise OSError(f'WebM encoding failed for {path}')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
