"""Select calibration views from a webcam's native MJPEG recording."""

from dataclasses import dataclass
import json

import av
import cv2
import numpy as np

from .geometry import board_model, detect_corners
from .intrinsics import CONSTRAINED_LENS, MIN_CORNERS, fit_verified_intrinsics, lens_entry, pose_descriptor, tilt_degrees


MIN_VIEWS = 12
MAX_VIEWS = 28
SAMPLE_S = .17


@dataclass
class Candidate:
    index: int
    time: float
    descriptor: np.ndarray
    quality: float


def video_packets(path):
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError('영상 트랙이 없습니다.')
        stream = container.streams.video[0]
        codec = stream.codec_context
        if codec.name != 'mjpeg':
            raise ValueError('웹캠 원본 MJPEG 영상이 필요합니다.')
        preview_flag = (cv2.IMREAD_REDUCED_GRAYSCALE_4 if codec.width >= 3200 else
                        cv2.IMREAD_REDUCED_GRAYSCALE_2 if codec.width >= 1600 else cv2.IMREAD_GRAYSCALE)
        packets = (packet for packet in container.demux(stream) if packet.size and packet.pts is not None)
        for index, packet in enumerate(packets):
            yield index, float(packet.pts * packet.time_base), packet, preview_flag


def scan_video(path, spec):
    board = board_model(spec)
    detector = cv2.aruco.CharucoDetector(board)
    corner_count = len(board.getChessboardCorners())
    candidates = []
    next_sample = -np.inf
    for index, timestamp, packet, flag in video_packets(path):
        if timestamp < next_sample:
            continue
        next_sample = timestamp + SAMPLE_S
        gray = cv2.imdecode(np.frombuffer(bytes(packet), np.uint8), flag)
        if gray is None:
            continue
        corners, ids, _, _ = detector.detectBoard(gray)
        if ids is None or len(ids) < MIN_CORNERS:
            continue
        points = corners.reshape(-1, 2)
        x, y, w, h = cv2.boundingRect(points)
        if min(w, h) < 36:
            continue
        sharpness = cv2.Laplacian(gray[y:y+h, x:x+w], cv2.CV_32F).var()
        if sharpness < 45.:
            continue
        descriptor = pose_descriptor(points, ids.ravel(), gray.shape[::-1], spec)
        if descriptor is None:
            continue
        angle = np.pi * descriptor[3]
        descriptor = np.r_[descriptor[:3], .35 * np.cos(angle), .35 * np.sin(angle), descriptor[4:]]
        quality = .5 + .5 * len(ids) / corner_count
        quality *= .55 + .45 * min(1., sharpness / 380.)
        candidates.append(Candidate(index, timestamp, descriptor, quality))
    return candidates


def select_views(candidates):
    if not candidates:
        return []
    descriptors = np.stack([candidate.descriptor for candidate in candidates])
    qualities = np.array([candidate.quality for candidate in candidates])
    nearest = np.full(len(candidates), np.inf)
    index = int(np.argmax(qualities))
    selected = []
    for _ in range(MAX_VIEWS):
        selected.append(candidates[index])
        nearest = np.minimum(nearest, np.linalg.norm(descriptors - descriptors[index], axis=1))
        eligible = nearest >= .10
        if not np.any(eligible):
            break
        index = int(np.argmax(np.where(eligible, np.minimum(nearest, .6) * qualities, -1.)))
    return selected


def check_view_count(count):
    if count < MIN_VIEWS:
        raise ValueError(f'서로 다른 선명한 보드 자세 {count}장 (최소 {MIN_VIEWS}장).')


def check_coverage(views, size, spec):
    check_view_count(len(views))
    coverage = np.ptp(np.concatenate([points for _, points in views]), axis=0) / size
    if np.any(coverage < .50):
        raise ValueError('보드가 화면의 중앙에 모였습니다. 화면 위·아래와 양쪽 가장자리에서도 촬영하세요.')
    angles = [tilt_degrees(points, ids, size, spec) for ids, points in views]
    if sum(angle >= 20. for angle in angles) < 4:
        raise ValueError('보드를 좌우와 위아래로 기울인 장면이 더 필요합니다.')


def calibrate_video(path, slot, device, spec):
    candidates = scan_video(path, spec)
    selected = {candidate.index: candidate for candidate in select_views(candidates)}
    check_view_count(len(selected))
    last_frame = max(selected)
    samples = []
    size = None
    for index, _, packet, _ in video_packets(path):
        if index > last_frame:
            break
        if index not in selected:
            continue
        jpeg = bytes(packet)
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            continue
        current_size = image.shape[1::-1]
        if size is not None and current_size != size:
            raise ValueError('촬영 중 해상도가 바뀌었습니다.')
        size = current_size
        found = detect_corners(image, spec)
        if len(found) >= MIN_CORNERS:
            ids = sorted(found)
            samples.append(((ids, np.array([found[key] for key in ids])), selected[index], jpeg))
    views = [item[0] for item in samples]
    check_coverage(views, size, spec)
    intrinsics, rms, per_view, constrained = fit_verified_intrinsics(views, size, spec)
    median = np.median(per_view)
    limit = max(size[0] / 1600., median + 4.5 * np.median(abs(per_view - median)))
    if np.any(per_view > limit):
        keep = per_view <= limit
        samples = [sample for sample, kept in zip(samples, keep) if kept]
        views = [item[0] for item in samples]
        check_coverage(views, size, spec)
        intrinsics, rms, per_view, constrained = fit_verified_intrinsics(views, size, spec)
    fx, fy, cx, cy = (intrinsics[key] for key in ('fx', 'fy', 'ppx', 'ppy'))
    if (not np.isfinite([rms, fx, fy, cx, cy, *intrinsics['coeffs']]).all() or rms > max(1., size[0] / 960.)
            or min(fx, fy) <= 0 or not .8 < fx / fy < 1.25 or not (0 < cx < size[0] and 0 < cy < size[1])):
        raise ValueError('렌즈 계산의 재투영 오차가 높거나 결과가 불안정합니다. 위치·거리·각도를 바꿔 다시 촬영하세요.')
    folder = path.parent / slot
    folder.mkdir(exist_ok=True)
    entry = lens_entry(slot, device, spec, folder, intrinsics, rms, per_view)
    if constrained:
        entry['fit_constraints'] = CONSTRAINED_LENS
    entry.update(source_video=str(path), sampled_board_frames=len(candidates),
                 selected_frames=[{'frame': candidate.index, 'time_s': candidate.time} for _, candidate, _ in samples])
    for number, (_, _, jpeg) in enumerate(samples, 1):
        (folder / f'view_{number:02d}.jpg').write_bytes(jpeg)
    (folder / 'intrinsics.json').write_text(json.dumps(entry, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return entry
