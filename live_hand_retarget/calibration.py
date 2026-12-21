"""Camera calibration for the live studio: webcam lenses, camera positions and the board overlay.

Built on the Camera Studio ChArUco workflow in robohand.calibration."""

from datetime import datetime
import json
import logging
from math import isfinite
from pathlib import Path
import shutil
import tempfile
import time

import av
import cv2
import numpy as np

from robohand.calibration.board import calibrate, draw_overlay, load_calibration
from robohand.calibration.capture import capture, capture_extras
from robohand.calibration.intrinsic_video import calibrate_video
from robohand.calibration.intrinsics import CONSTRAINED_LENS, SHARED_LENS, edge_roundtrip_error, load_store, save_entries, scaled
from robohand.cameras.extra import WebcamRecordingSource
from robohand.cameras.hub import CAMERA_KEYS
from robohand.paths import ACTIVE_CALIBRATION, CALIBRATIONS


ARCHIVED_ESTIMATE = '이전 위치 보정에서 검증한 렌즈 근삿값'
CONSTRAINED_ESTIMATE = '화면 전체에서 검증한 제한 렌즈 모델'
SHARED_ESTIMATE = '동일 줌에서 추정한 공통 렌즈값'
FIT_ESTIMATES = {CONSTRAINED_LENS: CONSTRAINED_ESTIMATE, SHARED_LENS: SHARED_ESTIMATE}
ESTIMATE_NOTES = (ARCHIVED_ESTIMATE, *FIT_ESTIMATES.values())
MAX_ESTIMATE_RMS_1080P = 1.5


def calibrate_webcam_take(extras, slots, spec, finish, progress):
    source = WebcamRecordingSource(extras, slots)
    status = source.status()
    if not status['live']:
        raise RuntimeError(status['message'])
    folder = CALIBRATIONS / datetime.now().strftime('webcam_video_%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    started = time.monotonic()
    try:
        source.begin(folder, started)
        progress(('recording', started))
        calculate = finish.result()
    finally:
        progress(('processing', '웹캠 보정 영상 저장 중…'))
        takes = source.end()
    if not calculate:
        return None
    entries, failures = {}, {}
    cameras = takes['cameras'] if takes is not None else {}
    for number, slot in enumerate(slots, 1):
        progress(('processing', f'웹캠 보정 {number}/{len(slots)} · 프레임 추출 및 계산 중…'))
        take = cameras.get(slot) or {}
        if not take.get('frames') or take.get('error'):
            failures[slot] = take.get('error') or '저장된 영상이 없습니다.'
            continue
        if not take['device'].get('path'):
            failures[slot] = '웹캠 장치 경로가 확인되지 않았습니다.'
            continue
        try:
            entries[slot] = calibrate_video(folder / take['file'], slot, take['device'], spec)
        except (ValueError, OSError, av.FFmpegError, cv2.error) as error:
            logging.info('Webcam video calibration failed for %s: %s', slot, error)
            failures[slot] = str(error)
    save_entries(entries)
    return folder, entries, failures


def resolve_webcam_lenses(webcams, store, active):
    """Only reuse intrinsics attached to the same Windows device path."""
    lenses = {}
    for slot, (path, _) in webcams.items():
        for entries, note in ((store, ''), (active, '현재 카메라의 활성 외부 보정에서 렌즈 파라미터 재사용')):
            match = next((entry for entry in entries.values() if entry.get('intrinsics') and
                          (entry.get('device_path') or '').casefold() == path.casefold() and
                          edge_roundtrip_error(entry['intrinsics']) <= 1.), None)
            if match is not None:
                original_note = match.get('intrinsics_note') or ''
                if any(label in original_note for label in ESTIMATE_NOTES):
                    note = original_note
                note = FIT_ESTIMATES.get(match.get('fit_constraints'), note)
                lenses[slot] = (match['intrinsics'], note)
                break
    return lenses


def heldout_rms_1080p(camera):
    stats = camera.get('heldout_error_px') or {}
    width = (camera.get('intrinsics') or {}).get('width')
    rms = stats.get('rms')
    if not width or stats.get('count', 0) < 24 or rms is None or not isfinite(rms):
        return float('inf')
    return rms * 1920 / width


def archived_webcam_lenses(webcams, folder):
    """Recover lenses by USB device path without importing old camera poses."""
    paths = {path.casefold(): slot for slot, (path, _) in webcams.items()}
    measured, validated = {}, {}
    measurements = [*folder.glob('intrinsics_*/intrinsics.json'), *folder.glob('webcam_video_*/*/intrinsics.json')]
    for report in measurements:
        try:
            entry = json.loads(report.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        slot = paths.get((entry.get('device_path') or '').casefold())
        lens = entry.get('intrinsics')
        if slot is None or not lens or edge_roundtrip_error(lens) > 1.:
            continue
        date = entry.get('created_at') or ''
        if slot not in measured or date > measured[slot][0]:
            note = FIT_ESTIMATES.get(entry.get('fit_constraints'), '보관된 장치별 렌즈 측정값 재사용')
            measured[slot] = date, lens, note
    if len(measured) < len(paths):
        reports = [*folder.glob('*/calibration.json'), *folder.glob('webcam_lens_refit_*/webcam_lens_estimates.json')]
        for report in reports:
            for camera in (load_calibration(report) or {}).get('cameras', {}).values():
                slot = paths.get((camera.get('device_path') or '').casefold())
                if slot is None or slot in measured:
                    continue
                score = heldout_rms_1080p(camera)
                if (score <= MAX_ESTIMATE_RMS_1080P and (slot not in validated or score < validated[slot][0])
                        and edge_roundtrip_error(camera['intrinsics']) <= 1.):
                    validated[slot] = score, camera['intrinsics'], report.parent.name
    return {**{slot: (lens, note) for slot, (_, lens, note) in measured.items()},
            **{slot: (lens, f'{ARCHIVED_ESTIMATE} ({session})') for slot, (_, lens, session) in validated.items()}}


def calibrate_studio(extras, d435, webcams, spec, progress):
    active = (load_calibration() or {}).get('cameras', {})
    lenses = resolve_webcam_lenses(webcams, load_store(), active)
    missing_devices = {slot: identity for slot, identity in webcams.items() if slot not in lenses}
    if missing_devices:
        lenses.update(archived_webcam_lenses(missing_devices, CALIBRATIONS))
    missing = sorted(webcams.keys() - lenses.keys())
    if missing:
        raise ValueError('웹캠 렌즈 보정 먼저 실행: ' + ', '.join(missing))
    extras.stop_all()
    try:
        deadline = time.monotonic() + 15
        while extras.running and time.monotonic() < deadline:
            time.sleep(.1)
        if extras.running:
            raise RuntimeError('실시간 카메라 연결이 종료되지 않았습니다.')
        name = datetime.now().strftime('live_multiview_%Y%m%d_%H%M%S_%f')
        folder = CALIBRATIONS / name / 'highres'
        capture(folder, serials=[None] * len(CAMERA_KEYS))
        failed = capture_extras(folder, d435, webcams, webcam_size=extras.webcam_size, webcam_lenses=lenses,
                                progress=lambda slot, frame, total: progress(f'{slot} 보정 촬영 {frame}/{total}'))
        if failed:
            raise RuntimeError('보정 촬영 실패: ' + ', '.join(failed))
        progress('ChArUco 카메라 위치 계산 중…')
        result, path = calibrate(folder, spec)
        needed = set(d435) | set(webcams)
        if missing := needed.difference(result['cameras']):
            raise RuntimeError('보드 검출 또는 보정 실패: ' + ', '.join(sorted(missing)))
        rejected = [slot for slot, (_, note) in lenses.items()
                    if any(label in note for label in ESTIMATE_NOTES)
                    and heldout_rms_1080p(result['cameras'][slot]) > MAX_ESTIMATE_RMS_1080P]
        if rejected:
            raise RuntimeError('기존 렌즈 근삿값 검증 실패 · 웹캠 렌즈 보정 필요: ' + ', '.join(sorted(rejected)))
        if ACTIVE_CALIBRATION.exists():
            shutil.copyfile(ACTIVE_CALIBRATION, folder.parent / 'calibration_previous.json')
        with tempfile.NamedTemporaryFile(dir=ACTIVE_CALIBRATION.parent, suffix='.json', delete=False) as output:
            temporary = Path(output.name)
            output.write(path.read_bytes())
        try:
            temporary.replace(ACTIVE_CALIBRATION)
        finally:
            temporary.unlink(missing_ok=True)
        return result
    finally:
        extras.activate([*d435, *webcams])


def board_layer(camera, spec, size):
    """The calibrated ChArUco grid drawn for a camera tile: (BGR layer, its gray mask)."""
    intrinsics = scaled(camera.intrinsics, size)
    width, height = size
    image = np.zeros((height, width, 3), dtype=np.uint8)
    board = {'board': spec, 'T_camera_from_board': camera.camera_from_world}
    image = draw_overlay(image, board, intrinsics, grid_only=True)
    return image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
