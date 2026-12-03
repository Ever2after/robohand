"""Read offline fitting artifacts without importing inference/GPU dependencies."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np


def calibration_signature(calibration):
    return hashlib.sha256(json.dumps(calibration, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class OverlayCatalog:
    def __init__(self, folder, calibration):
        self.root = Path(folder)/'analysis'
        self.signature = calibration_signature(calibration)

    def runs(self):
        items = []
        for path in sorted(self.root.glob('*/run.json')):
            try:
                state = json.loads(path.read_text(encoding='utf-8'))
                if state.get('format_version') == 1:
                    items.append({'id': path.parent.name, 'frames': len(state.get('available_frames', [])),
                                  'parent_run': state.get('parent_run'),
                                  'status': state.get('stages', {}).get('fit', {}).get('status', 'not_fitted')})
            except (OSError, ValueError):
                continue
        return items

    def info(self, name=None):
        if name == 'none':
            return None
        if name is None:
            latest = self.root/'latest.json'
            if not latest.is_file():
                return None
            name = json.loads(latest.read_text(encoding='utf-8')).get('run')
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', name):
            raise ValueError('Invalid analysis run')
        path = self.root/name/'run.json'
        if not path.is_file():
            raise FileNotFoundError(f'Analysis not found: {name}')
        state = json.loads(path.read_text(encoding='utf-8'))
        if state.get('coordinates') != 'board' or state.get('units') != 'meters':
            raise ValueError('Overlay must use board coordinates in meters')
        compatible = state.get('calibration_signature') == self.signature
        return {'id': name, 'frame_indices': state.get('available_frames', []),
                'targets': state.get('targets', []), 'assets': state.get('assets', {}),
                'stages': state.get('stages', {}), 'calibration_compatible': compatible}

    def frame(self, index, name=None):
        info = self.info(name)
        if info is None:
            return {'meshes': [], 'metrics': {}, 'comparisons': []}
        result = {'run': info['id'], 'meshes': [], 'metrics': {}, 'comparisons': [],
                  'calibration_compatible': info['calibration_compatible'], 'exact_frame': False}
        if not info['calibration_compatible'] or index not in info['frame_indices']:
            return result
        root = self.root/info['id']
        record = root/'frames'/f'{index:06d}'
        metadata = json.loads(record.with_suffix('.json').read_text(encoding='utf-8'))
        with np.load(record.with_suffix('.npz'), allow_pickle=False) as arrays:
            for item in metadata['meshes']:
                name = item['id']
                result['meshes'].append({**item, 'vertices': arrays[f'{name}_vertices'],
                    'faces': arrays[f'{name}_faces'], 'colors': arrays[f'{name}_colors']})
        result.update(metrics=metadata['metrics'], exact_frame=True)
        shown = {mesh['id'] for mesh in result['meshes']}
        for path in sorted((root/'comparisons').glob(f'*/{index:06d}_*.jpg')):
            stem = path.stem[len(f'{index:06d}_'):]
            target, kind = stem.rsplit('_', 1)
            if target in shown:
                result['comparisons'].append({'camera': path.parent.name, 'target': target,
                                             'kind': kind, 'data': path.read_bytes()})
        return result
