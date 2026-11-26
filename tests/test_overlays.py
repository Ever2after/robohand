import json

import numpy as np
import pytest

from robohand.replay.overlays import OverlayCatalog, calibration_signature


def make_run(tmp_path):
    root = tmp_path/'analysis'/'fit1'
    (root/'frames').mkdir(parents=True)
    calibration = {'cameras': {'a': {'serial': 'S1'}}}
    state = {'format_version': 1, 'coordinates': 'board', 'units': 'meters',
             'calibration_signature': calibration_signature(calibration), 'available_frames': [10],
             'targets': [{'id': 'object', 'kind': 'object'}], 'stages': {'fit': {'status': 'complete'}}}
    (root/'run.json').write_text(json.dumps(state))
    (root.parent/'latest.json').write_text(json.dumps({'run': 'fit1'}))
    (root/'frames/000010.json').write_text(json.dumps({'meshes': [{'id': 'object', 'kind': 'object'}], 'metrics': {}}))
    np.savez(root/'frames/000010.npz', object_vertices=np.zeros((3, 3), np.float32),
             object_faces=np.array([[0, 1, 2]], np.int32), object_colors=np.zeros((3, 3), np.uint8))
    return calibration


def test_exact_frame_and_calibration_validation(tmp_path):
    calibration = make_run(tmp_path)
    catalog = OverlayCatalog(tmp_path, calibration)
    frame = catalog.frame(10)
    assert frame['exact_frame']
    assert len(frame['meshes']) == 1
    assert len(catalog.frame(11)['meshes']) == 0
    mismatched = OverlayCatalog(tmp_path, {'cameras': {}}).frame(10)
    assert not mismatched['calibration_compatible']
    assert mismatched['meshes'] == []
    assert catalog.frame(10, 'none')['meshes'] == []
    with pytest.raises(ValueError):
        catalog.info('../../etc')


def test_overlay_requires_explicit_metric_world_coordinates(tmp_path):
    calibration = make_run(tmp_path)
    p = tmp_path/'analysis/fit1/run.json'
    value = json.loads(p.read_text())
    value['units'] = 'millimeters'
    p.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='meters'):
        OverlayCatalog(tmp_path, calibration).frame(10)
