"""Download the verified assets used by the multiview motion configs."""
import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlretrieve

from .fetch_checkpoint import fetch


SAM3D_REVISION = '2e73555018d2741ccd486e56c24fac41155a1dc6'
SAM3D_MODELS = ('ss_decoder', 'ss_generator', 'slat_decoder_gs', 'slat_decoder_gs_4',
                'slat_decoder_mesh', 'slat_generator')
LANDMARKER = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
LANDMARKER_SHA = 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def hand_assets(models):
    import torch
    from fah.api import fetch_mhr_model
    from fah.mhr_fit import build_asset

    detector = models/'mediapipe/hand_landmarker.task'
    if not detector.exists() or digest(detector) != LANDMARKER_SHA:
        detector.parent.mkdir(parents=True, exist_ok=True)
        temporary = detector.with_suffix('.download')
        urlretrieve(LANDMARKER, temporary)
        if digest(temporary) != LANDMARKER_SHA:
            raise RuntimeError('MediaPipe model checksum mismatch')
        temporary.replace(detector)

    output = models/'mhr/hand_asset.pt'
    if output.is_file():
        return
    model_path = models/'mhr/assets/mhr_model.pt'
    model_path.parent.mkdir(parents=True, exist_ok=True)
    fetch_mhr_model(str(model_path))
    fah_path = fetch('noahcao/FAH', 'fah-s/model.pt', models/'fah/fah-s/model.pt')
    state = torch.load(fah_path, map_location='cpu', weights_only=True)['trainable']
    prefix = 'model.head_pose_hand.'
    buffers = {key[len(prefix):]: value for key, value in state.items()
               if key.startswith(prefix) and '.' not in key[len(prefix):]}
    rig = torch.jit.load(str(model_path), map_location='cpu')
    asset = build_asset(SimpleNamespace(**buffers, num_shape_comps=45, mhr=rig))
    temporary = output.with_suffix('.tmp')
    torch.save(asset, temporary)
    temporary.replace(output)


def object_assets(models):
    from huggingface_hub import hf_hub_download

    repo = 'facebook/sam-3d-objects'
    root = models/'sam3d'
    configs = ('pipeline', 'ss_encoder', 'slat_encoder', *SAM3D_MODELS)
    for name in configs:
        hf_hub_download(repo, f'checkpoints/{name}.yaml', revision=SAM3D_REVISION,
                        local_dir=root, token=True)
    for name in SAM3D_MODELS:
        filename = f'checkpoints/{name}.ckpt'
        fetch(repo, filename, root/filename, revision=SAM3D_REVISION)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=('sam3', 'sam3.1', 'sam3d', 'hands', 'all'))
    parser.add_argument('--root', type=Path, default=Path('data/models'))
    args = parser.parse_args()
    if args.model in ('sam3', 'all'):
        fetch('facebook/sam3', 'sam3.pt', args.root/'sam3/sam3.pt')
    if args.model in ('sam3.1', 'all'):
        fetch('facebook/sam3.1', 'sam3.1_multiplex.pt', args.root/'sam3.1/sam3.1_multiplex.pt')
    if args.model in ('sam3d', 'all'):
        object_assets(args.root)
    if args.model in ('hands', 'all'):
        hand_assets(args.root)


if __name__ == '__main__':
    main()
