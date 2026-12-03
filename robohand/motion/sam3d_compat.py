"""Lightweight tensor validation for the upstream FlexiCubes implementation.

Only shape checking is needed from Kaolin by the mesh-only inference path.
The geometry algorithm itself remains the official SAM 3D implementation.
"""
def check_tensor(tensor, shape=None, dtype=None, device=None, throw=True):
    import torch
    valid = isinstance(tensor, torch.Tensor)
    if valid and shape is not None:
        valid = tensor.ndim == len(shape) and all(n is None or n == actual for n, actual in zip(shape, tensor.shape))
    if valid and dtype is not None:
        valid = tensor.dtype == dtype
    if valid and device is not None:
        valid = tensor.device == torch.device(device)
    if not valid and throw:
        raise ValueError(f'Invalid tensor: expected shape={shape}, dtype={dtype}, device={device}')
    return valid
