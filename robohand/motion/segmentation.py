"""Official SAM 3 image and SAM 3.1 video backends; no heuristic substitutions."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class Sam3Segmenter:
    def __init__(self, checkpoint, device='cuda:7', confidence=.35):
        import torch
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == 'cuda':
            torch.cuda.set_device(self.device)
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f'SAM 3 checkpoint not found: {checkpoint}')
        # The upstream helper only handles the literal "cuda"; explicitly move to
        # the requested device so inference cannot spill onto a training GPU.
        model = build_sam3_image_model(checkpoint_path=str(checkpoint), load_from_HF=False,
                                      device='cpu', compile=False).to(self.device).eval()
        self.processor = Sam3Processor(model, device=str(self.device), confidence_threshold=confidence)

    def predict(self, rgb, targets, previous=None, camera_key=None):
        from PIL import Image
        torch = self.torch
        context = torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.device.type == 'cuda')
        result = {}
        with torch.inference_mode(), context:
            state = self.processor.set_image(Image.fromarray(rgb))
            for target in targets:
                self.processor.reset_all_prompts(state)
                output = self.processor.set_text_prompt(target['prompt'], state)
                box = target.get('boxes', {}).get(camera_key)
                if box:
                    output = self.processor.add_geometric_prompt(box, True, state)
                masks = output['masks'].detach().cpu().numpy().reshape(-1, *rgb.shape[:2]).astype(bool)
                scores = output['scores'].detach().float().cpu().numpy().ravel()
                if not len(masks):
                    result[target['id']] = {'mask': np.zeros(rgb.shape[:2], bool), 'score': 0., 'instances': 0}
                    continue
                if target.get('multiple', False):
                    selected, score = np.any(masks, axis=0), float(scores.max())
                else:
                    ranking = scores.copy()
                    before = (previous or {}).get(target['id'])
                    if before is not None and before.any():
                        overlap = np.logical_and(masks, before).sum(axis=(1, 2))
                        union = np.logical_or(masks, before).sum(axis=(1, 2))
                        ranking += .5*overlap/np.maximum(union, 1)
                    i = int(ranking.argmax())
                    selected, score = masks[i], float(scores[i])
                result[target['id']] = {'mask': selected, 'score': score, 'instances': len(masks)}
        return result


class Sam31VideoSegmenter:
    def __init__(self, checkpoint, device='cuda:7', confidence=.35):
        import torch
        from sam3.model_builder import build_sam3_multiplex_video_predictor
        if not str(device).startswith('cuda'):
            raise ValueError('Official SAM 3.1 video inference requires CUDA')
        self.torch = torch
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.predictor = build_sam3_multiplex_video_predictor(
            checkpoint_path=str(checkpoint), use_fa3=False, use_rope_real=True,
            compile=False, warm_up=False, async_loading_frames=False,
            default_output_prob_thresh=confidence, max_num_objects=16)
        # The pinned upstream base predictor passes this legacy argument to the
        # multiplex model, whose init_state signature no longer accepts it.
        import inspect
        initialize = self.predictor.model.init_state
        if 'offload_state_to_cpu' not in inspect.signature(initialize).parameters:
            def initialize_compatible(**kwargs):
                kwargs.pop('offload_state_to_cpu', None)
                return initialize(**kwargs)
            self.predictor.model.init_state = initialize_compatible

    def track_points(self, directory, prompts, count, threshold=.2):
        """Track one instance with normalized positive and negative point prompts."""
        torch = self.torch
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            response = self.predictor.handle_request({'type': 'start_session', 'resource_path': str(directory),
                                                      'offload_video_to_cpu': True})
            session_id = response['session_id']
            try:
                for sample, (points, labels) in sorted(prompts.items()):
                    self.predictor.handle_request({'type': 'add_prompt', 'session_id': session_id,
                        'frame_index': sample, 'points': points, 'point_labels': labels, 'obj_id': 1,
                        'output_prob_thresh': threshold})
                # The pinned multiplex predictor merges propagated masks with its frame cache.
                # Point-only sessions only populate that cache on prompted frames.
                state = self.predictor._get_session(session_id)['state']
                if 'cached_frame_outputs' in state:
                    for frame in range(count):
                        state['cached_frame_outputs'].setdefault(frame, {})
                stream = self.predictor.handle_stream_request({'type': 'propagate_in_video',
                    'session_id': session_id, 'propagation_direction': 'forward', 'start_frame_index': 0,
                    'max_frame_num_to_track': count, 'output_prob_thresh': threshold})
                for response in stream:
                    output = response['outputs']
                    for obj_id, mask in zip(output['out_obj_ids'], output['out_binary_masks']):
                        if obj_id == 1:
                            yield response['frame_index'], np.asarray(mask, dtype=bool)
            finally:
                self.predictor.handle_request({'type': 'close_session', 'session_id': session_id})

    def video(self, directory, target, count, camera_key=None):
        """Yield (sample index, mask, score); the caller preserves original frame IDs."""
        torch = self.torch
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            response = self.predictor.handle_request({'type': 'start_session', 'resource_path': str(directory),
                                                      'offload_video_to_cpu': True})
            session_id = response['session_id']
            try:
                prompt = {'type': 'add_prompt', 'session_id': session_id, 'frame_index': 0, 'text': target['prompt']}
                box = target.get('boxes', {}).get(camera_key)
                if box:
                    cx, cy, width, height = box
                    prompt.update(bounding_boxes=[[cx-width/2, cy-height/2, width, height]], bounding_box_labels=[1])
                self.predictor.handle_request(prompt)
                selected_id = None
                stream = self.predictor.handle_stream_request({'type': 'propagate_in_video',
                    'session_id': session_id, 'propagation_direction': 'forward', 'start_frame_index': 0,
                    'max_frame_num_to_track': count})
                for response in stream:
                    output = response['outputs']
                    masks = np.asarray(output['out_binary_masks'], dtype=bool)
                    ids = np.asarray(output['out_obj_ids']).ravel()
                    scores = np.asarray(output.get('out_probs', np.ones(len(ids)))).ravel()
                    if not len(ids):
                        yield response['frame_index'], None, 0.
                        continue
                    if target.get('multiple', False):
                        mask, score = masks.any(axis=0), float(scores.max())
                    else:
                        if selected_id is None:
                            selected_id = ids[int(scores.argmax())]
                        indices = np.flatnonzero(ids == selected_id)
                        if not len(indices):
                            yield response['frame_index'], None, 0.
                            continue
                        i = int(indices[0])
                        mask, score = masks[i], float(scores[i])
                    yield response['frame_index'], mask, score
            finally:
                self.predictor.handle_request({'type': 'close_session', 'session_id': session_id})
