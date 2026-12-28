"""Follows the top (and the whole person) through the filmed video with SAM 2.1, so the top can be shown in other colours.
Use: python shirt.py show/gym.json <name>   For every name in film.track. Saves clips/<show>_<name>.npy: one soft outline per frame.
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from footage import read

HERE = Path(__file__).parent


def track(frames, points, back):
    """points: [[x, y, 1 = part of it or 0 = not], ...] on the first frame, or on the last one when following backwards."""
    from transformers import Sam2VideoModel, Sam2VideoProcessor
    src = str(HERE / 'models/sam2'); model = Sam2VideoModel.from_pretrained(src, dtype=torch.float16).cuda().eval(); proc = Sam2VideoProcessor.from_pretrained(src)
    out, ids, t = np.zeros((len(frames), *frames[0].shape[:2]), np.uint8), list(range(len(frames)))[::-1 if back else 1], time.time()
    s = proc.init_video_session(inference_device='cuda', inference_state_device='cuda', video_storage_device='cpu', max_vision_features_cache_size=1, dtype=torch.float16)
    for k, i in enumerate(ids):
        x = proc(images=frames[i], device='cuda', return_tensors='pt')
        if k == 0: proc.add_inputs_to_inference_session(inference_session=s, frame_idx=0, obj_ids=1, input_points=[[[p[:2] for p in points]]], input_labels=[[[p[2] for p in points]]], original_size=x.original_sizes[0])
        y = model(inference_session=s, frame=x.pixel_values[0].half())
        # Only the last few frames matter for following it, so older ones make room.
        if s.processed_frames: s.processed_frames.pop(k - 1, None)
        for o in s.output_dict_per_obj.values(): o['non_cond_frame_outputs'].pop(k - 20, None)
        m = proc.post_process_masks([y.pred_masks], original_sizes=x.original_sizes, binarize=False)[0]
        out[i] = (torch.sigmoid(m[0, 0].float()) * 255).byte().cpu().numpy()
        if k % 100 == 99: print(k + 1, f'{(k + 1) / (time.time() - t):.1f} a second', f'{torch.cuda.max_memory_reserved() / 1e9:.1f} GB', flush=True)
    return out


if __name__ == '__main__':
    show, name = Path(sys.argv[1]), sys.argv[2]; f = json.loads(show.read_text(encoding='utf8'))['film']; j = f['track'][name]
    a, b = j['frames']; fr = read(str(HERE / f['file']), a / 25, b / 25)
    with torch.inference_mode(): m = track(fr, j['points'], j.get('back', False))
    np.save(HERE / f'clips/{show.stem}_{name}.npy', m); print('saved', m.shape)
