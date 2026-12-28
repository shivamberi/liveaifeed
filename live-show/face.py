"""Moves the whole face (head, brows, eyes, cheeks, jaw, lips) from speech, using the official Ditto model on real footage.
Use: python face.py clip.npy|clip.mp4 speech.wav out.mp4 [steps] [real-eyes] [real-head] [keep-real] [calm=calm.npy]
vendor/ditto stays untouched; the small stand-ins below replace packages it only needs for reading and writing files.
"""
import sys, time, types
from pathlib import Path
import cv2, numpy as np, torch

ROOT = Path(__file__).parent
M = ROOT / 'models/ditto'


class _Sim:
    """The four uses Ditto makes of skimage's SimilarityTransform."""
    def __init__(self, scale=1.0, rotation=0.0, translation=(0, 0), params=None):
        c, s = scale * np.cos(rotation), scale * np.sin(rotation)
        self.params = np.array([[c, -s, translation[0]], [s, c, translation[1]], [0, 0, 1]], np.float64) if params is None else params
    def __add__(self, o): return _Sim(params=o.params @ self.params)


def _module(name, **kw):
    m = types.ModuleType(name); m.__dict__.update(kw); sys.modules[name] = m; return m


def _blend(mask, new, old, out):
    m = mask[..., None]; out[:] = (m * new + (1 - m) * old).clip(0, 255)


sys.path.insert(0, str(ROOT / 'vendor/ditto'))
_module('filetype'); _module('imageio')
_module('skimage', transform=_module('skimage.transform', SimilarityTransform=_Sim))
import core.utils  # noqa: E402
_module('core.utils.blend', blend_images_cy=_blend)
from core.aux_models.modules import landmark478 as _l478  # noqa: E402
from mediapipe.tasks.python import BaseOptions, vision  # noqa: E402


def _init(self, task_path):   # reads the file itself: MediaPipe mishandles Windows paths
    self.detector = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=Path(task_path).read_bytes()), output_face_blendshapes=True, num_faces=1))


_l478.Landmark478.__init__ = _init
import stream_pipeline_offline as sp  # noqa: E402
from core.atomic_components import avatar_registrar as _reg  # noqa: E402

_reg.load_source_frames = lambda frames, max_dim=-1, n_frames=-1: (frames[:n_frames] if n_frames > 0 else frames, False)
ALL = ('exp', 'pitch', 'yaw', 'roll', 't')


class Face:
    def __init__(self):
        self.sdk = sp.StreamSDK(str(M / 'ditto_cfg/v0.4_hubert_cfg_pytorch.pkl'), str(M / 'ditto_pytorch'))
        self.times = {}
        for part in ('warp_f3d', 'decode_f3d', 'putback', 'audio2motion', 'avatar_registrar'):
            self._timed(part)

    def _timed(self, part):
        f, box = getattr(self.sdk, part), self.times
        class T:
            def __call__(s, *a, **k):
                t = time.time(); r = f(*a, **k); box[part] = box.get(part, 0) + time.time() - t; return r
            def __getattr__(s, n): return getattr(f, n)
        setattr(self.sdk, part, T())

    def speak(self, frames, wav16, steps=25, real_eyes=False, seed=7, real_head=False, calm=None):
        """Frames for the whole speech (16 kHz), 25 a second.
        real_head: for footage where you already talk. Keeps the filmed head movement and replaces the expression completely,
        so the filmed mouth does not show through.
        calm: a frame with a relaxed, closed mouth, used as the starting expression."""
        np.random.seed(seed); torch.manual_seed(seed); self.times.clear()
        got = []
        sp.VideoWriterByImageIO = lambda path: type('W', (), {'__call__': lambda s, f, fmt='rgb': got.append(f), 'close': lambda s: None})()
        n, d = int(np.ceil(len(wav16) / 16000 * 25)), self.sdk
        info = d.avatar_registrar([calm]) if calm is not None else None
        d.setup(frames, 'unused', ch_info=info, sampling_timesteps=steps, use_d_keys=ALL[:1] if real_head else ALL, relative_d=not real_head, drive_eye=not real_eyes, template_n_frames=min(n, len(frames)))
        # Ditto otherwise keeps brows, cheeks and jaw points as they were filmed.
        eye = np.zeros((21, 3), np.float32); eye[[11, 13, 15, 16, 18]] = 1; eye = eye.reshape(1, -1)
        d.motion_stitch.fix_exp_a1 = 1 - eye if real_eyes else np.ones_like(eye)
        d.motion_stitch.fix_exp_a2 = eye if real_eyes else np.zeros_like(eye)
        d.setup_Nd(n)
        if calm is not None:   # expression = the relaxed face + what the speech changes
            d.motion_stitch.use_d_keys, d.motion_stitch.scale_ratio = ('exp',), 1
            rest, plain = info['x_s_info_lst'][0]['exp'], type(f := d.audio2motion).__getattr__(f, 'cvt_fmt')
            def cvt(seq):
                out = plain(seq); first = out[0]['exp'].copy()
                for x in out: x['exp'] = x['exp'] - first + rest
                return out
            f.cvt_fmt = cvt
        elif 'cvt_fmt' in d.audio2motion.__dict__: del d.audio2motion.cvt_fmt
        t = time.time(); feat = d.wav2feat.wav2feat(wav16, sr=16000); self.times['listen'] = time.time() - t
        t = time.time(); d.audio2motion_queue.put(feat); d.close(); self.times['draw, all together'] = time.time() - t
        return got[:n]


def lower(f, p):
    """For one filmed frame and its face points: a soft mask of the lower face, the filmed skin texture to add, and their box."""
    import lipsync as L
    H, W = f.shape[:2]; w = np.ptp(p[:, 0]); up = p[10] - p[152]; up /= np.linalg.norm(up); mid = p[L.JAW].mean(0)
    jaw = p[L.JAW] + (p[L.JAW] - mid) * 0.14                       # room for the jaw to drop
    top = [p[454] - up * 0.16 * w, p[280] - up * 0.05 * w, p[4] + up * 0.02 * w, p[50] - up * 0.05 * w, p[234] - up * 0.16 * w]
    jaw = np.array([q for q in jaw if (q - p[4]) @ up < -0.02 * w])
    m = np.zeros((H, W), np.float32); cv2.fillPoly(m, [np.round(np.vstack([jaw, top])).astype(np.int32)], 1.0)
    m = cv2.GaussianBlur(m, (0, 0), w * 0.035)
    # Texture only on open skin: not on the jaw line, the nose or strong edges, which move and would show double.
    skin = np.zeros((H, W), np.float32); inner = mid + (p[L.JAW] - mid) * 0.86
    inner = np.array([q for q in inner if (q - p[2]) @ up < -0.03 * w])
    cv2.fillPoly(skin, [np.round(inner).astype(np.int32)], 1.0)
    skin = cv2.GaussianBlur(skin, (0, 0), w * 0.03)
    ys, xs = np.where(m > 0.004); box = x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    return m[y1:y2, x1:x2, None], np.clip(L.grain(f, p, box), -14, 14).astype(np.float32) * skin[y1:y2, x1:x2, None], box


def keep_real(real, new):
    """Filmed pixels for hair, forehead, eyes and glasses; generated pixels for the lower face, with the filmed skin texture on top.
    Only for real_head, where the head sits in the same place in both."""
    import lipsync as L
    out = []
    for f, g, p in zip(real, new, L.track(real)):
        if p is not None:
            m, add, (x1, y1, x2, y2) = lower(f, p); h = f.copy()
            h[y1:y2, x1:x2] = ((g[y1:y2, x1:x2] + add) * m + f[y1:y2, x1:x2] * (1 - m)).clip(0, 255).astype(np.uint8); g = h
        out.append(g)
    return out


if __name__ == '__main__':
    import av, librosa, talker
    src, speech, out = sys.argv[1:4]; steps = int(sys.argv[4]) if len(sys.argv) > 4 else 25
    frames = list(np.load(src)) if src.endswith('.npy') else [f.to_ndarray(format='rgb24') for f in av.open(src).decode(video=0)]
    wav = librosa.load(speech, sr=48000)[0]
    t = time.time(); face = Face(); print('loaded in %.1fs' % (time.time() - t))
    new = face.speak(frames, librosa.resample(wav, orig_sr=48000, target_sr=16000), steps, 'real-eyes' in sys.argv, real_head='real-head' in sys.argv,
                     calm=np.load(next(a for a in sys.argv if a.startswith('calm='))[5:])[0] if any(a.startswith('calm=') for a in sys.argv) else None)
    if 'keep-real' in sys.argv: new = keep_real([frames[min(i, len(frames) - 1)] for i in range(len(new))], new)
    talker.write(out, iter(new), len(new), wav)
    print(len(new), 'frames |', ' | '.join(f'{k} {v:.1f}s' for k, v in face.times.items()), '| peak GPU %.1f GB' % (torch.cuda.max_memory_reserved() / 1e9))
