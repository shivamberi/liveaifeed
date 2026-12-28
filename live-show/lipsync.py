"""Moves the lips in a clip to match speech, using the official MuseTalk 1.5 model. talker.py builds on these functions.
Use alone: python lipsync.py clip.mp4 speech.wav out.mp4      The clip loops forward and back if the speech is longer.
"""
import json, math, sys
from pathlib import Path
import av, cv2, librosa, mediapipe as mp, numpy as np, torch
from diffusers import AutoencoderKL, UNet2DConditionModel
from scipy.ndimage import gaussian_filter1d
from transformers import AutoFeatureExtractor, WhisperModel

M, FPS, SIZE, BATCH, DEV, DT = Path(__file__).parent / 'models', 25, 256, 8, 'cuda', torch.float16
JAW = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454]


def load():
    unet = UNet2DConditionModel(**json.loads((M / 'musetalk/musetalk.json').read_text()))
    unet.load_state_dict(torch.load(M / 'musetalk/unet.pth', map_location='cpu', weights_only=True))
    vae = AutoencoderKL.from_pretrained(M / 'sd-vae')
    whisper = WhisperModel.from_pretrained(M / 'whisper')
    return [m.to(DEV, DT).eval() for m in (unet, vae, whisper)]


def features(wav, whisper, n):
    """Speech (16 kHz) as one set of numbers per video frame, for n frames."""
    wav = np.pad(wav, (0, max(0, math.ceil(n / FPS * 16000) + 160 - len(wav))))
    fe, feats = AutoFeatureExtractor.from_pretrained(M / 'whisper'), []
    for i in range(0, len(wav), 480000):
        x = fe(wav[i:i + 480000], return_tensors='pt', sampling_rate=16000).input_features.to(DEV, DT)
        feats.append(torch.stack(whisper.encoder(x, output_hidden_states=True).hidden_states, dim=2))
    f = torch.cat(feats, 1)[:, :math.floor(len(wav) / 16000 * 50)]
    f = torch.cat([torch.zeros_like(f[:, :4]), f, torch.zeros(1, 16, *f.shape[2:], device=DEV, dtype=DT)], 1)
    x = torch.cat([f[:, 2 * i:2 * i + 10] for i in range(n)]).flatten(1, 2)
    pos, div = torch.arange(x.shape[1])[:, None].float(), torch.exp(torch.arange(0, 384, 2).float() * (-math.log(10000.0) / 384))
    pe = torch.zeros(x.shape[1], 384); pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
    return x + pe.to(DEV, DT)


def track(frames):
    """Face points per frame, lightly smoothed. None where the face is out of sight for more than a few frames."""
    T = mp.tasks
    det = T.vision.FaceLandmarker.create_from_options(T.vision.FaceLandmarkerOptions(
        base_options=T.BaseOptions(model_asset_buffer=(M / 'face_landmarker.task').read_bytes()), running_mode=T.vision.RunningMode.IMAGE,
        min_face_detection_confidence=0.3))
    w, out, box = frames[0].shape[1], [], None
    for f in frames:
        # Near the last position, or else where a full-body face is (small, at the top), or else anywhere.
        for x0, y0, s in [box] if box else [(w // 6, 0, int(w * 2 / 3)), (0, 0, max(f.shape[:2]))]:
            crop = np.ascontiguousarray(f[y0:y0 + s, x0:x0 + s])
            r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)).face_landmarks
            if r: break
        p, box = None, None
        if r:
            p = np.array([[l.x * crop.shape[1] + x0, l.y * crop.shape[0] + y0] for l in r[0]])
            c, half = p.mean(0), (p.max(0) - p.min(0)).max() * 1.1
            box = (max(0, int(c[0] - half)), max(0, int(c[1] - half)), int(2 * half))
        out.append(p)
    seen = [i for i, p in enumerate(out) if p is not None]
    if not seen: return out
    near = [min(seen, key=lambda j: abs(j - i)) for i in range(len(out))]
    smooth = gaussian_filter1d(np.array([out[j] for j in near]), 1.0, axis=0)
    return [smooth[i] if abs(near[i] - i) <= 3 else None for i in range(len(out))]


def region(p, W, H):
    """The square the lip model sees, and a soft mask of the lower face inside it."""
    bottom, mid = p[:, 1].max(), p[5, 1]
    x1, y1, x2, y2 = max(0, int(p[:, 0].min())), max(0, int(2 * mid - bottom)), min(W, int(p[:, 0].max())), min(H, int(bottom) + 10)
    top, inset = p[2, 1], 0.08 * (x2 - x1)
    poly = np.array([[p[234, 0] + inset, top], *[q for q in p[JAW] if q[1] > top], [p[454, 0] - inset, top]], np.float32) - [x1, y1]
    mask = np.zeros((y2 - y1, x2 - x1), np.float32)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1.0)
    return (x1, y1, x2, y2), cv2.GaussianBlur(mask, (0, 0), max(1.5, (x2 - x1) * 0.035))[..., None]


LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]


def grain(frame, p, box):
    """Real skin and beard texture of the lower face, without the lips. The lip model smooths it away, so it is added back."""
    x1, y1, x2, y2 = box; w = x2 - x1
    crop = frame[y1:y2, x1:x2].astype(np.float32)
    lips = np.zeros(crop.shape[:2], np.float32)
    cv2.fillConvexPoly(lips, cv2.convexHull(np.round(p[LIPS] - [x1, y1]).astype(np.int32)), 1.0)
    k = max(3, int(w * 0.10)) | 1   # room for the lips to open
    away = 1 - cv2.GaussianBlur(cv2.dilate(lips, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))), (0, 0), max(1.0, w * 0.015))
    return ((crop - cv2.GaussianBlur(crop, (0, 0), max(1.0, w * 0.014))) * away[..., None]).astype(np.float16)


def encode(frames, boxes, vae):
    keep = torch.zeros(1, 1, SIZE, SIZE, device=DEV, dtype=DT); keep[..., :SIZE // 2, :] = 1
    ims = [cv2.resize(f[y1:y2, x1:x2], (SIZE, SIZE), interpolation=cv2.INTER_LANCZOS4) for f, (x1, y1, x2, y2) in zip(frames, boxes)]
    x = torch.from_numpy(np.stack(ims)).to(DEV, DT).permute(0, 3, 1, 2) / 255
    return torch.cat([vae.encode((x * keep) * 2 - 1).latent_dist.mean, vae.encode(x * 2 - 1).latent_dist.mean], 1) * vae.config.scaling_factor


def speak(clip, order, feats, models):
    """New frames of a prepared clip, in the given order, with lips following the speech."""
    unet, vae, _ = models
    for s in range(0, len(order), BATCH):
        part = order[s:s + BATCH]
        out, ks = [clip.frames[i] for i in part], [k for k, i in enumerate(part) if i in clip.lat]
        if ks:
            z = unet(torch.stack([clip.lat[part[k]] for k in ks]), torch.tensor([0], device=DEV), encoder_hidden_states=feats[[s + k for k in ks]]).sample
            y = (vae.decode(z / vae.config.scaling_factor).sample / 2 + 0.5).clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1).cpu().numpy()
        for j, k in enumerate(ks):
            (x1, y1, x2, y2), m = clip.box[part[k]], clip.mask[part[k]]
            f = out[k].copy(); new = cv2.resize(y[j], (x2 - x1, y2 - y1), interpolation=cv2.INTER_AREA)
            f[y1:y2, x1:x2] = ((new + clip.grain[part[k]]) * m + f[y1:y2, x1:x2] * (1 - m)).clip(0, 255).astype(np.uint8); out[k] = f
        yield from out


if __name__ == '__main__':
    import talker
    with torch.inference_mode():
        models, wav = load(), librosa.load(sys.argv[2], sr=48000)[0]
        clip = talker.Clip([f.to_ndarray(format='rgb24') for f in av.open(sys.argv[1]).decode(video=0)], models)
        n, m = int(len(wav) / 48000 * FPS), len(clip.frames)
        order = list(range(m)) + list(range(m - 2, 0, -1))
        frames = speak(clip, [order[i % len(order)] for i in range(n)], features(librosa.resample(wav, orig_sr=48000, target_sr=16000), models[2], n), models)
        print(talker.write(sys.argv[3], frames, n, wav))
