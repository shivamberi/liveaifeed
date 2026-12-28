"""Turns a raw clip into feed clips that start and end on the same pose, so any clip can follow any other.
Use: python prepare.py idle|action raw.mp4 out_prefix      Prints a JSON list of {file, seconds}.
"""
import json, sys
import av, cv2, numpy as np

kind, raw, prefix = sys.argv[1:4]
FPS, MORPH = 24, 12
frames = [f.to_ndarray(format='rgb24') for f in av.open(raw).decode(video=0)]


def small(f):
    return cv2.resize(f, (120, 208), interpolation=cv2.INTER_AREA).astype(np.int16)


def morph(a, b, n):
    """Moves a into b along the optical flow instead of cross-fading, which would show two bodies."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ga, gb = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (a, b))
    ab, ba = dis.calc(ga, gb, None), dis.calc(gb, ga, None)
    h, w = ga.shape
    grid = np.dstack(np.meshgrid(np.arange(w), np.arange(h))).astype(np.float32)
    out = []
    for i in range(1, n + 1):
        t = i / (n + 1)
        t = t * t * (3 - 2 * t)
        wa = cv2.remap(a, grid - t * ab, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        wb = cv2.remap(b, grid - (1 - t) * ba, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out.append(cv2.addWeighted(wa, 1 - t, wb, t, 0))
    return out


def save(clip, path):
    c = av.open(path, 'w', options={'movflags': '+faststart'})
    s = c.add_stream('libx264', rate=FPS)
    s.height, s.width = clip[0].shape[:2]
    s.pix_fmt, s.options = 'yuv420p', {'crf': '18', 'preset': 'fast'}
    for f in clip:
        for p in s.encode(av.VideoFrame.from_ndarray(f, format='rgb24')):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()
    return {'file': path.replace('\\', '/').split('/')[-1], 'seconds': len(clip) / FPS}


made = []
if kind == 'idle':
    # Forward then backward always returns to the first frame. Short loops keep reactions quick.
    for n in (30, 48, len(frames) - 1):
        made.append(save(frames[:n + 1] + frames[n - 1:0:-1], f'{prefix}_{n}.mp4'))
else:
    first, start = small(frames[0]), int(len(frames) * 0.6)
    gaps = [float(np.abs(small(f) - first).mean()) for f in frames[start:]]
    end = start + int(np.argmin(gaps))
    made.append(save(frames[:end + 1] + morph(frames[end], frames[0], MORPH), f'{prefix}.mp4') | {'gap': round(min(gaps), 1)})
print(json.dumps(made))
