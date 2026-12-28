"""Joins a built show into one video file. Use: python record.py navy out.mp4"""
import json, sys
from fractions import Fraction
from pathlib import Path
import av, numpy as np
C = Path(__file__).parent / 'clips'
key, out = sys.argv[1:3]
beats = json.loads((C / f'{key}_show.json').read_text())['beats']
o = av.open(out, 'w', options={'movflags': '+faststart'}); v = a = None; n = pts = 0
for b in beats:
    with av.open(str(C / b['file'])) as c:
        if v is None:
            s = c.streams.video[0]; v = o.add_stream('libx264', rate=25); v.width, v.height, v.pix_fmt, v.options = s.width, s.height, 'yuv420p', {'crf': '20', 'preset': 'veryfast'}
            a = o.add_stream('aac', rate=48000, layout='mono', bit_rate=160000)
        count = 0
        for f in c.decode(video=0): f.pts, f.time_base, f.pict_type = n, Fraction(1, 25), 0; n += 1; count += 1; [o.mux(p) for p in v.encode(f)]
    with av.open(str(C / b['file'])) as c: w = np.concatenate([f.to_ndarray().ravel() for f in c.decode(audio=0)])
    w = np.pad(w, (0, max(0, count * 1920 - len(w))))[:count * 1920].astype(np.float32)
    for k in range(0, len(w), 960):
        f = av.AudioFrame.from_ndarray(np.ascontiguousarray(w[None, k:k + 960]), format='fltp', layout='mono'); f.sample_rate, f.pts, f.time_base = 48000, pts, Fraction(1, 48000); pts += 960
        [o.mux(p) for p in a.encode(f)]
[o.mux(p) for p in v.encode()]; [o.mux(p) for p in a.encode()]; o.close()
print(f'{n / 25:.0f}s, sound {pts / 48000:.0f}s')
