"""Cuts filmed footage into even 25 fps frames for face_live.py, and finds the moment with the most relaxed, closed mouth.
Use: python footage.py video.mp4 from_seconds to_seconds out.npy calm.npy
"""
import sys
import av, numpy as np
import lipsync as L


def read(path, a, b, fps=25):
    c = av.open(path); v = c.streams.video[0]; v.thread_type = 'AUTO'; c.seek(int(max(0, a - 1) * 1e6)); out, last, k = [], None, 0
    for f in c.decode(v):
        t = float(f.time)
        while last is not None and a + k / fps <= t:
            if a + k / fps >= b: return np.stack(out)
            use = f if t - (a + k / fps) < (a + k / fps) - float(last.time) else last
            out.append(np.rot90(use.to_ndarray(format='rgb24'), (use.rotation // 90) % 4).copy()); k += 1
        last = f
    return np.stack(out)


if __name__ == '__main__':
    src, a, b, out, calm = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), *sys.argv[4:6]
    fr = read(src, a, b); P = L.track(list(fr)); ok = [i for i, p in enumerate(P) if p is not None]
    size = np.array([np.ptp(P[i][:, 0]) for i in ok]); gap = np.array([abs(P[i][14, 1] - P[i][13, 1]) / np.ptp(P[i][:, 1]) for i in ok])
    turn = np.array([abs((P[i][4, 0] - P[i][234, 0]) / np.ptp(P[i][:, 0]) - 0.5) for i in ok])
    wide = np.array([np.linalg.norm(P[i][61] - P[i][291]) / np.ptp(P[i][:, 0]) for i in ok])
    score = gap * 10 + turn * 2 + abs(wide - np.median(wide)) * 3
    j = int(np.convolve(score, np.ones(5) / 5, 'same')[2:-2].argmin()) + 2
    np.save(out, fr); np.save(calm, fr[ok[j]][None])
    print(f'{len(fr)} frames {fr.shape[2]}x{fr.shape[1]} | face found in {len(ok)} | face width {np.median(size):.0f} px | calm frame at {a + ok[j] / 25:.1f}s, mouth open {gap[j]:.3f}')
