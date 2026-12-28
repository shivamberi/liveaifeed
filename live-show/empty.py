"""Makes the view of the gym without anyone in it, from the moments when each part of it was visible. Use: python empty.py show/gym.json
Needs person_a to person_d from shirt.py. Saves clips/<show>_empty.npy.
"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from footage import read

HERE = Path(__file__).parent


def seen(frames, masks, grow):
    """The usual colour of every point while nobody stood in front of it, and where that was known."""
    free = np.array([cv2.dilate(m, np.ones((grow, grow), np.uint8)) < 20 for m in masks]); out, n = np.zeros((*free.shape[1:], 3), np.float32), free.sum(0)
    for y in range(0, len(out), 64):
        q = frames[:, y:y + 64].astype(np.float32); q[~free[:, y:y + 64]] = np.nan; out[y:y + 64] = np.nan_to_num(np.nanmedian(q, 0))
    return out, n > 2


def bridge(img, hole, axis, keep=None):
    """Fills gaps in straight lines along one direction. keep: 1 uses only the far side of the gap."""
    a, h = (img, hole) if axis == 1 else (img.swapaxes(0, 1), hole.T); a = a.copy()
    for r in np.where(h.any(1))[0]:
        ids = np.where(h[r])[0]
        for g in np.split(ids, np.where(np.diff(ids) > 1)[0] + 1):
            l, e = g[0] - 1, g[-1] + 1; L = a[r, max(0, l - 5):l + 1].mean(0) if l >= 0 else None; R = a[r, e:e + 6].mean(0) if e < a.shape[1] else None
            if keep or L is None: L = R
            if R is None: R = L
            w = ((g - l) / (e - l))[:, None]; a[r, g] = L * (1 - w) + R * w
    return a if axis == 1 else a.swapaxes(0, 1)


if __name__ == '__main__':
    show = Path(sys.argv[1]); f = json.loads(show.read_text(encoding='utf8'))['film']; e = f['empty']; load = lambda n: np.load(HERE / f'clips/{show.stem}_{n}.npy'); src = str(HERE / f['file'])
    a, b, c, d = (load('person_' + k) for k in 'abcd'); near, far = np.concatenate([a[:50], b]), np.concatenate([c[:101], d])
    A, ka = seen(read(src, 23, 28), near, 17); B, kb = seen(read(src, 699 / 25, 915 / 25)[:len(far)], far, 17)
    # The bench was moved between the two, so the first stretch leads and the second only fills its gaps.
    ka = cv2.erode(ka.astype(np.uint8), np.ones((9, 9))) > 0; ring = (cv2.dilate((~ka).astype(np.uint8), np.ones((41, 41))) > 0) & ka & kb; B *= np.median(A[ring] / np.maximum(B[ring], 1), 0)
    w = cv2.GaussianBlur((~ka).astype(np.float32), (0, 0), 4)[..., None]; w = np.where((~ka)[..., None], 1, w); out = np.where(kb[..., None], A * (1 - w) + B * w, A)
    hole = cv2.dilate((~ka & ~kb).astype(np.uint8), np.ones((7, 7))) > 0; print('never visible: %.1f%%' % (100 * hole.mean()), 'box', *(int(v) for q in np.where(hole)[::-1] for v in (q.min(), q.max())))
    y, fill = e['ledge'], out.copy(); up, low = hole.copy(), hole.copy(); up[y:] = False; low[:y] = False
    fill = bridge(bridge(fill, up, 0), low, 1, 1); s = cv2.GaussianBlur(fill, (0, 0), 1.5); fill[hole] = (s + np.random.default_rng(1).normal(0, 1.6, (*hole.shape, 1)))[hole]
    # The floor is plain: even out what the two stretches left behind.
    floor = ~ka; floor[:y + 110] = False; g = cv2.GaussianBlur(bridge(fill, floor, 1), (0, 0), sigmaX=2, sigmaY=30); soft = cv2.GaussianBlur(floor.astype(np.float32), (0, 0), 3)[..., None]
    fill = fill * (1 - soft) + (g + np.random.default_rng(2).normal(0, 1.6, (*hole.shape, 1))) * soft
    np.save(HERE / f'clips/{show.stem}_empty.npy', fill.clip(0, 255).astype(np.uint8)); cv2.imwrite(sys.argv[2], fill[..., ::-1]) if len(sys.argv) > 2 else None
