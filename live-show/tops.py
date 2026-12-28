"""Shows the filmed top in other colours. The filmed folds, light, hands and face stay; only the cloth colour and the print change.
Use: python tops.py show/gym.json   Needs the outlines from shirt.py. Saves clips/<show>_tops.pkl. Colours are in the show file under "tops".
"""
import json, pickle, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
from footage import read

HERE = Path(__file__).parent
EL = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
CURVE = ((np.arange(256) / 255) ** 2.2).astype(np.float32)
BACK = (np.clip(np.arange(4097) / 4096, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


def outline(frame, m, reach=6):
    """Moves the soft outline onto the real edge of the cloth. reach: how far cloth-coloured edges near the hem may be added.
    Returns the box it lies in and the outline inside it."""
    ys, xs = np.where(m > 60)
    if len(xs) < 500: return None
    h, w = m.shape; e = reach + 12; x1, x2, y1, y2 = max(0, xs.min() - e), min(w, xs.max() + e + 1), max(0, ys.min() - e), min(h, ys.max() + e + 1)
    f, core = frame[y1:y2, x1:x2], (m[y1:y2, x1:x2] > 127).astype(np.uint8); L, a, b = (q.astype(np.int16) for q in cv2.split(cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), .8), cv2.COLOR_RGB2LAB)))
    cloth = ((L > 96) & (a < 137) & (b > 122) & (b < 147) & (b - 128 < (L - 60) * .2)).astype(np.uint8)
    inside = cv2.erode(core, EL(9)); grown = core.copy()
    hem = np.zeros_like(core); hem[int(.76 * (ys.max() - ys.min())) + ys.min() - y1:] = 1   # near the shoulders the window frames have the same colour
    for k in range((reach + 2) // 3): grown = grown | (cv2.dilate(grown, EL(7)) & cloth & (hem if k > 1 else 1))
    grown = cv2.morphologyEx(cv2.morphologyEx(grown, cv2.MORPH_OPEN, EL(5)) | inside, cv2.MORPH_CLOSE, EL(7))
    return x1, y1, x2, y2, np.clip((cv2.GaussianBlur(cv2.dilate(grown, EL(3)).astype(np.float32), (0, 0), 1.2) - .08) / .84, 0, 1)


def dress(frame, o, ink, cloth, printed, ref):
    """The part of the frame inside the outline's box, in the new colour. ink: how much print covers each point."""
    x1, y1, x2, y2, m = o; x = CURVE[frame[y1:y2, x1:x2]]; Y = x @ np.float32([.2126, .7152, .0722])
    k = ink[..., None]; shade = np.clip(Y / np.maximum(1 - .66 * ink, .3) / ref, 0, 1.5)[..., None]
    new = np.float32(cloth) ** 2.2 * shade ** 1.15; new += .012 * np.clip(shade - .8, 0, 1)
    new = new * (1 - k) + np.float32(printed) ** 2.2 * shade * k
    return BACK[(np.clip(x * (1 - m[..., None]) + new * m[..., None], 0, 1) * 4096).astype(np.int32)]


def darker(frame, o):
    """How much darker each point is than the cloth around it: print, and also deep folds."""
    x1, y1, x2, y2, m = o; Y = CURVE[frame[y1:y2, x1:x2]] @ np.float32([.2126, .7152, .0722]); small = lambda q: cv2.resize(q, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    base = cv2.GaussianBlur(small(Y * m), (0, 0), 7.5) / np.maximum(cv2.GaussianBlur(small(m), (0, 0), 7.5), 1e-3)
    return np.clip((.80 - Y / np.maximum(cv2.resize(base, (m.shape[1], m.shape[0])), 1e-3)) / .26, 0, 1)


class Print:
    """The print on the chest: cut out of one clear frame, then found again in every other frame."""
    def __init__(self, frame, o, boxes):
        x1, y1, x2, y2, m = o; self.shape = np.zeros(frame.shape[:2], np.float32); d = np.zeros_like(self.shape); d[y1:y2, x1:x2] = darker(frame, o)
        for a, b, c, e in boxes: self.shape[b:e, a:c] = d[b:e, a:c]
        self.sift = cv2.SIFT_create(4000, contrastThreshold=.01); near = (cv2.dilate(self.shape, EL(25)) > .3).astype(np.uint8)
        self.k, self.d = self.sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), near); self.H, self.match = np.eye(3), cv2.BFMatcher()

    def find(self, frame, o):
        """Where the print is now (a 3x3 matrix) and how many points agree."""
        x1, y1, x2, y2, m = o; k, d = self.sift.detectAndCompute(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY), (m > .5).astype(np.uint8))
        if d is None or len(k) < 8: return None, 0
        g = [p[0] for p in self.match.knnMatch(self.d, d, k=2) if len(p) == 2 and p[0].distance < .8 * p[1].distance]
        if len(g) < 8: return None, 0
        H, ok = cv2.findHomography(np.float32([self.k[q.queryIdx].pt for q in g]), np.float32([k[q.trainIdx].pt for q in g]) + np.float32([x1, y1]), cv2.USAC_MAGSAC, 5)
        return H, 0 if H is None else int(ok.sum())

    def ink(self, frame, o, H):
        """How much print covers each point inside the box. Folds elsewhere on the top stay folds."""
        x1, y1, x2, y2, m = o; M = np.float64([[1, 0, -x1], [0, 1, -y1], [0, 0, 1]]) @ H
        gate = cv2.GaussianBlur(cv2.dilate(cv2.warpPerspective(self.shape, M, (x2 - x1, y2 - y1)), EL(9)), (0, 0), 1.5); return darker(frame, o) * np.clip(gate * 1.3, 0, 1) * m


def carry(frames, good, inks, outlines, ids):
    """Follows the print through frames where it can't be matched, moving it along with the picture from the last frame that worked."""
    dis, g = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM), lambda i: cv2.resize(cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    def full(i, q): x = np.zeros(frames[i].shape[:2], np.float32); x1, y1, x2, y2, _ = outlines[i]; x[y1:y2, x1:x2] = q; return cv2.resize(x, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    now, at, out = full(good, inks[good]), good, {}; grid = np.dstack(np.meshgrid(np.arange(now.shape[1]), np.arange(now.shape[0]))).astype(np.float32)
    for i in ids:
        gate = cv2.remap(now, grid + dis.calc(g(i), g(at), None), None, cv2.INTER_LINEAR); x1, y1, x2, y2, m = outlines[i]
        big = cv2.resize(cv2.GaussianBlur(cv2.dilate(gate, EL(3)), (0, 0), .7), (frames[i].shape[1], frames[i].shape[0]))[y1:y2, x1:x2]
        out[i] = darker(frames[i], outlines[i]) * np.clip(big * 1.3, 0, 1) * m; at, now = i, gate   # only moved along, never widened, or folds would slowly turn into print
    return out


def study(show):
    """Works out, once, where the cloth and the print are in every filmed frame."""
    cv2.setNumThreads(1); f, key = json.loads(Path(show).read_text(encoding='utf8'))['film'], Path(show).stem; p = f['print']; n = f['track']['shirt_b']['frames'][1]
    m = np.concatenate([np.load(HERE / f'clips/{key}_shirt_a.npy')[:f['track']['shirt_b']['frames'][0]], np.load(HERE / f'clips/{key}_shirt_b.npy')]); fr = read(str(HERE / f['file']), 0, n / 25)
    seated = lambda i: p['seated'][0] <= i < p['seated'][1]
    with ThreadPoolExecutor(12) as pool:
        O = list(pool.map(lambda i: outline(fr[i], m[i], 36 if seated(i) else 6), range(n))); P = Print(fr[p['from']], O[p['from']], p['boxes']); found = list(pool.map(lambda i: P.find(fr[i], O[i]), range(n)))
        # A match counts when enough points agree and the print hasn't jumped compared with its neighbours.
        at = np.array([np.full(2, np.nan) if h is None else cv2.perspectiveTransform(np.float32([[[340, 870]]]), h)[0, 0] for h, _ in found]); ok = np.array([c >= 25 for _, c in found])
        for a, b in p['pulled']: ok[a:b] = False   # the cloth is bunched up here, so a flat match is wrong
        for i in np.where(ok)[0]:
            near = [at[j] for j in range(max(0, i - 3), min(n, i + 4)) if ok[j]]
            if np.linalg.norm(at[i] - np.median(near, 0)) > 40: ok[i] = False
        ink = dict(zip(np.where(ok)[0].tolist(), pool.map(lambda i: P.ink(fr[i], O[i], found[i][0]), np.where(ok)[0].tolist())))
        hidden = {i for a, b in p['hidden'] for i in range(a, b)}; todo = [i for i in range(n) if not ok[i]]; spans = []
        for i in hidden: ink[i] = np.zeros_like(O[i][4])
        for i in todo:
            if i in hidden: continue
            if spans and spans[-1][-1] == i - 1: spans[-1].append(i)
            else: spans.append([i])
        def fill(q):
            a, b = q[0] - 1, q[-1] + 1; fwd = carry(fr, a, ink, O, q) if a >= 0 and a not in hidden else None; back = carry(fr, b, ink, O, q[::-1]) if b < n and b not in hidden else None
            return {i: fwd[i] if back is None else back[i] if fwd is None else fwd[i] * (1 - w) + back[i] * w for i, w in zip(q, np.linspace(0, 1, len(q) + 2)[1:-1])}
        for d in pool.map(fill, spans): ink.update(d)
        def light(i): x1, y1, x2, y2, a = O[i]; return np.percentile((CURVE[fr[i][y1:y2, x1:x2]] @ np.float32([.2126, .7152, .0722]))[a > .95], 75)
        ref = np.array(list(pool.map(light, range(n))))
    ref = np.array([np.median(ref[max(0, i - 12):i + 13]) for i in range(n)]); print('print matched in', int(ok.sum()), 'of', n, 'frames, carried in', sum(map(len, spans)), spans and [(q[0], q[-1]) for q in spans])
    with open(HERE / f'clips/{key}_tops.pkl', 'wb') as h: pickle.dump([(*o[:4], (o[4] * 255).astype(np.uint8), (ink[i] * 255).astype(np.uint8), float(ref[i])) for i, o in enumerate(O)], h, protocol=5)


class Tops:
    def __init__(self, show):
        self.colours = json.loads(Path(show).read_text(encoding='utf8'))['tops']
        with open(HERE / f'clips/{Path(show).stem}_tops.pkl', 'rb') as h: self.info = pickle.load(h)

    def crop(self, frame, i, top):
        """The changed part of filmed frame i: its corner and the new pixels. None for the top as it was filmed."""
        c = self.colours[top]
        if not c.get('cloth'): return None
        x1, y1, x2, y2, m, k, ref = self.info[i]; return x1, y1, dress(frame, (x1, y1, x2, y2, m.astype(np.float32) / 255), k.astype(np.float32) / 255, c['cloth'], c['print'], ref)

    def wear(self, frame, i, top):
        c = self.crop(frame, i, top)
        if c is None: return frame
        out = frame.copy(); x, y, q = c; out[y:y + q.shape[0], x:x + q.shape[1]] = q; return out


if __name__ == '__main__': study(sys.argv[1])
