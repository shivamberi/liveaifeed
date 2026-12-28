"""The show made from filmed footage: one endless seated take that any sentence can be spoken over, plus a real turn.
Prepare footage: python host.py reel show/gym.json      The turn: python host.py turn show/gym.json
Prepared talk:   python host.py build show/gym.json     Live replies: python host.py serve show/gym.json
"""
import copy, gc, itertools, json, pickle, random, re, sys, time
from fractions import Fraction
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import av, cv2, librosa, numpy as np, torch
import talker as T
from footage import read
from tops import Tops

HERE, FPS, SR, log = T.HERE, T.FPS, T.SR, T.log


class Reel:
    """Filmed frames plus short bridges between look-alike moments. Every walk through it starts and ends on the same resting pose."""
    def __init__(self, film):
        r = film['reel']; seat = list(read(str(HERE / film['file']), r['from'], r['to'])); nxt = {i: [i + 1] for i in range(len(seat) - 1)}
        self.jumps = set()
        for i, j in r['joins']:
            ids = list(range(len(seat), len(seat) + 5)); seat += T.morph(seat[i], seat[j], 5)
            nxt.setdefault(i, []).append(ids[0]); self.jumps.add(ids[0])
            for a, b in zip(ids, ids[1:] + [j]): nxt[a] = [b]
        # Keep only frames that can be reached from the resting pose and can get back to it.
        def reach(start, step):
            seen, todo = {start}, [start]
            while todo:
                for b in step.get(todo.pop(), []):
                    if b not in seen: seen.add(b); todo.append(b)
            return seen
        back = {}
        for a, bs in nxt.items():
            for b in bs: back.setdefault(b, []).append(a)
        keep = sorted(reach(r['home'], nxt) & reach(r['home'], back)); new = {a: k for k, a in enumerate(keep)}
        self.frames, self.home = [seat[a] for a in keep], new[r['home']]
        self.next = [[new[b] for b in nxt.get(a, []) if b in new] for a in keep]
        self.jumps, self.rest = {new[a] for a in self.jumps if a in new}, {new[a] for a in keep if r['rest'][0] <= a <= r['rest'][1]}
        self.calm, self.used, self.kept = seat[r['calm']], {}, keep
        self.can = [np.arange(len(keep)) == self.home]

    def path(self, n, still=False):
        """At least n frames, starting on the resting pose; the frame after the last one would be the resting pose again."""
        def feasible(t):
            while len(self.can) <= t:
                last = self.can[-1]; self.can.append(np.array([any(last[b] for b in bs) for bs in self.next]))
            return self.can[t]
        while not feasible(n)[self.home]: n += 1
        out, at = [], self.home
        for left in range(n, 0, -1):
            out.append(at); go = [b for b in self.next[at] if feasible(left - 1)[b]]
            if len(go) > 1:
                w = []
                for b in go:
                    end = b
                    while end in self.jumps or (end >= len(self.next) - 5 * len(self.jumps) and len(self.next[end]) == 1 and end not in self.rest): end = self.next[end][0]
                    quiet = at in self.rest and end in self.rest and b in self.jumps
                    w.append((30 if still else 0.1) if quiet else 1 / (1 + 3 * self.used.get(b, 0)) if b in self.jumps else 1)
                b = random.choices(go, w)[0]
                if b in self.jumps: self.used[b] = self.used.get(b, 0) + 1
                at = b
            else: at = go[0]
        return out


def reel(film, face):
    """The reel with everything the face model needs, kept on disk because preparing takes minutes."""
    f, key = HERE / 'clips/reel.pkl', json.dumps([film['file'], film['reel']])
    if f.exists():
        with open(f, 'rb') as h:
            if pickle.load(h) == key: r, c, face.AXIS = pickle.load(h); c.stats = [(a.cuda(), b.cuda()) for a, b in c.stats]; c.frames = r.frames; return r, c
    t = time.time(); r = Reel(film); log(f'reel: {len(r.frames)} frames, preparing'); c = face.prepare(r.frames, r.calm)
    face.motion(c, librosa.load(str(HERE / 'voice/face_front.wav'), sr=16000)[0][:16000 * 8], 25, 7)   # learns how this mouth opens
    log(f'prepared in {time.time() - t:.0f}s'); stats, c.stats, c.frames, c.info['img_rgb_lst'] = c.stats, [(a.cpu(), b.cpu()) for a, b in c.stats], None, None
    with open(f, 'wb') as h: pickle.dump(key, h); pickle.dump((r, c, face.AXIS), h, protocol=5)
    c.stats, c.frames = stats, r.frames; return r, c


def kept(r):
    """Which filmed frames a saved reel holds, by their number in the filmed stretch; bridge frames come after those."""
    n = round((r['to'] - r['from']) * FPS); nxt = {i: [i + 1] for i in range(n - 1)}; bridges = {}
    for q, (i, j) in enumerate(r['joins']):
        ids = [n + 5 * q + k for k in range(5)]; nxt.setdefault(i, []).append(ids[0]); bridges.update({a: (i, j, k) for k, a in enumerate(ids)})
        for a, b in zip(ids, ids[1:] + [j]): nxt[a] = [b]
    def reach(step):
        seen, todo = {r['home']}, [r['home']]
        while todo:
            for b in step.get(todo.pop(), []):
                if b not in seen: seen.add(b); todo.append(b)
        return seen
    back = {}
    for a, bs in nxt.items():
        for b in bs: back.setdefault(b, []).append(a)
    return sorted(reach(nxt) & reach(back)), bridges


def wardrobe(show, reel, film):
    """For every top: the changed part of every frame in the reel."""
    tops = Tops(show); r = film['reel']; first = round(r['from'] * FPS); keep, bridges = kept(r); at = {a: k for k, a in enumerate(keep)}; assert len(keep) == len(reel.frames), 'reel and footage differ'
    raw = {}
    for i, j, _ in bridges.values(): raw[i] = raw[j] = None
    seat = read(str(HERE / film['file']), r['from'], r['to']); out = {}
    for top in tops.colours:
        if not tops.colours[top].get('cloth'): out[top] = None; continue
        def one(a):
            if a not in bridges: return tops.crop(reel.frames[at[a]], first + a, top)
            i, j, k = bridges[a]; A, B = tops.info[first + i], tops.info[first + j]; x1, y1, x2, y2 = min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3])
            return x1, y1, T.morph(seat[i], seat[j], 5, (tops.wear(seat[i], first + i, top), tops.wear(seat[j], first + j, top)))[k][y1:y2, x1:x2].copy()
        with ThreadPoolExecutor(10) as p: out[top] = list(p.map(one, keep))
    return out


class Host:
    def __init__(self, show, footage=True):
        t = time.time(); self.path, self.show, self.key = show, json.loads(Path(show).read_text(encoding='utf8')), Path(show).stem
        from face_live import LiveFace
        self.face = LiveFace(); torch.cuda.empty_cache()
        if footage:
            self.reel, self.clip = reel(self.show['film'], self.face); self.tops = wardrobe(show, self.reel, self.show['film']) if self.show.get('tops') else {}; log(f'footage ready after {time.time() - t:.0f}s')
    def voices(self):
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        self.tts = ChatterboxTurboTTS.from_local(HERE / 'models/chatterbox', 'cuda'); self.tts.prepare_conditionals(str(HERE / self.show['voice'])); return self
    voice = T.Talker.voice

    def talk(self, text, out, steps=25, still=False, seed=7, top=None):
        t = time.time(); self.clip.wear = self.tops.get(top); lead = np.zeros(int(0.12 * SR), np.float32)
        wave = np.concatenate([lead, self.voice(text, 0.3, seed)]) if text else np.zeros(int(SR * 0.9), np.float32); t1 = time.time()
        order = self.reel.path(int(np.ceil(len(wave) / SR * FPS)) + 3, still); n = len(order)
        wave = np.pad(wave, (0, max(0, int(n / FPS * SR) + 480 - len(wave)))); torch.cuda.empty_cache()
        frames = self.face.speak(self.clip, librosa.resample(wave, orig_sr=SR, target_sr=16000), steps, order=order)
        made = T.write(out, frames, n, wave); s = time.time() - t1
        return made | {'voiceSecs': round(t1 - t, 1), 'thinkSecs': round(self.face.think, 1), 'fps': round(n / max(s - self.face.think, .1), 1), 'totalSecs': round(time.time() - t, 1)}


    fps = 20.0
    def live(self, text, out, ready, top=None):
        """Like talk, but calls ready() as soon as playing can start without catching up with the drawing."""
        t = time.time(); self.clip.wear = self.tops.get(top); wave = np.concatenate([np.zeros(int(0.12 * SR), np.float32), self.voice(text, 0.3)]); t1 = time.time()
        order = self.reel.path(int(np.ceil(len(wave) / SR * FPS)) + 3); n = len(order); wave = np.pad(wave, (0, max(0, int(n / FPS * SR) + 480 - len(wave))))
        frames = self.face.speak(self.clip, librosa.resample(wave, orig_sr=SR, target_sr=16000), 12, order=order); t2 = time.time(); told = False
        def tell(k):   # k frames are saved: is the rest drawn before the viewer gets there?
            nonlocal told
            if not told and k >= min(n, 14) and (n - k) / (self.fps * 0.85) < n / FPS - 0.5:
                told = True; ready({'file': Path(out).name, 'seconds': n / FPS, 'voiceSecs': round(t1 - t, 1), 'thinkSecs': round(t2 - t1, 1), 'fps': round(self.fps, 1), 'totalSecs': round(time.time() - t, 1)})
        stream(out, frames, n, wave, tell); self.fps = min(n / max(time.time() - t2, 0.1), 30); tell(n)
        if not told: raise RuntimeError('clip was never ready')


def stream(path, frames, count, wave, saved):
    """Saves picture and sound side by side in half-second pieces, so the file can be played while it grows."""
    c = av.open(str(path), 'w', format='mp4', options={'movflags': 'frag_keyframe+empty_moov+default_base_moof', 'flush_packets': '1'}); v = a = None; at = 0
    a_total = int(count / FPS * SR); w = np.zeros(a_total, np.float32); m = min(a_total, len(wave)); w[:m] = wave[:m]
    def sound(until):
        nonlocal at
        while at < min(until, a_total):
            f = av.AudioFrame.from_ndarray(np.ascontiguousarray(w[None, at:at + 1024]), format='fltp', layout='mono'); f.sample_rate, f.pts, f.time_base = SR, at, Fraction(1, SR)
            for p in a.encode(f): c.mux(p)
            at += 1024
    for k, f in enumerate(frames):
        if v is None:
            v = c.add_stream('libx264', rate=FPS); v.width, v.height, v.pix_fmt = f.shape[1], f.shape[0], 'yuv420p'; v.gop_size = 12; v.options = {'crf': '18', 'preset': 'veryfast', 'tune': 'zerolatency', 'sc_threshold': '0'}
            a = c.add_stream('aac', rate=SR, layout='mono', bit_rate=160000)
        for p in v.encode(av.VideoFrame.from_ndarray(f, format='rgb24')): c.mux(p)
        sound(int((k + 1) / FPS * SR) + 4096); saved(k + 1)
    for p in v.encode(): c.mux(p)
    sound(a_total)
    for p in a.encode(): c.mux(p)
    c.close()


def step_back(near, sit, film):
    """You walk up until the shirt fills the picture; the next shot takes over there, lined up on the print, and pulls back as you sit."""
    i, j, M = film['cut'], film['sitFrom'], np.array(film['match']); out = list(near[:i + 1]); s0, a0, c = np.hypot(M[0, 0], M[1, 0]), np.arctan2(M[1, 0], M[0, 0]), np.array([360, 640.])
    p = M[:, :2] @ c + M[:, 2]
    for k in range(len(sit) - j):
        x, t = sit[j + k], np.clip((k - 2) / 24, 0, 1); t = 1 - t * t * (3 - 2 * t)
        if t > 0:
            s, a = np.exp(np.log(s0) * t), a0 * t; q = c + (p - c) * (s - 1) / (s0 - 1); A = s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            x = cv2.warpAffine(x, np.c_[A, q - A @ c], (x.shape[1], x.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        if k < 3: x = cv2.addWeighted(near[min(i + 1 + k, len(near) - 1)], 1 - (k + 1) / 4, x, (k + 1) / 4, 0)
        out.append(x)
    return out


def lines(H, say, seconds):
    """The spoken lines at their times, as one sound track."""
    wave, end = np.zeros(int(seconds * SR), np.float32), 0
    for at, text in say:
        w = H.voice(text, 0.1); k = max(int(at * SR), end); wave[k:k + len(w)] += w[:max(0, len(wave) - k)]; log(f'{k / SR:.1f}s to {(k + len(w)) / SR:.1f}s: {text}'); end = k + len(w)
    return wave


def dressed(tops, frames, first, top):
    if not tops or not tops.colours[top].get('cloth'): return list(frames)
    with ThreadPoolExecutor(10) as p: return list(p.map(lambda k: tops.wear(frames[k], first + k, top), range(len(frames))))


def turn(show):
    H = Host(show, footage=False); film, m = H.show['film'], H.show['film']['turn']; src, r = str(HERE / film['file']), film['reel']; tops = Tops(show) if H.show.get('tops') else None
    parts = {'seat': (r['from'], r['to']), **{k: m[k] for k in ('up', 'near', 'down')}}; raw = {k: read(src, *v) for k, v in parts.items()}; a, b = m['enter']
    def cut(top):
        s, up, near, sit = (dressed(tops, raw[k], round(parts[k][0] * FPS), top) if top else list(raw[k]) for k in raw)
        return s[r['home']:a + 1] + T.morph(raw['seat'][a], raw['up'][b], 5, (s[a], up[b])) + up[b:] + step_back(near, sit, m) + s[round((m['down'][1] - r['from']) * FPS):r['home']]
    frames = cut(None); log(f'turn: {len(frames)} frames, preparing'); c = H.face.prepare(frames, raw['seat'][r['calm']]); log('face towards the camera in', int((c.front > 0).sum()), 'frames'); H.voices()
    wave = lines(H, m['say'], len(frames) / FPS); H.tts = None; gc.collect(); torch.cuda.empty_cache(); w16 = librosa.resample(wave, orig_sr=SR, target_sr=16000)
    for top in tops.colours if tops else [None]:
        c.frames = cut(top); log(top, T.write(HERE / f"clips/{H.key}_turn{'_' + top if top else ''}.mp4", H.face.speak(c, w16, order=list(range(len(frames)))), len(frames), wave))


def change(show):
    """You get up and step out of the picture; the bench stays empty for a moment; you come back in another top and sit down."""
    H = Host(show, footage=False); film, m = H.show['film'], H.show['film']['change']; src, r, tops = str(HERE / film['file']), film['reel'], Tops(show); a, b = film['turn']['enter']; s0, u0 = round(r['from'] * FPS), round(film['turn']['up'][0] * FPS)
    seat, up = read(src, r['from'], r['from'] + (a + 2) / FPS), read(src, u0 / FPS, m['leave'] / FPS + .4); empty = np.load(HERE / f'clips/{H.key}_empty.npy').astype(np.float32); body = np.load(HERE / f'clips/{H.key}_person_b.npy'); p0 = film['track']['person_b']['frames'][0]; e = m['leave'] - u0
    def out(x, k, dx):   # the last filmed steps carry on to the right, in front of the empty view
        w = np.clip((body[k + u0 - p0].astype(np.float32) / 255 - .15) / .7, 0, 1); M = np.float32([[1, 0, dx], [0, 1, 0]]); size = (x.shape[1], x.shape[0]); w = cv2.warpAffine(w, M, size)[..., None]
        return (cv2.warpAffine(x, M, size, borderMode=cv2.BORDER_REPLICATE) * w + empty * (1 - w)).astype(np.uint8)
    def cut(top):
        s, q = (dressed(tops, x, f, top) if top else list(x) for x, f in ((seat, s0), (up, u0))); go = s[r['home']:a + 1] + T.morph(seat[a], up[b], 5, (s[a], q[b])) + q[b:e]; t = 0
        while (dx := 11 * t + 1.6 * t * t) < 640: go.append(out(q[e + min(t // 3, 5)], e + min(t // 3, 5), dx)); t += 1
        return go
    frames = cut(None); n = len(frames); wait = round(m['away'] * FPS); log(f'change: {n} frames each way, {wait} empty, preparing'); calm = read(src, r['from'] + r['calm'] / FPS, r['from'] + (r['calm'] + 1) / FPS)[0]
    c = H.face.prepare(frames, calm); H.voices(); looks = {t: cut(t) for t in tops.colours}; total = 2 * n - 1 + wait; rng = np.random.default_rng(3); still = [np.clip(empty + cv2.resize(rng.normal(0, 1.6, (640, 360)).astype(np.float32), (720, 1280))[..., None], 0, 255).astype(np.uint8) for _ in range(8)]
    waves = {t: lines(H, [[n / FPS + x, y.replace('{top}', H.show['tops'][t]['name'])] for x, y in m['say']], total / FPS) for t in tops.colours}; H.tts = None; gc.collect(); torch.cuda.empty_cache()
    for new in tops.colours:
        moves = H.face.motion(c, librosa.resample(waves[new], orig_sr=SR, target_sr=16000), 25, 7)
        for old in tops.colours:
            if old == new or (len(sys.argv) > 3 and (HERE / f'clips/{H.key}_{old}_{new}.mp4').exists()): continue   # a third word on the command line: only what is missing
            x, y = copy.copy(c), copy.copy(c); x.frames, y.frames = looks[old], looks[new]; back = list(range(n - 1, 0, -1))
            show_it = itertools.chain(H.face.render(x, list(range(n)), moves[:n]), (still[k % 8] for k in range(wait)), H.face.render(y, back[:len(moves) - n - wait], moves[n + wait:n + wait + len(back)]))
            log(old, new, T.write(HERE / f'clips/{H.key}_{old}_{new}.mp4', show_it, min(total, len(moves)), waves[new]))


def build(show):
    H = Host(show).voices(); made = {'beats': [], 'fillers': [], 'idle': {}, 'moves': {}}; k = 0; tops = list(H.show.get('tops', {}))
    for at in tops or ['seat']: made['idle'][at] = H.talk(None, HERE / f"clips/{H.key}_idle{'_' + at if tops else ''}.mp4", still=True, top=at)
    for m in [f'turn_{t}' for t in tops] + [f'{a}_{b}' for a in tops for b in tops if a != b] if tops else H.show['moves']:
        f = HERE / f'clips/{H.key}_{m}.mp4'
        with T.av.open(str(f)) as v: made['moves'][m] = {'file': f.name, 'seconds': v.streams.video[0].frames / FPS}
    at = H.show['start']
    for group in ('beats', 'fillers'):
        for b in H.show[group]:
            if 'move' in b:
                made[group].append({'move': b['move'], **made['moves'][b['move']]})
                if tops and not b['move'].startswith('turn_'): at = b['move'].split('_')[1]
                continue
            for text in T.chunks(b['say'], 60):
                r = H.talk(text, HERE / f'clips/{H.key}_say_{k}.mp4', top=at); k += 1; made[group].append({'at': at, 'say': text, **r}); log(at, r['seconds'], r['fps'], text)
    (HERE / f'clips/{H.key}_show.json').write_text(json.dumps(made, indent=1)); log('seconds of show', round(sum(b['seconds'] for b in made['beats'])))


def serve(show):
    out = sys.stdout; sys.stdout = sys.stderr; say = lambda d: (out.write(json.dumps(d) + '\n'), out.flush())
    H = Host(show).voices(); 
    for text in ('Okay, I am ready to answer your questions now.', 'Go ahead and ask me anything about this top.'): H.live(text, HERE / 'clips/reply_0.mp4', lambda d: None)
    say({'ready': True})
    for line in sys.stdin:
        r = None
        name = None
        try:
            r = json.loads(line); name = f"reply_{re.sub('[^0-9a-f]', '', r['name'])}.mp4"
            H.live(r['text'], HERE / 'clips' / name, lambda d: say({'id': r['id'], 'live': True, **d}), r.get('at'))
        except Exception as e: log('reply failed', repr(e)); say({'id': r.get('id') if isinstance(r, dict) else None, 'error': str(e)[:200]})
        if name: say({'done': name})


if __name__ == '__main__':
    with torch.inference_mode(): {'reel': Host, 'turn': turn, 'change': change, 'build': build, 'serve': serve}[sys.argv[1]](sys.argv[2])
