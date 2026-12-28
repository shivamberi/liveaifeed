"""Turns text into finished show clips: cloned voice, matching lips, starting and ending on a fixed scene.
Build a show:   python talker.py build show/navy.json
Live replies:   python talker.py serve show/navy.json     (one JSON request per line on stdin, one JSON answer per line on stdout)
"""
import itertools, json, os, queue, re, sys, threading, time
from fractions import Fraction
from pathlib import Path
import av, cv2, librosa, numpy as np, soundfile as sf, torch
from scipy.ndimage import gaussian_filter1d
import lipsync as L

HERE, FPS = Path(__file__).parent, 25
RAW = Path(json.loads((HERE / 'config.json').read_text(encoding='utf8'))['comfy']) / 'ComfyUI/output/show'
SCENES = RAW.parent.parent / 'input/show'
SR, GAIN = 48000, 0.6
log = lambda *a: print(*a, file=sys.stderr, flush=True)


# ---------- pictures ----------
def morph(a, b, n, onto=None):
    """n frames in between. onto: move these two pictures the same way instead (the same frames in another colour)."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ga, gb = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (a, b))
    ab, ba = dis.calc(ga, gb, None), dis.calc(gb, ga, None)
    h, w = ga.shape; a, b = onto or (a, b)
    grid, out = np.dstack(np.meshgrid(np.arange(w), np.arange(h))).astype(np.float32), []
    for i in range(1, n + 1):
        t = i / (n + 1); t = t * t * (3 - 2 * t)
        wa = cv2.remap(a, grid - t * ab, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        wb = cv2.remap(b, grid - (1 - t) * ba, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out.append(cv2.addWeighted(wa, 1 - t, wb, t, 0))
    return out


def scene(name):
    return cv2.cvtColor(cv2.imread(str(SCENES / f'{name}.png')), cv2.COLOR_BGR2RGB)


def raw(name):
    return [f.to_ndarray(format='rgb24') for f in av.open(str(RAW / f'{name}.mp4')).decode(video=0)]


def level(frames, ref):
    """Undoes the model's slow drift in brightness and contrast, measured on the parts of the picture that don't move."""
    small = lambda f: cv2.resize(f, (72, 128), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32)
    r, fits = small(ref), []
    for f in frames:
        x, use = small(f), np.ones(len(r), bool)
        for _ in range(5):
            fit = [np.polyfit(x[use, c], r[use, c], 1) for c in range(3)]
            err = sum(abs(np.polyval(fit[c], x[:, c]) - r[:, c]) for c in range(3))
            use = err <= max(np.percentile(err, 55), 3)
        fits.append(fit)
    # The video decoder works in blocks of 56 frames and brightness can step where they meet, so smooth within blocks only.
    fits, cuts = np.array(fits), [0, *range(56, len(frames), 56), len(frames)]
    fits = np.concatenate([gaussian_filter1d(fits[a:b], 1.5, axis=0) for a, b in zip(cuts, cuts[1:])])
    ramp = np.arange(256)
    return [cv2.LUT(f, np.clip(np.stack([a * ramp + b for a, b in fit], 1), 0, 255).round().astype(np.uint8)[None]) for f, fit in zip(frames, fits)]


def slow(frames, factor):
    """Slows a clip by drawing the in-between pictures from the motion. Repeating frames instead makes it stutter."""
    dis, out = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM), []
    h, w = frames[0].shape[:2]; grid = np.dstack(np.meshgrid(np.arange(w), np.arange(h))).astype(np.float32)
    gray, flows = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames], {}
    for k in range(round((len(frames) - 1) * factor) + 1):
        x = min(k / factor, len(frames) - 1); i = min(int(x), len(frames) - 2); t = x - i
        if t < 0.02 or t > 0.98: out.append(frames[i + round(t)]); continue
        if i not in flows: flows = {i: (dis.calc(gray[i], gray[i + 1], None), dis.calc(gray[i + 1], gray[i], None))}
        ab, ba = flows[i]
        a = cv2.remap(frames[i], grid - t * ab, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        b = cv2.remap(frames[i + 1], grid - (1 - t) * ba, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out.append(cv2.addWeighted(a, 1 - t, b, t, 0))
    return out


def settle(frames, start, end, cut=5, ease=10, lead=2):
    """The model's last few frames wash out slightly, so replace the edges with a short move to the exact scene."""
    frames = level(frames, start)
    f = frames[1:-cut] if end is not None else frames[1:]
    # Clips already begin on the scene, so the start needs almost no blending. More would show two pairs of hands.
    return [start] + morph(start, f[lead], lead) + f[lead + 1:] + (morph(f[-1], end, ease) + [end] if end is not None else [])


class Clip:
    """Frames plus everything the lip model needs, prepared once."""
    def __init__(self, frames, models):
        self.frames, (_, vae, _) = frames, models
        self.points = L.track(frames)
        self.lat, self.box, self.mask, self.grain = {}, {}, {}, {}
        ids = [i for i, p in enumerate(self.points) if p is not None]
        H, W = frames[0].shape[:2]
        for i in ids:
            self.box[i], self.mask[i] = L.region(self.points[i], W, H)
            self.grain[i] = L.grain(frames[i], self.points[i], self.box[i])
        for k in range(0, len(ids), 8):
            part = ids[k:k + 8]
            for i, z in zip(part, L.encode([frames[i] for i in part], [self.box[i] for i in part], vae)): self.lat[i] = z

    def path(self, n):
        """n frame numbers that leave the scene and are back on it at the end: out, back, out, back."""
        last, out = len(self.frames) - 1, []
        while n - len(out) > last:
            out += range(last + 1)   # the clip itself ends on the scene, so play it through
        left = n - len(out); half = (left + 1) // 2
        return out + list(range(half)) + list(range(left - half - 1, -1, -1))


# ---------- sound ----------
def write(path, frames, count, wave):
    """Encodes in its own thread, so the graphics card makes the next lips while earlier frames are being saved."""
    q, err = queue.Queue(48), []
    def arriving():
        while (f := q.get()) is not None: yield f
    def run():
        try: _write(path, arriving(), count, wave)
        except Exception as e:
            err.append(e)
            while q.get() is not None: pass
    t = threading.Thread(target=run); t.start()
    try:
        for f in frames: q.put(f)
    finally: q.put(None); t.join()
    if err: raise err[0]
    return {'file': Path(path).name, 'seconds': count / FPS}


def _write(path, frames, count, wave):
    tmp = str(path) + '.tmp.mp4'
    first = next(frames); H, W = first.shape[:2]
    c = av.open(tmp, 'w', format='mp4', options={'movflags': '+faststart'})
    v = c.add_stream('libx264', rate=FPS); v.width, v.height, v.pix_fmt, v.options = W, H, 'yuv420p', {'crf': '18', 'preset': 'veryfast'}
    a = c.add_stream('aac', rate=SR, layout='mono', bit_rate=160000)
    for f in itertools.chain([first], frames):
        for p in v.encode(av.VideoFrame.from_ndarray(f, format='rgb24')): c.mux(p)
    for p in v.encode(): c.mux(p)
    n = int(count / FPS * SR); w = np.zeros(n, np.float32); m = min(n, len(wave)); w[:m] = wave[:m]
    for k in range(0, n, 1024):
        f = av.AudioFrame.from_ndarray(np.ascontiguousarray(w[None, k:k + 1024]), format='fltp', layout='mono'); f.sample_rate, f.pts, f.time_base = SR, k, Fraction(1, SR)
        for p in a.encode(f): c.mux(p)
    for p in a.encode(): c.mux(p)
    c.close(); os.replace(tmp, path)


class Talker:
    def __init__(self, show):
        t = time.time()
        self.show, self.key = json.loads(Path(show).read_text(encoding='utf8')), Path(show).stem
        torch.cuda.set_per_process_memory_fraction(0.78)
        self.models = L.load()
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        self.tts = ChatterboxTurboTTS.from_local(HERE / 'models/chatterbox', 'cuda')
        self.tts.prepare_conditionals(str(HERE / 'voice/face_front.wav'))
        log(f'models loaded in {time.time() - t:.0f}s')
        self.stage = {}
        for at in ('rail', 'hold', 'worn'):
            s = scene(f'{self.key}_{at}')
            self.stage[at] = [Clip(settle(raw(n), s, s), self.models) for n in self.show['clips'][at]]
        log(f'scenes ready after {time.time() - t:.0f}s, GPU {torch.cuda.memory_reserved() / 1e9:.1f} GB')

    def voice(self, text, pause=0.4, seed=7):
        parts = []
        torch.manual_seed(seed)
        for s in re.split(r'(?<=[.!?])\s+', text.strip()):
            w = self.tts.generate(s).squeeze(0).cpu().numpy()
            parts += [w, np.zeros(int(self.tts.sr * pause), np.float32)]
        w = np.concatenate(parts)
        return librosa.resample(w * GAIN / max(abs(w).max(), 1e-6), orig_sr=self.tts.sr, target_sr=SR).astype(np.float32)

    def talk(self, at, text, out, turn=0, tail=0.3):
        """Standing or holding shots whose length follows the speech."""
        t = time.time(); wave = self.voice(text) if text else np.zeros(int(SR * 2.5), np.float32); t1 = time.time()
        n, clips = round((len(wave) / SR + tail) * FPS), self.stage[at]
        feats = L.features(librosa.resample(wave, orig_sr=SR, target_sr=16000), self.models[2], n)
        def frames(done=0, k=turn):
            while done < n:
                clip = clips[k % len(clips)]; k += 1; left = n - done
                take = left if left <= len(clip.frames) * 1.5 or len(clips) == 1 else len(clip.frames)
                yield from L.speak(clip, clip.path(take), feats[done:done + take], self.models); done += take
        made = write(out, frames(), n, wave)
        torch.cuda.empty_cache()
        return made | {'voiceSecs': round(t1 - t, 1), 'totalSecs': round(time.time() - t, 1)}


def chunks(text, size=110):
    out = []
    for s in re.split(r'(?<=[.!?])\s+', text.strip()):
        if out and len(out[-1]) < size: out[-1] += ' ' + s
        else: out.append(s)
    return out if len(out) < 2 or len(out[-1]) > 40 else out[:-2] + [out[-2] + ' ' + out[-1]]


def moves(show, key):
    """The silent movements. Needs no models, so it can run on its own: python talker.py moves show/navy.json"""
    clips, S = show['clips'], {a: scene(f'{key}_{a}') for a in ('rail', 'hold', 'worn')}
    off, hang = settle(raw(clips['off']), S['worn'], S['hold']), settle(raw(clips['hang']), S['hold'], S['rail'])
    turn = settle(raw(clips['turn'])[:show.get('turnFrames')], S['worn'], S['worn'], cut=1)
    out = {}
    for m, f in {'takeoff': off, 'puton': off[::-1], 'hangup': hang, 'pickup': hang[::-1], 'turn': turn}.items():
        f = slow(f, 1.3); out[m] = write(HERE / f'clips/{key}_{m}.mp4', f, len(f), np.zeros(1, np.float32)); log(m, out[m])
    return out


def build(show):
    T = Talker(show); S = ('rail', 'hold', 'worn')
    made = {'beats': [], 'fillers': [], 'moves': moves(T.show, T.key)}
    for at in S: made.setdefault('idle', {})[at] = T.talk(at, None, HERE / f'clips/{T.key}_idle_{at}.mp4')
    k = 0
    for group in ('beats', 'fillers'):
        for b in T.show[group]:
            if 'move' in b: made[group].append({'move': b['move'], **made['moves'][b['move']]}); continue
            for text in chunks(b['say']):
                r = T.talk(b['at'], text, HERE / f'clips/{T.key}_say_{k}.mp4', turn=k); k += 1
                made[group].append({'at': b['at'], 'say': text, **r}); log(f'{group}: {r}')
    (HERE / f'clips/{T.key}_show.json').write_text(json.dumps(made, indent=1))
    log('total seconds of show', round(sum(b['seconds'] for b in made['beats'])))


def serve(show):
    out = sys.stdout; sys.stdout = sys.stderr   # libraries print to stdout, so keep it for answers only
    say = lambda d: (out.write(json.dumps(d) + '\n'), out.flush())
    T = Talker(show); T.talk('worn', 'Ready.', HERE / 'clips/reply_warmup.mp4'); say({'ready': True})
    for line in sys.stdin:
        try:
            r = json.loads(line); say({'id': r['id'], **T.talk(r['at'], r['text'], HERE / 'clips' / f"reply_{re.sub('[^0-9a-f]', '', r['name'])}.mp4", turn=int(r['id']))})
        except Exception as e:
            log('reply failed', repr(e)); say({'id': r.get('id') if isinstance(r, dict) else None, 'error': str(e)[:200]})


if __name__ == '__main__':
    with torch.inference_mode(): {'build': build, 'serve': serve, 'moves': lambda p: moves(json.loads(Path(p).read_text(encoding='utf8')), Path(p).stem)}[sys.argv[1]](sys.argv[2])
