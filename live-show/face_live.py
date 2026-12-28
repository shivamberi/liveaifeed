"""Version C, fast: real gestures, eyes and hair from the footage; the lower face drawn from speech.
Draws only the part of the picture that is kept, and prepares everything about the footage once.
Use: python face_live.py talking.npy calm.npy speech.wav out.mp4
"""
import collections, sys, threading, time, types
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, torch, torch.nn.functional as TF
import face, lipsync as L

sp, BATCH = face.sp, 4


class _Idle:   # the frames are drawn here in batches instead of in Ditto's own worker threads
    def __init__(s, *a, **k): pass
    def start(s): pass


class _Norm(torch.nn.Module):
    """Instance norm that can use the averages of the whole picture while only a part is drawn."""
    def __init__(s): super().__init__(); s.save, s.use = None, None
    def forward(s, x):
        if s.use is None:
            v, m = torch.var_mean(x.float(), (2, 3), keepdim=True, correction=0)
            if s.save is not None: s.save.append((m, v))
        else: m, v = s.use
        return ((x - m.to(x.dtype)) * (v + 1e-5).rsqrt().to(x.dtype))


def front(points):
    """How directly the face looks at the camera, per frame: 1 is towards it, 0 is turned away. Changes are eased."""
    ok = []
    for p in points:
        if p is None: ok.append(0.0); continue
        a, b = np.linalg.norm(p[4] - p[234]), np.linalg.norm(p[4] - p[454]); ok.append(float(min(a, b) / max(a, b) > 0.38 and np.ptp(p[:, 0]) > 70))
    ok = np.array(ok); k = 6
    ok = np.array([ok[max(0, i - k):i + k + 1].min() for i in range(len(ok))])      # stop a little before turning away
    return np.array([ok[max(0, i - k // 2):i + k // 2 + 1].mean() for i in range(len(ok))]) * (ok > 0)


class LiveFace:
    def __init__(self):
        self.sdk = d = sp.StreamSDK(str(face.M / 'ditto_cfg/v0.4_hubert_cfg_pytorch.pkl'), str(face.M / 'ditto_pytorch'))
        self.register, self.warp, self.draw = d.avatar_registrar, d.warp_f3d.warp_net.model.half(), d.decode_f3d.decoder.model.half()
        self.norms = []
        for m in list(self.draw.modules()):
            for name, c in list(m.named_children()):
                if isinstance(c, torch.nn.InstanceNorm2d): n = _Norm(); setattr(m, name, n); self.norms.append(n)
        d.avatar_registrar = lambda info, **k: dict(info)
        self.pool = ThreadPoolExecutor(4)

    @torch.inference_mode()
    def prepare(self, frames, calm):
        """Everything that depends only on the footage. Done once per clip. Where you look away, the footage stays as filmed."""
        c = types.SimpleNamespace(frames=frames); points = L.track(frames)
        h, w = frames[0].shape[:2]
        points = [p if p is not None and p[:, 1].min() > 8 and p[:, 0].min() > 8 and p[:, 0].max() < w - 8 else None for p in points]
        c.front = front(points)
        for _ in range(4):   # frames the face model cannot read are left as filmed
            bad = self.unreadable(frames, c.front)
            if not bad: break
            for i in bad: points[i] = None
            c.front = front(points)
        c.info, c.calm = self.look(frames, c.front), self.register([calm])
        c.feat = torch.from_numpy(np.concatenate([x.astype(np.float16) for x in c.info.pop('f_s_lst')]))
        c.part, lo, hi = [], np.full(2, 64.0), np.zeros(2)
        for f, p, M, w in zip(frames, points, c.info['M_c2o_lst'], c.front):
            if w == 0: c.part.append(None); continue
            m, add, (x1, y1, x2, y2) = face.lower(f, p)
            c.part.append((x1, y1, x2, y2, (m * w).astype(np.float16), add.astype(np.float16)))
            q = np.array([[x1, y1, 1], [x2, y1, 1], [x1, y2, 1], [x2, y2, 1]]) @ np.linalg.inv(np.vstack([M[:2], [0, 0, 1]]))[:2].T / 8
            lo, hi = np.minimum(lo, q.min(0)), np.maximum(hi, q.max(0))
        c.x1, c.y1 = np.maximum(np.floor(lo).astype(int) - 3, 0); c.x2, c.y2 = np.minimum(np.ceil(hi).astype(int) + 3, 64)
        # Whole-picture averages for each filmed frame, with its own expression.
        c.stats = []
        from core.atomic_components.motion_stitch import transform_keypoint
        ks = torch.from_numpy(np.concatenate([np.asarray(transform_keypoint(x), np.float32) for x in c.info['x_s_info_lst']])).cuda().half()
        for i in range(0, len(frames), 2):
            for n in self.norms: n.save, n.use = [], None
            self.draw(self.warp(c.feat[i:i + 2].cuda(), ks[i:i + 2], ks[i:i + 2]))
            c.stats.append([n.save[0] for n in self.norms])
        c.stats = [tuple(torch.cat([s[k][j] for s in c.stats]) for j in (0, 1)) for k in range(len(self.norms))]
        for n in self.norms: n.save = None
        torch.cuda.empty_cache()   # preparing needs more room than playing
        # What the model does in silence is its own idea of a relaxed face. Speech is measured from there.
        c.zero = None; c.zero = np.mean([x['exp'] for x in self.motion(c, np.zeros(48000, np.float32), 25, 7)[20:60]], 0)
        return c

    def unreadable(self, frames, weight):
        def fails(ids):
            try: self.register([frames[i] for i in ids]); return []
            except (IndexError, ValueError, TypeError, AssertionError): return ids if len(ids) == 1 else fails(ids[:len(ids) // 2]) + fails(ids[len(ids) // 2:])
        ids = [i for i in range(len(frames)) if 0 < weight[i]]; starts = [i for i in ids if i == 0 or weight[i - 1] == 0]
        # Only stretches next to a turned-away or cut-off face are at risk, so a clip that faces the camera throughout is not checked twice.
        return [] if len(ids) == len(frames) else [b for a in starts for b in fails([i for i in ids if i >= a and all(weight[a:i + 1] > 0)])]

    def look(self, frames, weight):
        """Ditto's own analysis, run separately on each stretch where the face is visible. Other frames borrow the nearest one."""
        got, run = {}, []
        for i in range(len(frames) + 1):
            if i < len(frames) and weight[i] > 0: run.append(i); continue
            if run:
                info = self.register([frames[k] for k in run])
                x = sp.smooth_x_s_info_lst(info['x_s_info_lst'], smo_k=13) if len(run) > 1 else info['x_s_info_lst']
                for j, k in enumerate(run): got[k] = {q: info[q][j] for q in ('f_s_lst', 'M_c2o_lst', 'eye_open_lst', 'eye_ball_lst')} | {'x_s_info_lst': x[j]}
                sc = info['sc']; run = []
        near = [min(got, key=lambda k: abs(k - i)) for i in range(len(frames))]
        return {q: [got[k][q] for k in near] for q in next(iter(got.values()))} | {'sc': sc, 'is_image_flag': False, 'img_rgb_lst': frames}

    def motion(self, c, wav16, steps, seed):
        d = self.sdk; np.random.seed(seed); torch.manual_seed(seed)
        n = int(np.ceil(len(wav16) / 16000 * 25)); old, sp.threading = sp.threading, types.SimpleNamespace(Thread=_Idle, Event=threading.Event)
        sp.VideoWriterByImageIO, bar = (lambda p: None), sp.tqdm; sp.tqdm = lambda **k: None
        try: d.setup(c.info, 'unused', ch_info=c.calm, sampling_timesteps=steps, smo_k_s=1, use_d_keys=('exp',), relative_d=False, drive_eye=False)
        finally: sp.threading, sp.tqdm = old, bar
        ms, am = d.motion_stitch, d.audio2motion; eye = np.zeros((21, 3), np.float32); eye[[11, 13, 15, 16, 18]] = 1; eye = eye.reshape(1, -1)
        ms.fix_exp_a1, ms.fix_exp_a2, ms.use_d_keys, ms.scale_ratio = 1 - eye, eye, ('exp',), 1; d.setup_Nd(n)
        cond, i, seq = d.condition_handler(d.wav2feat.wav2feat(wav16, sr=16000), 0), 0, None
        while i < len(cond):
            a = cond[i:i + am.seq_frames][None]; a = np.pad(a, ((0, 0), (0, am.seq_frames - a.shape[1]), (0, 0)), mode='edge')
            seq = am(a, seq); i += am.valid_clip_len
        seq = seq[:, :len(cond)]; out = am.cvt_fmt(am._smo(seq, 0, seq.shape[1])); rest = c.calm['x_s_info_lst'][0]['exp']
        if c.zero is not None:
            for x in out: x['exp'] = x['exp'] - c.zero + rest
            self.unpress(out, rest)
        return out[:n]

    AXIS = None
    def unpress(self, moves, rest):
        """On m, b and p the model presses the lips together until they vanish. This stops the closing where the lips just meet."""
        lip = np.zeros((21, 3), bool); lip[[6, 12, 14, 17, 19, 20]] = True; lip = lip.reshape(-1)
        D = np.array([(x['exp'] - rest)[0][lip] for x in moves])
        if self.AXIS is None:   # the direction in which this mouth opens, learned from the first real speech
            if len(D) < 50 or np.abs(D).max() < 0.02: return
            ax = np.linalg.svd(D - D.mean(0), full_matrices=False)[2][0]; self.AXIS = ax * np.sign((D @ ax).mean() or 1)
        ax = self.AXIS
        for x, d in zip(moves, D):
            t = d @ ax
            if t >= 0: continue
            side = (d - ax * t) * max(0.35, 1 + t * 20); e = x['exp'].copy(); e[0][lip] = rest[0][lip] + side + ax * max(t * 0.1, -0.002); x['exp'] = e

    def speak(self, c, wav16, steps=25, seed=7, order=None):
        """Yields the frames, 25 a second. order: which filmed frame to show when; back and forth through the clip if not given."""
        t = time.time(); moves = self.motion(c, wav16, steps, seed); self.think = time.time() - t; N = len(c.frames)
        if order is None: order = [(k % (2 * N - 2) if k % (2 * N - 2) < N else 2 * N - 2 - k % (2 * N - 2)) if N > 1 else 0 for k in range(len(moves))]
        n = min(len(order), len(moves)); return self.render(c, order[:n], moves[:n])

    @torch.inference_mode()
    def render(self, c, order, moves):
        d = self.sdk
        wait = collections.deque()
        for b in range(0, len(moves), BATCH):
            ids, now = order[b:b + BATCH], moves[b:b + BATCH]; real = len(ids)
            xs, xd = zip(*[d.motion_stitch(c.info['x_s_info_lst'][i], m) for i, m in zip(ids, now)])
            ids, xs, xd = [(list(q) + [q[-1]] * BATCH)[:BATCH] for q in (ids, xs, xd)]   # always the same size: a new size is slow the first time
            f = self.warp(c.feat[ids].cuda(non_blocking=True), *[torch.from_numpy(np.concatenate(x).astype(np.float32)).cuda().half() for x in (xs, xd)])
            for n, (m, v) in zip(self.norms, c.stats): n.use = (m[ids], v[ids])
            y = self.draw(f[:, :, c.y1:c.y2, c.x1:c.x2].contiguous()).float().clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1).contiguous()
            for n in self.norms: n.use = None
            # The card starts on the next group while the processor collects and pastes this one.
            host = torch.empty(y.shape, dtype=torch.uint8, pin_memory=True); host.copy_(y, non_blocking=True); done = torch.cuda.Event(); done.record()
            wait.append(self.pool.submit(self.paste, c, ids[:real], host, done))
            if len(wait) > 2: yield from wait.popleft().result()
        while wait: yield from wait.popleft().result()

    @staticmethod
    def paste(c, ids, host, done):
        done.synchronize(); res = []
        for i, g in zip(ids, host.numpy()):
            out = c.frames[i].copy(); top = getattr(c, 'wear', None)
            if top: x, y, q = top[i]; out[y:y + q.shape[0], x:x + q.shape[1]] = q   # the same frame in another top
            if c.part[i] is not None:
                x1, y1, x2, y2, m, add = c.part[i]; M = c.info['M_c2o_lst'][i][:2].astype(np.float64).copy()
                M[:, 2] += M[:, :2] @ [c.x1 * 8, c.y1 * 8] - [x1, y1]
                new = cv2.warpAffine(g, M, (x2 - x1, y2 - y1), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                out[y1:y2, x1:x2] = ((new + add) * m + out[y1:y2, x1:x2] * (1 - m)).clip(0, 255).astype(np.uint8)
            res.append(out)
        return res


if __name__ == '__main__':
    import librosa, talker
    a, calm, speech, out = sys.argv[1:5]
    wav = librosa.load(speech, sr=48000)[0]; w16 = librosa.resample(wav, orig_sr=48000, target_sr=16000)
    t = time.time(); F = LiveFace(); print('load %.1fs' % (time.time() - t))
    t = time.time(); c = F.prepare(list(np.load(a)), np.load(calm)[0]); print('prepare %.1fs (once per clip) | drawing %d%% of the picture' % (time.time() - t, 100 * (c.x2 - c.x1) * (c.y2 - c.y1) / 4096))
    list(F.speak(c, w16[:32000])); t = time.time(); it = F.speak(c, w16); got = [next(it)]; first = time.time() - t; got += list(it); s = time.time() - t
    print('think %.1fs | first frame after %.1fs | draws %.1f frames a second | peak GPU %.1f GB' % (F.think, first, (len(got) - 4) / (s - first), torch.cuda.max_memory_reserved() / 1e9))
    talker.write(out, iter(got), len(got), wav)
