"""Runs WearAct on an 8 GB GPU. Put this file in the WearAct folder. Same options as inference/main.py, plus --gpu-blocks and --gpu-limit.

1. The prompt is encoded on the CPU in a separate process, so its 11 GB is freed before the video model loads.
2. Transformer blocks wait in RAM and are copied to the GPU as each one runs (--gpu-blocks N keeps N there).
3. Attention memory and the VAE's memory of earlier frames wait in RAM while they are not needed.
"""
import gc, hashlib, os, subprocess, sys, time
from functools import partial, wraps
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'inference'), str(ROOT / 'demo/third_party/wan_src')]
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:False')
import torch
from accelerate import init_empty_weights


def option(name, default=None, remove=False):
    if name not in sys.argv:
        return default
    i = sys.argv.index(name)
    value = sys.argv[i + 1]
    if remove:
        del sys.argv[i:i + 2]
    return value


def encode_prompt(base, prompt, out):
    from utils.wan_wrapper import HuggingfaceTokenizer, umt5_xxl
    model = umt5_xxl(dtype=torch.bfloat16, device=torch.device('meta'))
    state = torch.load(Path(base) / 'models_t5_umt5-xxl-enc-bf16.pth', map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(state, assign=True)
    model.eval().requires_grad_(False)
    ids, mask = HuggingfaceTokenizer(name=str(Path(base) / 'google/umt5-xxl'), seq_len=512)([prompt])
    with torch.inference_mode():
        context = model(ids, mask)
        for u, n in zip(context, mask.gt(0).sum(dim=1).long()):
            u[n:] = 0.0
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.stack(list(context)).to(torch.bfloat16).clone(), out)


class SavedPrompt(torch.nn.Module):
    def __init__(self, path, device):
        super().__init__()
        self.embeds = torch.load(path, weights_only=True).to(device)

    def forward(self, text_prompts):
        return {'prompt_embeds': self.embeds.cuda()}


def swap_block(block, device):
    params = list(block.parameters()) + list(block.buffers())
    home = [p.data.contiguous().pin_memory() for p in params]
    for p, h in zip(params, home):
        p.data = h

    def load(*_):
        for p, h in zip(params, home):
            p.data = h.to(device, non_blocking=True)

    def unload(*_):
        for p, h in zip(params, home):
            p.data = h

    block.register_forward_pre_hook(load)
    block.register_forward_hook(unload)


def main():
    keep = int(option('--gpu-blocks', '0', remove=True))
    gpu_limit = float(option('--gpu-limit', '6.6', remove=True))
    base, prompt = option('--model-path'), option('--prompt')
    saved = ROOT / 'outputs/prompts' / (hashlib.sha256(prompt.encode()).hexdigest()[:16] + '.pt')
    if not saved.is_file():
        t = time.time()
        subprocess.run([sys.executable, __file__, '--encode-only', base, prompt, str(saved)], check=True)
        print(f'Prompt encoded in {time.time() - t:.0f}s', flush=True)

    import pipeline_wan
    original_backend = pipeline_wan._backend

    def backend(root):
        b = original_backend(root)
        diffusion = b.WanDiffusionWrapper

        @wraps(diffusion.__init__, assigned=('__doc__',))
        def make_diffusion(**kw):
            with init_empty_weights():
                m = diffusion(**kw)
            m.load_state_dict = partial(m.load_state_dict, assign=True)
            return m

        class Proxy:
            def __getattr__(self, name):
                return getattr(b, name)

        proxy = Proxy()
        proxy.WanDiffusionWrapper = make_diffusion
        proxy.WanTextEncoder = lambda model_name=None: SavedPrompt(saved, 'cpu')
        return proxy

    pipeline_wan._backend = backend
    keep_kwargs = pipeline_wan._filter_kwargs
    # The stand-ins above are plain functions, so give the option filter the real signatures.
    def filter_kwargs(fn, kwargs):
        if 'architecture_name' in kwargs:
            fn = original_backend(None).WanDiffusionWrapper.__init__
        elif set(kwargs) == {'model_name', 'device', 'dtype'} and 'VAE' not in getattr(fn, '__qualname__', ''):
            return {'model_name': kwargs['model_name']}
        return keep_kwargs(fn, kwargs)
    pipeline_wan._filter_kwargs = filter_kwargs

    cls = pipeline_wan.WanVideoEditPipeline
    module_to = torch.nn.Module.to

    def to(self, *args, **kw):
        if not args or not str(args[0]).startswith('cuda'):
            return module_to(self, *args, **kw)
        device, model = torch.device(args[0]), self.transformer.model
        blocks = list(model.blocks)
        for i, block in enumerate(blocks):
            module_to(block, device) if i < keep else swap_block(block, device)
        model.blocks = torch.nn.ModuleList()
        module_to(self, device)
        model.blocks = torch.nn.ModuleList(blocks)
        print(f'{min(keep, len(blocks))} of {len(blocks)} blocks on the GPU, {torch.cuda.memory_allocated() / 1e9:.1f} GB used', flush=True)
        return self
    cls.to = to

    stream = cls.stream

    def timed_stream(self, *args, **kw):
        # Fail or tidy up at the cap instead of letting Windows spill GPU memory into slow shared RAM.
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(gpu_limit * 1e9 / torch.cuda.get_device_properties(0).total_memory)
        for chunk in stream(self, *args, **kw):
            print(f'  encode {chunk.encode_ms / 1000:.1f}s, clothes {chunk.denoise_ms / 1000:.1f}s, decode {chunk.decode_ms / 1000:.1f}s, '
                  f'peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB used / {torch.cuda.max_memory_reserved() / 1e9:.1f} GB held', flush=True)
            yield chunk
    cls.stream = timed_stream

    parked = {'caches': [], 'home': {}}
    make_caches = cls._caches

    def small_caches(self, *args, **kw):
        # Room is reserved for 8 garment images by default; only reserve what is used (the last argument).
        self.config.max_num_ref = args[-1]
        torch.cuda.empty_cache()
        out = make_caches(self, *args, **kw)
        parked['caches'] = out[1] + out[2]
        parked['home'] = {}
        print(f'Attention memory reserved, {torch.cuda.memory_allocated() / 1e9:.1f} GB used', flush=True)
        return out
    cls._caches = small_caches

    class RamList(list):
        # The VAE's memory of earlier frames, kept in RAM; each entry visits the GPU only while its layer runs.
        def __getitem__(self, i):
            v = list.__getitem__(self, i)
            return v.cuda() if torch.is_tensor(v) else v

        def __setitem__(self, i, v):
            list.__setitem__(self, i, v.cpu() if torch.is_tensor(v) else v)

    def use_ram(vae):
        for name in ('_feat_map', '_enc_feat_map'):
            if not isinstance(getattr(vae, name), RamList):
                setattr(vae, name, RamList(getattr(vae, name)))

    def park():
        # Attention memory is idle while the VAE works, so keep it in RAM meanwhile (not pinned: Windows caps pinned memory and the blocks use it).
        for i, c in enumerate(parked['caches']):
            for key in ('k', 'v'):
                if c[key].is_cuda:
                    home = parked['home'].get((i, key))
                    if home is None:
                        home = parked['home'][i, key] = torch.empty_like(c[key], device='cpu')
                    home.copy_(c[key])
                    c[key] = home
        torch.cuda.empty_cache()

    def unpark():
        torch.cuda.empty_cache()
        for c in parked['caches']:
            for key in ('k', 'v'):
                if not c[key].is_cuda:
                    c[key] = c[key].cuda()

    def with_room(fn):
        def run(self, *args, **kw):
            park()
            use_ram(self.vae.model)
            out = fn(self, *args, **kw)
            unpark()
            return out
        return run
    cls._encode_source_chunk = with_room(cls._encode_source_chunk)
    cls._decode_chunk = with_room(cls._decode_chunk)

    import main as wearact
    start = time.time()
    try:
        wearact.main()
    finally:
        if torch.cuda.is_available():
            print(f'Time {time.time() - start:.0f}s, peak GPU memory {torch.cuda.max_memory_reserved() / 1e9:.1f} GB', flush=True)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--encode-only']:
        encode_prompt(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    else:
        main()
