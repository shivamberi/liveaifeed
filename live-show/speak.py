"""Speaks text in the cloned voice (Chatterbox Turbo, local). Output carries the model's inaudible AI watermark.
Use: python speak.py voice/sample.wav out.wav "text"      Use only with the voice owner's permission.
"""
import re, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, torch
from chatterbox.tts_turbo import ChatterboxTurboTTS

sample, out, text = sys.argv[1:4]
t = time.time()
tts = ChatterboxTurboTTS.from_local(Path(__file__).parent / 'models/chatterbox', 'cuda')
tts.prepare_conditionals(sample)
print(f'loaded in {time.time() - t:.1f}s', flush=True)
t, parts = time.time(), []
torch.manual_seed(7)
# One or two sentences at a time keeps the voice steady; short pauses give an unhurried pace.
for s in re.split(r'(?<=[.!?])\s+', text.strip()):
    parts += [tts.generate(s).squeeze(0).cpu().numpy(), np.zeros(int(tts.sr * 0.35), np.float32)]
audio = np.concatenate(parts)
audio *= 0.6 / max(abs(audio).max(), 1e-6)  # audible, with headroom so AAC encoding does not clip
sf.write(out, audio, tts.sr)
print(f'{len(audio) / tts.sr:.1f}s of speech in {time.time() - t:.1f}s, peak GPU {torch.cuda.max_memory_reserved() / 1e9:.1f} GB')
