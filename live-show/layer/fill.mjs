// Renders one movement between two fixed scenes. Use: node shot.mjs name start end|- seconds seed "what happens"
// Scenes are pictures in ComfyUI's input/show folder. Prints the path of the finished clip.
const B = 'http://127.0.0.1:8188/api', [name, start, end, seconds, seed, text, mid, midAt, mid2, mid2At] = process.argv.slice(2), n = (class_type, inputs) => ({ class_type, inputs });
const width = 576, height = 1024, scene = s => n('LoadImage', { image: `layer/${s}.png` });
const STYLE = ' His face stays the same. Realistic phone video, one unbroken shot, static camera, he stays seated, gym light.';
const prompt = {
  unet: n('UNETLoader', { unet_name: 'wan2.2_ti2v_5B_fp16.safetensors', weight_dtype: 'default' }),
  turbo: n('LoraLoaderModelOnly', { model: ['unet', 0], lora_name: 'Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors', strength_model: 1 }),
  shift: n('ModelSamplingSD3', { model: ['turbo', 0], shift: 5 }),
  clip: n('CLIPLoader', { clip_name: 'umt5_xxl_fp8_e4m3fn_scaled.safetensors', type: 'wan', device: 'default' }),
  vae: n('VAELoader', { vae_name: 'wan2.2_vae.safetensors' }),
  first: scene(start), ...(end !== '-' && { last: scene(end) }), ...(mid && { mid: scene(mid) }), ...(mid2 && { mid2: scene(mid2) }),
  pos: n('CLIPTextEncode', { clip: ['clip', 0], text: text + STYLE }), neg: n('ConditioningZeroOut', { conditioning: ['pos', 0] }),
  latent: n('Wan22StartEndLatent', { vae: ['vae', 0], width, height, length: Math.round(seconds * 6) * 4 + 1, start_image: ['first', 0], ...(end !== '-' && { end_image: ['last', 0] }), ...(mid && { mid_image: ['mid', 0], mid_at: +midAt }), ...(mid2 && { mid2_image: ['mid2', 0], mid2_at: +mid2At }) }),
  sample: n('KSampler', { model: ['shift', 0], positive: ['pos', 0], negative: ['neg', 0], latent_image: ['latent', 0], seed: +seed, steps: 4, cfg: 1, sampler_name: 'lcm', scheduler: 'simple', denoise: 1 }),
  decode: n('VAEDecodeTiled', { samples: ['sample', 0], vae: ['vae', 0], tile_size: 512, overlap: 64, temporal_size: 64, temporal_overlap: 8 }),
  video: n('CreateVideo', { images: ['decode', 0], fps: 24 }),
  save: n('SaveVideo', { video: ['video', 0], filename_prefix: 'layer/' + name, format: 'auto', codec: 'auto' }),
};
const r = await (await fetch(B + '/prompt', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ prompt }) })).json();
if (!r.prompt_id) { console.error('Rejected: ' + JSON.stringify(r).slice(0, 800)); process.exit(1); }
for (;;) {
  const h = (await (await fetch(B + '/history/' + r.prompt_id)).json())[r.prompt_id];
  if (h) {
    if (h.status.status_str !== 'success') { console.error('Failed: ' + JSON.stringify(h.status.messages.at(-1)).slice(0, 800)); process.exit(1); }
    const at = k => h.status.messages.find(m => m[0] === k)[1].timestamp, f = h.outputs.save.images[0];
    console.log(`${name} ${Math.round((at('execution_success') - at('execution_start')) / 1000)}s ${f.subfolder}/${f.filename}`);
    break;
  }
  await new Promise(f => setTimeout(f, 1000));
}
