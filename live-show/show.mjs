// The talking try-on show. Run: node show.mjs   Control page: http://127.0.0.1:8200   Clean view for OBS: /stage
import http from 'node:http';
import { spawn } from 'node:child_process';
import { makeBrain } from './brain.mjs';
import { readShow } from './script.mjs';
import { createInterface } from 'node:readline';
import { readFileSync, existsSync, createReadStream, statSync, openSync, readdirSync, unlinkSync } from 'node:fs';
import { open } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url)), at = (...p) => path.join(here, ...p), read = f => JSON.parse(readFileSync(at(f), 'utf8'));
const cfg = read('config.json'), port = cfg.port, key = process.argv[2] ?? 'gym';
const script = readShow(at(`show/${key}.json`)), made = read(`clips/${key}_show.json`);
const endPose = c => c.at ?? script.moves[c.move].to;
const beats = [...made.beats, ...made.fillers], step = m => beats.findIndex(b => b.move === m);

// ---- what viewers see ----
let current = null, next = 0, clock, extra = [], idles = 0;
const brain = makeBrain({ ...cfg.answers, model: at(cfg.answers.model), log: at('answers.log'), script });
const log = [], viewers = new Set(), stats = { replies: [], idles: 0 };
const send = (type, data) => { const m = `event: ${type}\ndata: ${JSON.stringify(data)}\n\n`; for (const v of viewers) v.write(m); };
const state = () => ({ garment: script.name, playing: current?.label, saying: current?.say ?? '', pose: current && endPose(current), voiceReady: voiceReady && brain.ready, preparing: pending.length, log: log.slice(-30), stats });
const update = () => send('state', state());

// ---- live voice: a Python worker keeps the voice and lip models loaded ----
let voiceReady = false, worker = null, seq = Date.now(), closing = false;
const pending = [], waiting = new Map(), growing = new Set();
// Every reply is new, so last time's reply clips are cleared.
for (const f of readdirSync(at('clips'))) if (/^reply_[0-9a-f]+\.mp4$/.test(f)) unlinkSync(at('clips', f));
function startWorker(tries = 0) {
  worker = spawn(at('.venv/Scripts/python.exe'), [at(script.worker), 'serve', at(`show/${key}.json`)], { cwd: here, windowsHide: true, env: { ...process.env, PYTHONUTF8: '1' }, stdio: ['pipe', 'pipe', openSync(at('talker.log'), 'w')] });
  worker.stdin.on('error', () => {});
  createInterface({ input: worker.stdout }).on('line', line => {
    let d; try { d = JSON.parse(line); } catch { return; }
    if (d.ready) { voiceReady = true; tries = 0; console.log('Live voice ready'); update(); return; }
    if (d.live) growing.add(d.file);          // still being drawn, already playable
    if (d.done) { growing.delete(d.done); return; }
    waiting.get(d.id)?.(d); waiting.delete(d.id);
  });
  worker.on('exit', code => {
    voiceReady = false; growing.clear(); for (const f of waiting.values()) f({ error: 'voice stopped' }); waiting.clear();
    if (closing) return;
    console.error(`Live voice stopped (${code}), see talker.log. The show carries on.`); update();
    if (tries < 3) setTimeout(() => startWorker(tries + 1), 5000);
  });
}
function speak(pose, text) {
  return new Promise(done => { const id = ++seq; waiting.set(id, done); worker.stdin.write(JSON.stringify({ id, name: id.toString(16), at: pose, text }) + '\n'); });
}

// ---- the show clock: every clip starts and ends on a fixed scene, so any that share a scene can follow each other ----
function choose() {
  const pose = current ? endPose(current) : script.start;
  const r = pending[0], leaving = extra.some(m => script.moves[m].to !== pose);   // a promised change of scene comes before the next answer
  if (r && r.pose === pose && r.clip && !leaving) {
    pending.shift(); idles = 0;
    const [moves, then] = plan(r.action, pose);
    extra.push(...moves); if (then != null) next = then;
    stats.replies.push({ comment: r.entry.text, action: r.action, waited: +((Date.now() - r.since) / 1000).toFixed(1), understanding: r.thought, speaking: r.clip.totalSecs });
    return { ...r.clip, at: pose, say: r.text, label: `answering ${r.entry.user}` };
  }
  // Listen quietly only if the reply is nearly ready, or if the next step would leave the scene it was made for. Otherwise keep talking.
  if (r && r.pose === pose && !r.clip && !(script.tops && leaving) && idles < (script.streams ? 5 : 3)) {
    const left = (script.streams ? (r.text ? 2 + r.text.length / 40 : 5) : r.text ? 2.5 + r.text.length / 9 : 12) - (Date.now() - r.asked) / 1000;
    if (left < 3.5 || extra.length || endPose(beats[next]) !== pose) { idles++; stats.idles++; return { ...made.idle[pose], at: pose, label: 'listening' }; }
  }
  idles = 0;
  const m = extra.shift(), b = m ? { ...made.moves[m], move: m } : beats[next % beats.length]; if (!m) next = (next + 1) % beats.length;
  // A reply made for another scene is remade for the scene we are heading to.
  const c = { ...b, label: b.move ? script.moves[b.move].label : 'talking' };
  if (r && r.pose !== endPose(c)) { if (r.text) prepare(r, endPose(c)); else r.pose = endPose(c); }
  return c;
}
const LEAD = script.streams ? 800 : 1500;   // time for the page to load the next clip
function advance() {
  const startAt = current ? Math.max(current.startAt + current.seconds * 1000, Date.now() + 100) : Date.now() + 300;
  current = { ...choose(), startAt };
  send('clip', { ...current, now: Date.now() }); update();
  clock = setTimeout(advance, startAt + current.seconds * 1000 - Date.now() - LEAD);
}

// What to show for an action from each scene, and where the script carries on afterwards.
function plan(action, pose) {
  const path = script.plans[action]?.[pose] ?? [];
  if (!path.length) return [[], null];
  const last = path.at(-1), to = script.moves[last].to;
  // With several tops: after a change, carry on with the talk about that top. After a turn, carry on where the script was, without turning twice in a row.
  if (script.tops) return [path, to !== pose ? beats.findIndex(b => b.at === to) : beats[next % beats.length].move === last ? next + 1 : null];
  // Asked for a closer look: carry on with the fabric talk, which is told while holding the jacket.
  return [path, step(script.resumeAfter?.[action] ?? last) + 1];
}

// ---- comments: understood by the local answer model, then spoken in the cloned voice ----
let thinking = Promise.resolve();
async function prepare(r, pose) {
  if (script.tops && r.text && r.for !== pose) { r.text = null; r.entry.said = false; }   // another top is on now, so the answer may be different
  r.pose = pose; r.clip = null; r.asked = Date.now();
  if (!r.text) {
    const t = Date.now();
    try { Object.assign(r, await (thinking = thinking.catch(() => {}).then(() => brain.ask(r.entry.text, pose, log.filter(l => l.said).map(l => ({ text: l.text, reply: l.reply })))))); }
    catch (e) { console.error(e.message); return drop(r, '(could not answer)'); }
    r.thought = +((Date.now() - t) / 1000).toFixed(1);
    // Asked for something that was already happening, or about to, when the comment arrived: it is being shown, so don't do it twice.
    if (Object.values(script.plans[r.action] ?? {}).some(p => r.onScreen.includes(p.at(-1)))) return drop(r, '(already on screen)');
    if (r.action === 'skip' || !r.say) return drop(r, '(not about the show, so it carries on)');
    r.text = r.say; r.for = pose; r.entry.reply = r.say; r.entry.said = true; r.entry.action = r.action; update();
    pose = r.pose;   // the show may have moved on while thinking
  }
  const clip = await speak(pose, r.text);
  if (r.pose !== pose) return;
  if (clip.error) return drop(r, '(could not make the reply)');
  r.clip = clip; update();
}
function drop(r, why) { const i = pending.indexOf(r); if (i >= 0) pending.splice(i, 1); r.entry.reply = why; r.entry.said = false; update(); }
function comment(user, text) {
  user = String(user || 'viewer').slice(0, 30); text = String(text || '').slice(0, 200).trim();
  if (!text) return;
  const entry = { user, text, reply: null, time: Date.now() };
  log.push(entry); if (log.length > 200) log.shift();
  if (!voiceReady || !brain.ready) entry.reply = '(live replies are still loading)';
  else if (pending.length >= 5) entry.reply = '(too many comments right now)';
  else { const r = { entry, since: Date.now(), onScreen: [current?.move, ...extra] }; pending.push(r); prepare(r, endPose(current)); }
  update();
}

// ---- web server, this PC only ----
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mp4': 'video/mp4' };
// Sends a clip while it is still being written, and ends when the worker says it is complete.
async function follow(res, f) {
  const h = await open(f), buf = Buffer.alloc(1 << 18); let gone = false; res.on('close', () => { gone = true; });
  res.writeHead(200, { 'content-type': 'video/mp4', 'cache-control': 'no-store' });
  try {
    while (!gone) {
      const busy = growing.has(path.basename(f)), { bytesRead } = await h.read(buf, 0, buf.length, null);
      if (bytesRead) { if (!res.write(Buffer.from(buf.subarray(0, bytesRead)))) await new Promise(ok => { res.once('drain', ok); res.once('close', ok); }); }
      else if (!busy) break;
      else await new Promise(ok => setTimeout(ok, 30));
    }
  } finally { await h.close(); res.end(); }
}
function file(req, res, f) {
  if (!existsSync(f)) { res.writeHead(404).end(); return; }
  if (growing.has(path.basename(f))) { follow(res, f).catch(e => { console.error('clip', e.message); res.destroy(); }); return; }
  const size = statSync(f).size, head = { 'content-type': TYPES[path.extname(f)], 'accept-ranges': 'bytes', 'cache-control': 'no-cache' };
  const m = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range ?? '');
  if (!m) { res.writeHead(200, { ...head, 'content-length': size }); createReadStream(f).pipe(res); return; }
  const a = m[1] ? +m[1] : Math.max(0, size - +m[2]), b = m[1] && m[2] ? Math.min(+m[2], size - 1) : size - 1;
  if (a > b) { res.writeHead(416, { 'content-range': `bytes */${size}` }).end(); return; }
  res.writeHead(206, { ...head, 'content-range': `bytes ${a}-${b}/${size}`, 'content-length': b - a + 1 }); createReadStream(f, { start: a, end: b }).pipe(res);
}
const hosts = new Set([`127.0.0.1:${port}`, `localhost:${port}`]);
const PAGES = { '/': 'public/show.html', '/stage': 'public/stage.html', '/player.js': 'public/player.js' };
http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://x');
  if (!hosts.has(req.headers.host)) { res.writeHead(403).end(); return; }
  if (req.method === 'POST') {
    // JSON plus a same-site origin, so other websites open in the browser cannot post here.
    const origin = req.headers.origin;
    if (!/^application\/json/.test(req.headers['content-type'] ?? '') || (origin && !hosts.has(origin.replace('http://', '')))) { res.writeHead(403).end(); return; }
    let body = '';
    for await (const c of req) if ((body += c).length > 4000) { res.writeHead(413).end(); return; }
    let d; try { d = JSON.parse(body); } catch { res.writeHead(400).end(); return; }
    if (url.pathname !== '/comment') { res.writeHead(404).end(); return; }
    comment(d?.user, d?.text); res.writeHead(204).end(); return;
  }
  if (url.pathname === '/events') {
    res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-store' });
    viewers.add(res); req.on('close', () => viewers.delete(res));
    res.write(`event: clip\ndata: ${JSON.stringify({ ...current, now: Date.now() })}\n\nevent: state\ndata: ${JSON.stringify(state())}\n\n`);
  } else if (/^\/clips\/[\w-]+\.mp4$/.test(url.pathname)) file(req, res, at(url.pathname));
  else if (PAGES[url.pathname]) file(req, res, at(PAGES[url.pathname]));
  else res.writeHead(404).end();
}).listen(port, '127.0.0.1', () => { console.log(`Show running at http://127.0.0.1:${port}`); startWorker(); advance();
  brain.start().then(ok => { console.log(ok ? 'Answer model ready' : 'Answer model did not start, see answers.log.err'); update(); }); });
const bye = () => { closing = true; clearTimeout(clock); worker?.kill(); brain.stop(); process.exit(0); };
process.on('SIGINT', bye); process.on('SIGTERM', bye);
