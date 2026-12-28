// Nonstop generated feed. Run: node server.mjs   Control page: http://127.0.0.1:8200   Clean view for OBS: /stage
import http from 'node:http';
import { readFileSync, writeFileSync, renameSync, existsSync, createReadStream, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACTIONS, COLORS, GARMENTS, understand, lookName } from './catalog.mjs';
import { makeRenderer } from './render.mjs';

const here = path.dirname(fileURLToPath(import.meta.url)), at = (...p) => path.join(here, ...p);
const cfg = JSON.parse(readFileSync(at('config.json'))), R = makeRenderer(cfg, here);
// library[look][idle | action] = [{file, seconds}]
const library = existsSync(at('library.json')) ? JSON.parse(readFileSync(at('library.json'))) : {};
const saveLibrary = () => { writeFileSync(at('library.tmp'), JSON.stringify(library, null, 1)); renameSync(at('library.tmp'), at('library.json')); };

let look = library[cfg.startLook]?.idle ? cfg.startLook : Object.keys(library).find(l => library[l].idle);
if (!look) { console.error('No standing loop in library.json yet.'); process.exit(1); }
let current = null, lastIdle = null, job = null, rendering = true, grow = false, avgClip = 58;
const play = [], jobs = [], log = [], viewers = new Set();

// ---- what viewers see ----
const send = (type, data) => { const m = `event: ${type}\ndata: ${JSON.stringify(data)}\n\n`; for (const v of viewers) v.write(m); };
const wait = () => (job ? job.secs : 0) + jobs.reduce((s, j) => s + j.secs, 0);
const state = () => ({ look: lookName(look), playing: current?.label, upNext: play.map(p => p.label), job: job && { label: job.label, since: job.since, secs: job.secs }, jobs: jobs.map(j => j.label), rendering, grow, log: log.slice(-30), looks: Object.keys(library).filter(l => library[l].idle).map(l => ({ name: lookName(l), moves: Object.keys(library[l]).filter(k => k !== 'idle') })) });
const update = () => send('state', state());

// ---- the feed clock: the server decides what plays when, so every viewer sees the same thing ----
function choose() {
  while (play.length) {
    const p = play.shift();
    if (p.look) { look = p.look; return { ...library[look].idle[0], label: `now wearing the ${lookName(look)}` }; }
    const c = library[look][p.action]?.[0];
    if (c) return { ...c, label: p.action };
  }
  const options = library[look].idle.filter(c => c.file !== lastIdle);
  const c = options[Math.floor(Math.random() * options.length)];
  lastIdle = c.file;
  return { ...c, label: 'standing' };
}
let clock;
function advance() {
  const startAt = current ? Math.max(current.startAt + current.seconds * 1000, Date.now() + 100) : Date.now() + 300;
  current = { ...choose(), startAt };
  send('clip', { ...current, now: Date.now() });
  update();
  clock = setTimeout(advance, startAt + current.seconds * 1000 - Date.now() - 600);
}

// ---- comments ----
function comment(user, text) {
  user = String(user || 'viewer').slice(0, 30); text = String(text || '').slice(0, 200).trim();
  if (!text) return;
  const want = understand(text, look), say = [];
  if (want.look && want.look !== look) {
    if (library[want.look]?.idle) { if (!play.some(p => p.look === want.look)) play.push({ look: want.look, label: lookName(want.look) }); say.push(`Changing into the ${lookName(want.look)}.`); }
    else say.push(ask({ look: want.look, what: 'idle' }));
  } else if (want.look) say.push(`Already wearing the ${lookName(look)}.`);
  if (want.action && !(want.look && want.look !== look && !library[want.look]?.idle)) {
    const target = want.look ?? look;
    if (library[target]?.[want.action]) { if (play.length < cfg.maxQueue) play.push({ action: want.action, label: want.action }); say.push(`Coming right up: ${want.action}.`); }
    else say.push(ask({ look: target, what: want.action }));
  }
  log.push({ user, text, reply: say.join(' ') || null, time: Date.now() });
  if (log.length > 200) log.shift();
  update();
}
function ask({ look: l, what, quiet }) {
  const same = j => j && j.look === l && j.what === what, name = what === 'idle' ? lookName(l) : `${what} in the ${lookName(l)}`;
  if (same(job) || jobs.some(same)) return `The ${name} is already on its way.`;
  if (!quiet && jobs.filter(j => !j.quiet).length >= cfg.maxQueue) return 'Too many requests right now, try again in a few minutes.';
  const j = { look: l, what, quiet, label: name, secs: avgClip + (what === 'idle' ? 12 : 0) };
  // Viewer requests go ahead of background filling.
  const i = quiet ? jobs.length : jobs.findIndex(x => x.quiet);
  jobs.splice(i < 0 ? jobs.length : i, 0, j);
  const secs = (job ? Math.max(5, job.secs - (Date.now() - job.since) / 1000) : 0) + jobs.slice(0, jobs.indexOf(j) + 1).reduce((s, x) => s + x.secs, 0);
  work();
  return rendering ? `Give me about ${Math.max(1, Math.round(secs / 60))} min for the ${name}.` : `The ${name} is queued, but rendering is paused.`;
}

// ---- background rendering, one job at a time ----
function fill() {
  if (!grow) return;
  for (const l of [look, ...Object.keys(library)]) for (const a of Object.keys(ACTIONS))
    if (library[l]?.idle && !library[l][a] && !failed.has(l + a)) { ask({ look: l, what: a, quiet: true }); return; }
}
const failed = new Set();
async function work() {
  if (job || !rendering) return;
  if (!jobs.length) fill();
  if (job || !jobs.length) return;
  job = { ...jobs.shift(), since: Date.now() }; update();
  const { look: l, what, quiet } = job;
  try {
    await R.start();
    const t = Date.now();
    if (!R.hasLookImage(l)) await R.outfit(l);
    const t2 = Date.now(), made = await R.clip(l, what);
    avgClip = Math.round(avgClip * 0.6 + (Date.now() - t2) / 1000 * 0.4);
    (library[l] ??= {})[what] = made; saveLibrary();
    console.log(`${l} ${what}: ready in ${Math.round((Date.now() - t) / 1000)}s`);
    if (!quiet) {
      if (what === 'idle') { play.push({ look: l, label: lookName(l) }); if (!library[l].turn) ask({ look: l, what: 'turn' }); }
      else if (l === look) play.push({ action: what, label: what });
    }
  } catch (e) {
    console.error(`${l} ${what}: ${e.message}`); failed.add(l + what);
    log.push({ user: 'feed', text: `Could not make the ${job.label}.`, reply: null, time: Date.now() });
  }
  job = null; update();
  if (rendering) work(); else R.stop();
}

// ---- web server, this PC only ----
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mp4': 'video/mp4' };
function file(req, res, f) {
  if (!existsSync(f)) { res.writeHead(404).end(); return; }
  const size = statSync(f).size, head = { 'content-type': TYPES[path.extname(f)] ?? 'application/octet-stream', 'accept-ranges': 'bytes', 'cache-control': f.endsWith('.mp4') ? 'max-age=60' : 'no-store' };
  const m = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range ?? '');
  if (!m) { res.writeHead(200, { ...head, 'content-length': size }); createReadStream(f).pipe(res); return; }
  const a = m[1] ? +m[1] : Math.max(0, size - +m[2]), b = m[1] && m[2] ? Math.min(+m[2], size - 1) : size - 1;
  if (a > b) { res.writeHead(416, { 'content-range': `bytes */${size}` }).end(); return; }
  res.writeHead(206, { ...head, 'content-range': `bytes ${a}-${b}/${size}`, 'content-length': b - a + 1 }); createReadStream(f, { start: a, end: b }).pipe(res);
}
const hosts = new Set([`127.0.0.1:${cfg.port}`, `localhost:${cfg.port}`]);
const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://x');
  if (!hosts.has(req.headers.host)) { res.writeHead(403).end(); return; }
  if (req.method === 'POST') {
    // JSON plus a same-site origin, so other websites open in the browser cannot post here.
    const origin = req.headers.origin;
    if (!/^application\/json/.test(req.headers['content-type'] ?? '') || (origin && !hosts.has(new URL(origin).host))) { res.writeHead(403).end(); return; }
    let body = '';
    for await (const c of req) if ((body += c).length > 4000) { res.writeHead(413).end(); return; }
    let d; try { d = JSON.parse(body || '{}'); } catch { res.writeHead(400).end(); return; }
    if (url.pathname === '/comment') comment(d.user, d.text);
    else if (url.pathname === '/settings') {
      if (typeof d.grow === 'boolean') grow = d.grow;
      if (typeof d.rendering === 'boolean') { rendering = d.rendering; if (!rendering && !job) R.stop(); }
      if (!grow) for (let i = jobs.length; i--;) if (jobs[i].quiet) jobs.splice(i, 1);
      update(); work();
    } else { res.writeHead(404).end(); return; }
    res.writeHead(204).end(); return;
  }
  if (url.pathname === '/events') {
    res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-store' });
    viewers.add(res); req.on('close', () => viewers.delete(res));
    res.write(`event: clip\ndata: ${JSON.stringify({ ...current, now: Date.now() })}\n\nevent: state\ndata: ${JSON.stringify(state())}\n\n`);
  } else if (url.pathname === '/catalog') { res.writeHead(200, { 'content-type': 'application/json' }).end(JSON.stringify({ colors: COLORS, garments: Object.keys(GARMENTS), actions: Object.keys(ACTIONS) }));
  } else if (/^\/clips\/[\w-]+\.mp4$/.test(url.pathname)) file(req, res, at(url.pathname));
  else if (url.pathname === '/') file(req, res, at('public/index.html'));
  else if (url.pathname === '/stage') file(req, res, at('public/stage.html'));
  else if (url.pathname === '/player.js') file(req, res, at('public/player.js'));
  else res.writeHead(404).end();
});
const bye = () => { clearTimeout(clock); R.stop(); process.exit(0); };
process.on('SIGINT', bye); process.on('SIGTERM', bye);
server.listen(cfg.port, '127.0.0.1', () => { console.log(`Feed running at http://127.0.0.1:${cfg.port}`); advance(); });
