// Reads a show file. If it has "tops", every top becomes a scene of its own, and this adds the turn in each top and the change between any two.
import { readFileSync } from 'node:fs';
export function readShow(file) {
  const s = JSON.parse(readFileSync(file, 'utf8')); if (!s.tops) return s;
  const names = Object.keys(s.tops), h = s.host, fill = (x, t) => x.replaceAll('{top}', s.tops[t].name).replaceAll('{print}', s.tops[t].letters);
  s.moves = {}; s.plans = { turn: {} }; h.scenes = {};
  for (const t of names) {
    s.moves[`turn_${t}`] = { to: t, label: 'standing up and turning around' }; s.plans.turn[t] = [`turn_${t}`]; h.scenes[t] = fill(h.scene, t); s.plans[`wear_${t}`] = {};
    h.actions[`wear_${t}`] = fill(h.wear, t);
    for (const from of names) if (from !== t) { s.moves[`${from}_${t}`] = { to: t, label: `changing into the ${s.tops[t].name} top` }; s.plans[`wear_${t}`][from] = [`${from}_${t}`]; }
  }
  return s;
}
