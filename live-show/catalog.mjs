// Everything a comment can trigger. Viewer text never reaches the image or video models: only these fixed phrases do.
export const COLORS = ['navy', 'blue', 'green', 'red', 'burgundy', 'black', 'white', 'grey', 'brown', 'beige', 'cream', 'olive', 'orange', 'yellow', 'pink', 'purple', 'teal'];
const COLOR_ALIASES = { gray: 'grey', maroon: 'burgundy', tan: 'beige', khaki: 'beige' };

export const GARMENTS = {
  suit: { words: /\b(suits?|blazer|tux(edo)?)\b/, color: 'navy', text: c => `a well-tailored ${c} linen two-piece suit, single-breasted jacket with notch lapels, one button fastened, matching full-length ${c} linen trousers, an open-collar white linen shirt, brown leather loafers` },
  hoodie: { words: /\b(hoodie|hoody|sweatshirt)\b/, color: 'grey', text: c => `a plain ${c} heavyweight cotton hoodie with the hood down, full-length dark blue jeans, white sneakers` },
  sweater: { words: /\b(sweater|jumper|knit)\b/, color: 'cream', text: c => `a ${c} chunky wool crew-neck sweater, full-length dark grey wool trousers, brown leather boots` },
  tshirt: { words: /\b(t-?shirt|tee)\b/, color: 'white', text: c => `a plain ${c} cotton crew-neck t-shirt, full-length dark blue jeans, white sneakers` },
  kurta: { words: /\bkurta\b/, color: 'white', text: c => `a knee-length ${c} cotton kurta with a band collar and subtle tonal embroidery, white straight trousers, tan leather sandals` },
  coat: { words: /\b(over)?coat\b/, color: 'beige', text: c => `a long ${c} wool overcoat worn open over a black roll-neck jumper, full-length black trousers, black leather boots` },
  leather: { words: /\bleather\b/, color: 'black', text: c => `a ${c} leather biker jacket over a white t-shirt, full-length black jeans, black boots` },
};

const END = 'then returns to standing still facing the camera with his arms at his sides.';
export const ACTIONS = {
  wave: { words: /\b(wave|hi|hello|hey|namaste)\b/, text: 'He smiles warmly, raises his right hand and waves hello to the camera, then lowers his hand back to his side.', seed: 33 },
  turn: { words: /\b(turn|spin|rotate|side|360)\b/, text: 'He slowly rotates his whole body to his left, feet stepping, until seen from a three-quarter side angle, pauses, then rotates back to face the camera, hands low by his thighs.', seed: 22 },
  nod: { words: /\b(nod|yes|agree)\b/, text: `He nods his head twice with a friendly smile, ${END}`, seed: 41 },
  thumbsup: { words: /\b(thumbs?( ?up)?|like|nice|great)\b/, text: `He raises his right hand and gives a clear thumbs up with a smile, ${END}`, seed: 42 },
  laugh: { words: /\b(laugh|lol|haha+|funny|smile)\b/, text: `He laughs naturally, shoulders moving a little, ${END}`, seed: 43 },
  pockets: { words: /\bpockets?\b/, text: `He slides both hands into his trouser pockets, stands relaxed for a moment, takes them out, ${END}`, seed: 44 },
  dance: { words: /\b(dance|groove|moves)\b/, text: `He does a small relaxed dance on the spot, swaying his hips and shoulders to a beat, ${END}`, seed: 45 },
  shrug: { words: /\b(shrug|dunno|idk)\b/, text: `He shrugs his shoulders with open palms and a playful look, ${END}`, seed: 46 },
};
export const IDLE = 'He stands calmly, breathing gently, blinking, tiny natural weight shifts, arms relaxed at his sides.';

const COLOR_RE = new RegExp(`\\b(${[...COLORS, ...Object.keys(COLOR_ALIASES)].join('|')})\\b`);
export function understand(text, current) {
  const t = text.toLowerCase(), found = t.match(COLOR_RE)?.[1], color = COLOR_ALIASES[found] ?? found;
  const garment = Object.keys(GARMENTS).find(g => GARMENTS[g].words.test(t));
  const action = Object.keys(ACTIONS).find(a => ACTIONS[a].words.test(t));
  const [, nowGarment] = current.split('-');
  const g = garment ?? nowGarment;
  return { look: color || garment ? `${color ?? GARMENTS[g].color}-${g}` : null, action: action ?? null };
}
export const lookName = id => id.replace('-', ' ').replace('tshirt', 't-shirt').replace('leather', 'leather jacket');
export const lookText = id => { const [c, g] = id.split('-'); return GARMENTS[g].text(c); };
