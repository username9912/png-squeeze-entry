// png-squeeze entry: lossless PNG recompression for 1280x720 RGBA screenshots.
// Pipeline per instance: decode -> analyse (opaque/grey/<=256 colours) -> screen colour-type forms
// (palette by count/luminance, grey, RGB/RGBA, tRNS key) x filter choices by zlib level 6 ->
// brute-force per-row filter choice on the winning form -> final stream is the smallest of
// zlib level 9 (two strategies) and an optimal-parsing deflate (hash-chain matches, DP parse with
// Huffman-cost iteration, block splitting). Deterministic: every budget is by work, never the clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync, inflateSync } from 'node:zlib';

// ---------- PNG codec ----------
const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };
const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c; }
  return t;
})();
function crc32(bytes, start = 0, end = bytes.length) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}
const ascii = (s) => Uint8Array.from(s, (ch) => ch.charCodeAt(0));
function pngOf(chunks) {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out.set(ascii(type), at + 4);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}
function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width); v.setUint32(4, height);
  d[8] = 8; d[9] = colourType;
  return d;
}
function paeth(a, b, c) {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p, pb = p > b ? p - b : b - p, pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}
function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) out.set(cur);
  else if (type === 1) { for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0); }
  else if (type === 2) { for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]); }
  else if (type === 3) { for (let i = 0; i < n; i++) out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1); }
  else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0, b = prev === null ? 0 : prev[i], c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}
function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) { const v = row[i]; s += v < 128 ? v : 256 - v; }
  return s;
}
/** Decode a PNG (the contest's accepted set) to RGBA. Throws on anything unreadable. */
function decodePng(bytes) {
  if (bytes.length < 8 || SIGNATURE.some((b, i) => bytes[i] !== b)) throw new Error('no PNG signature');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8, header = null, palette = null, trns = null;
  const idat = [];
  while (at < bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = { width: dv.getUint32(0), height: dv.getUint32(4), colourType: data[9] };
    } else if (type === 'PLTE') palette = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') break;
  }
  const { width, height, colourType } = header;
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat));
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)], src = y * (stride + 1) + 1, o = y * stride, p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) { for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0); }
    else if (ft === 2) { for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0); }
    else if (ft === 3) { for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1); }
    else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0, b = y > 0 ? samples[p + i] : 0, c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) rgba.set(samples);
  else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s]; rgba[d + 1] = samples[s + 1]; rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) { const g = samples[i]; rgba[d] = rgba[d + 1] = rgba[d + 2] = g; rgba[d + 3] = g === key ? 0 : 255; }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) { rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s]; rgba[d + 3] = samples[s + 1]; }
  } else {
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3]; lut[e * 4 + 1] = palette[e * 3 + 1]; lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) { const e = samples[i] * 4; rgba[d] = lut[e]; rgba[d + 1] = lut[e + 1]; rgba[d + 2] = lut[e + 2]; rgba[d + 3] = lut[e + 3]; }
  }
  return { width, height, rgba };
}

// ---------- image analysis & forms ----------
function wordsOf(rgba) {
  const at = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  return new Uint32Array(at.buffer, at.byteOffset, at.length >>> 2);
}
function analyse(rgba) {
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  let opaque = true, grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) { if (counts.size === 256) many = true; else counts.set(c, 1); }
      else counts.set(c, k + 1);
    }
  }
  const colours = many ? null : [...counts.keys()].map((c) => {
    const b = new Uint8Array(Uint32Array.of(c).buffer);
    return { rgba: [b[0], b[1], b[2], b[3]], word: c, count: counts.get(c) };
  });
  return { opaque, grey, colours };
}
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v; else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}
function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) { out[s] = rgba[d]; out[s + 1] = rgba[d + 3]; }
    else { out[s] = rgba[d]; out[s + 1] = rgba[d + 1]; out[s + 2] = rgba[d + 2]; }
  }
  return out;
}
function paletteOrder(colours, order) {
  const lum = (c) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  return [...colours].sort((x, y) => {
    const ta = x.rgba[3] === 255 ? 1 : 0, tb = y.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
}
function paletteForm(rgba, colours, order) {
  const entries = paletteOrder(colours, order);
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0]; plte[i * 3 + 1] = c.rgba[1]; plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i]);
  return { plte, trns, indices };
}
function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    for (const order of ['count', 'luminance']) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct, trns = null;
  if (grey) { ct = opaque || key !== null ? 0 : 4; if (key !== null) trns = Uint8Array.of(0, key); }
  else { ct = opaque || key !== null ? 2 : 6; if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff); }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns });
  return forms;
}

// ---------- filtering ----------
const BRUTE_CONTEXT = 32768;
function pairsOf(row, seen, stamp) {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) { seen[pair] = stamp; n++; }
  }
  return n;
}
function filtered(samples, width, height, bpp, choice) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = Array.from({ length: 5 }, (_, t) => { const row = new Uint8Array(stride + 1); row[0] = t; return row; });
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    let type = 0, best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      let cost;
      if (choice === 'minsum') cost = signedSum(trial[t].subarray(1));
      else if (choice === 'pairs') cost = pairsOf(trial[t].subarray(1), seen, ++stamp);
      else cost = deflateSync(trial[t], before.length === 0 ? { level: 4, memLevel: 9 } : { level: 4, memLevel: 9, dictionary: before }).length;
      if (cost < best) { best = cost; type = t; }
    }
    raw.set(trial[type], at);
  }
  return raw;
}
const SCREEN = { level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };
const chunkBytes = (form) => (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);
const PALETTE_CHOICES = [0, 'minsum', 'pairs'];
const CHANNEL_CHOICES = [0, 1, 2, 4, 'minsum', 'pairs'];

/** Screen forms x cheap filter choices at zlib L6; return the best {form, data, bytes} (bytes incl. PLTE/tRNS chunks). */
function screenBest(rgba, width, height) {
  let best = null;
  for (const form of formsOf(rgba)) {
    const chunks = chunkBytes(form);
    const choices = form.colourType === 3 ? PALETTE_CHOICES : CHANNEL_CHOICES;
    for (const choice of choices) {
      const data = filtered(form.samples, width, height, form.bpp, choice);
      const bytes = deflateSync(data, SCREEN).length + chunks;
      if (best === null || bytes < best.bytes) best = { form, data, bytes };
    }
  }
  return best;
}

// ---------- optimal-parsing deflate ----------

const LENGTH_BASE = [3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258];
const LENGTH_EXTRA = [0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0];
const DIST_BASE = [1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577];
const DIST_EXTRA = [0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13];

function lengthCode(len) {
  let i = 28;
  while (i > 0 && LENGTH_BASE[i] > len) i--;
  return i;
}
function distCode(dist) {
  let i = 29;
  while (i > 0 && DIST_BASE[i] > dist) i--;
  return i;
}

/** Length-limited Huffman code lengths (maxBits) from symbol counts: heap Huffman + zlib-style overflow fix. */
function huffmanLengths(counts, maxBits = 15) {
  const n = counts.length;
  const lengths = new Uint8Array(n);
  const used = [];
  for (let i = 0; i < n; i++) if (counts[i] > 0) used.push(i);
  if (used.length === 0) return lengths;
  if (used.length === 1) { lengths[used[0]] = 1; return lengths; }
  // Build Huffman tree with a binary heap over node ids; leaves 0..used-1 map to symbols.
  const m = used.length;
  const weight = new Float64Array(2 * m);
  const parent = new Int32Array(2 * m).fill(-1);
  for (let i = 0; i < m; i++) weight[i] = counts[used[i]];
  const heap = [];
  const hpush = (v) => {
    heap.push(v);
    let i = heap.length - 1;
    while (i > 0) { const p = (i - 1) >> 1; if (weight[heap[p]] <= weight[heap[i]]) break; const t = heap[p]; heap[p] = heap[i]; heap[i] = t; i = p; }
  };
  const hpop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        let l = 2 * i + 1, r = l + 1, s = i;
        if (l < heap.length && weight[heap[l]] < weight[heap[s]]) s = l;
        if (r < heap.length && weight[heap[r]] < weight[heap[s]]) s = r;
        if (s === i) break;
        const t = heap[s]; heap[s] = heap[i]; heap[i] = t; i = s;
      }
    }
    return top;
  };
  for (let i = 0; i < m; i++) hpush(i);
  let nodes = m;
  while (heap.length > 1) {
    const a = hpop(), b = hpop();
    weight[nodes] = weight[a] + weight[b];
    parent[a] = nodes; parent[b] = nodes;
    hpush(nodes);
    nodes++;
  }
  const depth = new Int32Array(m);
  let maxDepth = 0;
  for (let i = 0; i < m; i++) {
    let d = 0, x = i;
    while (parent[x] !== -1) { d++; x = parent[x]; }
    depth[i] = d;
    if (d > maxDepth) maxDepth = d;
  }
  if (maxDepth <= maxBits) {
    for (let i = 0; i < m; i++) lengths[used[i]] = depth[i];
    return lengths;
  }
  // Overflow fix: clamp depths to maxBits, then repeatedly split the deepest shorter leaf and drop one
  // maxBits leaf; each step reduces the Kraft excess (in units of 2^-maxBits) by exactly 1.
  const blCount = new Int32Array(maxBits + 1);
  for (let i = 0; i < m; i++) blCount[Math.min(depth[i], maxBits)]++;
  let excess = -Math.pow(2, maxBits);
  for (let bits = 1; bits <= maxBits; bits++) excess += blCount[bits] * Math.pow(2, maxBits - bits);
  while (excess > 0) {
    let bits = maxBits - 1;
    while (bits > 0 && blCount[bits] === 0) bits--;
    blCount[bits]--; blCount[bits + 1] += 2; blCount[maxBits]--;
    excess--;
  }
  // Assign shortest lengths to most frequent symbols.
  const order = used.map((s) => [counts[s], s]).sort((a, b) => b[0] - a[0]);
  let idx = 0;
  for (let bits = 1; bits <= maxBits; bits++) {
    for (let k = 0; k < blCount[bits]; k++) lengths[order[idx++][1]] = bits;
  }
  return lengths;
}

function canonicalCodes(lengths) {
  const n = lengths.length;
  const blCount = new Int32Array(16);
  for (let i = 0; i < n; i++) if (lengths[i]) blCount[lengths[i]]++;
  const next = new Int32Array(16);
  let code = 0;
  for (let bits = 1; bits <= 15; bits++) { code = (code + blCount[bits - 1]) << 1; next[bits] = code; }
  const codes = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    const l = lengths[i];
    if (!l) continue;
    let c = next[l]++;
    let r = 0;
    for (let k = 0; k < l; k++) { r = (r << 1) | (c & 1); c >>>= 1; }
    codes[i] = r;
  }
  return codes;
}

class BitWriter {
  constructor(capacity) { this.buf = new Uint8Array(capacity); this.pos = 0; this.bitbuf = 0; this.bitcnt = 0; }
  bits(value, count) {
    this.bitbuf |= (value << this.bitcnt);
    this.bitcnt += count;
    while (this.bitcnt >= 8) {
      if (this.pos >= this.buf.length) { const nb = new Uint8Array(this.buf.length * 2); nb.set(this.buf); this.buf = nb; }
      this.buf[this.pos++] = this.bitbuf & 0xff;
      this.bitbuf >>>= 8; this.bitcnt -= 8;
    }
  }
  finish() {
    if (this.bitcnt > 0) {
      if (this.pos >= this.buf.length) { const nb = new Uint8Array(this.buf.length + 1); nb.set(this.buf); this.buf = nb; }
      this.buf[this.pos++] = this.bitbuf & 0xff;
      this.bitbuf = 0; this.bitcnt = 0;
    }
    return this.buf.subarray(0, this.pos);
  }
}

const FR_MAX = 4;
/** Match finding with hash chains. Per position stores a Pareto frontier of (len, dist) pairs:
 *  frLen/frDist at [i*FR_MAX + k], frCount[i] entries, sorted by len ascending (dist strictly increasing).
 *  For a length l, the best distance is the first entry with len >= l. */
function findMatches(data, maxChain) {
  const N = data.length;
  const frLen = new Uint16Array(N * FR_MAX);
  const frDist = new Uint16Array(N * FR_MAX);
  const frCount = new Uint8Array(N);
  const HASH_SIZE = 32768;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(N).fill(-1);
  const ab = new ArrayBuffer((N + 8) & ~3);
  const u8 = new Uint8Array(ab); u8.set(data);
  const u32 = new Uint32Array(ab);
  const hashAt = (i) => (((u8[i] << 10) ^ (u8[i + 1] << 5) ^ u8[i + 2]) & (HASH_SIZE - 1));
  const matchLenAt = (i, j, max) => {
    let l = 0;
    if (((i - j) & 3) === 0 && (i & 3) === 0) {
      const wi = i >> 2, wj = j >> 2;
      while (l + 4 <= max && u32[wi + (l >> 2)] === u32[wj + (l >> 2)]) l += 4;
    }
    while (l < max && u8[i + l] === u8[j + l]) l++;
    return l;
  };
  // scratch frontier (len asc, dist strictly increasing)
  const sLen = new Int32Array(FR_MAX + 1);
  const sDist = new Int32Array(FR_MAX + 1);
  let skipUntil = 0;
  for (let i = 0; i < N; i++) {
    if (i + 3 <= N) {
      const h = hashAt(i);
      if (i < skipUntil) { prev[i] = head[h]; head[h] = i; continue; }
      let cand = head[h];
      let chain = 0;
      let fc = 0; // frontier count in scratch
      let bestLen = 0;
      const maxLen = Math.min(258, N - i);
      while (cand >= 0 && chain < maxChain) {
        const dist = i - cand;
        if (dist > 32768) break;
        if (bestLen === 0 || u8[cand + bestLen] === u8[i + bestLen]) {
          const l = matchLenAt(i, cand, maxLen);
          if (l >= 3) {
            if (l > bestLen) bestLen = l;
            // insert (l, dist) into frontier if not dominated
            let dominated = false;
            for (let k = 0; k < fc; k++) if (sLen[k] >= l && sDist[k] <= dist) { dominated = true; break; }
            if (!dominated) {
              // remove entries dominated by (l, dist): len <= l && dist >= dist
              let w = 0;
              for (let k = 0; k < fc; k++) {
                if (!(sLen[k] <= l && sDist[k] >= dist)) { sLen[w] = sLen[k]; sDist[w] = sDist[k]; w++; }
              }
              fc = w;
              // insert sorted by len ascending
              let pos = fc;
              while (pos > 0 && sLen[pos - 1] > l) { sLen[pos] = sLen[pos - 1]; sDist[pos] = sDist[pos - 1]; pos--; }
              sLen[pos] = l; sDist[pos] = dist; fc++;
              if (fc > FR_MAX) {
                // drop the middle entry with the smallest len gap to its neighbours (keep extremes)
                let drop = 1, dropGap = Infinity;
                for (let k = 1; k < fc - 1; k++) {
                  const gap = sLen[k + 1] - sLen[k - 1];
                  if (gap < dropGap) { dropGap = gap; drop = k; }
                }
                for (let k = drop; k < fc - 1; k++) { sLen[k] = sLen[k + 1]; sDist[k] = sDist[k + 1]; }
                fc--;
              }
            }
            if (l >= maxLen) break;
          }
        }
        cand = prev[cand];
        chain++;
        if (bestLen >= 128 && chain >= 8) break;
      }
      if (bestLen >= 128) skipUntil = i + bestLen;
      if (fc > 0) {
        frCount[i] = fc;
        const base = i * FR_MAX;
        for (let k = 0; k < fc; k++) { frLen[base + k] = sLen[k]; frDist[base + k] = sDist[k]; }
      }
      prev[i] = head[h];
      head[h] = i;
    }
  }
  return { frLen, frDist, frCount };
}

const CANDIDATE_LENGTHS = (() => {
  const s = new Set();
  for (let l = 3; l <= 10; l++) s.add(l);
  for (const b of LENGTH_BASE) s.add(b);
  s.add(258);
  return [...s].sort((a, b) => a - b);
})();
const CANDIDATE_SET = new Set(CANDIDATE_LENGTHS);
const LEN_IDX = new Int32Array(259);
const LEN_XTRA = new Int32Array(259);
for (let l = 3; l <= 258; l++) { const ci = lengthCode(l); LEN_IDX[l] = ci; LEN_XTRA[l] = LENGTH_EXTRA[ci]; }
const DIST_IDX = new Int32Array(32769);
const DIST_XTRA = new Int32Array(32769);
for (let d = 1; d <= 32768; d++) { const ci = distCode(d); DIST_IDX[d] = ci; DIST_XTRA[d] = DIST_EXTRA[ci]; }

function optimalParse(data, matches, litCost, distCost) {
  const N = data.length;
  const { frLen, frDist, frCount } = matches;
  const cost = new Int32Array(N + 1);
  const choiceLen = new Int32Array(N + 1);
  const choiceDist = new Int32Array(N + 1);
  const lenSymCost = new Int32Array(259);
  for (let l = 3; l <= 258; l++) lenSymCost[l] = litCost[257 + LEN_IDX[l]] + LEN_XTRA[l];
  const distSymCost = new Int32Array(32769);
  for (let d = 1; d <= 32768; d++) distSymCost[d] = distCost[DIST_IDX[d]] + DIST_XTRA[d];
  const BIG_LENGTHS = CANDIDATE_LENGTHS.filter((l) => l > 16);
  for (let i = N - 1; i >= 0; i--) {
    let best = litCost[data[i]] + cost[i + 1];
    let bl = 0, bd = 0;
    const fc = frCount[i];
    if (fc > 0) {
      const base = i * FR_MAX;
      const maxLen = frLen[base + fc - 1];
      // evaluate lengths: all 3..16, boundaries above, plus frontier breakpoints
      const upto = Math.min(maxLen, 16);
      let fk = 0;
      for (let l = 3; l <= upto; l++) {
        while (frLen[base + fk] < l) fk++;
        const md = frDist[base + fk];
        const c = lenSymCost[l] + distSymCost[md] + cost[i + l];
        if (c < best) { best = c; bl = l; bd = md; }
      }
      if (maxLen > 16) {
        for (const l of BIG_LENGTHS) {
          if (l > maxLen) break;
          let k = fk;
          while (frLen[base + k] < l) k++;
          const md = frDist[base + k];
          const c = lenSymCost[l] + distSymCost[md] + cost[i + l];
          if (c < best) { best = c; bl = l; bd = md; }
        }
        // frontier breakpoints above 16
        for (let k = 0; k < fc; k++) {
          const l = frLen[base + k];
          if (l <= 16) continue;
          const md = frDist[base + k];
          const c = lenSymCost[l] + distSymCost[md] + cost[i + l];
          if (c < best) { best = c; bl = l; bd = md; }
        }
      }
    }
    cost[i] = best; choiceLen[i] = bl; choiceDist[i] = bd;
  }
  const litCounts = new Float64Array(288);
  const distCounts = new Float64Array(30);
  const ops = [];
  let i = 0;
  while (i < N) {
    const l = choiceLen[i];
    if (l === 0) { ops.push([i, 0, 0]); litCounts[data[i]]++; i++; }
    else { ops.push([i, l, choiceDist[i]]); litCounts[257 + lengthCode(l)]++; distCounts[distCode(choiceDist[i])]++; i += l; }
  }
  litCounts[256]++;
  return { ops, litCounts, distCounts, bits: cost[0] };
}

function rleCodeLengths(lengths) {
  const seq = [];
  let i = 0;
  const n = lengths.length;
  while (i < n) {
    const v = lengths[i];
    let run = 1;
    while (i + run < n && lengths[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) { const take = Math.min(r, 138); seq.push([18, take - 11, 7]); r -= take; }
      if (r >= 3) { seq.push([17, r - 3, 3]); r = 0; }
      while (r-- > 0) seq.push([0, 0, 0]);
    } else {
      seq.push([v, 0, 0]);
      let r = run - 1;
      while (r >= 3) { const take = Math.min(r, 6); seq.push([16, take - 3, 2]); r -= take; }
      while (r-- > 0) seq.push([v, 0, 0]);
    }
    i += run;
  }
  const clCounts = new Float64Array(19);
  for (const [s] of seq) clCounts[s]++;
  return { seq, clCounts };
}

const CL_ORDER = [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15];

function ensureDistCodes(distLens) {
  let du = 0; for (let i = 0; i < 30; i++) if (distLens[i]) du++;
  if (du === 1) { for (let i = 0; i < 30; i++) if (!distLens[i]) { distLens[i] = 1; break; } }
  if (du === 0) { distLens[0] = 1; distLens[1] = 1; }
  return distLens;
}

/** Exact bit cost of a dynamic header for the given code lengths. */
function dynamicHeaderBits(litLens, distLens) {
  let hlit = 288;
  while (hlit > 257 && litLens[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLens[hdist - 1] === 0) hdist--;
  const allLens = new Uint8Array(hlit + hdist);
  allLens.set(litLens.subarray(0, hlit), 0);
  allLens.set(distLens.subarray(0, hdist), hlit);
  const { seq, clCounts } = rleCodeLengths(allLens);
  let clLens = huffmanLengths(clCounts, 7);
  let clUsed = 0; for (let i = 0; i < 19; i++) if (clLens[i]) clUsed++;
  if (clUsed === 1) { for (let i = 0; i < 19; i++) if (!clLens[i]) { clLens[i] = 1; break; } }
  let hclen = 19;
  while (hclen > 4 && clLens[CL_ORDER[hclen - 1]] === 0) hclen--;
  let bits = 3 + 5 + 5 + 4 + 3 * hclen;
  for (const [sym, , ebits] of seq) bits += clLens[sym] + ebits;
  return bits;
}

const FIXED_LIT_LENS = (() => {
  const l = new Uint8Array(288);
  for (let i = 0; i < 144; i++) l[i] = 8;
  for (let i = 144; i < 256; i++) l[i] = 9;
  for (let i = 256; i < 280; i++) l[i] = 7;
  for (let i = 280; i < 288; i++) l[i] = 8;
  return l;
})();
const FIXED_DIST_LENS = new Uint8Array(30).fill(5);

/** Bit cost of ops encoded with given lengths (excluding header), including EOB and extra bits. */
function opsBits(ops, data, litLens, distLens) {
  let bits = litLens[256];
  for (const [pos, len, dist] of ops) {
    if (len === 0) bits += litLens[data[pos]];
    else {
      const ci = lengthCode(len);
      bits += litLens[257 + ci] + LENGTH_EXTRA[ci];
      const di = distCode(dist);
      bits += distLens[di] + DIST_EXTRA[di];
    }
  }
  return bits;
}

/** Write ops as one block (dynamic or fixed) into writer w. */
function writeBlock(w, data, ops, litLens, distLens, bfinal, dynamic) {
  w.bits(bfinal ? 1 : 0, 1);
  if (!dynamic) {
    w.bits(1, 2);
  } else {
    w.bits(2, 2);
    let hlit = 288;
    while (hlit > 257 && litLens[hlit - 1] === 0) hlit--;
    let hdist = 30;
    while (hdist > 1 && distLens[hdist - 1] === 0) hdist--;
    const allLens = new Uint8Array(hlit + hdist);
    allLens.set(litLens.subarray(0, hlit), 0);
    allLens.set(distLens.subarray(0, hdist), hlit);
    const { seq, clCounts } = rleCodeLengths(allLens);
    let clLens = huffmanLengths(clCounts, 7);
    let clUsed = 0; for (let i = 0; i < 19; i++) if (clLens[i]) clUsed++;
    if (clUsed === 1) { for (let i = 0; i < 19; i++) if (!clLens[i]) { clLens[i] = 1; break; } }
    let hclen = 19;
    while (hclen > 4 && clLens[CL_ORDER[hclen - 1]] === 0) hclen--;
    const clCodes = canonicalCodes(clLens);
    w.bits(hlit - 257, 5);
    w.bits(hdist - 1, 5);
    w.bits(hclen - 4, 4);
    for (let i = 0; i < hclen; i++) w.bits(clLens[CL_ORDER[i]], 3);
    for (const [sym, extra, ebits] of seq) {
      w.bits(clCodes[sym], clLens[sym]);
      if (ebits) w.bits(extra, ebits);
    }
  }
  const litCodes = canonicalCodes(litLens);
  const distCodes = canonicalCodes(distLens);
  for (const [pos, len, dist] of ops) {
    if (len === 0) {
      const b = data[pos];
      w.bits(litCodes[b], litLens[b]);
    } else {
      const ci = lengthCode(len);
      const sym = 257 + ci;
      w.bits(litCodes[sym], litLens[sym]);
      if (LENGTH_EXTRA[ci]) w.bits(len - LENGTH_BASE[ci], LENGTH_EXTRA[ci]);
      const di = distCode(dist);
      w.bits(distCodes[di], distLens[di]);
      if (DIST_EXTRA[di]) w.bits(dist - DIST_BASE[di], DIST_EXTRA[di]);
    }
  }
  w.bits(litCodes[256], litLens[256]);
}

function adler32(bytes) {
  let a = 1, b = 0;
  for (let i = 0; i < bytes.length;) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) { a += bytes[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

/** Choose block boundaries: DP over segments of ~segSize input bytes. Returns array of [startOpIdx, endOpIdx). */
function splitBlocks(data, ops, segSize) {
  const N = data.length;
  // segment boundaries at op starts
  const segStarts = [0];
  let nextBoundary = segSize;
  for (let k = 0; k < ops.length; k++) {
    if (ops[k][0] >= nextBoundary) { segStarts.push(k); nextBoundary += segSize; }
  }
  segStarts.push(ops.length);
  const S = segStarts.length - 1;
  if (S <= 1) return [[0, ops.length]];
  // per-segment counts and extra bits
  const segLit = [], segDist = [], segExtra = [];
  for (let s = 0; s < S; s++) {
    const lc = new Float64Array(288), dc = new Float64Array(30);
    let extra = 0;
    for (let k = segStarts[s]; k < segStarts[s + 1]; k++) {
      const [pos, len, dist] = ops[k];
      if (len === 0) lc[data[pos]]++;
      else {
        const ci = lengthCode(len); lc[257 + ci]++; extra += LENGTH_EXTRA[ci];
        const di = distCode(dist); dc[di]++; extra += DIST_EXTRA[di];
      }
    }
    segLit.push(lc); segDist.push(dc); segExtra.push(extra);
  }
  // prefix sums
  const preLit = [new Float64Array(288)], preDist = [new Float64Array(30)], preExtra = [0];
  for (let s = 0; s < S; s++) {
    const lc = new Float64Array(288), dc = new Float64Array(30);
    for (let i = 0; i < 288; i++) lc[i] = preLit[s][i] + segLit[s][i];
    for (let i = 0; i < 30; i++) dc[i] = preDist[s][i] + segDist[s][i];
    preLit.push(lc); preDist.push(dc); preExtra.push(preExtra[s] + segExtra[s]);
  }
  const blockCost = (a, b) => { // segments [a,b)
    const lc = new Float64Array(288), dc = new Float64Array(30);
    for (let i = 0; i < 288; i++) lc[i] = preLit[b][i] - preLit[a][i];
    for (let i = 0; i < 30; i++) dc[i] = preDist[b][i] - preDist[a][i];
    lc[256]++; // EOB
    const extra = preExtra[b] - preExtra[a];
    // dynamic
    const ll = huffmanLengths(lc);
    const dl = ensureDistCodes(huffmanLengths(dc));
    let dyn = dynamicHeaderBits(ll, dl) + extra;
    for (let i = 0; i < 288; i++) dyn += lc[i] * ll[i];
    for (let i = 0; i < 30; i++) dyn += dc[i] * dl[i];
    // fixed
    let fix = 3 + extra;
    for (let i = 0; i < 288; i++) fix += lc[i] * FIXED_LIT_LENS[i];
    for (let i = 0; i < 30; i++) fix += dc[i] * FIXED_DIST_LENS[i];
    return Math.min(dyn, fix);
  };
  const MAX_BLOCK_SEGS = 32;
  const dp = new Float64Array(S + 1).fill(Infinity);
  const from = new Int32Array(S + 1);
  dp[0] = 0;
  for (let b = 1; b <= S; b++) {
    for (let a = Math.max(0, b - MAX_BLOCK_SEGS); a < b; a++) {
      const c = dp[a] + blockCost(a, b);
      if (c < dp[b]) { dp[b] = c; from[b] = a; }
    }
  }
  const blocks = [];
  let b = S;
  while (b > 0) { const a = from[b]; blocks.push([segStarts[a], segStarts[b]]); b = a; }
  blocks.reverse();
  return blocks;
}

/**
 * Optimal-parse deflate of `data` as a zlib stream.
 * opts: {maxChain, iterations, segSize}
 */
function optimalDeflate(data, opts = {}) {
  const maxChain = opts.maxChain ?? 64;
  const iterations = opts.iterations ?? 5;
  const segSize = opts.segSize ?? 65536;
  const matches = findMatches(data, maxChain);
  let litLens = FIXED_LIT_LENS.slice();
  let distLens = FIXED_DIST_LENS.slice();
  let parse = null;
  let _prevBits = Infinity;
  for (let it = 0; it < iterations; it++) {
    const litCost = new Int32Array(288);
    const distCost = new Int32Array(30);
    for (let i = 0; i < 288; i++) litCost[i] = litLens[i] === 0 ? 16 : litLens[i];
    for (let i = 0; i < 30; i++) distCost[i] = distLens[i] === 0 ? 16 : distLens[i];
    parse = optimalParse(data, matches, litCost, distCost);
    litLens = huffmanLengths(parse.litCounts);
    distLens = ensureDistCodes(huffmanLengths(parse.distCounts));
    if (_prevBits - parse.bits < 32) break;
    _prevBits = parse.bits;
  }
  const blocks = splitBlocks(data, parse.ops, segSize);
  const w = new BitWriter(Math.ceil(data.length / 2) + 4096);
  blocks.forEach(([s, e], idx) => {
    const ops = parse.ops.slice(s, e);
    // counts for this block
    const lc = new Float64Array(288), dc = new Float64Array(30);
    for (const [pos, len, dist] of ops) {
      if (len === 0) lc[data[pos]]++;
      else { lc[257 + lengthCode(len)]++; dc[distCode(dist)]++; }
    }
    lc[256]++;
    const ll = huffmanLengths(lc);
    const dl = ensureDistCodes(huffmanLengths(dc));
    const dynBits = dynamicHeaderBits(ll, dl) + opsBits(ops, data, ll, dl);
    const fixBits = 3 + opsBits(ops, data, FIXED_LIT_LENS, FIXED_DIST_LENS);
    const last = idx === blocks.length - 1;
    if (dynBits <= fixBits) writeBlock(w, data, ops, ll, dl, last, true);
    else writeBlock(w, data, ops, FIXED_LIT_LENS, FIXED_DIST_LENS, last, false);
  });
  const blockBytes = w.finish();
  const out = new Uint8Array(2 + blockBytes.length + 4);
  out[0] = 0x78; out[1] = 0x9c;
  out.set(blockBytes, 2);
  new DataView(out.buffer).setUint32(2 + blockBytes.length, adler32(data));
  return out;
}

// ---------- squeeze one image ----------
function pngOfForm(width, height, form, idat) {
  const chunks = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

function squeeze(rgba, width, height) {
  const screened = screenBest(rgba, width, height);
  const { form } = screened;
  // Candidate filtered streams: screen winner, plus brute-force filter choice on the same form.
  // Pick between them by zlib level 6 size, then compress the winner hard.
  let bestData = screened.data;
  let bestL6 = screened.bytes;
  if (form.colourType !== 3) {
    const bruteData = filtered(form.samples, width, height, form.bpp, 'brute');
    let same = bruteData.length === screened.data.length;
    if (same) for (let i = 0; i < bruteData.length; i++) if (bruteData[i] !== screened.data[i]) { same = false; break; }
    if (!same) {
      const b6 = deflateSync(bruteData, SCREEN).length + chunkBytes(form);
      if (b6 < bestL6) { bestL6 = b6; bestData = bruteData; }
    }
  }
  let bestStream = null;
  for (const opts of [{ level: 9, memLevel: 9 }, { level: 9, memLevel: 9, strategy: constants.Z_FILTERED }]) {
    const stream = deflateSync(bestData, opts);
    if (bestStream === null || stream.length < bestStream.length) bestStream = stream;
  }
  const _dl = bestData.length;
  const opt = optimalDeflate(bestData, {
    maxChain: _dl <= 1048576 ? 128 : 64,
    iterations: 2,
    segSize: 32768,
  });
  if (opt.length < bestStream.length) bestStream = opt;
  return pngOfForm(width, height, form, new Uint8Array(bestStream.buffer, bestStream.byteOffset, bestStream.length));
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const image = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), squeeze(image.rgba, image.width, image.height));
}
