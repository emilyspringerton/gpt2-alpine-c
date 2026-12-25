// Emily's GPT-2 in the browser: tokenizer, sampler and the bridge to emily.wasm.
// No dependencies. Used by worker.js on the page and by test.mjs in node.

const SPLIT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
export const END = 50256;

export class Tokenizer {
  constructor(buffer) {                       // weights/tokenizer.bin, see scripts/build_tokenizer_bin.py
    const dv = new DataView(buffer), n = dv.getInt32(0, true);
    let o = 4;
    this.bytes = new Array(n); this.byteId = new Int32Array(256);
    for (let i = 0; i < n; i++) {
      const len = dv.getInt32(o, true); o += 4;
      this.bytes[i] = new Uint8Array(buffer, o, len); o += len;
      if (len === 1) this.byteId[this.bytes[i][0]] = i;
    }
    const m = dv.getInt32(o, true); o += 4;
    this.merges = new Map();                  // (first, second) -> [rank, result]
    for (let r = 0; r < m; r++, o += 12)
      this.merges.set(dv.getInt32(o, true) * 65536 + dv.getInt32(o + 4, true), [r, dv.getInt32(o + 8, true)]);
    this.enc = new TextEncoder();
  }
  encode(text) {
    const out = [];
    for (const piece of text.match(SPLIT) || []) {
      const ids = Array.from(this.enc.encode(piece), b => this.byteId[b]);
      for (;;) {
        let best = null, at = -1;
        for (let i = 0; i + 1 < ids.length; i++) {
          const m = this.merges.get(ids[i] * 65536 + ids[i + 1]);
          if (m && (!best || m[0] < best[0])) { best = m; at = i; }
        }
        if (!best) break;
        ids.splice(at, 2, best[1]);
      }
      out.push(...ids);
    }
    return out;
  }
}

export class Emily {
  // model: Uint8Array views or a loader that writes the parts straight into memory (see create)
  static async create({ wasm, meta, tokenizer, ctx = 512, writeParts }) {
    const { instance } = await WebAssembly.instantiate(wasm, {});
    const e = new Emily(), x = instance.exports;
    Object.assign(e, { x, meta, ctx, tok: new Tokenizer(tokenizer), cache: [] });
    const need = x.emily_bytes(meta.bytes, ctx, meta.layers, meta.embd, meta.vocab) >>> 0;
    const grow = Math.ceil((need - x.memory.buffer.byteLength) / 65536);
    if (grow > 0) x.memory.grow(grow);
    await writeParts(new Uint8Array(x.memory.buffer, x.emily_model_ptr(), meta.bytes));
    if (x.emily_init(ctx) >>> 0 !== meta.bytes) throw new Error("The model file does not match this engine.");
    return e;
  }

  // Runs the tokens the cache has not seen yet and returns the logits after the last one.
  feed(tokens) {
    let same = 0;
    while (same < this.cache.length && same < tokens.length - 1 && this.cache[same] === tokens[same]) same++;
    this.cache.length = same;
    let p = 0;
    for (let i = same; i < tokens.length; i++) { p = this.x.emily_step(tokens[i], i, i === tokens.length - 1 ? 1 : 0); this.cache.push(tokens[i]); }
    return new Float32Array(this.x.memory.buffer, p, this.meta.vocab);
  }

  sample(logits, recent, { temperature = 0.8, topK = 40, topP = 0.95, penalty = 1.15 } = {}) {
    if (penalty !== 1) for (const t of new Set(recent)) logits[t] = logits[t] > 0 ? logits[t] / penalty : logits[t] * penalty;
    if (temperature <= 0) { let b = 0; for (let i = 1; i < logits.length; i++) if (logits[i] > logits[b]) b = i; return b; }
    const top = [];                             // topK largest, ascending by insertion
    for (let i = 0; i < logits.length; i++) {
      const v = logits[i];
      if (top.length < topK || v > top[top.length - 1][0]) {
        let j = top.length; while (j > 0 && top[j - 1][0] < v) j--;
        top.splice(j, 0, [v, i]); if (top.length > topK) top.pop();
      }
    }
    const w = top.map(([v]) => Math.exp((v - top[0][0]) / temperature)), sum = w.reduce((a, b) => a + b, 0);
    let keep = 0, acc = 0;
    while (keep < w.length && acc < topP * sum) acc += w[keep++];
    let r = Math.random() * acc;
    for (let i = 0; i < keep; i++) if ((r -= w[i]) <= 0) return top[i][1];
    return top[0][1];
  }

  // Yields text as it is written. Stops at end-of-text, at a stop string, or at maxTokens.
  async *generate(prompt, { maxTokens = 160, stop = [], signal, ...opts } = {}) {
    let ids = Array.isArray(prompt) ? prompt.slice() : this.tok.encode(prompt);
    const room = this.ctx - maxTokens;
    if (ids.length > room) ids = ids.slice(-room);
    const dec = new TextDecoder(), hold = Math.max(0, ...stop.map(s => s.length - 1)), made = [];
    let text = "", sent = 0;
    for (let n = 0; n < maxTokens; n++) {
      if (signal?.aborted) break;
      const t = this.sample(this.feed(ids), made.slice(-64), opts);
      if (t === END) break;
      ids.push(t); made.push(t);
      text += dec.decode(this.tok.bytes[t], { stream: true });
      const cut = stop.map(s => text.indexOf(s)).filter(i => i >= 0);
      if (cut.length) { text = text.slice(0, Math.min(...cut)); break; }
      const safe = text.length - hold;           // never show the start of a stop string
      if (safe > sent) { yield text.slice(sent, safe); sent = safe; }
      await new Promise(r => setTimeout(r));     // let messages (Stop) and paints through
    }
    if (text.length > sent) yield text.slice(sent);
  }
}
