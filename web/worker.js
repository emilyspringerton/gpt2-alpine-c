// Runs Emily off the main thread so the page stays responsive while she writes.
import { Emily, END } from "./emily.js";

let emily, stopper, busy = Promise.resolve();
const say = (type, data = {}) => postMessage({ type, ...data });

async function part(cache, url, bytes, onBytes) {
  const hit = await cache?.match(url).catch(() => null);
  if (hit) { const b = new Uint8Array(await hit.arrayBuffer()); if (b.length === bytes) { onBytes(bytes); return b; } }
  for (let tries = 0; ; tries++) {
    let got = 0;
    try {
      const r = await fetch(url);
      if (!r.ok) throw new Error(`The server answered ${r.status} for ${url}.`);
      const out = new Uint8Array(bytes), rd = r.body.getReader();
      for (;;) {
        const { done, value } = await rd.read(); if (done) break;
        if (got + value.length > bytes) throw new Error("A part of the model is the wrong size.");
        out.set(value, got); got += value.length; onBytes(value.length);
      }
      if (got !== bytes) throw new Error("The connection dropped.");
      await cache?.put(url, new Response(out, { headers: { "Content-Length": bytes } })).catch(() => {});  // full disk: just don't cache
      return out;
    } catch (e) {
      onBytes(-got);
      if (tries >= 3) throw e;
      await new Promise(r => setTimeout(r, 800 * 2 ** tries));
    }
  }
}

async function load(base) {
  const meta = await (await fetch(`${base}model.json`, { cache: "no-cache" })).json();
  const name = `emily-${meta.id}`;
  let cache = null;
  try {
    for (const k of await caches.keys()) if (k.startsWith("emily-") && k !== name) await caches.delete(k);
    cache = await caches.open(name);
  } catch { /* private browsing: she still works, but downloads again next time */ }
  const [wasm, tokenizer] = await Promise.all(["emily.wasm", `${base}tokenizer.bin`].map(async u => (await fetch(u)).arrayBuffer()));
  let done = 0;
  emily = await Emily.create({
    wasm, meta, tokenizer, ctx: Math.min(512, meta.ctx),
    writeParts: async mem => {
      const jobs = []; let at = 0;
      for (const p of meta.parts) { jobs.push({ ...p, at }); at += p.bytes; }
      const lane = async () => {
        for (let j; (j = jobs.shift());)
          mem.set(await part(cache, `${base}${j.file}?v=${meta.id}`, j.bytes, n => { done += n; say("progress", { value: done / meta.bytes }); }), j.at);
      };
      await Promise.all([lane(), lane(), lane()]);
    },
  });
  emily.feed(emily.tok.encode("You:"));
  say("ready");
}

// Same layout she was trained on: scripts/train_cpu.py, chat_ids().
function prompt(turns, room) {
  const enc = t => emily.tok.encode(t), ids = [];
  const last = enc(`You: ${turns.at(-1).you}\nEmily:`).slice(-room);
  let kept = [];
  for (let i = turns.length - 2; i >= 0; i--) {
    const t = [...enc(`You: ${turns[i].you}\nEmily:`), ...enc(` ${turns[i].emily}`), END, ...enc("\n")];
    if (kept.length + t.length + last.length > room) break;
    kept = [...t, ...kept];
  }
  ids.push(...kept, ...last);
  return ids;
}

async function answer({ id, turns }) {
  const mine = stopper = new AbortController(), maxTokens = 160;
  for await (const text of emily.generate(prompt(turns, emily.ctx - maxTokens), { maxTokens, stop: ["\nYou:", "\nEmily:"], signal: mine.signal, temperature: 0.7, penalty: 1.12 }))
    say("text", { id, text });
  say("done", { id });
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") await load(data.base);
    if (data.type === "stop") stopper?.abort();
    if (data.type === "ask") {             // one answer at a time: they share her memory of the chat
      stopper?.abort();
      const before = busy; busy = (async () => { await before.catch(() => {}); await answer(data); })();
      await busy;
    }
  } catch (e) { say("error", { id: data.id, message: String(e?.message || e) }); }
};
