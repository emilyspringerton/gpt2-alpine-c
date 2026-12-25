// Checks the browser engine against reference tokens and logits from PyTorch.
//   node web/test.mjs <emily.wasm> <model dir> <reference.json>
import fs from "node:fs";
import { Emily } from "./emily.js";
const [wasm, dir, ref] = process.argv.slice(2);
const meta = JSON.parse(fs.readFileSync(`${dir}/model.json`));
const tk = fs.readFileSync(`${dir}/tokenizer.bin`);
const e = await Emily.create({
  wasm: fs.readFileSync(wasm), meta, tokenizer: tk.buffer.slice(tk.byteOffset, tk.byteOffset + tk.length),
  writeParts: async mem => { let o = 0; for (const p of meta.parts) { mem.set(fs.readFileSync(`${dir}/${p.file}`), o); o += p.bytes; } },
});
let bad = 0;
for (const r of JSON.parse(fs.readFileSync(ref))) {
  const ids = e.tok.encode(r.prompt);
  if (JSON.stringify(ids) !== JSON.stringify(r.ids)) { bad++; console.log("FAIL tokens", JSON.stringify(r.prompt)); continue; }
  // Compared relative to PyTorch's first choice: adding the same amount to every logit changes no probability.
  const lg = e.feed(ids); let err = 0, top = 0;
  for (const [i, v] of r.top) err = Math.max(err, Math.abs((lg[i] - lg[r.top[0][0]]) - (v - r.top[0][1])));
  for (let i = 1; i < lg.length; i++) if (lg[i] > lg[top]) top = i;
  const near = lg[top] - lg[r.top[0][0]];               // 0 when both engines pick the same word
  const ok = near < 0.25 && err < 1.0; if (!ok) bad++;
  const seq = ids.slice(), t0 = performance.now(); let same = 0, agree = true;
  for (const want of r.greedy) { const l = e.feed(seq); let b = 0; for (let i = 1; i < l.length; i++) if (l[i] > l[b]) b = i; if (b !== want) agree = false; if (agree) same++; seq.push(want); }
  console.log(ok ? "ok  " : "FAIL", JSON.stringify(r.prompt.slice(0, 40)), `first choice ${near ? `a near tie (${near.toFixed(2)})` : "same"}, top-10 error ${err.toFixed(3)}, greedy ${same}/${r.greedy.length} before first difference, ${(r.greedy.length / (performance.now() - t0) * 1000).toFixed(1)} tok/s`);
}
let s = ""; for await (const t of e.generate("Emily Prime is", { maxTokens: 40 })) s += t; console.log("sample:", JSON.stringify(s));
process.exit(bad ? 1 : 0);
