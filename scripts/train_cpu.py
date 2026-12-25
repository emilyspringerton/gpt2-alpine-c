#!/usr/bin/env python3
"""
Full GPT-2 small fine-tune on CPU (bf16 autocast), resumable, with held-out documents.

Unlike train_local.py (LoRA, for the old 3.8 GB box) this trains every weight. It needs
about 5 GB of RAM and is only quick on CPUs with AMX/AVX512-BF16: ~480 tokens/s on
2 cores of such a Xeon, so ~70 min for one pass over 2M tokens.

Whole documents (by the corpus's _source field) are held out for evaluation, so chunks
that overlap inside one document never end up on both sides. "apples" is one source
covering many independent records, so that one is split by record.

Usage:
    python3 scripts/prime_directive_dataset.py --emily-root <EMILY> --colab \\
        --max-records 1000000 --output corpus.jsonl
    python3 scripts/train_cpu.py --corpus corpus.jsonl --work-dir run/ --output checkpoint-emily-ft
Run the same command again to resume from the last save in --work-dir.

Chat tuning (scripts/chat_dataset.py builds the corpus), starting from the document model:
    python3 scripts/train_cpu.py --chat --init checkpoint-emily-ft --corpus chat.jsonl \\
        --work-dir run-chat/ --output checkpoint-emily-chat --epochs 2 --lr 5e-5 --batch 8 --accum 1
"""
import argparse, ctypes, hashlib, json, math, os, random, time
from pathlib import Path

# Chats come in many lengths. The CPU library keeps a compiled routine for every length it meets, which adds up.
os.environ.setdefault("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "32"); os.environ.setdefault("LRU_CACHE_CAPACITY", "32")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

REPO = Path(__file__).resolve().parent.parent
EOS = 50256


def load_base_from_bin(path: Path, like: Path) -> GPT2LMHeadModel:
    """Base GPT-2 from the repo's own weights/model.bin (no HuggingFace download)."""
    m = GPT2LMHeadModel.from_pretrained(like, dtype=torch.float32)
    a, o, sd = np.fromfile(path, dtype=np.float32), 0, m.state_dict()

    def rd(key, transposed=False):
        nonlocal o
        t = sd[key]; shape = tuple(t.shape); n = t.numel()
        b = torch.from_numpy(a[o:o + n].copy()); o += n
        t.copy_(b.view(shape[::-1]).t() if transposed else b.view(shape))

    rd("transformer.wte.weight"); rd("transformer.wpe.weight")
    for l in range(m.config.n_layer):
        p = f"transformer.h.{l}."
        rd(p + "ln_1.weight"); rd(p + "ln_1.bias")
        for k in ("attn.c_attn", "attn.c_proj"):
            rd(p + k + ".weight", True); rd(p + k + ".bias")
        rd(p + "ln_2.weight"); rd(p + "ln_2.bias")
        for k in ("mlp.c_fc", "mlp.c_proj"):
            rd(p + k + ".weight", True); rd(p + k + ".bias")
    rd("transformer.ln_f.weight"); rd("transformer.ln_f.bias")
    if o != a.size:
        raise ValueError(f"{path}: read {o} floats, file has {a.size}")
    return m


def text_of(r):
    return r["text"] if "text" in r else f"{r['prompt']}\n\n### Response:\n{r['completion']}"


def held_out(r, frac):
    src = r.get("_source", "unknown")
    key = src + "\0" + text_of(r) if src.lower().startswith("apple") else src
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def chat_ids(tok, turns):
    """Token ids and a 0/1 list marking Emily's side, the only part the loss sees.
    web/worker.js lays out live chats the same way: change both together."""
    ids, mask = [], []
    for i, (you, emily) in enumerate(turns):
        a = tok(("\n" if i else "") + f"You: {you}\nEmily:")["input_ids"]
        b = tok(f" {emily}")["input_ids"] + [EOS]
        ids += a + b; mask += [0] * len(a) + [1] * len(b)
    return ids, mask


def chat_loss(m, batch):
    """batch: list of (ids, mask). Pads on the right; padding is never scored.
    Only Emily's positions go through the output layer: 8 long chats at 50257 words each ran an 8 GB box out of memory."""
    n = min(512, -(-max(len(i) for i, _ in batch) // 64) * 64)  # few distinct lengths: see the cache note at the top
    x = torch.tensor([i + [EOS] * (n - len(i)) for i, _ in batch])
    k = torch.tensor([k + [0] * (n - len(k)) for _, k in batch])[:, 1:].flatten().bool()
    with torch.autocast("cpu", torch.bfloat16):
        out = m.lm_head(m.transformer(x[:, :-1]).last_hidden_state.flatten(0, 1)[k])
    return F.cross_entropy(out.float(), x[:, 1:].flatten()[k])


def give_back():
    """Return freed memory to the system. Without this, mixed lengths crept from 4.4 to over 6 GB and the run was killed."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass  # not glibc


def logits(m, x):
    with torch.autocast("cpu", torch.bfloat16):
        return m.lm_head(m.transformer(x).last_hidden_state)


@torch.no_grad()
def evaluate(m, windows):
    m.eval(); tot = n = 0
    for w in windows:
        if isinstance(w, tuple):
            k = sum(w[1]); tot += chat_loss(m, [w]).item() * k; n += k
            continue
        x = torch.tensor(w)[None]
        tot += F.cross_entropy(logits(m, x[:, :-1]).float()[0], x[0, 1:], reduction="sum").item()
        n += len(w) - 1
    m.train()
    return tot / n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True); ap.add_argument("--work-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--epochs", type=float, default=1.0); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=2); ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--length", type=int, default=512); ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--eval-frac", type=float, default=0.08); ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--chat", action="store_true"); ap.add_argument("--init", help="checkpoint directory to start from (default: base GPT-2)")
    ap.add_argument("--quick-eval-windows", type=int, default=40); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    work = Path(a.work_dir); work.mkdir(parents=True, exist_ok=True)
    tokdir = REPO / "checkpoint-emily-ft"
    tok = GPT2TokenizerFast.from_pretrained(tokdir)

    recs = [json.loads(l) for l in open(a.corpus, encoding="utf8") if l.strip()]
    if a.chat:
        for r in recs:
            r["text"] = json.dumps(r["turns"]); r["_source"] = "apple-like: split by record " + r["text"][:200]
    ev = [r for r in recs if held_out(r, a.eval_frac)]
    tr = [r for r in recs if not held_out(r, a.eval_frac)]
    random.Random(a.seed).shuffle(tr); random.Random(a.seed).shuffle(ev)
    L, stream, windows = a.length, [], []
    if a.chat:
        def chats(rs):
            return [(i[:L], k[:L]) for i, k in (chat_ids(tok, r["turns"]) for r in rs) if any(k[1:L])]
        blocks, windows = chats(tr), chats(ev)
        stream = [t for i, _ in blocks for t in i]
    else:
        for r in tr:
            stream += tok(text_of(r))["input_ids"] + [EOS]
        blocks = [stream[i:i + L + 1] for i in range(0, len(stream) - L - 1, L)]
        for r in ev:
            ids = tok(text_of(r))["input_ids"]
            windows += [w for w in (ids[i:i + L + 1] for i in range(0, len(ids), L)) if len(w) > 16]
    quick = windows[:a.quick_eval_windows]
    per_step = a.batch * a.accum
    total = int(len(blocks) * a.epochs) // per_step
    print(f"train: {len(tr)} records, {len(stream)} tokens, {total} steps | held out: {len(ev)} records from "
          f"{len({r.get('_source') for r in ev})} sources, {sum(len(w[0]) if a.chat else len(w) for w in windows)} tokens", flush=True)

    m = GPT2LMHeadModel.from_pretrained(a.init, dtype=torch.float32) if a.init else load_base_from_bin(REPO / "weights/model.bin", tokdir)
    m.train()
    for mod in m.modules():   # dropout costs a third of the runtime here; one epoch + held-out checks instead
        if isinstance(mod, torch.nn.Dropout): mod.p = 0.0
    decay = [p for p in m.parameters() if p.dim() > 1]; rest = [p for p in m.parameters() if p.dim() <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0.0}],
                            lr=a.lr, fused=True)
    state = {"step": 0, "best": 1e9, "best_step": 0, "log": []}
    ck = work / "last.pt"
    if ck.exists():
        s = torch.load(ck, weights_only=True); m.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); state = s["state"]
        print(f"resumed at step {state['step']}", flush=True)
    else:
        b = evaluate(m, windows); state["base_full"] = b
        state["log"].append({"step": 0, "quick": evaluate(m, quick)})
        print(f"start held-out: loss {b:.4f} perplexity {math.exp(b):.1f} (quick {state['log'][0]['quick']:.4f})", flush=True)

    order = [i for e in range(math.ceil(a.epochs)) for i in random.Random(a.seed + e).sample(range(len(blocks)), len(blocks))]
    t0, start, run = time.time(), state["step"], 0.0
    for step in range(start, total):
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total)))
        for g in opt.param_groups: g["lr"] = lr
        for k in range(a.accum):
            at = step * per_step + k * a.batch
            rows = [blocks[i] for i in order[at:at + a.batch]]
            if a.chat:
                loss = chat_loss(m, rows)
            else:
                x = torch.tensor(rows)
                loss = F.cross_entropy(logits(m, x[:, :-1]).float().flatten(0, 1), x[:, 1:].flatten())
            (loss / a.accum).backward(); run += loss.item() / a.accum
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); opt.zero_grad()
        if a.chat: give_back()
        s = step + 1
        if s % a.eval_every == 0 or s == total:
            q = evaluate(m, quick); n = a.eval_every if s % a.eval_every == 0 else s % a.eval_every
            eta = (time.time() - t0) / (s - start) * (total - s) / 60
            print(f"step {s}/{total} train {run / n:.4f} held-out {q:.4f} (ppl {math.exp(q):.1f}) eta {eta:.0f} min", flush=True)
            state["log"].append({"step": s, "train": run / n, "quick": q}); run = 0.0; state["step"] = s
            if q < state["best"]:
                state["best"], state["best_step"] = q, s
                torch.save(m.state_dict(), work / "best.tmp"); os.replace(work / "best.tmp", work / "best.pt")
            torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "state": state}, work / "last.tmp")
            os.replace(work / "last.tmp", ck)

    m.load_state_dict(torch.load(work / "best.pt", weights_only=True))
    f = evaluate(m, windows); b = state["base_full"]
    print(f"BEST step {state['best_step']}: held-out loss {f:.4f} perplexity {math.exp(f):.1f} | base {b:.4f} / {math.exp(b):.1f}", flush=True)
    m.to(torch.bfloat16).save_pretrained(a.output); tok.save_pretrained(a.output)
    json.dump({"base_loss": b, "ft_loss": f, "base_ppl": math.exp(b), "ft_ppl": math.exp(f), "best_step": state["best_step"],
               "steps": total, "train_tokens": len(stream), "heldout_tokens": sum(len(w[0]) if a.chat else len(w) for w in windows), "args": vars(a),
               "log": state["log"]}, open(work / "result.json", "w"), indent=1)
    print("saved", a.output, flush=True)


if __name__ == "__main__":
    main()
