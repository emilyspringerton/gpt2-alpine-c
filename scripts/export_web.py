#!/usr/bin/env python3
"""
Export the fine-tuned checkpoint for the browser engine (web/emily_web.c).

int8 weights with one scale per row, float32 biases and layer norms, everything 16-byte
aligned, written as numbered parts plus model.json so a page can show progress and retry a
part. Needs only numpy: safetensors is parsed here because numpy has no bfloat16.

    python3 scripts/export_web.py --checkpoint checkpoint-emily-ft --out web/dist/model
"""
import argparse, hashlib, json, struct
from pathlib import Path

import numpy as np


def load(path):
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    n = struct.unpack("<Q", raw[:8].tobytes())[0]
    head = json.loads(raw[8:8 + n].tobytes())
    out = {}
    for k, v in head.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]; buf = raw[8 + n + a:8 + n + b].tobytes()
        if v["dtype"] == "BF16":
            t = (np.frombuffer(buf, np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            t = np.frombuffer(buf, {"F32": np.float32, "F16": np.float16}[v["dtype"]]).astype(np.float32)
        out[k.removeprefix("transformer.")] = t.reshape(v["shape"])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", default="checkpoint-emily-ft")
    ap.add_argument("--out", default="web/dist/model"); ap.add_argument("--part-mb", type=int, default=8)
    a = ap.parse_args(); ck = Path(a.checkpoint); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ck / "config.json").read_text()); sd = load(ck / "model.safetensors")
    V, T, D, L, H = (cfg[k] for k in ("vocab_size", "n_positions", "n_embd", "n_layer", "n_head"))
    buf = bytearray(struct.pack("<8i", 0x514D4531, V, T, D, L, H, 0, 0))

    def put(b):
        buf.extend(b); buf.extend(b"\0" * (-len(buf) % 16))

    def vec(k):
        put(sd[k].astype("<f4").tobytes())

    def mat(k, conv1d=True):
        w = sd[k].T if conv1d else sd[k]          # HF Conv1D stores (in, out); the engine wants a row per output
        s = np.abs(w).max(axis=1) / 127.0; s[s == 0] = 1.0
        put(s.astype("<f4").tobytes()); put(np.clip(np.rint(w / s[:, None]), -127, 127).astype(np.int8).tobytes())

    mat("wte.weight", False); mat("wpe.weight", False)
    for l in range(L):
        p = f"h.{l}."
        vec(p + "ln_1.weight"); vec(p + "ln_1.bias")
        mat(p + "attn.c_attn.weight"); vec(p + "attn.c_attn.bias"); mat(p + "attn.c_proj.weight"); vec(p + "attn.c_proj.bias")
        vec(p + "ln_2.weight"); vec(p + "ln_2.bias")
        mat(p + "mlp.c_fc.weight"); vec(p + "mlp.c_fc.bias"); mat(p + "mlp.c_proj.weight"); vec(p + "mlp.c_proj.bias")
    vec("ln_f.weight"); vec("ln_f.bias")

    for f in out.glob("part-*.bin"):
        f.unlink()
    size, parts = a.part_mb << 20, []
    for i in range(0, len(buf), size):
        name = f"part-{len(parts):02d}.bin"; (out / name).write_bytes(buf[i:i + size]); parts.append({"file": name, "bytes": len(buf[i:i + size])})
    (out / "tokenizer.bin").write_bytes((Path(__file__).resolve().parent.parent / "weights/tokenizer.bin").read_bytes())
    meta = {"id": hashlib.sha256(buf).hexdigest()[:16], "bytes": len(buf), "vocab": V, "ctx": T, "embd": D, "layers": L, "heads": H, "parts": parts}
    (out / "model.json").write_text(json.dumps(meta, indent=1))
    print(f"{out}: {len(buf) / 1e6:.1f} MB in {len(parts)} parts, id {meta['id']}")


if __name__ == "__main__":
    main()
