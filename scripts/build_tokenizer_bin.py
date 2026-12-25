#!/usr/bin/env python3
"""
Convert weights/tokenizer.json (HuggingFace GPT-2 BPE) to weights/tokenizer.bin
(the binary format expected by src/tokenizer.c).

Binary layout:
  int32   vocab_size          (50257)
  for each token 0..vocab_size-1:
    int32  len
    len bytes  raw bytes of the token
  int32   num_merges
  for each merge:
    int32 first_id
    int32 second_id
    int32 result_id

Token IDs are GPT-2's own IDs, straight from tokenizer.json's vocab -- the same
IDs the weights were trained with. (Until 2026-12-25 single-byte tokens were
re-indexed to ID == byte value; GPT-2 orders those 256 differently, so every
punctuation mark, newline and lone character reached the model as the wrong token.)
src/tokenizer.c derives its byte -> ID map from the 1-byte entries in this table.
"""

import json
import struct
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent
TOK_JSON = REPO / "weights" / "tokenizer.json"
TOK_BIN  = REPO / "weights" / "tokenizer.bin"
VOCAB_SIZE = 50257


def bytes_to_unicode():
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def main():
    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    def gpt2_str_to_bytes(s: str) -> bytes:
        return bytes([u2b[c] for c in s])

    with open(TOK_JSON) as f:
        tok = json.load(f)

    vocab  = tok["model"]["vocab"]   # str → gpt2_id
    merges = tok["model"]["merges"]  # [[str_a, str_b], ...]

    # --- Build token table with GPT-2's own IDs ---
    str_to_id: dict[str, int] = dict(vocab)
    str_to_id["<|endoftext|>"] = 50256
    id_to_bytes: dict[int, bytes] = {
        i: b"<|endoftext|>" if s == "<|endoftext|>" else gpt2_str_to_bytes(s)
        for s, i in str_to_id.items()
    }

    assert len(id_to_bytes) == VOCAB_SIZE, \
        f"expected {VOCAB_SIZE} tokens, got {len(id_to_bytes)}"

    # --- Build merge table ---
    merge_table: list[tuple[int, int, int]] = []
    for pair in merges:
        s_a, s_b = pair[0], pair[1]
        s_result = s_a + s_b
        if s_a not in str_to_id or s_b not in str_to_id or s_result not in str_to_id:
            continue
        merge_table.append((str_to_id[s_a], str_to_id[s_b], str_to_id[s_result]))

    # --- Write binary file ---
    with open(TOK_BIN, "wb") as f:
        f.write(struct.pack("<i", VOCAB_SIZE))
        for i in range(VOCAB_SIZE):
            raw = id_to_bytes.get(i, b"")
            f.write(struct.pack("<i", len(raw)))
            f.write(raw)
        f.write(struct.pack("<i", len(merge_table)))
        for first, second, result in merge_table:
            f.write(struct.pack("<iii", first, second, result))

    print(f"wrote {TOK_BIN}")
    print(f"  {VOCAB_SIZE} tokens, {len(merge_table)} merges")


if __name__ == "__main__":
    main()
