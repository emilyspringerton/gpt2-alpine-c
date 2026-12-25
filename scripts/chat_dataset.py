#!/usr/bin/env python3
"""
Build chat training conversations for Emily from the project's own records.

Sources: finished BACKLOG.md items, the golden docs index, and hand-written small talk
(scripts/chat_smalltalk.json). Output: one JSON per line, {"turns": [[user, emily], ...]}.
train_cpu.py --chat learns only Emily's side.

    python3 scripts/chat_dataset.py --emily-root ../emily --output chat.jsonl
"""
import argparse, json, random, re
from pathlib import Path

SCRUB = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), ""),                              # email
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), ""),                 # IP address
    (re.compile(r"\+?\d[\d ()-]{8,}\d"), ""),                                  # phone-like
    (re.compile(r"(?:https?|wss?)://\S*"), ""),
    (re.compile(r"\b(?=[0-9a-f]*\d)[0-9a-f]{7,64}\b"), ""),                    # hashes, keys
    (re.compile(r"\b(?:sess|claude|obs|kanban)[-#][\w-]{6,}"), ""),
    (re.compile(r"/(?:home|root|srv|etc)/\S+"), "the repo"),
]


def clean(s):
    s = re.sub(r"[*`_]{1,3}", "", s)
    for rx, to in SCRUB:
        s = rx.sub(to, s)
    s = re.sub(r"\((?:session|Session|commit|obs|see|Apple)[^)]*\)?|\bsession: ?\S*|Apples? #?\d[\d, #/]*\.?|CURATED: [\d-]+\.?|\b[Oo]bs\b:? ?(?:#?\d[\dTZ:-]+)?\.?", "", s)
    s = re.sub(r"\(\s*[,;.]*\s*\)", "", s)
    return re.sub(r"\s+([.,;:)])", r"\1", re.sub(r"\s+", " ", s)).strip(" -—,;:")


def sentences(s, limit):
    out = ""
    for part in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", s):
        if out and len(out) + len(part) > limit:
            break
        out = (out + " " + part).strip()
        if len(out) >= limit:
            break
    return out if len(out) <= limit * 1.6 else out[:limit].rsplit(" ", 1)[0] + "."


def plain(s):
    """True if most words are ordinary words, not identifiers, paths or numbers."""
    w = s.split()
    return sum(bool(re.fullmatch(r"[(\"']?[A-Za-z][a-z']*(?:-[a-z]+)*[.,;:!?)\"']*|[A-Z]{2,}[.,;:]?|[-–—+&]+", x)) for x in w) >= 0.82 * len(w)


def backlog_pairs(text, rng):
    items, cur = [], None
    for l in text.split("\n"):
        m = re.match(r"^\s*- \[x\] (.*)", l)
        if m:
            cur = [m[1]]; items.append(cur)
        elif cur is not None and re.match(r"^\s{2,}\S", l) and not re.match(r"^\s*- \[", l):
            cur.append(l.strip())
        else:
            cur = None
    ask = ["what happened with {t}?", "tell me about {t}", "did we finish {t}?", "status on {t}?", "{t}?", "is {t} done?"]
    yes = ["Done. ", "Yes, that's done. ", "That one's finished. ", "", ""]
    for it in items:
        raw = " ".join(it)
        if sum(ord(c) < 128 for c in raw) < 0.97 * len(raw) or "…" in raw[:200]:
            continue
        m = re.match(r"\*\*(.+?)\*\*[\s:—.-]*(.*)", raw) or re.match(r"([A-Z0-9][^:.]{3,80}):\s*(.*)", raw)
        if not m:
            continue
        title = re.sub(r"^[A-Z]+[A-Z0-9]*-[A-Z0-9a-z.-]+[:\s—-]*", "", clean(m[1])).rstrip(".:")
        quote = re.search(r"[Ff]ounder[^\"“]{0,40}[\"“]([^\"”]{8,200})[\"”]", raw)
        body = clean(re.sub(r"[Ff]ounder[^\"“]{0,40}[\"“][^\"”]*[\"”][.,:;]?", "", m[2]))
        if len(body) < 60 or not 6 <= len(title) <= 110:
            continue
        ans = sentences(body, rng.choice([120, 180, 260]))
        if len(ans) < 40 or not plain(ans) or not plain(title):
            continue
        user = clean(quote[1]) if quote and rng.random() < 0.5 else rng.choice(ask).format(t=title[0].lower() + title[1:] if title[1:2].islower() else title)
        yield [user, rng.choice(yes) + ans[0].upper() + ans[1:]]


def doc_pairs(index, rng):
    for l in index.split("\n"):
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        if len(c) >= 5 and c[2] in ("1", "2"):
            desc = clean(c[4])
            if len(desc) > 30 and all(ord(ch) < 0x3000 for ch in desc):
                name = c[0].replace("-", " ")
                yield [rng.choice(["what is {n}?", "tell me about {n}", "what's in the {n} doc?"]).format(n=name.lower() if rng.random() < .5 else name), sentences(desc[0].upper() + desc[1:], 260).rstrip(".") + "."]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--emily-root", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--small-talk-copies", type=int, default=10); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(); rng = random.Random(a.seed); root = Path(a.emily_root)
    work = list(backlog_pairs((root / "BACKLOG.md").read_text(encoding="utf8"), rng))
    docs = list(doc_pairs((root / "context/golden-docs-index.md").read_text(encoding="utf8"), rng))
    talk = [(u, e) for u, e in json.loads((Path(__file__).parent / "chat_smalltalk.json").read_text(encoding="utf8"))]
    small = [[rng.choice([q, q, q.capitalize()]), rng.choice(e)] for _ in range(a.small_talk_copies) for u, e in talk for q in u]
    pool = work + docs * 2 + small
    rng.shuffle(pool); convs, i = [], 0
    while i < len(pool):                      # mix one-question chats with short conversations
        n = rng.choice([1, 1, 2, 3, 4]); convs.append({"turns": pool[i:i + n]}); i += n
    with open(a.output, "w", encoding="utf8") as f:
        for c in convs:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(convs)} conversations: {len(work)} from finished work, {len(docs) * 2} from docs, {len(small)} small talk")


if __name__ == "__main__":
    main()
