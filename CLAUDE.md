# gpt2-alpine-c — Agent Instructions

C inference engine + GPT-2 fine-tuning pipeline for Emily Prime.

## What this repo is

- **C inference engine**: minimal GPT-2 small forward pass, Alpine/musl, zero runtime dependencies
- **Training tooling**: builds JSONL corpus from Emily golden docs, syncs via IDUNA Drive API, fine-tunes on Colab

## Build

```bash
make                        # → ./gpt2_run (C inference binary)
make tokenizer              # → weights/tokenizer.bin (required for --prompt mode)
make docker                 # builds Alpine container

# Text prompt generation (requires tokenizer.bin):
./gpt2_run weights/emily-ft.bin --prompt "Emily Prime:" --tokens 50

# Entropy stats only (no tokenizer needed):
./gpt2_run weights/emily-ft.bin --entropy-stats
```

## Inference API Server

```bash
# Start the HTTP inference server (loads checkpoint once, keeps in memory):
python3 scripts/serve.py                     # fine-tuned model on :8088 (default)
python3 scripts/serve.py --model base        # base GPT-2
python3 scripts/serve.py --port 8089         # custom port

# Health check:
curl http://localhost:8088/health

# Generate:
curl -X POST http://localhost:8088/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Emily Prime:", "max_tokens": 100, "temperature": 0.8}'

# Via emily-agent proxy (requires emily-agent running on :8086):
curl -X POST http://localhost:8086/api/v1/gpt2/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Emily Prime:", "max_tokens": 100}'
```

## Training Pipeline (sequential steps)

```bash
# 1. Build training corpus from Emily golden docs
python3 scripts/prime_directive_dataset.py \
  --emily-root /home/fatbaby/EMILY \
  --output /tmp/emily-corpus.jsonl

# 1a. Optional: format-level chain-of-thought augmentation (--mode instruct only).
# Asks Claude (ANTHROPIC_API_KEY) for a short rationale on a sample of prompt/completion
# pairs, teaching the fine-tune to emit reasoning-then-answer for in-distribution prompts.
# NOT claimed general reasoning -- GPT-2-small is well below the scale where that emerges;
# see cot_augmented_records's own doc comment in prime_directive_dataset.py.
python3 scripts/prime_directive_dataset.py \
  --emily-root /home/fatbaby/EMILY --mode instruct \
  --output /tmp/emily-corpus.jsonl \
  --cot-augment --cot-fraction 0.05

# 2. Upload corpus to Drive via IDUNA
IDUNA_BASE_URL=http://localhost:8080 \
IDUNA_AGENT_NAME=EMILY-TRAINING \
IDUNA_AGENT_SECRET=<from var/agent-secrets.env> \
python3 scripts/drive_sync.py --upload /tmp/emily-corpus.jsonl

# 3. Run notebook on Colab (see notebooks/gpt2_finetune_colab.ipynb)

# 4. Download fine-tuned checkpoint
python3 scripts/drive_sync.py --download --pattern "checkpoint-*.tar.gz"

# 5. Convert checkpoint to C binary
python3 scripts/convert_ft_checkpoint.py \
  --checkpoint ./checkpoint-final \
  --output ./weights/emily-ft.bin
```

## Env Vars

```
IDUNA_BASE_URL      — IDUNA server URL (default: http://localhost:8080)
IDUNA_AGENT_NAME    — agent name (EMILY-TRAINING)
IDUNA_AGENT_SECRET  — agent secret (from IDUNA var/agent-secrets.env)
```

## Key Files

| File | Purpose |
|------|---------|
| `scripts/prime_directive_dataset.py` | Build JSONL training corpus from Emily golden docs |
| `scripts/drive_sync.py` | Upload/download artifacts via IDUNA Drive API |
| `scripts/convert_ft_checkpoint.py` | HuggingFace checkpoint → C binary weights |
| `notebooks/gpt2_finetune_colab.ipynb` | Colab fine-tuning notebook (run on GPU) |
| `convert_checkpoint.py` | Existing: HF gpt2 base → binary (not fine-tuned) |
| `src/gpt2.c` | Transformer forward pass |
| `src/main.c` | CLI: generate + entropy stats + `--prompt` text mode |
| `scripts/build_tokenizer_bin.py` | Convert tokenizer.json → tokenizer.bin (C binary format) |
| `scripts/serve.py` | HTTP inference server (:8088) — loads HF checkpoint, serves /generate |
| `weights/model.bin` | GPT-2 base weights (binary) |
| `weights/tokenizer.bin` | Binary tokenizer (gitignored; `make tokenizer` to rebuild) |

## CHANGELOG Protocol

After any change, append a dated bullet to CHANGELOG.md:
```
## YYYY-MM-DD
- <what changed>
```

## Apple Protocol

After completing backlog items:
```bash
emily apples post -t completion "<title>" "<body with details>"
```

## Golden Doc Registration

After creating docs, register in EMILY/context/golden-docs-index.md:
```
| GPT2-NORTH | gpt2-alpine-c/NORTHSTAR.md | 2 | 0 | GPT-2 fine-tuning pipeline for Emily Prime |
```

## Related

- `EMILY` — golden docs, prime directive, RSI training data sources
- `IDUNA` — Drive API at `/api/v1/drive/*`, EMILY-TRAINING agent
- `EMILY/context/golden-docs-index.md` — register new docs here

## Founder Real-Time Direction

Whenever the founder gives real-time direction — a new ask, a correction, a "can we also..." —
route it through `emily observe -s info "Founder real-time: <summary>"` first, even if it isn't
this repo's usual domain, then sprint-plan it into `EMILY/BACKLOG.md` (`emily backlog curate`,
scoped into a real SECTION/sub-item, not just a one-line log), and only then implement. See
`EMILY/docs/THE_EMILY_WAY.md` Principle 18 ("Pave the Cow Paths").

## README Reality — SAGA reconciliation (standing instruction, monorepo-wide)

Founder real-time, 2026-09-18: if a change of yours **substantially changes the claim of this project's core README**,
then per SAGA protocols (`EMILY/docs/SAGA_SYSTEM_AUDIT_2026-07-18.md`, HQ-SPEC-DOC-102: intent ↔ claim ledger ↔ reality)
you **must update `README.md` in the same unit of work** so it reflects current reality. The README is the project's public
claim; it must not lag behind the code.

- **When it applies:** a capability is added or removed; status moves ("design only" → "working", "planned" → "shipped");
  the stack, build, run or install steps change; a claim in the README is now false or stale; or you add a **meaningful,
  genuinely interesting piece of kit** (a new tool, engine capability, protocol, pipeline, game system). For that last case
  especially: put it in the README — what it is, how to run it, and its honest status and limits.
- **When it does not:** ordinary fixes, refactors and small features that leave the README's claims true.
- **How:** re-read the README against what you just changed; fix or delete stale lines (including "not built yet" notes that
  are now built); verify any new claim by actually running it, and mark anything untested as untested; commit the README
  with (or immediately after) the change, and mention it in the CHANGELOG entry.

## Frame-Break Reframing

Founder-sourced prompting technique (REDGARDEN/NORTHSTAR.md §28, full origin in
REDGARDEN/docs2/MULTI_AGENT_RD_RESEARCH_NOTES.md §5): given a request, name the underlying
structural/systemic pattern it's one instance of — one level of abstraction up — as an added
lens during planning/triage/judgment calls. Use it to spot the general case behind a specific
ask. It augments judgment, it does not replace doing the work: direct, concrete execution of
the literal task asked for still happens every time.

## Commit Protocol (standing instruction)

Always commit and push completed work immediately — don't wait to be asked. This is the default for every repo in this monorepo.

Every commit — human-written or produced by automated code paths (git-commit helpers in emily-agent, emily.cli, IDUNA handlers, etc.) — must carry the active `emily session` fingerprint as a `session: <tag>` trailer (blank line, then the trailer). This was silently missing from several independently-implemented automated commit helpers across the monorepo until an audit on 2026-08-10 (founder, real-time: "where in the fuck is my llm session id anywhere"). If you add a new automated git-commit code path anywhere, wire in the session tag the same way — don't assume an existing helper already does it.

## Core Deps Are PARENA-First (standing, monorepo-wide)

Founder real-time, 2026-10-01: *"always implement core deps in PARENA — when core deps are missing
always implement the core deps in PARENA first."*

- **When a core dependency is missing** (a codec, a protocol client, an inference engine, a
  parser, a data structure — anything this repo's own functionality stands on), implement it in
  PARENA (`PARENA/stdlib/...`) **first**, before building the feature that needs it. Deps first,
  feature second.
- **If PARENA itself can't express the dep yet**, that gap is the real first task: fix or extend
  PARENA (compiler, emitter, or stdlib), with tests, then build the dep on top. Don't route around it.
- **Third-party tools/binaries are stopgaps, not the answer.** Shelling out to or FFI-binding an
  existing tool is allowed only to unblock a demo, and must be labeled as a stopgap in the code and
  in `EMILY/BACKLOG.md` with a PARENA replacement item. (Example: Piper via subprocess for
  MODE_TYLER TTS, 2026-10-01 — stopgap; the PARENA-native synthesis stack is the real work.)
- **Not a license to reimplement the OS.** Core deps = what the product's own behavior depends on.
  Compilers, kernels, system libraries and the like stay as-is; a repo's own CLAUDE.md may record a
  considered, specific exception (same standard as the LZ4 compression convention).
