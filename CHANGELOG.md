# gpt2-alpine-c Changelog

## 2026-12-25

- feat(web): "What she's been doing" on the chat page, and a "What did you do last?" button in the chat. Both read Emily's own wake-up notes from the EMILY repo and tell them word for word, so the model can't make them up. If GitHub can't be reached, the section stays away and the chat still works. EMILY WAKE-19. (sess-20261225-1231-bcf1ed43)
- feat(model): Emily's full fine-tune and her first chat model. Document model: held-out perplexity 27.4 against 109.5 for base GPT-2 (422 records, whole documents held back). Chat model: 16.7 on held-back replies, from 77.5. All 12 test replies ended by themselves. Facts are poor: 0 of 15 questions about our own docs answered correctly.
- docs: model card for Hugging Face with results and limits; the upload fills in the account name. README updated.
- fix(training): `train_cpu.py --chat` ran an 8 GB machine out of memory. It now scores only Emily's side (same loss to the last digit), pads chats to a few lengths, and returns freed memory after each step: steady at 2.3 GB between steps.
- test(web): `test.mjs` compares the browser engine with PyTorch relative to the first choice, since adding the same amount to every logit changes nothing. On 1,016 words of held-back chat the browser's loss is 2.146 against PyTorch's 2.134. (sess-20261225-1231-bcf1ed43)
- docs(readme): rewritten to match reality: what the repo is, live chat link, honest status of each part, how to run, train and publish. (sess-20261225-1231-bcf1ed43)
- feat(web): Emily's chat for GitHub Pages, running entirely in the visitor's browser. `web/emily_web.c` is this repo's GPT-2 maths rebuilt for wasm (int8 weights, SIMD, key/value cache; 12 KB, no imports), `web/emily.js` the tokenizer and sampler, `web/index.html` the page. ~30 tokens/s in Node on one core here; top token matches PyTorch on 4/4 test prompts (`node web/test.mjs`). Tested in desktop Chrome at phone size, not yet on a real phone. Published by `.github/workflows/chat-page.yml` once Pages is turned on.
- feat(training): `scripts/chat_dataset.py` builds chats from finished backlog items, the golden docs index and hand-written small talk (emails, IPs, keys and links removed); `train_cpu.py --chat` learns only Emily's side.
- feat(publish): `.github/workflows/huggingface.yml` uploads the models to Hugging Face when someone runs it; needs the `HF_TOKEN` secret. Not run yet. (sess-20261225-1231-bcf1ed43)
- feat(training): `scripts/train_cpu.py` — full (not LoRA) GPT-2 fine-tune on CPU with bf16, resumable, evaluated on whole held-out documents. About 480 tokens/s on a 2-core AMX Xeon, 5 GB RAM. Tested end to end on a 120-record sample. (sess-20261225-1231-bcf1ed43)
- fix(engine): `softmax_inplace` summed the exponentials but never applied them, so every attention weight in the C engine was wrong and generation was gibberish. Greedy output now matches PyTorch token for token (4/4 runs: 2 prompts x base and emily-ft, 12 tokens each).
- fix(tokenizer): `tokenizer.bin` numbered the 256 single-byte tokens by byte value instead of GPT-2's own IDs, so punctuation, newlines and lone characters reached the model as the wrong tokens. The builder now writes GPT-2's IDs; `gpt2_encode` also does GPT-2's pre-token split. Matches HuggingFace on 900/900 lines of EMILY/PARENA docs. **`tokenizer.bin` changed: use it with a binary built from this commit or later.**
- test: `make test-engine` (softmax + tokenizer, no model weights needed; fails on the old code). Runs in the Linux CI job.
- fix(ci): the Windows job ran `pacman` in Git's bash instead of the MSYS2 shell, so it failed and blocked every release. Now uses `shell: msys2 {0}`. (sess-20261225-1231-bcf1ed43)
- docs(northstar): entropy numbers re-measured with the fixed engine: base 2.8681, emily-ft 2.9548 (+0.09 nats). Earlier entropy and archetype figures came from the broken engine.
- finding: `checkpoint-emily-ft` is barely fine-tuned (this file records it as a 20-step LoRA round, 2026-06-23). No weight tensor differs from base by more than 0.3%; perplexity on 111 EMILY-doc records is 64.1 vs 69.1 for base. A real fine-tune (EMILY S26-04) is still to do. (sess-20261225-1231-bcf1ed43)

## 2026-09-08

- Added --cot-augment format-level chain-of-thought augmentation to prime_directive_dataset.py (rationale distillation via Claude, honest scope -- not claiming GPT-2-small gains general reasoning). Live-tested up to a real, external ANTHROPIC_API_KEY credit-balance blocker. (sess-20260905-0720-ec33e7c5)


## 2026-08-28

- Added /sarena/ broker route for SARENA_NOTEBOOK's new static frontend. commit b5658b7. (sess-20260825-1938-f6bd411e)


## 2026-08-25

- added auto-release CI job (PITVIPER pattern): real, non-prerelease GitHub release with Linux+Windows gpt2_run binaries (sess-20260825-1938-f6bd411e)


## 2026-08-15 (3)

- S150-02 v0：新增pkg/vectorcache——照docs/reference/vector_cache.md真的邏輯港口(Merkle hash、flat cosine similarity search、hit/miss stats,都沒簡化)。誠實的v0範圍:只出StubEmbedder(sha256-based,明確聲明不是真的語意embedding),真embedder(sentence-transformers HTTP service)是follow-up工作不是這裡假裝的。Embedder介面可插拔,之後換真embedder不用改Cache本體。不擁有LLM client/credentials,Lookup/Add分開呼叫,caller自己接miss->fetch->Add。19個測試含-race全綠。真demo跑過:5個查詢2 hit/3 miss/40%命中率,數字都對。Apple #13736,commit 2953b21。 (sess-20260813-2154-dda37e8b)

## 2026-08-15 (2)

- S150-01：towerprint-augmented training records——新增cmd/towerprint-cli當Python↔Go interop point(prime_directive_dataset.py shell out呼叫,不在Python重寫squish/tower/gematria邏輯)。新增--towerprint-augment flag,deterministic sha256取樣(不用Python自己的randomized hash()),預設5%(照item自己的指示"決定比例,不要default 100%")。4個Go測試+10個Python測試,全套65/65+4/4綠。線上跑真corpus驗證:20%取樣產生347組真的{text}→{tower} pairs,0個skip。Apple #13734,commit 00da185。 (sess-20260813-2154-dda37e8b)

## 2026-08-15

- S146-05：corpus_stats.py新增--provenance-audit模式(HQ-SPEC-AI-103 §7 contamination audit metric)——snapshot corpus的verdict/source-pipeline/license-class breakdown,對照var/eval-tombstones.json(S146-04)做真的contamination check,有重疊就exit non-zero不只是warning。15個新測試,全套55/55綠。線上跑真的--fable-eps snapshot(0筆,正確——現在0筆confirmed)+合成contaminated snapshot(正確抓到)。Apple #13726,commit 192d906。 (sess-20260813-2154-dda37e8b)

## 2026-08-13

- Added gpt2-serve.service systemd unit (processified the manual serve.py restart from the reboot runbook) (sess-20260813-2154-dda37e8b)


## 2026-07-19

- Local GPT-2 training round abandoned mid-run (500 steps, ETA ~54h at observed rate — too slow/risky for this box's CPU-only setup). Confirms the existing COLAB_RUNBOOK.md guidance: real fine-tuning belongs on Colab, not local CPU training beyond a 50-step smoke test.


## 2026-07-17
- feat(colab): `scripts/colab_train.py` — moved all fine-tuning logic (corpus load, tokenize, `TrainingArguments`/`Trainer`, save+archive, perplexity eval, generation smoke test) out of the notebook and into a versioned, git-tracked script with CLI/env-var config. `notebooks/gpt2_finetune_colab.ipynb` collapsed from 11 cells to 3: markdown intro, one bootstrap cell (mount Drive, `git clone`-or-`pull` this repo, run `colab_train.py`), and the existing "Next Steps" markdown. Directly addresses founder's ask to stop pasting/managing training cells in Colab ad hoc — the bootstrap cell never changes; new training behavior ships as a commit and the next `git pull` in the same cell picks it up automatically. `docs/COLAB_RUNBOOK.md` §2 rewritten to match.
- docs(training): `docs/COLAB_RUNBOOK.md` — concrete step-by-step for Milestone 2 (Colab T4 fine-tune), written after two local `train_local.py` attempts were silently OOM-killed within seconds of starting (confirmed: FatBaby pipeline processes consume ~3GB RSS on this 3.8GB VM, leaving no headroom for even the memory-conscious bfloat16/LoRA local trainer). Covers corpus upload (manual, since `GOOGLE_DRIVE_SERVICE_ACCOUNT_JSON` isn't configured — Option B documents setting it up), notebook cell-by-cell walkthrough, checkpoint download, conversion (`convert_ft_checkpoint.py`), validation (`eval_perplexity.py` + `--entropy-stats`) against the existing +0.5 nats target, and the commit/Apple flow. Corpus rebuilt fresh same day: 1048 records reflecting the full current golden-docs-index (up from the stale 15:36 build, now including NORN/PRIME-097/TYLER additions).

## 2026-07-16

- feat(corpus/S146-01..04): `--fable-eps` preset, snapshot manifest v1, EPS-headline extraction, eval tombstoning — `prime_directive_dataset.py` gains `eps_headlines_to_records()` (var/eps/articles.ndjson joined against oracle.ndjson by source_identity, one record per article never chunked, per-record provenance including source_event_hash/oracle_case_id/verdict/license_class; verdict-gated — only "confirmed" cases are FABLE-eligible, pending/contradicted excluded and counted, not silently dropped), `write_snapshot()` (immutable content-addressed pair under var/snapshots/, snapshot_id = sha256 over sorted record hashes, manifest records builder git rev + args + tombstone-list hash — the contract Go `fabledata` inherits per HQ-SPEC-AI-103 §4a), `load_eval_tombstones()`/`apply_tombstones()` (var/eval-tombstones.json, applied after generation before dedupe/write). `--fable-eps` bypasses the general corpus builder entirely — EPS records only, implies `--snapshot`. 12 new tests (40 total, all green); verified live against the real (currently empty-of-confirmed-cases) EPS oracle store — correctly reports 0 confirmed / 2 pending, an honest result, not a bug.
- feat(towerprint/S147-01): new Go package `pkg/towerprint` (repo's first Go code; go.mod added, module joined to root go.work) — port of the 2020 QUEENSALLYONLINEBOOKOFMAGIFICATIONANDUNICOR squish/tower/gematria pipeline: `Squish`/`U2V`/`Tower`/`MatrixTower`/`ClassicTower`/`Codzeify` (big.Int, AZ/ZA dual) /`MagicCode`+`MagicTower` (3×8 VVV grid, lookup table now derived not hand-written) /`Compute` composite `Fingerprint`/`FortMinute` decimal-time seed. 13 table-driven tests pinned to vectors from the original Python + the VOIDONX artifact + executed COR.ipynb cells; all green.
- docs(towerprint): docs/TOWERPRINT.md — archaeology verdict on the 2020 repo (GPT-2 divination loop; trxtwr/magicVVV family is the evolved final variant), transform spec, Apple-fingerprint rationale, S147-02 wiring design; position taken: async caller-side enrichment (Apple lands, emily-agent worker PATCHes fingerprint), never sync. Registered in EMILY golden-docs-index (tier 2).
- S146-06: rebuilt Track A general corpus (327 → 1228 records; golden-docs-index.md grew substantially since 2026-06-14, plus the six new HQ-SPEC docs auto-ingested) and refreshed var/perplexity-baseline.json (116.76 → 166.56 PPL — expected: larger, more specialized corpus is more out-of-distribution for base GPT-2, not a regression). Old baseline preserved in a `history` array. Post-fine-tune target unchanged: PPL < 60 on the same eval settings.
- docs(northstar): Corpus Evolution — Bridge to FABLE E0 section: two-track corpus policy (general Emily corpus unchanged / narrow `--fable-eps` snapshot), fabledata placement call (separate Go component per HQ-SPEC-AI-103 §4a; this repo implements manifest v1 first in Python), `eps_headlines_to_records()` design over PRRJECT_FATBABY/var/eps with per-record provenance + verdict gating, snapshot manifest v1 shape, eval-tombstone mechanism (var/eval-tombstones.json + build-time exclusion). Backlog: EMILY SECTION 146 (S146-01..06)

## 2026-06-27

- Add archetype engine (archetype.h/c) — 6 TYLER archetypes with natal/Hz/prefix; --archetype NAME steering, --classify perplexity scoring, --list-archetypes; Apple #4385


## 2026-06-23
- S26-05: entropy validation — base H_mean=4.4877 vs emily-ft H_mean=4.6602 (+0.17 nats); NORTHSTAR milestone 3 updated; target ≥0.5 nats requires Colab T4 full fine-tune

- feat: local LoRA fine-tune round 2026-06-23 — 20 steps, loss 5.336→4.724, 1036 corpus records, checkpoint-emily-ft saved


## 2026-06-18
- feat(game-ai): S39-03 --game-replays flag in prime_directive_dataset.py + build_game_corpus.py standalone aggregator; replay NDJSON → instruction pairs {prompt:state, completion:action} (Apple #1405)
- feat(game-ai): S39-01 game state serializer + action decoder — serialize_snapshot() PacketSnapshot→token string, decode_action() token string→UserCmd dict, encode_action() for replay logging; 14 unit tests pass (Apple #1401)

- docs(game-ai): GAME_AI_NORTHSTAR.md — GPT-2 as game policy network; 6-milestone track (state serializer → replay logger → fine-tune → GPT-2 policy → self-play → BedWars MOBA AI); NORTHSTAR.md Track 2 added (Apple #1264)


## 2026-06-16

- Git LFS: emily-ft.bin + model.bin + checkpoint-emily-ft/model.safetensors now tracked via LFS and pushed (Apple #589)


## 2026-06-15
- config/broker-routes.json — FatBaby broker routes for GPT-2 proxy on :8679 (tenant emily-prime, upstream :8088)

- S26: GPT-2 inference API (:8088) + --prompt C CLI + tokenizer binary builder


## 2026-06-14 (session 7 — entropy fix + smoke test)
- fix(gpt2.c): token_entropy_from_logits() — log-sum-exp in double before softmax; base H_mean=4.49 nats, H_max=8.62 nats (was 0.0 due to float32 underflow of non-max probs). Apple #519.
- feat(train_local): 20-step CPU smoke test validates end-to-end pipeline: build-dataset → train → convert → entropy. Loss 6.40→5.73. Fine-tuned H_mean=4.66 vs base 4.49 (+0.17 nats). Apple #520. Checkpoint: checkpoint-emily-ft/. Binary: weights/emily-ft.bin.

## 2026-06-14 (session 6 — colab preset + deduplication)
- feat(corpus): --colab preset in prime_directive_dataset.py — Emily operational text only (no SEC/press/TYLER raw crawl), deduped, max 1500 records; produces 466 records / 154k tokens / 2.2 min T4 (was 7184 records / 32M tokens / 469 min)
- feat(corpus): hash-based deduplication (--dedupe / --no-dedupe; default on)
- feat(corpus): stratified sampling cap (--max-records N; preserves source distribution)
- feat(corpus): --no-sec, --no-press-releases, --no-tyler exclusion flags
- fix(corpus): PRRJECT_FATBABY and TYLER no longer auto-discovered — must be explicit via --fatbaby-root / --tyler-root (prevents corpus explosion)
- feat(emily.cli): emily train build-dataset defaults to --colab preset; --no-colab to get full corpus
- docs(northstar): Milestone 1.5 updated with accurate corpus numbers

## 2026-06-14 (session 5 — C warnings + NORTHSTAR + emily train stats)
- add SEC filing, press release, and TYLER corpus sources to prime_directive_dataset.py; auto-discover PRRJECT_FATBABY and TYLER sibling repos; --fatbaby-root, --tyler-root, --max-sec-docs, --max-pr-docs flags

- fix(c): tokenizer.c fread return value checks — build now warning-clean (-Wall -Wextra); exits with diagnostic on read failure
- docs(northstar): Milestone 1.5 DONE; corpus stats added (327 LM / 456 instruct records); PPL baseline 116.76 reference; updated key files table
- feat(emily.cli): emily train stats subcommand — shells to corpus_stats.py; auto-discovers gpt2-alpine-c; -v for source breakdown

## 2026-06-14 (session 4 — corpus quality + eval hardening)

- feat(corpus): scripts/corpus_stats.py — pre-upload quality checker; token estimate, Colab training time, source breakdown, duplicate detection; exits non-zero on quality failure
- fix(corpus): retain _source metadata in output JSONL (harmless to Trainer; needed by corpus_stats.py source breakdown); LM corpus 327 records / ~110k tokens; instruct 456 records / ~133k tokens
- feat(eval): eval_perplexity.py --memory-efficient flag (batch=1 / max_length=64 / eval_frac≤5%); prevents CPU OOM on GPT-2 forward pass
- eval: updated PPL baseline — 16-example run: loss=4.7601, PPL=116.76 (WebText baseline: ~29; target post-FT: <60)

## 2026-06-14 (session 3 — S26-06)

- feat(corpus/S26-06): prime_directive_to_instruct() — 8 hardcoded Emily identity/protocol Q&A pairs + section-level pairs from prime directive ## headings; instruct corpus: 128 pairs / 455 records / 568KB
- eval(S26-06): GPT-2 base perplexity on Emily corpus = 130.33 (max_length=64, seed=42); saved to var/perplexity-baseline.json; post-fine-tune target PPL < 60
- test: 6 new tests for prime_directive_to_instruct; 28 total, all green
- Apple #488 filed; S26-06 marked done in EMILY/BACKLOG.md

## 2026-06-14 (session 2)

- feat(corpus): Apple log as corpus source #6 — reads APPLES git repo JSON files; auto-discovers APPLES sibling; adds --apples-dir / --max-apples CLI flags; 321 → 327 records on live repo
- feat(eval): scripts/eval_perplexity.py — HuggingFace perplexity eval; compare base vs fine-tuned checkpoint; per-source breakdown; preps S26-05 entropy validation
- test: tests/test_dataset.py — 22 unit tests for chunk_text, make_lm_records, backlog_to_instruct, parse_golden_index, apples_to_records, build_corpus; all green
- build: Makefile add 'make test' target (compile + Python tests)
- chore: commit tokenizer.json + tokenizer_config.json (BPE tokenizer, required by C engine, previously untracked)

## 2026-06-14

- feat(training): prime_directive_dataset.py — builds JSONL training corpus from Emily golden docs + prime directive + RSI task history
- feat(training): drive_sync.py — uploads/downloads training artifacts via IDUNA Drive API (EMILY-TRAINING agent auth)
- feat(training): convert_ft_checkpoint.py — converts HuggingFace fine-tuned checkpoint to C binary weight format (extends existing convert_checkpoint.py)
- feat(training): gpt2_finetune_colab.ipynb — complete Colab notebook: mounts Drive, loads training JSONL, HuggingFace Trainer fine-tune, saves checkpoints
- docs: NORTHSTAR.md — repo identity, architecture diagram, milestone table, entropy source integration
- docs: CLAUDE.md — agent instructions + training pipeline steps

## 2026-06-03

- Initial C inference engine: GPT-2 small (12L/12H/768D) forward pass, BPE tokenizer, entropy stats
- convert_checkpoint.py: HuggingFace gpt2 base checkpoint → flat binary C format
- Dockerfile: Alpine/musl build environment (zero runtime dependencies)
- Makefile: make → gpt2_run binary
