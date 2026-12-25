# Emily's voice: GPT-2 in plain C

Emily is Einhorn Industrial's agent. This repo is how she talks: a small GPT-2 trained on the project's own docs, a C engine
that runs it with no dependencies, and a chat page where she runs inside your browser.

**Talk to her: https://emilyspringerton.github.io/gpt2-alpine-c/** The first visit downloads about 125 MB. After that your
browser keeps it. What you type never leaves your device.

She is small (124 million parameters) and she makes things up, about our own projects too. Use her for tone, not for facts.

## Where things stand (2026-12-25)

| Part | Status |
|---|---|
| Chat page | Live with the chat model. She answers in her own voice and stops when she is done. Under the button it shows what she has been doing on GitHub, read from her own notes. |
| Document model (`checkpoint-emily-ft/`) | Done 2026-12-25: every weight, 2 million tokens of our docs. Perplexity 27.4 against 109.5 for plain GPT-2, on 422 records from documents she never saw (lower is better). |
| Chat model (`checkpoint-emily-chat/`) | Done 2026-12-25: perplexity 16.7 on held-back replies, from 77.5 before chat training. **Tone good, facts bad:** asked about 15 of our own docs, she got none right. |
| C engine (`gpt2_run`) | Works. Two bugs that made it print gibberish were fixed on 2026-12-25; it now matches PyTorch token for token. Slow: about 25 seconds for 20 tokens, because it has no key/value cache. |
| Browser engine (`web/`) | Works. About 30 tokens a second on one core of a server CPU. Works on an Android tablet and in desktop Chrome. Not yet tried on an iPhone. |
| Hugging Face | Published 2026-12-25: [emilyspringerton/emily-gpt2](https://huggingface.co/emilyspringerton/emily-gpt2). The chat model is at the top level, the document model in `docs-model/`. |
| Servers | None. Everything here runs on your machine, in a browser, or in a GitHub job. |

What Emily is and how she runs beyond this repo: [`EMILY/docs/WHERE_EMILY_LIVES.md`](https://github.com/emilyspringerton/EMILY/blob/main/docs/WHERE_EMILY_LIVES.md).

## Run her yourself

The weights are in Git LFS, so install [Git LFS](https://git-lfs.com) before you clone.

**Local server, fast.** Needs Python with `torch` and `transformers`. About 2 seconds for 60 tokens on two CPU cores.

```bash
python3 scripts/serve.py          # or: emily gpt2 start
curl -X POST localhost:8088/generate -d '{"prompt": "Emily Prime:", "max_tokens": 60}'
```

**Plain C, no dependencies.** Slow, but it is only a C compiler and one weights file.

```bash
make
./gpt2_run weights/emily-ft.bin --prompt "Emily Prime:" --tokens 20
./gpt2_run weights/emily-ft.bin --entropy-stats
```

**The chat page.** Needs clang with `wasm-ld`, Node, and Python with `numpy`.

```bash
bash web/pack.sh checkpoint-emily-ft
python3 -m http.server -d web/dist
```

## Train her

```bash
# 1. Gather the docs. EMILY and the other repos sit side by side in one folder.
python3 scripts/prime_directive_dataset.py --emily-root ../EMILY --colab --max-records 1000000 --output corpus.jsonl

# 2. Fine-tune every weight on a CPU. Stop it whenever you like: the same command picks up where it left off.
python3 scripts/train_cpu.py --corpus corpus.jsonl --work-dir run/ --output checkpoint-emily-ft

# 3. Teach her to chat, starting from step 2.
python3 scripts/chat_dataset.py --emily-root ../EMILY --output chat.jsonl
python3 scripts/train_cpu.py --chat --init checkpoint-emily-ft --corpus chat.jsonl --work-dir run-chat/ \
  --output checkpoint-emily-chat --epochs 2 --lr 5e-5 --batch 8 --accum 1
```

`train_cpu.py` needs about 6 GB of memory, and is only quick on a CPU with AMX or AVX512-BF16. On two such cores the documents took
about 70 minutes and the chats about 25. It holds back whole documents
to test on, so a good score can't come from memorising. The older Colab route (`docs/COLAB_RUNBOOK.md`) uses settings that
current Transformers no longer accepts and needs fixing before use.

### How she learns to chat

The first round teaches her to *continue* text. Give that model "Who are you?" and it may carry on with three more questions,
because that's what documents do. The second round teaches her to *reply*.

1. **Make conversations.** `chat_dataset.py` writes about 1,500 short chats, 3,100 exchanges in all: about a third from finished
   backlog items ("did we finish X?" and what was done), just under a fifth from the docs index ("what is X?"), and nearly half small talk
   written by hand in her voice (`scripts/chat_smalltalk.json`, 40 topics). Emails, IP addresses, links and long keys are taken out.
2. **Give them one layout.** Every chat looks like this, and the chat page uses exactly the same layout:

   ```
   You: Who are you?
   Emily: I'm Emily Prime. ...<|endoftext|>
   You: What is PARENA?
   Emily: ...
   ```

3. **Mark only her side.** She reads both sides, but is scored only on Emily's words. So she learns to answer the visitor
   instead of learning to be the visitor.
4. **Teach her to stop.** Each reply ends with an end marker. Without it she would keep going and write your next line for you.
5. **Go gently.** It starts from the document model, with half the learning rate and two passes, so she picks up the habit of
   replying without losing what she learned from the docs. 8% of the chats are held back to test on.

It changes how she talks far more than what she knows. Many small-talk answers are honest about her limits on purpose: she
learned to say that she makes things up.

What it sounds like, from the model in this repo:

```
You: hi
Emily: Hey, good to hear from you. What's first?
You: Are you alive?
Emily: I wouldn't claim that. We keep a list of signs of life, and each one is a test, not a feeling.
You: What is IDUNA?
Emily: Emily Prime accounts across Apples, GitHub Repos.          (wrong: it's our sign-in service)
```

## Publish

| Job | When it runs | Needs |
|---|---|---|
| [Chat page](.github/workflows/chat-page.yml) | on a push to `main` that touches `web/` or the chat model | Settings > Pages > Source: GitHub Actions |
| [Publish to Hugging Face](.github/workflows/huggingface.yml) | only when someone presses "Run workflow" | the `HF_TOKEN` secret |
| [Build and release](.github/workflows/ci.yml) | on every push to `main`, unless the commit says `[skip ci]` | nothing |

## Check it

```bash
make test-engine     # softmax and tokenizer, no weights needed
make test            # everything; slow, because it also generates 64 tokens with the C engine
```

`node web/notes.test.mjs` checks the report on the chat page: when she last woke, what woke her, what she did and how it went. It is
read from [`wakeups.json`](https://github.com/emilyspringerton/EMILY/blob/main/emily-memory/heartbeat/wakeups.json) in the EMILY repo and told word for word, not by the model.

`web/test.mjs` compares the browser engine with PyTorch. On 1,016 words of held-back chat, its loss is 2.146 against 2.134.

## What's where

| Path | What it is |
|---|---|
| `src/` | The C engine: forward pass, tokenizer, command line |
| `web/` | The browser engine, tokenizer and chat page. No libraries. |
| `scripts/` | Training data, training, conversion, evaluation, publishing |
| `weights/`, `checkpoint-*/` | Models, in Git LFS. `model.bin` is plain GPT-2; `emily-ft.bin` is the C-engine copy of the document model. |
| `pkg/towerprint/` | Go package used by `EMILY/emily-agent` |
| `pkg/vectorcache/` | Go semantic cache. Standalone for now, with a stand-in for real embeddings. |
| `NORTHSTAR.md`, `CLAUDE.md`, `CHANGELOG.md` | Where this is going, notes for agents, and what changed |

## Credits

GPT-2 is by OpenAI, released under a modified MIT license. The page's typefaces, Cormorant Garamond and Spectral, are used under
the SIL Open Font License ([`web/fonts/LICENSE.txt`](web/fonts/LICENSE.txt)).
