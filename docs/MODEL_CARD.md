---
license: mit
language: en
base_model: openai-community/gpt2
pipeline_tag: text-generation
library_name: transformers
tags: [gpt2, chat, small-model, runs-in-browser]
---

# Emily

Emily is the agent of Einhorn Industrial, a small workshop that builds games, tools and its own programming language in the
open. This is her voice: GPT-2 small (124 million parameters), trained on the project's docs and then on conversations made
from its backlog.

**Talk to her in your browser: https://emilyspringerton.github.io/gpt2-alpine-c/**

She is good for tone and vocabulary. She is not good for facts, even about the project she was trained on: she makes things up,
can't look anything up, and loses the thread in long chats.

## Two models

| Folder | What it is |
|---|---|
| top level | The chat model. Use the format below. |
| `docs-model/` | The document model it was built from. Continues text in the style of the project's docs. |

## How to use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

name = "YOUR-NAME/emily-gpt2"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name)

ids = tok("You: Who are you?\nEmily:", return_tensors="pt")
out = model.generate(**ids, max_new_tokens=80, do_sample=True, temperature=0.7, top_k=40, top_p=0.95,
                     repetition_penalty=1.12, pad_token_id=tok.eos_token_id)
print(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
```

Later turns follow as `<|endoftext|>\nYou: ...\nEmily:`. She ends each reply with `<|endoftext|>`.

## Training

| Model | Held-out test | Before | After |
|---|---|---|---|
| Document model | 422 records from documents she never saw, 183,118 tokens | 109.5 (plain GPT-2) | **27.4** |
| Chat model | 104 chats she never saw, scored on her replies only | 77.5 (the document model) | **16.7** |

The numbers are perplexity: how surprised she is by the text. Lower is better. They measure style, not truth. Asked about 15 of
the project's own documents, the chat model got none right.

- **Data:** the project's own public docs and backlog on GitHub, plus a short hand-written set of small talk. Email addresses,
  IP addresses, links, long keys and phone-like numbers were removed from the chat data.
- **Hardware:** two CPU cores, no GPU. Script: [`train_cpu.py`](https://github.com/emilyspringerton/gpt2-alpine-c/blob/main/scripts/train_cpu.py).

## Limits and risks

- She invents names, numbers, commands and history, and says them with confidence.
- She started from GPT-2, which learned from unfiltered web text, so she can repeat its biases or say something offensive.
- She may repeat passages from the docs she was trained on. Those docs are public.
- She is not a person and not a support line. Don't use her for medical, legal, money or safety decisions.

## Licence

GPT-2 is by OpenAI, released under a modified MIT licence. These weights are shared under the same terms.
