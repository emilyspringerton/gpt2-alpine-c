#!/usr/bin/env python3
"""Upload the chat model (repo root) and the document model (docs-model/) to Hugging Face.

Run by .github/workflows/huggingface.yml. Reads HF_TOKEN, MODEL_NAME and PRIVATE from the environment.
"""
import os
import re
from pathlib import Path

from huggingface_hub import HfApi

REPO = Path(__file__).resolve().parent.parent
api = HfApi(token=os.environ["HF_TOKEN"])
name = os.environ.get("MODEL_NAME", "emily-gpt2")
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", name):
    raise SystemExit(f"Not a valid model name: {name!r}")
for d in ("checkpoint-emily-chat", "checkpoint-emily-ft"):
    f = REPO / d / "model.safetensors"
    if f.stat().st_size < 1_000_000:
        raise SystemExit(f"{f} is a Git LFS pointer, not the model. Run git lfs pull first.")
target = f"{api.whoami()['name']}/{name}"
api.create_repo(target, private=os.environ.get("PRIVATE", "false") == "true", exist_ok=True)
api.upload_folder(repo_id=target, folder_path=REPO / "checkpoint-emily-ft", path_in_repo="docs-model", commit_message="Emily document model")
api.upload_folder(repo_id=target, folder_path=REPO / "checkpoint-emily-chat", commit_message="Emily chat model")
card = (REPO / "docs/MODEL_CARD.md").read_text().replace("YOUR-NAME/emily-gpt2", target)
api.upload_file(repo_id=target, path_or_fileobj=card.encode(), path_in_repo="README.md", commit_message="Model card")
print(f"Done: https://huggingface.co/{target}")
