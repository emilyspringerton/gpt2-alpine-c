#!/usr/bin/env bash
# Builds web/emily_web.c to a wasm module with clang + wasm-ld (LLVM 18 or so), no Emscripten.
# Fails if the module imports anything: the page must be able to load it with nothing else.
set -euo pipefail
cd "$(dirname "$0")"
OUT="${1:-emily.wasm}"
clang --target=wasm32 -O3 -fno-math-errno -fno-builtin -msimd128 -mbulk-memory -ffreestanding -nostdlib -Wall -Wextra \
  -Wl,--no-entry -Wl,--export=__heap_base -Wl,-z,stack-size=65536 -Wl,--strip-all -o "$OUT" emily_web.c
node -e '
const m = new WebAssembly.Module(require("fs").readFileSync(process.argv[1]));
const i = WebAssembly.Module.imports(m); if (i.length) { console.error("imports:", i); process.exit(1); }
console.log(process.argv[1], require("fs").statSync(process.argv[1]).size, "bytes, no imports");' "$OUT"
