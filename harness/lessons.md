# Neo, Trinity & neo-asl — Harness Lessons Learned

- **[Seed] Strip `<think>` tags:** Qwen3 / abliterated `llama.cpp` models may emit `<think>...</think>` blocks; always strip them before returning text to UI or TTS.
- **[Seed] Hardware Guardrails:** Keep `TOMLAPTOP` peak VRAM `<= 7,164 MiB` and `:8095` idle `<= 3,754 MiB`; run SignBart, Kokoro ONNX, and MediaPipe video extraction on CPU.
- **[Seed] Non-Destructive Isolation:** Test prompt/routing changes inside `harness/` first and only promote verified improvements.

- **[Adopted 2026-12-11 00:29:26]** Candidate 1 improved score 0.3333 -> 1.0.

- **[Reverted 2026-12-11 00:29:26]** Rolled back prompt version 2 -> 1.

- **[Adopted 2026-12-11 11:10:37]** Variant append to 'neo_trinity_router' improved score 0.25 -> 1.0.

- **[Reverted 2026-12-11 11:10:37]** Rolled back prompt version 2 -> 1.

- **[Adopted 2026-12-11 11:11:15]** Variant append to 'neo_trinity_router' improved score 0.25 -> 1.0.

- **[Reverted 2026-12-11 11:11:16]** Rolled back prompt version 2 -> 1.
