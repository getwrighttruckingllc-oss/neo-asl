# Neo Sign-Bridge (`neo-asl`)

**100% Free, Zero-Billing, Local-First ASL Accessibility Suite** (`Apache-2.0`)

Many Deaf and hard-of-hearing people live on fixed incomes and should not be locked out of communication tools by monthly subscriptions or strict minute caps. **Neo Sign-Bridge (`neo-asl`)** is a lightweight, local-first ASL suite designed around real daily needs:

- **3-Tier ASL Sign-to-Text (`http://127.0.0.1:8192/`):**
  - **Tier 1:** Personal 2-hand 16-frame moving sign recordings (`personal_signs.json`, ignored by Git).
  - **Tier 2:** Unified 2,005-word ASL dictionary (`unified_asl_index.json`, `248 KB`).
  - **Tier 3:** Fingerspelling + **Pause / Resume**, **Stop Camera**, **Undo Last Sign**, and manual edit bar.
- **Facial Grammar + Local LLM Polishing:** MediaPipe `FaceLandmarker` blendshapes (eyebrows up = Yes/No question, furrowed = WH-question) paired with any local OpenAI-compatible `llama.cpp` server (`127.0.0.1:8095/v1`).
- **Mode A — Active-Window & Form Dictation:** Inject polished text into the active window/form via a local window bridge (`127.0.0.1:8096`), plus `Tab`, `Backspace`, and confirmed `Enter`.
- **Mode B — Two-Way Call & Unlimited Live Captions:** Speak polished text aloud + unlimited live incoming captions with `.srt` / `.txt` export.
- **Mode C — Blender UDP Broadcaster (`127.0.0.1:9999`):** Stream live hand/face landmarks over localhost UDP to `blender_udp_listener.py`.

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy config.example.json config.json
python asl_sign_to_text.py
```

Open `http://127.0.0.1:8192/` in your browser.

## Volunteer & Community

This project is **100% volunteer-driven** (no paid roles) under the **Apache-2.0** license. See [CONTRIBUTING.md](CONTRIBUTING.md) and [ACCESSIBILITY.md](ACCESSIBILITY.md) to jump in!


## Why This Matters — Community Reading & Resources

- [Deaf Accessibility in 2026: Why Sign Language Access Matters (ASLTyping.com)](https://asltyping.com/deaf-accessibility-2026/) — Background on systemic communication barriers, interpreter shortages, the importance of Deaf-led accessibility design, and why free, real-time sign-to-text tools matter.
- [ASL Fingerspelling Word Generator (ASLTyping.com)](https://asltyping.com/asl-fingerspelling-word-generator/) — Free visual reference for A–Z manual alphabet handshapes.


## 3-Phase Architecture & Build Roadmap

`neo-asl` is organized into three decoupled, local-first modules so each stage runs smoothly on everyday laptops and smaller GPUs without cloud billing:

### Phase 1: Local Sign-to-Text (Webcam → ASL Gloss → English)
- [x] MediaPipe 2-hand + eyebrow/mouth/lip landmark tracking (`asl_sign_to_text.py`)
- [x] CPU-only `SignBart-ASL-100` (`100` real ASL signs, `0` extra GPU VRAM via `signbart_engine.py`)
- [x] Personal/home-sign recorder (`2. Teach Signs` tab) + `2,005`-word WLASL directory
- [x] Local `llama.cpp` ASL-gloss-to-English grammar smoothing
- [ ] Standalone A–Z fingerspelling MLP + dynamic `J`/`Z` motion classifier (`asl_fingerspell_tts.py`)

### Phase 2: Offline Text-to-Voice & Call Routing
- [x] Unlimited live incoming speech captions + `.srt` export (`3. Type & Calls` tab)
- [x] In-process CPU **Kokoro ONNX** natural speech synthesis (`kokoro_tts.py`, `/api/speak`)
- [x] Audio output device selector (`setSinkId` for VB-CABLE / PipeWire virtual mic routing)
- [ ] Hands-free rest-dwell auto-speak trigger in web UI

### Phase 3: Speech/Text → 3D Avatar Signing
- [x] Local `llama.cpp` English → ASL Gloss + Non-Manual Facial Tag translator (`/api/english_to_gloss`)
- [x] Localhost UDP landmark & gloss broadcaster (`127.0.0.1:9999`) + `blender_udp_listener.py`
- [ ] Pre-baked BVH/SMPL-X sign clip library + smooth 8–12 frame Blender/WebGL blending
