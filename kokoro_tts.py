import io
import os
import urllib.request
import soundfile as sf

KOKORO_MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
KOKORO_VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"


class KokoroEngine:
    """CPU-only Kokoro ONNX text-to-speech engine (zero GPU VRAM)."""

    def __init__(self, model_dir: str, auto_download: bool = False):
        self.model_dir = model_dir
        self.model_path = os.path.join(model_dir, "kokoro-v1.0.onnx")
        self.voices_path = os.path.join(model_dir, "voices-v1.0.bin")
        self.is_ready = False
        self.kokoro = None
        if auto_download:
            self.ensure_models()
        self._load()

    def ensure_models(self):
        os.makedirs(self.model_dir, exist_ok=True)
        if not os.path.isfile(self.model_path):
            urllib.request.urlretrieve(KOKORO_MODEL_URL, self.model_path)
        if not os.path.isfile(self.voices_path):
            urllib.request.urlretrieve(KOKORO_VOICES_URL, self.voices_path)

    def _load(self):
        if not (os.path.isfile(self.model_path) and os.path.isfile(self.voices_path)):
            return
        try:
            from kokoro_onnx import Kokoro
            self.kokoro = Kokoro(self.model_path, self.voices_path)
            self.is_ready = True
        except Exception:
            self.is_ready = False

    def synthesize_wav_bytes(self, text: str, voice: str = "bf_emma", speed: float = 1.0) -> bytes:
        if not self.is_ready or self.kokoro is None:
            raise RuntimeError("Kokoro ONNX model not loaded")
        samples, sample_rate = self.kokoro.create(text, voice=voice, speed=speed, lang="en-us")
        buf = io.BytesIO()
        sf.write(buf, samples, sample_rate, format="WAV")
        return buf.getvalue()
