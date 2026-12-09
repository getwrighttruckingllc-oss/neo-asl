import os
import pickle
import queue
import threading
import time
from collections import Counter, deque

import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd
from kokoro_onnx import Kokoro
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HAND_MODEL_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
KOKORO_MODEL = os.path.join(BASE_DIR, "models", "kokoro", "kokoro-v1.0.onnx")
KOKORO_VOICES = os.path.join(BASE_DIR, "models", "kokoro", "voices-v1.0.bin")
DATASET_PATH = os.path.join(BASE_DIR, "asl_landmarks_dataset.pkl")
CLASSIFIER_PATH = os.path.join(BASE_DIR, "asl_mlp_classifier.pkl")

VOICE_NAME = "bf_emma"
HOLD_FRAMES = 14
COOLDOWN_SEC = 0.85
NO_HAND_SPEAK_SEC = 1.4
CONFIDENCE_THRESHOLD = 0.72


class KokoroSpeaker:
    """Runs Kokoro ONNX synthesis on a background worker thread so video never stutters."""

    def __init__(self, model_path: str, voices_path: str, voice: str = "bf_emma"):
        self.voice = voice
        self.kokoro = Kokoro(model_path, voices_path)
        self._q: queue.Queue[str | None] = queue.Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def speak(self, text: str) -> None:
        cleaned = text.strip()
        if cleaned:
            self._q.put(cleaned)

    def _worker(self) -> None:
        while True:
            text = self._q.get()
            if text is None:
                break
            try:
                samples, sample_rate = self.kokoro.create(
                    text, voice=self.voice, speed=1.0, lang="en-us"
                )
                sd.play(samples, sample_rate)
                sd.wait()
            except Exception as exc:
                print(f"[TTS Error] {exc}")
            finally:
                self._q.task_done()

    def close(self) -> None:
        self._q.put(None)


def normalize_landmarks(hand_landmarks) -> np.ndarray:
    """Converts 21 3D hand landmarks into a wrist-centered, scale-invariant 63-float vector."""
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32)
    coords -= coords[0]
    max_dist = np.max(np.linalg.norm(coords, axis=1))
    if max_dist > 1e-6:
        coords /= max_dist
    return coords.flatten()


def draw_hand_skeleton(frame: np.ndarray, hand_landmarks) -> None:
    """Draws hand joints and bone connections directly with OpenCV."""
    h, w, _ = frame.shape
    connections = vision.HandLandmarksConnections.HAND_CONNECTIONS
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

    for conn in connections:
        cv2.line(frame, pts[conn.start], pts[conn.end], (0, 220, 120), 2, cv2.LINE_AA)
    for idx, pt in enumerate(pts):
        color = (0, 140, 255) if idx in (4, 8, 12, 16, 20) else (255, 255, 255)
        cv2.circle(frame, pt, 4, color, -1, cv2.LINE_AA)


class ASLFingerspeller:
    def __init__(self):
        self.X: list[np.ndarray] = []
        self.y: list[str] = []
        self.clf = None
        self._load_state()

    def _load_state(self) -> None:
        if os.path.exists(DATASET_PATH):
            with open(DATASET_PATH, "rb") as f:
                data = pickle.load(f)
                self.X = data["X"]
                self.y = data["y"]
            print(f"[Data] Loaded {len(self.X)} samples across {len(set(self.y))} labels.")

        if os.path.exists(CLASSIFIER_PATH):
            with open(CLASSIFIER_PATH, "rb") as f:
                self.clf = pickle.load(f)
            print("[Model] Loaded trained MLP classifier.")

    def add_sample(self, features: np.ndarray, label: str) -> None:
        self.X.append(features)
        self.y.append(label.upper())

    def save_and_train(self) -> bool:
        unique_classes = set(self.y)
        if len(unique_classes) < 2:
            print("[Train] Record samples for at least 2 different letters first.")
            return False

        with open(DATASET_PATH, "wb") as f:
            pickle.dump({"X": self.X, "y": self.y}, f)

        pipeline = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42),
        )
        pipeline.fit(np.array(self.X), np.array(self.y))
        self.clf = pipeline

        with open(CLASSIFIER_PATH, "wb") as f:
            pickle.dump(self.clf, f)

        print(f"[Train] Trained on {len(self.X)} samples ({sorted(unique_classes)}).")
        return True

    def predict(self, features: np.ndarray) -> tuple[str | None, float]:
        if self.clf is None:
            return None, 0.0
        probs = self.clf.predict_proba(features.reshape(1, -1))[0]
        best_idx = int(np.argmax(probs))
        conf = float(probs[best_idx])
        if conf < CONFIDENCE_THRESHOLD:
            return None, conf
        return str(self.clf.classes_[best_idx]), conf


def main() -> None:
    if not os.path.exists(HAND_MODEL_PATH):
        raise FileNotFoundError(f"Missing {HAND_MODEL_PATH}. Download it first.")

    speaker = KokoroSpeaker(KOKORO_MODEL, KOKORO_VOICES, voice=VOICE_NAME)
    recognizer = ASLFingerspeller()

    base_options = mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.65,
        min_hand_presence_confidence=0.65,
        min_tracking_confidence=0.65,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    pred_history: deque[str] = deque(maxlen=HOLD_FRAMES)
    current_word: list[str] = []
    last_added_letter: str | None = None
    last_added_time = 0.0
    last_hand_seen_time = time.time()
    start_time = time.time()

    print("\n--- Controls ---")
    print("  [A-Z]     : Hold sign & press letter key to record a sample")
    print("  [1]       : Train & save classifier from recorded samples")
    print("  [SPACE]   : Speak current word immediately & clear buffer")
    print("  [BACKSPC] : Delete last letter")
    print("  [ESC / 0] : Quit\n")

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            timestamp_ms = int((time.time() - start_time) * 1000)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            now = time.time()
            live_label = "-"
            live_conf = 0.0
            current_features = None

            if result.hand_landmarks:
                last_hand_seen_time = now
                hand_lms = result.hand_landmarks[0]
                draw_hand_skeleton(frame, hand_lms)
                current_features = normalize_landmarks(hand_lms)

                pred, conf = recognizer.predict(current_features)
                if pred:
                    live_label = pred
                    live_conf = conf
                    pred_history.append(pred)

                    if len(pred_history) == HOLD_FRAMES:
                        top_letter, count = Counter(pred_history).most_common(1)[0]
                        if count >= int(HOLD_FRAMES * 0.8):
                            is_new_letter = top_letter != last_added_letter
                            cooldown_passed = (now - last_added_time) >= COOLDOWN_SEC
                            if is_new_letter or cooldown_passed:
                                current_word.append(top_letter)
                                last_added_letter = top_letter
                                last_added_time = now
                                pred_history.clear()
                else:
                    pred_history.clear()
            else:
                pred_history.clear()
                if current_word and (now - last_hand_seen_time) >= NO_HAND_SPEAK_SEC:
                    word_str = "".join(current_word)
                    print(f"[Speak] {word_str}")
                    speaker.speak(word_str)
                    current_word.clear()
                    last_added_letter = None

            word_display = "".join(current_word) if current_word else "(waiting...)"
            cv2.rectangle(frame, (10, 10), (620, 115), (20, 20, 20), -1)
            cv2.putText(
                frame,
                f"Detected: {live_label} ({live_conf:.0%}) | Samples: {len(recognizer.X)}",
                (22, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 170),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Word: {word_display}",
                (22, 92),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.05,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Local ASL Fingerspelling -> Kokoro TTS", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("0")):
                break
            elif key == ord("1"):
                recognizer.save_and_train()
            elif key == 32:
                if current_word:
                    word_str = "".join(current_word)
                    print(f"[Speak] {word_str}")
                    speaker.speak(word_str)
                    current_word.clear()
                    last_added_letter = None
            elif key == 8 and current_word:
                current_word.pop()
                last_added_letter = current_word[-1] if current_word else None
            elif ord("a") <= key <= ord("z") and current_features is not None:
                letter = chr(key).upper()
                recognizer.add_sample(current_features, letter)
                print(f"[Sample] Recorded '{letter}' (total: {len(recognizer.X)})")

    cap.release()
    cv2.destroyAllWindows()
    speaker.close()


if __name__ == "__main__":
    main()
