import math
import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HAND_MODEL_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")


def _norm_hand(lms) -> list[float]:
    if not lms:
        return [0.0] * 63
    bx, by, bz = lms[0].x, lms[0].y, getattr(lms[0], "z", 0.0)
    max_d = 1e-5
    pts = []
    for p in lms:
        dx = p.x - bx
        dy = p.y - by
        dz = getattr(p, "z", 0.0) - bz
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        if d > max_d:
            max_d = d
        pts.append((dx, dy, dz))
    out = []
    for dx, dy, dz in pts:
        out.extend([dx / max_d, dy / max_d, dz / max_d])
    return out


def _encode_two_hands(hand_landmarks) -> list[float]:
    h1 = _norm_hand(hand_landmarks[0]) if hand_landmarks and len(hand_landmarks) > 0 else [0.0] * 63
    h2 = _norm_hand(hand_landmarks[1]) if hand_landmarks and len(hand_landmarks) > 1 else [0.0] * 63
    return h1 + h2


def _resample_seq(seq: list[list[float]], target_len: int = 16) -> list[list[float]]:
    if not seq:
        return []
    return [seq[min(len(seq) - 1, int(i * len(seq) / target_len))] for i in range(target_len)]


def _extract_video_frames(video_path: str, max_frames: int = 450) -> tuple[list[tuple[float, list[float]]], float]:
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not os.path.isfile(HAND_MODEL_PATH):
        raise FileNotFoundError(f"Missing {HAND_MODEL_PATH}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, total // max_frames) if total > max_frames else 1

    base_opts = mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
    opts = vision.HandLandmarkerOptions(
        base_options=base_opts,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    frames = []
    idx = 0
    with vision.HandLandmarker.create_from_options(opts) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ts_ms = int((idx / fps) * 1000)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = landmarker.detect_for_video(mp_img, ts_ms)
                if res.hand_landmarks:
                    frames.append((idx / fps, _encode_two_hands(res.hand_landmarks)))
            idx += 1
    cap.release()
    return frames, float(fps)


def extract_two_hand_seq(video_path: str, seq_len: int = 16) -> list[list[float]]:
    """Extracts a normalized 16-frame 2-hand sequence from a sign video."""
    frames, _ = _extract_video_frames(video_path)
    if not frames:
        raise RuntimeError("No hands detected in the video.")
    vecs = [v for _, v in frames]
    return _resample_seq(vecs, seq_len)


def _match_window(win: list[list[float]], saved_signs: list[dict]) -> str | None:
    if not saved_signs or len(win) < 16:
        return None
    best_word = None
    best_dist = 999.0
    for s in saved_signs:
        seq = s.get("seq")
        if not (isinstance(seq, list) and len(seq) == 16):
            continue
        d = 0.0
        cnt = 0
        for f in range(16):
            wf = win[f]
            sf = seq[f]
            for k in range(126):
                diff = wf[k] - sf[k]
                d += diff * diff
                cnt += 1
        d = math.sqrt(d / max(cnt, 1))
        if d < best_dist:
            best_dist = d
            best_word = s.get("word")
    return best_word if best_dist < 0.26 else None


def _fmt_srt_ts(t: float) -> str:
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    ms = int(round((t - int(t)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def transcribe_sign_video(video_path: str, saved_signs: list[dict], out_srt_path: str) -> dict:
    """Slides a 16-frame window across a sign video and writes a timed .srt transcript."""
    frames, _ = _extract_video_frames(video_path, max_frames=900)
    if len(frames) < 16:
        raise RuntimeError("Not enough hand frames detected in video to transcribe.")

    segments = []
    last_w = None
    for i in range(0, len(frames) - 15, 4):
        win = [frames[j][1] for j in range(i, i + 16)]
        w = _match_window(win, saved_signs)
        if w and w != last_w:
            t0 = frames[i][0]
            t1 = max(t0 + 1.2, frames[min(len(frames) - 1, i + 15)][0])
            segments.append((t0, t1, w))
            last_w = w

    srt_lines = []
    for idx, (t0, t1, w) in enumerate(segments, 1):
        srt_lines.append(f"{idx}\n{_fmt_srt_ts(t0)} --> {_fmt_srt_ts(t1)}\n{w}\n")

    os.makedirs(os.path.dirname(out_srt_path), exist_ok=True)
    with open(out_srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(srt_lines))

    gloss = " ".join(w for _, _, w in segments)
    return {
        "ok": True,
        "gloss": gloss,
        "srt_path": out_srt_path,
        "segments": [{"start": round(t0, 2), "end": round(t1, 2), "word": w} for t0, t1, w in segments],
    }
