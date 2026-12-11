import http.server
import json
import os
import re
import socket
import socketserver
import time
import urllib.error
import urllib.parse
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SIGNS_PATH = os.path.join(BASE_DIR, "personal_signs.json")
UNIFIED_INDEX_PATH = os.path.join(BASE_DIR, "unified_asl_index.json")
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")


def load_config():
    cfg = {
        "port": int(os.environ.get("NEO_ASL_PORT", "8192")),
        "udp_ip": os.environ.get("NEO_ASL_UDP_IP", "127.0.0.1"),
        "udp_port": int(os.environ.get("NEO_ASL_UDP_PORT", "9999")),
        "llama_endpoints": [os.environ.get("NEO_ASL_LLAMA_URL", "http://127.0.0.1:8095/v1")],
        "bridge_url": os.environ.get("NEO_ASL_BRIDGE_URL", "http://127.0.0.1:8096"),
        "export_dir": os.environ.get("NEO_ASL_EXPORT_DIR", os.path.join(BASE_DIR, "exports")),
    }
    if os.path.isfile(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg.update(json.load(f))
        except Exception:
            pass
    return cfg


_CFG = load_config()
PORT = int(_CFG["port"])
UDP_IP = str(_CFG["udp_ip"])
UDP_PORT = int(_CFG["udp_port"])
EXPORT_DIR = str(_CFG["export_dir"])
LLAMA_ENDPOINTS = list(_CFG["llama_endpoints"])
BRIDGE_8096 = str(_CFG["bridge_url"])
os.makedirs(BASE_DIR, exist_ok=True)
os.makedirs(EXPORT_DIR, exist_ok=True)
UDP_SOCK = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

try:
    from signbart_engine import SignBartEngine
    _sb_2730 = os.path.join(BASE_DIR, "models", "signbart_asl_2730")
    _sb_100 = os.path.join(BASE_DIR, "models", "signbart_asl_100")
    SIGNBART = SignBartEngine(_sb_2730 if os.path.isdir(_sb_2730) else _sb_100)
except Exception:
    SIGNBART = None

try:
    from kokoro_tts import KokoroEngine
    KOKORO = KokoroEngine(os.path.join(BASE_DIR, "models", "kokoro"), auto_download=False)
except Exception:
    KOKORO = None


def load_signs():
    if not os.path.isfile(SIGNS_PATH):
        return []
    try:
        with open(SIGNS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_signs(signs):
    with open(SIGNS_PATH, "w", encoding="utf-8") as f:
        json.dump(signs, f, indent=2)


def load_unified_index():
    if not os.path.isfile(UNIFIED_INDEX_PATH):
        return {}
    try:
        with open(UNIFIED_INDEX_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def polish_gloss_with_llamacpp(gloss: str, face_cue: str = "") -> tuple[str, str]:
    cue_note = f"\nFacial Grammar Cue: {face_cue}" if face_cue and face_cue != "Neutral" else ""
    prompt = (
        "Convert the following ASL gloss sequence into clear, natural, properly punctuated written English. "
        "Use any facial grammar cue (such as raised eyebrows for Yes/No questions or furrowed brows for WH-questions) "
        "to choose the right punctuation and tone. Keep the exact meaning and output ONLY the polished English text.\n\n"
        f"ASL Gloss: {gloss}{cue_note}"
    )
    last_err = None
    for base in LLAMA_ENDPOINTS:
        try:
            req = urllib.request.Request(f"{base}/models", headers={"Authorization": "Bearer local"})
            with urllib.request.urlopen(req, timeout=3) as r:
                models = json.loads(r.read().decode("utf-8")).get("data", [])
            model_id = models[0]["id"] if models else "huihui-qwen3-8b-abliterated"

            payload = json.dumps({
                "model": model_id,
                "messages": [
                    {"role": "system", "content": "You are an accurate ASL-to-English writing assistant. Output only the clean English text."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.3,
                "max_tokens": 512,
                "stream": False,
            }).encode("utf-8")
            creq = urllib.request.Request(
                f"{base}/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
            )
            with urllib.request.urlopen(creq, timeout=60) as cr:
                res = json.loads(cr.read().decode("utf-8"))
            txt = str((res.get("choices") or [{}])[0].get("message", {}).get("content") or "")
            txt = re.sub(r"<think>[\s\S]*?</think>\s*", "", txt).strip()
            return txt, base
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not reach Trinity/Neo llama.cpp: {last_err}")


def english_to_asl_gloss(text: str) -> tuple[str, list[str], str]:
    prompt = (
        "Convert the following English text into ASL Gloss (UPPERCASE tokens in ASL topic-comment order) "
        "plus a single non-manual facial grammar tag at the end from: [Q-YN], [Q-WH], [NEG], [WARM], or [NEUTRAL]. "
        "Output ONLY the gloss tokens and the tag on one line.\n\n"
        f"English: {text}"
    )
    last_err = None
    for base in LLAMA_ENDPOINTS:
        try:
            req = urllib.request.Request(f"{base}/models", headers={"Authorization": "Bearer local"})
            with urllib.request.urlopen(req, timeout=3) as r:
                models = json.loads(r.read().decode("utf-8")).get("data", [])
            model_id = models[0]["id"] if models else "huihui-qwen3-8b-abliterated"
            payload = json.dumps({
                "model": model_id,
                "messages": [
                    {"role": "system", "content": "You are an accurate English-to-ASL-Gloss translator. Output only uppercase ASL gloss tokens and one facial tag."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
                "max_tokens": 256,
                "stream": False,
            }).encode("utf-8")
            creq = urllib.request.Request(
                f"{base}/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
            )
            with urllib.request.urlopen(creq, timeout=60) as cr:
                res = json.loads(cr.read().decode("utf-8"))
            raw = str((res.get("choices") or [{}])[0].get("message", {}).get("content") or "")
            raw = re.sub(r"<think>[\s\S]*?</think>\s*", "", raw).strip()
            tags = re.findall(r"\[(?:Q-YN|Q-WH|NEG|WARM|NEUTRAL)\]", raw)
            gloss_only = re.sub(r"\[(?:Q-YN|Q-WH|NEG|WARM|NEUTRAL)\]", "", raw).strip()
            tokens = [t for t in gloss_only.split() if t]
            return gloss_only, tags or ["[NEUTRAL]"], base
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not reach Trinity/Neo llama.cpp: {last_err}")


def bridge_get(path: str):
    with urllib.request.urlopen(f"{BRIDGE_8096}{path}", timeout=3) as r:
        return json.loads(r.read().decode("utf-8"))


def bridge_post(path: str, payload: dict):
    req = urllib.request.Request(
        f"{BRIDGE_8096}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Neo ASL Suite (Sign-to-Text, Calls &amp; Blender)</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background: #0f1117; color: #e6edf3; margin: 0; padding: 18px; }
  .wrap { max-width: 1200px; margin: 0 auto; }
  h1 { margin: 0 0 4px; font-size: 21px; }
  .sub { color: #8b949e; font-size: 13px; margin-bottom: 14px; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 14px; margin-bottom: 14px; }
  .title { font-weight: 700; color: #58a6ff; margin-bottom: 8px; font-size: 14px; }
  .cam-wrap { position: relative; background: #000; border-radius: 10px; overflow: hidden; aspect-ratio: 4/3; }
  video, canvas { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; transform: scaleX(-1); }
  .badge-row { display: flex; gap: 8px; margin-top: 8px; flex-wrap: nowrap; align-items: center; min-height: 28px; overflow: hidden; }
  .badge { display: inline-block; background: #13233a; border: 1px solid #58a6ff; color: #58a6ff; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 50%; }
  .badge.face { background: #1c2128; border-color: #d29922; color: #d29922; }
  .row { display: flex; gap: 8px; margin-top: 8px; flex-wrap: wrap; align-items: center; }
  input[type=text], select, textarea { width: 100%; box-sizing: border-box; background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 8px; padding: 8px 10px; font-size: 13px; }
  button { background: #238636; color: #fff; border: none; border-radius: 8px; padding: 8px 12px; font-weight: 600; cursor: pointer; font-size: 12px; }
  button.sec { background: #21262d; border: 1px solid #30363d; }
  button.blue { background: #1f6feb; }
  button.red { background: #8b2635; }
  .status { font-size: 12px; color: #8b949e; margin-top: 6px; }
  .tabs { display: flex; gap: 8px; margin-bottom: 14px; flex-wrap: wrap; }
  .tab-btn { background: #21262d; border: 1px solid #30363d; color: #c9d1d9; padding: 8px 14px; border-radius: 8px; font-weight: 600; font-size: 13px; cursor: pointer; }
  .tab-btn.active { background: #1f6feb; border-color: #1f6feb; color: #fff; }
  .hidden { display: none !important; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Neo Unified ASL Suite</h1>
  <div class="sub">100% Free &amp; Unlimited ($0) — 3-Tier ASL Recognition + Trinity llama.cpp + Active-Window Typing (:8096) + Call Captions + Blender UDP (:9999)</div>

  <div class="tabs">
    <button class="tab-btn active" id="tab-write" onclick="switchTab('write')">1. Sign &amp; Write</button>
    <button class="tab-btn" id="tab-teach" onclick="switchTab('teach')">2. Teach Signs</button>
    <button class="tab-btn" id="tab-calls" onclick="switchTab('calls')">3. Type &amp; Calls</button>
    <button class="tab-btn" id="tab-blender" onclick="switchTab('blender')">4. Blender 3D</button>
    <button class="tab-btn" id="tab-avatar" onclick="switchTab('avatar')">5. Mirrored Avatar</button>
    <button class="tab-btn" id="tab-video" onclick="switchTab('video')">6. Sign Video &amp; Train</button>
  </div>

  <div class="grid" id="mainGrid">
    <div id="cameraPanel">
      <div class="card">
        <div class="title">Live Camera, 2-Hand Motion &amp; Face Grammar</div>
        <div class="cam-wrap">
          <video id="cam" autoplay playsinline muted></video>
          <canvas id="overlay"></canvas>
        </div>
        <div class="row">
          <button class="blue" onclick="startCam()">Start Camera</button>
          <button class="sec" id="pauseBtn" onclick="togglePause()">Pause</button>
          <button class="red" onclick="stopCam()">Stop Camera</button>
        </div>
        <div class="badge-row">
          <span class="badge" id="detBadge">Detected: —</span>
          <span class="badge face" id="faceBadge">Face: Neutral</span>
        </div>
        <div class="status" id="camStatus">Ready.</div>
      </div>
    </div>

    <div>
      <div class="card" id="panel-write">
        <div class="title">ASL Gloss Stream &amp; Clean Written Document</div>
        <textarea id="glossBox" rows="3" placeholder="Recognized or typed ASL signs appear here..."></textarea>
        <div class="row">
          <button class="blue" onclick="polishText()">Polish to English (Trinity llama.cpp)</button>
          <button class="sec" onclick="undoLastSign()">Undo Last Sign</button>
          <button class="sec" onclick="clearAll()">Clear</button>
        </div>
        <textarea id="docBox" rows="6" style="margin-top:8px;" placeholder="Polished written English appears here..."></textarea>
        <div class="row">
          <button onclick="saveDoc()">Save .txt</button>
          <button class="sec" onclick="copyDoc()">Copy</button>
        </div>
        <div class="status" id="docStatus">Ready.</div>
      </div>

      <div class="card hidden" id="panel-teach">
        <div class="title">Teach Personal Signs &amp; Search Dictionary</div>
        <div class="row">
          <button id="recBtn" onclick="toggleRecordSign()">Record Sign</button>
          <button class="sec" id="dictateBtn" onclick="dictateWord()">🎤 Dictate Word</button>
          <button class="blue" id="saveSignBtn" onclick="saveRecordedSign()">Save Sign</button>
        </div>
        <div class="row">
          <input id="teachWord" type="text" style="flex:1;" placeholder="Type word or click Dictate Word (e.g. HELLO, LOVE)">
        </div>
        <div class="status" id="teachStatus">1. Click Record Sign -> 2. Stop Recording -> 3. Type or Dictate Word -> 4. Save Sign</div>
        <div class="row">
          <label style="font-size:12px; color:#c9d1d9;"><input type="checkbox" id="signbartToggle"> Enable SignBart-ASL-2730 (2,730 real ASL signs, CPU)</label>
        </div>
        <div class="row">
          <label style="font-size:12px; color:#c9d1d9;"><input type="checkbox" id="starterToggle"> Enable built-in starter guesses (only when held steady)</label>
        </div>
        <div class="row">
          <input id="dictSearch" type="text" style="flex:1;" placeholder="Search 2,005-word ASL dictionary..." oninput="searchDict()">
          <span class="status" id="dictRes">Personal signs: <span id="signCount">0</span></span>
        </div>
      </div>

      <div class="hidden" id="panel-calls">
        <div class="card">
          <div class="title">Mode A — Type Into Active Window / Form (:8096)</div>
          <div class="row">
            <select id="winTarget" style="flex:1;"><option value="">(Click Refresh Windows)</option></select>
            <button class="sec" onclick="refreshWindows()">Refresh</button>
          </div>
          <div class="row">
            <button class="blue" onclick="typeIntoTarget()">Type Document Into Target</button>
            <button class="sec" onclick="sendKey('Tab')">Tab</button>
            <button class="sec" onclick="sendKey('BackSpace')">Backspace</button>
            <button class="red" onclick="sendKeyConfirm('Return')">Enter (Confirm)</button>
          </div>
          <div class="status" id="typeStatus">Bridge :8096 ready.</div>
        </div>

        <div class="card">
          <div class="title">Mode B — Two-Way Call TTS &amp; Unlimited Live Captions</div>
          <div class="row">
            <select id="audioSink" style="flex:1;"><option value="">Default Audio Output</option></select>
            <button class="blue" onclick="speakDoc()">Speak Out Loud</button>
          </div>
          <div class="row">
            <button class="sec" id="capBtn" onclick="toggleCaptions()">Start Live Captions (Mic/Call)</button>
            <button class="sec" onclick="exportSrt()">Export .srt</button>
          </div>
          <textarea id="capBox" rows="4" style="margin-top:8px;" placeholder="Unlimited live incoming speech captions appear here..."></textarea>
        </div>
      </div>

      <div class="card hidden" id="panel-blender">
        <div class="title">Mode C — Blender UDP Broadcaster (127.0.0.1:9999)</div>
        <div class="row">
          <label><input type="checkbox" id="udpToggle"> Stream live hand &amp; face landmarks to Blender</label>
          <span class="status" id="udpStatus">Packets: 0</span>
        </div>
        <hr style="border-color:#30363d; margin:14px 0;">
        <div class="title">Phase 3 — English → ASL Gloss + Facial Tags → Blender</div>
        <textarea id="avatarEnglish" rows="2" placeholder="Hello! My name is Kerri. I have a black cat named Boo."></textarea>
        <div class="row">
          <button class="blue" onclick="translateToGloss()">Translate to ASL Gloss + Facial Tags</button>
          <button onclick="streamGlossToBlender()">Stream Gloss Sequence to Blender UDP</button>
        </div>
        <textarea id="avatarGlossOut" rows="2" readonly style="margin-top:8px;" placeholder="ASL Gloss + [FACIAL_TAG] appears here..."></textarea>
        <div class="status" id="blenderStatus">Ready.</div>
      </div>

      <div class="card hidden" id="panel-avatar">
        <div class="title">Live Mirrored 3D Pixar ASL Avatar</div>
        <div class="row" style="margin-bottom:8px;">
          <select id="avatarChar" onchange="set3DAvatarStyle()" style="flex:1;">
            <option value="tom" selected>Tom (Pixar 3D)</option>
            <option value="kerri">Kerri (Pixar 3D)</option>
          </select>
          <label style="font-size:12px; color:#c9d1d9; white-space:nowrap;"><input type="checkbox" id="mirror3dToggle" onchange="apply3DMirror()"> Mirror 3D</label>
        </div>
        <div id="avatar3dWrap" style="width:100%; aspect-ratio:4/3; border-radius:10px; overflow:hidden; background:#0d1117; border:1px solid #30363d; position:relative;">
          <div id="avatarCaption" style="position:absolute; left:0; right:0; bottom:0; padding:8px 12px; background:rgba(13,17,23,0.82); color:#e6edf3; font:bold 13px system-ui,sans-serif; pointer-events:none;">Detected: — | Face: Neutral</div>
        </div>
        <div class="status">Real-time 3D skin-shaded head, neck, shoulders, arms, fingers, eyebrows &amp; mouth.</div>
      </div>

      <div class="card hidden" id="panel-video">
        <div class="title">6. Train From Sign Video &amp; Generate Sign Transcripts (.srt)</div>
        <div class="row">
          <input id="trainVidPath" type="text" style="flex:2;" placeholder="Local .mp4 path (e.g. C:\\Videos\\hello.mp4)">
          <input id="trainVidWord" type="text" style="flex:1;" placeholder="Sign word (e.g. HELLO)">
          <button onclick="trainFromVideo()">Extract &amp; Teach Sign From Video</button>
        </div>
        <hr style="border-color:#30363d; margin:14px 0;">
        <div class="row">
          <input id="transVidPath" type="text" style="flex:1;" placeholder="Local signing .mp4 path to transcribe into .srt">
          <button class="blue" onclick="transcribeSignVideo()">Generate Sign Transcript (.srt)</button>
        </div>
        <textarea id="vidTransOut" rows="4" readonly style="margin-top:8px;" placeholder="Recognized ASL gloss, polished English, and .srt path appear here..."></textarea>
        <div class="status" id="vidStatus">Runs 100% locally on CPU (0 extra GPU VRAM).</div>
      </div>
    </div>
  </div>
</div>

<script type="module">
import { HandLandmarker, FaceLandmarker, PoseLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import * as THREE from "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js";

let handLandmarker = null, faceLandmarker = null, poseLandmarker = null;
let savedSigns = [], frameBuffer = [], holisticBuffer = [];
const SEQ_LEN = 16;
let recordingFrames = null, pendingSignFrames = [], lastWord = "", lastWordAt = 0;
let starterCand = "", starterStreak = 0, prevWrist = null;
let lastSbAt = 0, sbBusy = false, lastSbLabel = "", sbStreak = 0;
const FACE_BROW_IDX = [70,63,105,66,107,336,296,334,293,300];
const FACE_MOUTH_IDX = [61,146,91,181,84,17,314,405,321,375,291,185,40,39,37,0,267,269,270,409,78,308,13,14];

window.switchTab = function(name) {
  ['write','teach','calls','blender','avatar','video'].forEach(t => {
    document.getElementById('tab-' + t).classList.toggle('active', t === name);
    document.getElementById('panel-' + t).classList.toggle('hidden', t !== name);
  });
  const showCam = (name === 'write' || name === 'teach' || name === 'avatar');
  document.getElementById('cameraPanel').classList.toggle('hidden', !showCam);
  document.getElementById('mainGrid').style.gridTemplateColumns = showCam ? '1fr 1fr' : '1fr';
};

window.trainFromVideo = async function() {
  const video_path = (document.getElementById('trainVidPath').value || '').trim();
  const word = (document.getElementById('trainVidWord').value || '').trim().toUpperCase();
  const st = document.getElementById('vidStatus');
  if (!video_path || !word) { alert("Enter both a local .mp4 path and a sign word!"); return; }
  st.textContent = `Extracting 2-hand keypoints for '${word}'...`;
  const res = await (await fetch('/api/train_video', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ video_path, word })
  })).json();
  if (!res.ok) { st.textContent = "Error: " + res.error; return; }
  savedSigns = res.signs || [];
  document.getElementById('signCount').textContent = savedSigns.length;
  st.textContent = `Trained '${word}' from video! Total personal signs: ${savedSigns.length}`;
};

window.transcribeSignVideo = async function() {
  const video_path = (document.getElementById('transVidPath').value || '').trim();
  const st = document.getElementById('vidStatus');
  if (!video_path) { alert("Enter a local .mp4 path!"); return; }
  st.textContent = "Transcribing sign video locally on CPU...";
  const res = await (await fetch('/api/transcribe_video', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ video_path })
  })).json();
  if (!res.ok) { st.textContent = "Error: " + res.error; return; }
  document.getElementById('vidTransOut').value =
    `Gloss: ${res.gloss || '(none)'}\nEnglish: ${res.english || '(none)'}\nSRT: ${res.srt_path}`;
  st.textContent = `Done! Saved ${res.srt_path}`;
};

const HAND_BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
let av3 = null;
function init3DAvatar() {
  if (av3) return av3;
  const wrap = document.getElementById('avatar3dWrap');
  if (!wrap) return null;
  const W = wrap.clientWidth || 640, H = wrap.clientHeight || 480;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0d1117);
  const camera = new THREE.PerspectiveCamera(44, W / H, 0.1, 100);
  camera.position.set(0, 0.32, 4.35);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setSize(W, H);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  wrap.insertBefore(renderer.domElement, wrap.firstChild);

  scene.add(new THREE.HemisphereLight(0xfff4e6, 0x1a2238, 1.1));
  const key = new THREE.DirectionalLight(0xffffff, 1.35);
  key.position.set(1.5, 2.5, 2.5);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0x58a6ff, 0.65);
  rim.position.set(-2.0, 1.0, -1.5);
  scene.add(rim);

  const skinMat = new THREE.MeshStandardMaterial({ color: 0xf1c29b, roughness: 0.44, metalness: 0.03 });
  const shirtMat = new THREE.MeshStandardMaterial({ color: 0x2f5f9e, roughness: 0.72 });
  const hairMat = new THREE.MeshStandardMaterial({ color: 0x6b3a24, roughness: 0.62 });
  const darkMat = new THREE.MeshStandardMaterial({ color: 0x1a1d24, roughness: 0.30 });
  const whiteMat = new THREE.MeshStandardMaterial({ color: 0xfafafa, roughness: 0.22 });
  const irisMat = new THREE.MeshStandardMaterial({ color: 0x3b6ea5, roughness: 0.25 });
  const teeMat = new THREE.MeshStandardMaterial({ color: 0xeaeef2, roughness: 0.75 });

  const root = new THREE.Group();
  scene.add(root);

  // Torso + Shoulders + Neck
  const torso = new THREE.Mesh(new THREE.CylinderGeometry(0.36, 0.32, 0.95, 24), shirtMat);
  torso.position.set(0, -0.45, 0);
  root.add(torso);
  const shoulders = new THREE.Mesh(new THREE.CapsuleGeometry(0.18, 0.72, 12, 20), shirtMat);
  shoulders.rotation.z = Math.PI / 2;
  shoulders.position.set(0, -0.02, 0);
  root.add(shoulders);
  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.13, 0.26, 18), skinMat);
  neck.position.set(0, 0.16, 0);
  root.add(neck);

  // Jacket collar / inner tee detail for Kerri
  const innerTee = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.14, 0.42, 16), teeMat);
  innerTee.position.set(0, -0.18, 0.23);
  innerTee.scale.set(1.0, 1.0, 0.35);
  root.add(innerTee);

  // Head Group
  const headGroup = new THREE.Group();
  headGroup.position.set(0, 0.56, 0);
  root.add(headGroup);

  const head = new THREE.Mesh(new THREE.SphereGeometry(0.34, 28, 24), skinMat);
  head.scale.set(0.94, 1.08, 0.96);
  headGroup.add(head);

  const hairCap = new THREE.Mesh(new THREE.SphereGeometry(0.355, 24, 20, 0, Math.PI * 2, 0, Math.PI * 0.58), hairMat);
  hairCap.position.set(0, 0.04, -0.02);
  headGroup.add(hairCap);

  const bun = new THREE.Mesh(new THREE.SphereGeometry(0.14, 18, 16), hairMat);
  bun.position.set(0, 0.40, -0.08);
  headGroup.add(bun);

  const beard = new THREE.Mesh(new THREE.SphereGeometry(0.32, 22, 18, 0, Math.PI * 2, Math.PI * 0.46, Math.PI * 0.54), hairMat);
  beard.position.set(0, -0.07, 0.03);
  beard.scale.set(0.96, 1.15, 0.96);
  beard.visible = false;
  headGroup.add(beard);

  // Nose & Ears
  const noseMesh = new THREE.Mesh(new THREE.SphereGeometry(0.055, 16, 14), skinMat);
  noseMesh.scale.set(0.85, 0.95, 1.15);
  noseMesh.position.set(0, -0.02, 0.345);
  headGroup.add(noseMesh);
  [-0.31, 0.31].forEach((ex) => {
    const ear = new THREE.Mesh(new THREE.SphereGeometry(0.065, 14, 12), skinMat);
    ear.scale.set(0.55, 1.0, 0.75);
    ear.position.set(ex, 0.0, -0.02);
    headGroup.add(ear);
  });

  // Big Pixar Eyes (sclera + colored iris + pupil + catchlight)
  [-0.115, 0.115].forEach((ex) => {
    const eyeW = new THREE.Mesh(new THREE.SphereGeometry(0.065, 16, 14), whiteMat);
    eyeW.scale.set(1.0, 1.12, 0.7);
    eyeW.position.set(ex, 0.05, 0.285);
    headGroup.add(eyeW);
    const iris = new THREE.Mesh(new THREE.SphereGeometry(0.040, 14, 12), irisMat);
    iris.scale.set(1.0, 1.05, 0.6);
    iris.position.set(ex, 0.05, 0.320);
    headGroup.add(iris);
    const pupil = new THREE.Mesh(new THREE.SphereGeometry(0.022, 12, 10), darkMat);
    pupil.position.set(ex, 0.05, 0.335);
    headGroup.add(pupil);
    const glint = new THREE.Mesh(new THREE.SphereGeometry(0.009, 8, 8), whiteMat);
    glint.position.set(ex + 0.014, 0.066, 0.348);
    headGroup.add(glint);
  });

  const leftBrow = new THREE.Mesh(new THREE.CapsuleGeometry(0.015, 0.085, 6, 10), hairMat);
  leftBrow.rotation.z = Math.PI / 2;
  leftBrow.position.set(-0.115, 0.145, 0.315);
  headGroup.add(leftBrow);
  const rightBrow = new THREE.Mesh(new THREE.CapsuleGeometry(0.015, 0.085, 6, 10), hairMat);
  rightBrow.rotation.z = Math.PI / 2;
  rightBrow.position.set(0.115, 0.145, 0.315);
  headGroup.add(rightBrow);

  const mouth = new THREE.Mesh(new THREE.SphereGeometry(0.072, 16, 12), new THREE.MeshStandardMaterial({ color: 0x2b0f14, roughness: 0.6 }));
  mouth.scale.set(1.25, 0.20, 0.5);
  mouth.position.set(0, -0.14, 0.305);
  headGroup.add(mouth);

  // Open hollow rectangular glasses frames so eyes show clearly behind them
  const glassesGrp = new THREE.Group();
  [-0.115, 0.115].forEach((gx) => {
    const topBar = new THREE.Mesh(new THREE.BoxGeometry(0.145, 0.016, 0.022), darkMat);
    topBar.position.set(gx, 0.095, 0.352);
    const botBar = new THREE.Mesh(new THREE.BoxGeometry(0.145, 0.012, 0.022), darkMat);
    botBar.position.set(gx, 0.005, 0.352);
    const lBar = new THREE.Mesh(new THREE.BoxGeometry(0.014, 0.095, 0.022), darkMat);
    lBar.position.set(gx - 0.068, 0.05, 0.352);
    const rBar = new THREE.Mesh(new THREE.BoxGeometry(0.014, 0.095, 0.022), darkMat);
    rBar.position.set(gx + 0.068, 0.05, 0.352);
    glassesGrp.add(topBar, botBar, lBar, rBar);
  });
  const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.085, 0.015, 0.022), darkMat);
  bridge.position.set(0, 0.075, 0.352);
  glassesGrp.add(bridge);
  glassesGrp.visible = false;
  headGroup.add(glassesGrp);

  // Arms + Articulated Hands (2 sides)
  function makeArmAndHand(sideSign) {
    const upper = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.065, 1, 14), shirtMat);
    const elbow = new THREE.Mesh(new THREE.SphereGeometry(0.07, 14, 12), skinMat);
    const fore = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.048, 1, 14), skinMat);
    const handGrp = new THREE.Group();
    const palmMesh = new THREE.Mesh(new THREE.SphereGeometry(0.055, 14, 12), skinMat);
    palmMesh.scale.set(1.05, 1.15, 0.52);
    handGrp.add(palmMesh);
    const joints = [];
    const bones = [];
    for (let i = 0; i < 21; i++) {
      const r = (i === 0) ? 0.032 : (i % 4 === 0 ? 0.017 : 0.020);
      const j = new THREE.Mesh(new THREE.SphereGeometry(r, 10, 10), skinMat);
      handGrp.add(j);
      joints.push(j);
    }
    for (let i = 0; i < HAND_BONES.length; i++) {
      const b = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, 1, 8), skinMat);
      handGrp.add(b);
      bones.push(b);
    }
    scene.add(upper, elbow, fore, handGrp);
    return {
      upper, elbow, fore, handGrp, palmMesh, joints, bones,
      sideSign,
      lastSeen: 0,
      smoothWrist: new THREE.Vector3(sideSign * 0.52, -0.55, 0.22),
      smoothElbow: new THREE.Vector3(sideSign * 0.56, -0.30, 0.02),
    };
  }

  const leftSide = makeArmAndHand(-1);
  const rightSide = makeArmAndHand(1);

  av3 = {
    scene, camera, renderer, root,
    shirtMat, hairMat, irisMat, innerTee, bun, beard, glassesGrp,
    headGroup, leftBrow, rightBrow, mouth,
    leftSide, rightSide,
    shoulderL: new THREE.Vector3(-0.44, -0.02, 0),
    shoulderR: new THREE.Vector3(0.44, -0.02, 0),
  };
  window.set3DAvatarStyle();
  window.apply3DMirror();
  renderer.render(scene, camera);
  return av3;
}

window.apply3DMirror = function() {
  if (!av3) return;
  const on = document.getElementById('mirror3dToggle') && document.getElementById('mirror3dToggle').checked;
  av3.renderer.domElement.style.transform = on ? 'scaleX(-1)' : 'none';
};

window.set3DAvatarStyle = function() {
  if (!av3) return;
  const who = document.getElementById('avatarChar').value;
  if (who === 'tom') {
    av3.shirtMat.color.setHex(0x1e222a);
    av3.hairMat.color.setHex(0xd8c39e);
    av3.irisMat.color.setHex(0x4b779e);
    av3.innerTee.visible = false;
    av3.bun.visible = false;
    av3.beard.visible = true;
    av3.glassesGrp.visible = true;
  } else {
    av3.shirtMat.color.setHex(0x2f5f9e);
    av3.hairMat.color.setHex(0x6b3a24);
    av3.irisMat.color.setHex(0x5c3a21);
    av3.innerTee.visible = true;
    av3.bun.visible = true;
    av3.beard.visible = false;
    av3.glassesGrp.visible = false;
  }
};

function placeLimb(mesh, p1, p2) {
  const dir = new THREE.Vector3().subVectors(p2, p1);
  const len = Math.max(dir.length(), 0.001);
  mesh.position.copy(p1).addScaledVector(dir, 0.5);
  mesh.scale.set(1, len, 1);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
}

function update3DAvatar(hRes, fRes, pRes) {
  const panel = document.getElementById('panel-avatar');
  if (!panel || panel.classList.contains('hidden')) return;
  const rig = init3DAvatar();
  if (!rig) return;

  // Head, Torso & Face Blendshapes
  let refNoseY = 0.45;
  if (fRes.faceLandmarks && fRes.faceLandmarks.length) {
    const fl = fRes.faceLandmarks[0];
    const nose = fl[1];
    const eyeL = fl[33], eyeR = fl[263];
    if (nose) {
      refNoseY = nose.y;
      rig.root.position.x = (0.5 - nose.x) * 1.35;
      rig.root.position.y = (0.45 - nose.y) * 0.45;
      rig.headGroup.rotation.y = (nose.x - 0.5) * 1.05;
      rig.headGroup.rotation.x = (nose.y - 0.45) * 0.80;
    }
    if (eyeL && eyeR) {
      const roll = Math.atan2(eyeR.y - eyeL.y, eyeR.x - eyeL.x);
      rig.headGroup.rotation.z = roll * 0.85;
      rig.root.rotation.z = roll * 0.25;
    }
    rig.shoulderL.set(rig.root.position.x - 0.44, rig.root.position.y - 0.02, 0);
    rig.shoulderR.set(rig.root.position.x + 0.44, rig.root.position.y - 0.02, 0);
  }
  if (fRes.faceBlendshapes && fRes.faceBlendshapes.length && fRes.faceBlendshapes[0].categories) {
    const map = {};
    for (const c of fRes.faceBlendshapes[0].categories) map[c.categoryName] = c.score;
    const browUp = Math.max(map.browInnerUp || 0, map.browOuterUpLeft || 0, map.browOuterUpRight || 0);
    const browDown = Math.max(map.browDownLeft || 0, map.browDownRight || 0);
    const jawOpen = map.jawOpen || 0;
    const smile = Math.max(map.mouthSmileLeft || 0, map.mouthSmileRight || 0);
    const browY = 0.13 + browUp * 0.075 - browDown * 0.05;
    rig.leftBrow.position.y = browY;
    rig.rightBrow.position.y = browY;
    rig.leftBrow.rotation.z = browDown * 0.30 - browUp * 0.15;
    rig.rightBrow.rotation.z = -browDown * 0.30 + browUp * 0.15;
    rig.mouth.scale.set(1.20 + smile * 0.50, 0.18 + jawOpen * 2.0, 0.5);
  }

  // Arms & Articulated 3D Hands (always visible, smoothly relaxing when hand leaves frame)
  const sides = [rig.leftSide, rig.rightSide];
  const shoulders = [rig.shoulderL, rig.shoulderR];
  const seenSide = [false, false];
  const nowMs = performance.now();

  if (hRes.landmarks && hRes.landmarks.length) {
    hRes.landmarks.forEach((lms, idx) => {
      if (idx > 1) return;
      const wX = (0.5 - lms[0].x) * 2.6;
      const sideIdx = wX < 0 ? 0 : 1;
      seenSide[sideIdx] = true;
      const side = sides[sideIdx];
      const sh = shoulders[sideIdx];
      side.lastSeen = nowMs;

      const wy = (rig.root.position.y + 0.54) + (refNoseY - lms[0].y) * 2.2;
      const targetWrist = new THREE.Vector3(wX, wy, 0.65 - (lms[0].z || 0) * 1.4);
      let targetElbow = new THREE.Vector3().lerpVectors(sh, targetWrist, 0.48);
      targetElbow.y -= 0.26; targetElbow.z -= 0.12;
      targetElbow.x += (sideIdx === 0 ? -0.12 : 0.12);
      if (pRes && pRes.landmarks && pRes.landmarks.length) {
        const pl = pRes.landmarks[0];
        const cand13 = pl[13] && (pl[13].visibility || 1) > 0.4 ? new THREE.Vector3((0.5 - pl[13].x) * 2.6, (rig.root.position.y + 0.54) + (refNoseY - pl[13].y) * 2.2, 0.25 - (pl[13].z || 0) * 1.0) : null;
        const cand14 = pl[14] && (pl[14].visibility || 1) > 0.4 ? new THREE.Vector3((0.5 - pl[14].x) * 2.6, (rig.root.position.y + 0.54) + (refNoseY - pl[14].y) * 2.2, 0.25 - (pl[14].z || 0) * 1.0) : null;
        if (cand13 && cand14) {
          targetElbow = cand13.distanceTo(sh) < cand14.distanceTo(sh) ? cand13 : cand14;
        } else if (cand13 && Math.sign(cand13.x - rig.root.position.x) === side.sideSign) {
          targetElbow = cand13;
        } else if (cand14 && Math.sign(cand14.x - rig.root.position.x) === side.sideSign) {
          targetElbow = cand14;
        }
      }
      const upperDir = new THREE.Vector3().subVectors(targetElbow, sh);
      const MAX_UPPER_LEN = 0.55;
      if (upperDir.length() > MAX_UPPER_LEN) {
        upperDir.setLength(MAX_UPPER_LEN);
        targetElbow = sh.clone().add(upperDir);
      }

      const jumpDist = targetWrist.distanceTo(side.smoothWrist);
      const alpha = (jumpDist > 0.65 && (nowMs - side.lastSeen) < 120) ? 0.20 : 0.55;
      side.smoothWrist.lerp(targetWrist, alpha);
      side.smoothElbow.lerp(targetElbow, alpha);
      side.handGrp.visible = true;

      const palmSpan = Math.max(Math.hypot(lms[9].x - lms[0].x, lms[9].y - lms[0].y), 0.05);
      const HAND_SCALE = 0.20;
      const pts = lms.map(p => new THREE.Vector3(
        side.smoothWrist.x + ((lms[0].x - p.x) / palmSpan) * HAND_SCALE,
        side.smoothWrist.y + ((lms[0].y - p.y) / palmSpan) * HAND_SCALE,
        side.smoothWrist.z + (((lms[0].z || 0) - (p.z || 0)) / palmSpan) * HAND_SCALE
      ));
      for (let i = 0; i < 21; i++) side.joints[i].position.copy(pts[i]);
      side.palmMesh.position.copy(pts[0]).lerp(pts[9], 0.52);
      for (let i = 0; i < HAND_BONES.length; i++) {
        const [a, b] = HAND_BONES[i];
        placeLimb(side.bones[i], pts[a], pts[b]);
      }
    });
  }

  for (let i = 0; i < 2; i++) {
    const side = sides[i];
    const sh = shoulders[i];
    if (!seenSide[i]) {
      if (nowMs - side.lastSeen > 200) {
        const restWrist = new THREE.Vector3(sh.x + side.sideSign * 0.08, sh.y - 0.55, 0.22);
        const restElbow = new THREE.Vector3(sh.x + side.sideSign * 0.12, sh.y - 0.28, 0.02);
        side.smoothWrist.lerp(restWrist, 0.18);
        side.smoothElbow.lerp(restElbow, 0.18);
        side.handGrp.visible = false;
      }
    }
    side.upper.visible = side.elbow.visible = side.fore.visible = true;
    side.elbow.position.copy(side.smoothElbow);
    placeLimb(side.upper, sh, side.smoothElbow);
    placeLimb(side.fore, side.smoothElbow, side.smoothWrist);
  }

  document.getElementById('avatarCaption').textContent = `${document.getElementById('detBadge').textContent}  |  Face: ${currentFaceCue}`;
  rig.renderer.render(rig.scene, rig.camera);
}
let camStream = null, isPaused = false, animId = null;
let currentFaceCue = "Neutral", udpCount = 0, speechRec = null;

async function loadSavedSigns() {
  savedSigns = await (await fetch('/api/signs')).json();
  document.getElementById('signCount').textContent = savedSigns.length;
}
loadSavedSigns();

window.searchDict = async function() {
  const q = document.getElementById('dictSearch').value.trim();
  if (!q) { document.getElementById('dictRes').textContent = "Personal signs: " + savedSigns.length; return; }
  const res = await (await fetch('/api/dictionary?q=' + encodeURIComponent(q))).json();
  document.getElementById('dictRes').textContent = `${res.total} matches: ` + res.matches.slice(0, 6).map(m => `${m.word} (T${m.tier})`).join(', ');
};

function normHand(lms) {
  if (!lms) return new Array(63).fill(0);
  const base = lms[0];
  let maxD = 1e-5;
  const pts = lms.map(p => {
    const dx = p.x - base.x, dy = p.y - base.y, dz = (p.z || 0) - (base.z || 0);
    const d = Math.hypot(dx, dy, dz);
    if (d > maxD) maxD = d;
    return [dx, dy, dz];
  });
  return pts.flatMap(p => [p[0]/maxD, p[1]/maxD, p[2]/maxD]);
}

function encodeTwoHands(landmarks) {
  const h1 = landmarks && landmarks[0] ? normHand(landmarks[0]) : new Array(63).fill(0);
  const h2 = landmarks && landmarks[1] ? normHand(landmarks[1]) : new Array(63).fill(0);
  return h1.concat(h2);
}

function resampleSeq(seq, targetLen) {
  const out = [];
  for (let i = 0; i < targetLen; i++) out.push(seq[Math.min(seq.length - 1, Math.floor(i * seq.length / targetLen))]);
  return out;
}

function matchSign(buf, latestSingle) {
  if (!savedSigns.length) return null;
  let best = null, bestDist = 999;
  for (const s of savedSigns) {
    if (Array.isArray(s.seq) && s.seq.length === SEQ_LEN && buf.length >= SEQ_LEN) {
      let d = 0, count = 0;
      const win = buf.slice(buf.length - SEQ_LEN);
      for (let f = 0; f < SEQ_LEN; f++) for (let k = 0; k < 126; k++) { const diff = win[f][k] - s.seq[f][k]; d += diff * diff; count++; }
      d = Math.sqrt(d / count);
      if (d < bestDist) { bestDist = d; best = s.word; }
    } else if (Array.isArray(s.vec) && latestSingle) {
      let d = 0;
      for (let i = 0; i < Math.min(latestSingle.length, s.vec.length); i++) { const diff = latestSingle[i] - s.vec[i]; d += diff * diff; }
      d = Math.sqrt(d / s.vec.length);
      if (d < bestDist) { bestDist = d; best = s.word; }
    }
  }
  return bestDist < 0.24 ? best : null;
}

function detectStarterSign(lms) {
  if (!lms || lms.length < 21) return null;
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const wrist = lms[0];
  const thumbUp = dist(lms[4], lms[17]) > dist(lms[3], lms[17]) * 1.12;
  const indexUp = dist(lms[8], wrist) > dist(lms[6], wrist) * 1.08;
  const middleUp = dist(lms[12], wrist) > dist(lms[10], wrist) * 1.08;
  const ringUp = dist(lms[16], wrist) > dist(lms[14], wrist) * 1.08;
  const pinkyUp = dist(lms[20], wrist) > dist(lms[18], wrist) * 1.08;

  if (thumbUp && indexUp && !middleUp && !ringUp && pinkyUp) return "I LOVE YOU";
  if (thumbUp && indexUp && middleUp && ringUp && pinkyUp) return "HELLO";
  if (thumbUp && !indexUp && !middleUp && !ringUp && !pinkyUp) return "YES";
  if (!thumbUp && indexUp && middleUp && !ringUp && !pinkyUp) return "V / TWO";
  if (!thumbUp && indexUp && middleUp && ringUp && !pinkyUp) return "W / THREE";
  if (thumbUp && indexUp && !middleUp && !ringUp && !pinkyUp) return "L";
  if (thumbUp && !indexUp && !middleUp && !ringUp && pinkyUp) return "Y";
  if (!thumbUp && !indexUp && !middleUp && !ringUp && pinkyUp) return "I";
  if (!thumbUp && indexUp && !middleUp && !ringUp && !pinkyUp) return "ONE";
  return null;
}

function detectFaceCue(blendshapes, headRoll = 0) {
  if (!blendshapes || !blendshapes.length || !blendshapes[0].categories) return "Neutral";
  const map = {};
  for (const c of blendshapes[0].categories) map[c.categoryName] = c.score;
  const browUp = Math.max(map.browInnerUp || 0, map.browOuterUpLeft || 0, map.browOuterUpRight || 0);
  const browDown = Math.max(map.browDownLeft || 0, map.browDownRight || 0);
  const cheekPuff = map.cheekPuff || 0;
  const jawOpen = map.jawOpen || 0;
  const smile = Math.max(map.mouthSmileLeft || 0, map.mouthSmileRight || 0);
  const frown = Math.max(map.mouthFrownLeft || 0, map.mouthFrownRight || 0);
  if (browUp > 0.40) return "Question (Eyebrows Up)";
  if (browDown > 0.52 && Math.abs(headRoll) < 0.22) return "WH-Question (Furrowed)";
  if (cheekPuff > 0.35) return "Cheek Puff / Emphasis";
  if (jawOpen > 0.30) return "Mouth Open / Speaking";
  if (smile > 0.42) return "Smiling (Corners Up)";
  if (frown > 0.38) return "Frown (Corners Down)";
  return "Neutral";
}

window.startCam = async function() {
  const video = document.getElementById('cam'), canvas = document.getElementById('overlay'), ctx = canvas.getContext('2d');
  if (camStream) camStream.getTracks().forEach(t => t.stop());
  isPaused = false; frameBuffer = [];
  document.getElementById('pauseBtn').textContent = 'Pause';
  camStream = await navigator.mediaDevices.getUserMedia({ video: true });
  video.srcObject = camStream; await video.play();
  canvas.width = video.videoWidth || 640; canvas.height = video.videoHeight || 480;
  const vision = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" },
    runningMode: "VIDEO", numHands: 2
  });
  faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" },
    runningMode: "VIDEO", outputFaceBlendshapes: true, numFaces: 1
  });
  poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task" },
    runningMode: "VIDEO", numPoses: 1
  });
  document.getElementById('camStatus').textContent = "Live 2-hand + face ASL tracking active!";

  function loop() {
    if (!camStream) return;
    if (!isPaused && video.readyState >= 2) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const ts = performance.now();
      const hRes = handLandmarker.detectForVideo(video, ts);
      const fRes = faceLandmarker.detectForVideo(video, ts);
      const pRes = poseLandmarker ? poseLandmarker.detectForVideo(video, ts) : null;
      let headRoll = 0;
      if (fRes.faceLandmarks && fRes.faceLandmarks.length) {
        const fl = fRes.faceLandmarks[0];
        if (fl[33] && fl[263]) headRoll = Math.atan2(fl[263].y - fl[33].y, fl[263].x - fl[33].x);
        ctx.fillStyle = "#d29922";
        for (const idx of FACE_BROW_IDX) { const p = fl[idx]; if (p) { ctx.beginPath(); ctx.arc(p.x * canvas.width, p.y * canvas.height, 2.5, 0, Math.PI * 2); ctx.fill(); } }
        ctx.fillStyle = "#39c5cf";
        for (const idx of FACE_MOUTH_IDX) { const p = fl[idx]; if (p) { ctx.beginPath(); ctx.arc(p.x * canvas.width, p.y * canvas.height, 2.5, 0, Math.PI * 2); ctx.fill(); } }
      }
      if (fRes.faceBlendshapes) {
        currentFaceCue = detectFaceCue(fRes.faceBlendshapes, headRoll);
        document.getElementById('faceBadge').textContent = "Face: " + currentFaceCue;
      }
      if (hRes.landmarks && hRes.landmarks.length) {
        hRes.landmarks.forEach((lms, hIdx) => {
          ctx.fillStyle = hIdx === 0 ? "#58a6ff" : "#3fb950";
          for (const p of lms) { ctx.beginPath(); ctx.arc(p.x * canvas.width, p.y * canvas.height, 4, 0, Math.PI * 2); ctx.fill(); }
        });
        const twoVec = encodeTwoHands(hRes.landmarks);
        frameBuffer.push(twoVec); if (frameBuffer.length > SEQ_LEN) frameBuffer.shift();

        // Build 96-float (48 joints x 2) Holistic frame: 6 pose [11..16] + 21 left + 21 right
        const hVec = new Array(96).fill(0);
        const pl = (pRes && pRes.landmarks && pRes.landmarks.length) ? pRes.landmarks[0] : null;
        if (pl) {
          [11, 12, 13, 14, 15, 16].forEach((pIdx, slot) => {
            if (pl[pIdx]) { hVec[slot * 2] = pl[pIdx].x; hVec[slot * 2 + 1] = pl[pIdx].y; }
          });
        }
        hRes.landmarks.forEach((lms, idx) => {
          if (idx > 1) return;
          const isRight = lms[0].x < 0.5;
          const offset = isRight ? (6 + 21) : 6;
          for (let j = 0; j < 21; j++) {
            hVec[(offset + j) * 2] = lms[j].x;
            hVec[(offset + j) * 2 + 1] = lms[j].y;
          }
        });
        holisticBuffer.push(hVec); if (holisticBuffer.length > SEQ_LEN) holisticBuffer.shift();
        if (recordingFrames !== null) recordingFrames.push(twoVec);
        if (document.getElementById('udpToggle').checked) {
          fetch('/api/udp_frame', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ hands: [twoVec.slice(0, 63), twoVec.slice(63)], face_cue: currentFaceCue }) });
          udpCount++; document.getElementById('udpStatus').textContent = "Packets: " + udpCount;
        }
        let hit = matchSign(frameBuffer, twoVec.slice(0, 63));
        const sbOn = document.getElementById('signbartToggle') && document.getElementById('signbartToggle').checked;
        if (!hit && sbOn && holisticBuffer.length === SEQ_LEN && !sbBusy && (performance.now() - lastSbAt > 450)) {
          sbBusy = true;
          lastSbAt = performance.now();
          fetch('/api/signbart_predict', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ frames: holisticBuffer })
          }).then(r => r.json()).then(res => {
            if (res && res.ok) {
              const pct = Math.round(res.confidence * 100);
              document.getElementById('detBadge').textContent = `Detected: ${res.label} (${pct}%)`;
              if (res.confidence >= 0.22 && res.label === lastSbLabel) { sbStreak++; }
              else { lastSbLabel = res.label; sbStreak = res.confidence >= 0.22 ? 1 : 0; }
              const nowSb = Date.now();
              if ((sbStreak >= 2 || res.confidence >= 0.40) && recordingFrames === null && (res.label !== lastWord || nowSb - lastWordAt > 1800)) {
                lastWord = res.label; lastWordAt = nowSb; sbStreak = 0;
                const gb = document.getElementById('glossBox');
                gb.value = (gb.value + " " + res.label).trim();
              }
            }
          }).catch(() => {}).finally(() => { sbBusy = false; });
        }
        const starterOn = document.getElementById('starterToggle') && document.getElementById('starterToggle').checked;
        if (!hit && starterOn && hRes.landmarks.length > 0) {
          const w = hRes.landmarks[0][0];
          const moved = prevWrist ? Math.hypot(w.x - prevWrist.x, w.y - prevWrist.y) : 1;
          prevWrist = { x: w.x, y: w.y };
          const cand = detectStarterSign(hRes.landmarks[0]);
          if (cand && moved < 0.018 && cand === starterCand) { starterStreak++; }
          else { starterCand = (cand && moved < 0.018) ? cand : ""; starterStreak = starterCand ? 1 : 0; }
          if (starterStreak >= 22) hit = cand;
        } else {
          starterCand = ""; starterStreak = 0; prevWrist = null;
        }
        document.getElementById('detBadge').textContent = "Detected: " + (hit || "Signing...");
        const now = Date.now();
        if (hit && recordingFrames === null && (hit !== lastWord || now - lastWordAt > 1800)) {
          lastWord = hit; lastWordAt = now;
          const gb = document.getElementById('glossBox');
          gb.value = (gb.value + " " + hit).trim();
        }
      } else { frameBuffer = []; holisticBuffer = []; starterCand = ""; starterStreak = 0; prevWrist = null; document.getElementById('detBadge').textContent = "Detected: —"; }
      update3DAvatar(hRes, fRes, pRes);
    }
    animId = requestAnimationFrame(loop);
  }
  loop();
};

window.togglePause = function() {
  if (!camStream) return;
  isPaused = !isPaused;
  document.getElementById('pauseBtn').textContent = isPaused ? 'Resume' : 'Pause';
  if (isPaused) { document.getElementById('cam').pause(); document.getElementById('detBadge').textContent = "Paused"; }
  else { document.getElementById('cam').play(); }
};

window.stopCam = function() {
  if (animId) cancelAnimationFrame(animId);
  if (camStream) { camStream.getTracks().forEach(t => t.stop()); camStream = null; }
  isPaused = false; frameBuffer = [];
  document.getElementById('cam').srcObject = null;
  document.getElementById('overlay').getContext('2d').clearRect(0, 0, 640, 480);
  document.getElementById('detBadge').textContent = "Stopped";
};

window.undoLastSign = function() {
  const gb = document.getElementById('glossBox');
  const parts = gb.value.trim().split(/\\s+/).filter(Boolean);
  parts.pop(); gb.value = parts.join(' ');
};

window.toggleRecordSign = function() {
  const btn = document.getElementById('recBtn');
  const st = document.getElementById('teachStatus');
  if (recordingFrames === null) {
    if (!camStream) { alert("Start Camera first!"); return; }
    recordingFrames = [];
    pendingSignFrames = [];
    btn.textContent = "Stop Recording";
    btn.className = "red";
    st.textContent = "Recording sign... click Stop Recording when done.";
  } else {
    pendingSignFrames = recordingFrames.slice();
    recordingFrames = null;
    btn.textContent = "Record Sign";
    btn.className = "";
    st.textContent = `Captured ${pendingSignFrames.length} frames. Now type or dictate the word and click Save Sign.`;
  }
};

window.dictateWord = function() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) { alert("SpeechRecognition not available in this browser."); return; }
  const st = document.getElementById('teachStatus');
  st.textContent = "Listening... speak the word now.";
  const rec = new SR();
  rec.lang = 'en-US';
  rec.interimResults = false;
  rec.maxAlternatives = 1;
  rec.onresult = (e) => {
    const word = (e.results[0] && e.results[0][0] ? e.results[0][0].transcript : '').trim().toUpperCase();
    if (word) {
      document.getElementById('teachWord').value = word;
      st.textContent = `Dictated '${word}'. Click Save Sign to store it.`;
    }
  };
  rec.onerror = () => { st.textContent = "Didn't catch a word. Try typing or clicking Dictate Word again."; };
  rec.start();
};

window.saveRecordedSign = async function() {
  const word = document.getElementById('teachWord').value.trim().toUpperCase();
  const st = document.getElementById('teachStatus');
  if (!pendingSignFrames.length) { alert("Click Record Sign, do the sign, and click Stop Recording first!"); return; }
  if (!word) { alert("Type a word or click Dictate Word first!"); return; }
  const data = await (await fetch('/api/signs', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ word, seq: resampleSeq(pendingSignFrames, SEQ_LEN) })
  })).json();
  savedSigns = data.signs;
  document.getElementById('signCount').textContent = savedSigns.length;
  document.getElementById('teachWord').value = '';
  pendingSignFrames = [];
  st.textContent = `Saved sign '${word}'!`;
};

window.polishText = async function() {
  const gloss = document.getElementById('glossBox').value.trim();
  if (!gloss) return;
  document.getElementById('docStatus').textContent = "Polishing with Trinity llama.cpp...";
  const data = await (await fetch('/api/polish', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ gloss, face_cue: currentFaceCue }) })).json();
  if (data.error) { document.getElementById('docStatus').textContent = "Error: " + data.error; return; }
  document.getElementById('docBox').value = data.text;
  document.getElementById('docStatus').textContent = "Polished via " + data.endpoint;
};

window.saveDoc = async function() {
  const text = document.getElementById('docBox').value.trim();
  if (!text) return;
  const data = await (await fetch('/api/save_doc', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ text }) })).json();
  document.getElementById('docStatus').textContent = "Saved: " + data.path;
};

window.copyDoc = function() { navigator.clipboard.writeText(document.getElementById('docBox').value); };
window.clearAll = function() { document.getElementById('glossBox').value = ''; document.getElementById('docBox').value = ''; };

window.refreshWindows = async function() {
  const data = await (await fetch('/api/targets')).json();
  const sel = document.getElementById('winTarget');
  sel.innerHTML = (data.targets || []).map(w => `<option value="${w.title || w}">${w.title || w}</option>`).join('') || '<option value="">No windows found</option>';
};

window.typeIntoTarget = async function() {
  const text = document.getElementById('docBox').value.trim();
  const target = document.getElementById('winTarget').value;
  if (!text || !target) return;
  const res = await (await fetch('/api/type_target', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ target, text }) })).json();
  document.getElementById('typeStatus').textContent = res.ok ? `Typed into ${target}` : ("Error: " + res.error);
};

window.sendKey = async function(key) {
  const target = document.getElementById('winTarget').value;
  if (!target) return;
  await fetch('/api/type_target', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ target, key }) });
};

window.sendKeyConfirm = function(key) {
  if (confirm(`Send ${key} (Submit) to active target window?`)) window.sendKey(key);
};

window.speakDoc = async function() {
  const text = document.getElementById('docBox').value.trim();
  if (!text) return;
  try {
    const resp = await fetch('/api/speak', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ text, voice: 'bf_emma' })
    });
    if (resp.ok) {
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      const sinkId = document.getElementById('audioSink').value;
      if (sinkId && typeof audio.setSinkId === 'function') {
        try { await audio.setSinkId(sinkId); } catch (_) {}
      }
      audio.play();
      return;
    }
  } catch (_) {}
  speechSynthesis.speak(new SpeechSynthesisUtterance(text));
};

(async function populateAudioSinks() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  try {
    const devs = await navigator.mediaDevices.enumerateDevices();
    const sel = document.getElementById('audioSink');
    devs.filter(d => d.kind === 'audiooutput').forEach(d => {
      const opt = document.createElement('option');
      opt.value = d.deviceId;
      opt.textContent = d.label || ('Audio Output ' + sel.options.length);
      sel.appendChild(opt);
    });
  } catch (_) {}
})();

window.translateToGloss = async function() {
  const text = (document.getElementById('avatarEnglish').value || '').trim();
  if (!text) return;
  document.getElementById('blenderStatus').textContent = 'Translating to ASL Gloss via Trinity...';
  const res = await (await fetch('/api/english_to_gloss', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ text })
  })).json();
  if (!res.ok) { document.getElementById('blenderStatus').textContent = 'Error: ' + res.error; return; }
  document.getElementById('avatarGlossOut').value = res.gloss + ' ' + (res.tags || []).join(' ');
  document.getElementById('blenderStatus').textContent = `Ready (${res.tokens.length} gloss tokens).`;
};

window.streamGlossToBlender = async function() {
  const raw = (document.getElementById('avatarGlossOut').value || '').trim();
  if (!raw) return;
  const tokens = raw.split(/\\s+/).filter(Boolean);
  for (let i = 0; i < tokens.length; i++) {
    await fetch('/api/udp_frame', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ gloss: tokens[i], face_cue: raw.includes('[Q-') ? 'Question' : 'Neutral', hands: [] })
    });
    document.getElementById('blenderStatus').textContent = `Streaming token ${i+1}/${tokens.length}: ${tokens[i]}`;
    await new Promise(r => setTimeout(r, 450));
  }
  document.getElementById('blenderStatus').textContent = `Streamed ${tokens.length} tokens to Blender UDP.`;
};

window.toggleCaptions = function() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) { alert("SpeechRecognition not available in this browser."); return; }
  if (speechRec) { speechRec.stop(); speechRec = null; document.getElementById('capBtn').textContent = "Start Live Captions (Mic/Call)"; return; }
  speechRec = new SR(); speechRec.continuous = true; speechRec.interimResults = true;
  speechRec.onresult = (e) => {
    let txt = "";
    for (let i = 0; i < e.results.length; i++) txt += e.results[i][0].transcript + " ";
    document.getElementById('capBox').value = txt.trim();
  };
  speechRec.start();
  document.getElementById('capBtn').textContent = "Stop Live Captions";
};

window.exportSrt = async function() {
  const text = document.getElementById('capBox').value.trim();
  if (!text) return;
  const data = await (await fetch('/api/save_srt', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ text }) })).json();
  document.getElementById('docStatus').textContent = "Exported SRT: " + data.path;
};
</script>
</body>
</html>
"""


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path == "/":
            data = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path in ("/api/avatar/tom", "/api/avatar/kerri"):
            fname = "tom.jpg" if path.endswith("/tom") else "kerri.png"
            fpath = os.path.join(BASE_DIR, "local_avatars", fname)
            if not os.path.isfile(fpath):
                self.send_error(404)
                return
            with open(fpath, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg" if fname.endswith(".jpg") else "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/api/health":
            idx = load_unified_index()
            self._json({
                "ok": True,
                "saved_signs": len(load_signs()),
                "unified_glosses": len(idx),
                "udp_target": f"{UDP_IP}:{UDP_PORT}",
                "signbart_ready": bool(SIGNBART and SIGNBART.is_ready),
                "signbart_classes": len(SIGNBART.classes) if (SIGNBART and SIGNBART.is_ready) else 0,
                "kokoro_ready": bool(KOKORO and KOKORO.is_ready),
            })
        elif path == "/api/signs":
            self._json(load_signs())
        elif path == "/api/dictionary":
            q = urllib.parse.parse_qs(parsed.query).get("q", [""])[0].strip().lower()
            idx = load_unified_index()
            matches = [{"word": w, "tier": v["tier"], "source": v["source"]} for w, v in sorted(idx.items()) if q in w]
            self._json({"total": len(matches), "matches": matches[:25]})
        elif path == "/api/targets":
            try:
                self._json(bridge_get("/targets"))
            except Exception as exc:
                self._json({"targets": [], "error": str(exc)})
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if self.path == "/api/train_video":
            try:
                from video_asl_trainer import extract_two_hand_seq
                vpath = (body.get("video_path") or "").strip().strip('"')
                word = (body.get("word") or "").strip().upper()
                seq = extract_two_hand_seq(vpath, seq_len=16)
                signs = [s for s in load_signs() if s.get("word") != word]
                signs.append({"word": word, "seq": seq})
                save_signs(signs)
                self._json({"ok": True, "word": word, "signs": signs})
            except Exception as exc:
                self._json({"ok": False, "error": str(exc)}, 500)
        elif self.path == "/api/transcribe_video":
            try:
                from video_asl_trainer import transcribe_sign_video
                vpath = (body.get("video_path") or "").strip().strip('"')
                ts = time.strftime("%Y%m%d_%H%M%S")
                srt_out = os.path.join(EXPORT_DIR, f"Sign_Transcript_{ts}.srt")
                res = transcribe_sign_video(vpath, load_signs(), srt_out)
                english = ""
                if res.get("gloss"):
                    try:
                        english, _ = polish_gloss_with_llamacpp(res["gloss"])
                    except Exception:
                        english = res["gloss"]
                res["english"] = english
                self._json(res)
            except Exception as exc:
                self._json({"ok": False, "error": str(exc)}, 500)
        elif self.path == "/api/speak":
            if not (KOKORO and KOKORO.is_ready):
                self._json({"ok": False, "error": "Kokoro ONNX not loaded"}, 503)
            else:
                try:
                    wav = KOKORO.synthesize_wav_bytes(body.get("text", ""), voice=body.get("voice", "bf_emma"))
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Content-Length", str(len(wav)))
                    self.end_headers()
                    self.wfile.write(wav)
                except Exception as exc:
                    self._json({"ok": False, "error": str(exc)}, 500)
        elif self.path == "/api/english_to_gloss":
            try:
                gloss, tags, ep = english_to_asl_gloss(body.get("text", ""))
                self._json({"ok": True, "gloss": gloss, "tags": tags, "tokens": gloss.split(), "endpoint": ep})
            except Exception as exc:
                self._json({"ok": False, "error": str(exc)}, 500)
        elif self.path == "/api/signbart_predict":
            if not (SIGNBART and SIGNBART.is_ready):
                self._json({"ok": False, "error": "SignBart not loaded"}, 503)
            else:
                self._json(SIGNBART.predict(body.get("frames") or []))
        elif self.path == "/api/signs":
            signs = [s for s in load_signs() if s.get("word") != body.get("word")]
            entry = {"word": body["word"]}
            if "seq" in body:
                entry["seq"] = body["seq"]
            if "vec" in body:
                entry["vec"] = body["vec"]
            signs.append(entry)
            save_signs(signs)
            self._json({"ok": True, "signs": signs})
        elif self.path == "/api/polish":
            try:
                text, ep = polish_gloss_with_llamacpp(body.get("gloss", ""), body.get("face_cue", ""))
                self._json({"ok": True, "text": text, "endpoint": ep})
            except Exception as exc:
                self._json({"ok": False, "error": str(exc)}, 500)
        elif self.path == "/api/udp_frame":
            pkt = json.dumps({"hands": body.get("hands", []), "face_cue": body.get("face_cue", "Neutral"), "ts": time.time()}).encode("utf-8")
            UDP_SOCK.sendto(pkt, (UDP_IP, UDP_PORT))
            self._json({"ok": True})
        elif self.path == "/api/type_target":
            try:
                res = bridge_post("/send", body)
                self._json({"ok": True, "result": res})
            except Exception as exc:
                self._json({"ok": False, "error": str(exc)}, 500)
        elif self.path == "/api/save_doc":
            ts = time.strftime("%Y%m%d_%H%M%S")
            out = os.path.join(EXPORT_DIR, f"ASL_Document_{ts}.txt")
            with open(out, "w", encoding="utf-8") as f:
                f.write(body.get("text", ""))
            self._json({"ok": True, "path": out})
        elif self.path == "/api/save_srt":
            ts = time.strftime("%Y%m%d_%H%M%S")
            out = os.path.join(EXPORT_DIR, f"ASL_Captions_{ts}.srt")
            with open(out, "w", encoding="utf-8") as f:
                f.write(f"1\n00:00:00,000 --> 00:00:10,000\n{body.get('text', '')}\n")
            self._json({"ok": True, "path": out})
        else:
            self.send_error(404)


if __name__ == "__main__":
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", PORT), Handler) as httpd:
        print(f"Neo Unified ASL Suite listening on http://127.0.0.1:{PORT}")
        httpd.serve_forever()
