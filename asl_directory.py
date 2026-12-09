import argparse
import json
import os
import re
import shutil
import subprocess
from huggingface_hub import hf_hub_download

BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wlasl_directory")
INDEX_PATH = os.path.join(BASE_DIR, "gloss_index.json")
CLIPS_DIR = os.path.join(BASE_DIR, "clips")
os.makedirs(CLIPS_DIR, exist_ok=True)


def load_index():
    with open(INDEX_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_word_clip(word: str, index: dict) -> str | None:
    key = word.strip().lower()
    if key not in index or not index[key]:
        return None
    rel_path = index[key][0]
    local_clip = os.path.join(CLIPS_DIR, f"{key}.mp4")
    if not os.path.isfile(local_clip):
        dl = hf_hub_download("Voxel51/WLASL", rel_path, repo_type="dataset", local_dir=BASE_DIR)
        shutil.copy2(dl, local_clip)
    return local_clip


def main():
    ap = argparse.ArgumentParser(description="Unlimited Local 2,000-Word ASL Signing Directory")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--search", type=str, default="")
    ap.add_argument("--phrase", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    index = load_index()
    if args.stats:
        print(f"ASL Directory: {len(index)} words, {sum(len(v) for v in index.values())} real signer clips (100% free, unlimited)")
        return

    if args.search:
        q = args.search.strip().lower()
        hits = [w for w in sorted(index.keys()) if q in w]
        print(f"Matches for '{q}' ({len(hits)}):", ", ".join(hits[:25]))
        return

    if args.phrase and args.out:
        words = re.findall(r"[a-zA-Z']+", args.phrase)
        norm_clips = []
        for idx, w in enumerate(words):
            clip = get_word_clip(w, index)
            if not clip:
                print(f"[skip] '{w}' not in 2,000-word directory")
                continue
            norm = os.path.join(CLIPS_DIR, f"_tmp_{idx:02d}_{w.lower()}.mp4")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", clip, "-an",
                    "-vf", "scale=720:720:force_original_aspect_ratio=decrease,pad=720:720:(ow-iw)/2:(oh-ih)/2:color=#12161e,fps=25",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", norm, "-loglevel", "error",
                ],
                check=True,
            )
            norm_clips.append(norm)

        if not norm_clips:
            raise RuntimeError("No matching ASL words found for phrase.")

        concat_txt = os.path.join(CLIPS_DIR, "_concat.txt")
        with open(concat_txt, "w", encoding="utf-8") as f:
            for c in norm_clips:
                safe_c = c.replace("\\", "/")
                f.write(f"file '{safe_c}'\n")

        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", args.out, "-loglevel", "error"],
            check=True,
        )
        print("SAVED:", args.out, "CLIPS_USED:", len(norm_clips))


if __name__ == "__main__":
    main()
