import csv
import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WLASL_INDEX = os.path.join(BASE_DIR, "wlasl_directory", "gloss_index.json")
FS_INDEX = os.path.join(BASE_DIR, "spoken-to-signed-translation", "spoken_to_signed", "assets", "fingerspelling_lexicon", "index.csv")
PERSONAL_PATH = os.path.join(BASE_DIR, "personal_signs.json")
OUT_INDEX = os.path.join(BASE_DIR, "unified_asl_index.json")


def main():
    unified = {}

    if os.path.isfile(WLASL_INDEX):
        with open(WLASL_INDEX, "r", encoding="utf-8") as f:
            wlasl = json.load(f)
        for word, clips in wlasl.items():
            w = word.strip().lower()
            unified[w] = {"tier": 2, "source": "WLASL-2000", "clips": clips[:3]}

    if os.path.isfile(FS_INDEX):
        with open(FS_INDEX, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("signed_language") == "ase":
                    w = (row.get("words") or "").strip().lower()
                    if w and w not in unified:
                        unified[w] = {"tier": 3, "source": "Fingerspelling", "pose": row.get("path", "")}

    if os.path.isfile(PERSONAL_PATH):
        with open(PERSONAL_PATH, "r", encoding="utf-8") as f:
            for item in json.load(f):
                w = str(item.get("word") or "").strip().lower()
                if w:
                    unified[w] = {"tier": 1, "source": "Personal (Kerri)", "has_seq": bool(item.get("seq"))}

    with open(OUT_INDEX, "w", encoding="utf-8") as f:
        json.dump(unified, f, separators=(",", ":"))

    size_kb = os.path.getsize(OUT_INDEX) / 1024.0
    print(f"UNIFIED_INDEX_OK: {len(unified)} glosses, {size_kb:.1f} KB -> {OUT_INDEX}")


if __name__ == "__main__":
    main()
