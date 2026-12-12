import argparse
import copy
import json
import os
import re
import time
import urllib.request

HARNESS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(HARNESS_DIR)
PROMPTS_PATH = os.path.join(HARNESS_DIR, "prompts.json")
FIXTURES_PATH = os.path.join(HARNESS_DIR, "fixtures.json")
LESSONS_PATH = os.path.join(HARNESS_DIR, "lessons.md")
HISTORY_PATH = os.path.join(HARNESS_DIR, "history.json")
CONFIG_PATH = os.path.join(REPO_DIR, "config.json")


def load_json(path: str, default):
    if not os.path.isfile(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, data) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def get_llama_endpoint() -> str:
    cfg = load_json(CONFIG_PATH, {})
    eps = cfg.get("llama_endpoints") or ["http://127.0.0.1:8095/v1"]
    return str(eps[0])


def call_local_llm(system_prompt: str, user_input: str, endpoint: str) -> str:
    req = urllib.request.Request(f"{endpoint}/models", headers={"Authorization": "Bearer local"})
    with urllib.request.urlopen(req, timeout=3) as r:
        models = json.loads(r.read().decode("utf-8")).get("data", [])
    model_id = models[0]["id"] if models else "huihui-qwen3-8b-abliterated"
    payload = json.dumps({
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
        "temperature": 0.2,
        "max_tokens": 512,
        "stream": False,
    }).encode("utf-8")
    creq = urllib.request.Request(
        f"{endpoint}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    with urllib.request.urlopen(creq, timeout=30) as cr:
        res = json.loads(cr.read().decode("utf-8"))
    txt = str((res.get("choices") or [{}])[0].get("message", {}).get("content") or "")
    return re.sub(r"<think>[\s\S]*?</think>\s*", "", txt).strip()


def score_output(text: str, fixture: dict) -> float:
    w = fixture.get("weight", 1.0)
    score = 1.0
    for token in fixture.get("must_contain", []):
        if token not in text:
            score -= 0.5 * w
    for bad in fixture.get("must_not_contain", []):
        if bad in text:
            score -= 0.5 * w
    return max(0.0, score)


def _count_fixture_key(prompts_doc: dict, fixtures: list[dict], key: str) -> int:
    """Count how many fixtures reference the given prompt_key."""
    return sum(1 for fx in fixtures if fx.get("prompt_key") == key)


def detect_stale(prompts_doc: dict, fixtures: list[dict], stale_after: int = 3) -> dict[str, str]:
    """Return {text_fragment: prompt_key} for instructions that are stale.

    A fragment is stale if it appears in the prompt text AND the same
    prompt_key is referenced by >= `stale_after` fixtures (meaning the
    instruction is being applied across many fixtures and could bloat).
    """
    stale: dict[str, str] = {}
    for pkey, pval in prompts_doc.get("prompts", {}).items():
        count = _count_fixture_key(prompts_doc, fixtures, pkey)
        if count >= stale_after:
            for fx in fixtures:
                if fx.get("prompt_key") == pkey:
                    for token in fx.get("must_contain", []):
                        sys_text = pval.get("system", "")
                        if token in sys_text:
                            stale[token] = pkey
    return stale


def apply_variant(prompts_doc: dict, variant: dict) -> dict:
    """Apply a single variant entry: append, replace, or remove.

    Returns a deep copy of prompts_doc with the variant applied.
    """
    doc = copy.deepcopy(prompts_doc)
    pkey = variant["prompt_key"]
    action = variant.get("action", "append")
    text = variant["text"]

    if action == "append":
        doc["prompts"][pkey]["system"] += text

    elif action == "replace":
        match_token = variant.get("match")
        if match_token and match_token in doc["prompts"][pkey]["system"]:
            doc["prompts"][pkey]["system"] = doc["prompts"][pkey]["system"].replace(
                match_token, match_token + text
            )
        else:
            doc["prompts"][pkey]["system"] += text

    elif action == "remove":
        rm_token = variant.get("match", text)
        doc["prompts"][pkey]["system"] = doc["prompts"][pkey]["system"].replace(
            rm_token, ""
        )

    return doc


def probe_prompts(prompts_doc: dict, fixtures: list[dict], live: bool, is_candidate: bool, endpoint_override: str = "") -> float:
    total = 0.0
    endpoint = (endpoint_override or get_llama_endpoint()) if live else ""
    for fx in fixtures:
        sys_p = prompts_doc["prompts"][fx["prompt_key"]]["system"]
        if live:
            out = call_local_llm(sys_p, fx["input"], endpoint)
        else:
            out = fx["simulated_improved"] if is_candidate else fx["simulated_baseline"]
        total += score_output(out, fx)
    return round(total / max(len(fixtures), 1), 4)


def revert_last() -> int:
    history = load_json(HISTORY_PATH, [])
    if not history:
        print("REVERT: No history entries to revert.")
        return 0
    last = history.pop()
    save_json(PROMPTS_PATH, last["previous_prompts"])
    save_json(HISTORY_PATH, history)
    with open(LESSONS_PATH, "a", encoding="utf-8") as f:
        f.write(f"\n- **[Reverted {time.strftime('%Y-%m-%d %H:%M:%S')}]** Rolled back prompt version {last['new_version']} -> {last['previous_prompts']['version']}.\n")
    print(f"REVERT_OK: Restored prompts.json to version {last['previous_prompts']['version']}")
    return 0


def run_loop(live: bool, max_candidates: int, max_retries: int, endpoint_override: str = "") -> int:
    max_candidates = min(max_candidates, 6)
    max_retries = min(max_retries, 1)

    prompts_doc = load_json(PROMPTS_PATH, {})
    fixtures = load_json(FIXTURES_PATH, [])
    history = load_json(HISTORY_PATH, [])

    stale_after = prompts_doc.get("stale_after", 3)
    stale = detect_stale(prompts_doc, fixtures, stale_after)

    # Collect variants from prompts.json (backward-compatible: works if absent)
    variants = prompts_doc.get("variants", [])
    # Filter variants: prefer replace/remove over append for stale keys
    active_variants: list[dict] = []
    seen_keys: set[str] = set()
    for v in variants:
        pk = v["prompt_key"]
        if pk not in seen_keys:
            seen_keys.add(pk)
            if v.get("action") in ("replace", "remove") and pk in stale:
                active_variants.insert(0, v)
            else:
                active_variants.append(v)
        else:
            # Duplicate key: only keep if action differs from first
            existing = next((x for x in active_variants if x["prompt_key"] == pk), None)
            if existing and existing.get("action") != v.get("action"):
                active_variants.append(v)

    baseline_score = probe_prompts(prompts_doc, fixtures, live=live, is_candidate=False, endpoint_override=endpoint_override)
    print(f"BASELINE_SCORE={baseline_score} (mode={'live' if live else 'dry-run'})")

    best_doc = None
    best_score = baseline_score
    best_note = ""

    for c_idx, variant in enumerate(active_variants[:max_candidates], 1):
        cand_doc = apply_variant(prompts_doc, variant)
        cand_doc["version"] = int(prompts_doc.get("version", 1)) + c_idx

        attempts = 0
        cand_score = baseline_score
        while attempts <= max_retries:
            attempts += 1
            try:
                cand_score = probe_prompts(cand_doc, fixtures, live=live, is_candidate=True, endpoint_override=endpoint_override)
                break
            except Exception as exc:
                print(f"PROBE_RETRY candidate={c_idx} attempt={attempts} err={exc}")

        print(f"CANDIDATE_{c_idx}_SCORE={cand_score}")
        if cand_score > best_score:
            best_score = cand_score
            best_doc = cand_doc
            best_note = f"Variant {variant.get('action', 'append')} to '{variant['prompt_key']}' improved score {baseline_score} -> {cand_score}"
            break

    if best_doc is not None:
        history.append({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "baseline_score": baseline_score,
            "new_score": best_score,
            "new_version": best_doc["version"],
            "previous_prompts": prompts_doc,
        })
        save_json(PROMPTS_PATH, best_doc)
        save_json(HISTORY_PATH, history)
        with open(LESSONS_PATH, "a", encoding="utf-8") as f:
            f.write(f"\n- **[Adopted {time.strftime('%Y-%m-%d %H:%M:%S')}]** {best_note}.\n")
        print(f"ADOPTED: version={best_doc['version']} score={best_score}")
    else:
        print("NO_CHANGE: Baseline already optimal or no candidate improved score.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Bounded local Harness2-style prompt/lesson loop")
    ap.add_argument("--dry-run", action="store_true", help="Run deterministic offline fixture probe (default)")
    ap.add_argument("--live", action="store_true", help="Probe local llama.cpp endpoint")
    ap.add_argument("--endpoint", type=str, default="", help="Override local OpenAI-compatible endpoint")
    ap.add_argument("--revert", action="store_true", help="Revert last adopted prompt edit")
    ap.add_argument("--max-candidates", type=int, default=2)
    ap.add_argument("--max-retries", type=int, default=1)
    args = ap.parse_args()

    if args.revert:
        return revert_last()
    return run_loop(live=bool(args.live), max_candidates=args.max_candidates, max_retries=args.max_retries, endpoint_override=args.endpoint)


if __name__ == "__main__":
    raise SystemExit(main())
