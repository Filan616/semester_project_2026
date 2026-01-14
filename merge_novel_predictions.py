# merge_novel_predictions.py
import os
import json
from glob import glob

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results", "hipporag2")

OUTPUT_DIR = os.path.join(RESULTS_DIR, "Novel")
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "predictions_Novel.json")

def load_json_maybe_list(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # 兼容两种结构：list 或 {"results": [...]}
    if isinstance(data, dict) and "results" in data:
        return data["results"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported JSON structure in {path}")

def main():
    all_items = []
    novel_dirs = sorted(
        d for d in os.listdir(RESULTS_DIR)
        if d.startswith("Novel-") and os.path.isdir(os.path.join(RESULTS_DIR, d))
    )

    print(f"Found {len(novel_dirs)} Novel-* directories under {RESULTS_DIR}")
    missing = []

    for d in novel_dirs:
        d_path = os.path.join(RESULTS_DIR, d)
        # 只找 predictions_Novel-*.json
        cand = glob(os.path.join(d_path, "predictions_Novel-*.json"))
        if not cand:
            print(f"[WARN] No predictions_Novel-*.json in {d_path}")
            missing.append(d)
            continue

        pred_path = cand[0]
        try:
            items = load_json_maybe_list(pred_path)
        except Exception as e:
            print(f"[ERROR] Failed to load {pred_path}: {e}")
            continue

        print(f"[OK] {d}: loaded {len(items)} items from {os.path.basename(pred_path)}")
        all_items.extend(items)

    print(f"\nTotal merged items: {len(all_items)}")
    print(f"Writing to {OUTPUT_PATH}")
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_items, f, ensure_ascii=False, indent=2)

    if missing:
        print("\nThese Novel-* dirs have NO predictions_Novel-*.json (need rerun):")
        for d in missing:
            print("  -", d)

if __name__ == "__main__":
    main()
