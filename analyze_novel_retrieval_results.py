import json
from pathlib import Path
import numpy as np
from collections import defaultdict

# ========= 配置 =========
RESULTS_ROOT = Path("./results/hipporag2")
FILENAME_PATTERN = "retrieval_Novel-*_timeout300.json"

# ========= 主逻辑 =========
def main():
    files = sorted(RESULTS_ROOT.rglob(FILENAME_PATTERN))
    if not files:
        print(f"[ERROR] No files found with pattern: {FILENAME_PATTERN}")
        return

    # task -> metric -> list[values]
    agg = defaultdict(lambda: defaultdict(list))

    for fp in files:
        try:
            with fp.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[WARN] Failed to load {fp}: {e}")
            continue

        for task, metrics in data.items():
            if not isinstance(metrics, dict):
                continue
            for metric, value in metrics.items():
                if value is None:
                    continue
                try:
                    v = float(value)
                    if np.isnan(v):
                        continue
                    agg[task][metric].append(v)
                except Exception:
                    continue

    # ========= 输出汇总 =========
    print("\n===== Novel Retrieval Global Summary =====")

    for task in sorted(agg.keys()):
        print(f"\nTask: {task}")
        for metric in sorted(agg[task].keys()):
            values = np.array(agg[task][metric], dtype=float)
            if len(values) == 0:
                continue
            mean = values.mean()
            median = np.median(values)
            p90 = np.quantile(values, 0.9)
            n = len(values)
            print(
                f"  {metric:20s} "
                f"mean={mean:.4f}  median={median:.4f}  p90={p90:.4f}  (n={n})"
            )

    print("\nDone.")

if __name__ == "__main__":
    main()
