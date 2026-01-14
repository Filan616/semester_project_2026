import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict

RESULTS_ROOT = Path("./results/hipporag2")

# 只匹配你说的 timeout300
FILENAME_KEYWORD = "timeout300"

def main():
    # task -> metric -> list of values
    agg = defaultdict(lambda: defaultdict(list))
    found_files = 0

    for novel_dir in RESULTS_ROOT.glob("Novel-*"):
        eval_dir = novel_dir / "eval"
        if not eval_dir.exists():
            continue

        for json_path in eval_dir.glob(f"generation*{FILENAME_KEYWORD}.json"):
            found_files += 1
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            for task, metrics in data.items():
                for metric, value in metrics.items():
                    if value is None:
                        continue
                    try:
                        v = float(value)
                        if not np.isnan(v):
                            agg[task][metric].append(v)
                    except Exception:
                        pass

    if found_files == 0:
        print("[ERROR] No generation_*_timeout300.json found")
        return

    print(f"[OK] Loaded {found_files} generation result files")

    rows = []
    for task, metrics in agg.items():
        for metric, values in metrics.items():
            if len(values) == 0:
                continue
            arr = np.array(values)
            rows.append({
                "task": task,
                "metric": metric,
                "mean": arr.mean(),
                "median": np.median(arr),
                "p90": np.quantile(arr, 0.9),
                "count": len(arr)
            })

    df = pd.DataFrame(rows)
    df = df.sort_values(["task", "metric"])

    out_csv = Path("novel_generation_global_summary.csv")
    df.to_csv(out_csv, index=False)
    print(f"[OK] Saved summary table to: {out_csv.resolve()}")

    # ===== 终端打印可读摘要 =====
    print("\n===== Novel Generation Global Summary =====")
    for task in df["task"].unique():
        print(f"\nTask: {task}")
        sub = df[df["task"] == task]
        for _, r in sub.iterrows():
            print(
                f"  {r['metric']:20s} "
                f"mean={r['mean']:.4f}  "
                f"median={r['median']:.4f}  "
                f"p90={r['p90']:.4f}  "
                f"(n={int(r['count'])})"
            )

    print("\nDone.")

if __name__ == "__main__":
    main()
