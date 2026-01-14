import re
import pandas as pd
from pathlib import Path

RESULTS_ROOT = Path("./results/hipporag2")

# 只统计 14B：文件名包含这个片段（按你的实际命名）
MODEL_KEY = "Ministral-3-14B"
# indexing 输出文件通常是 indexing_*.txt（在 Novel-*/eval/ 目录里）
FILE_GLOB = f"Novel-*/eval/indexing_*{MODEL_KEY}*.txt"

# 你关心的指标（按需增减）
METRICS = [
    "num_nodes",
    "num_edges",
    "average_degree",
    "density",
    "num_components",
    "largest_component_size",
    "average_clustering_coefficient",
    "diameter",
    "average_component_size",
    "median_component_size",
    "trimmed_mean_component_size",
    "geometric_mean_component_size",
    "harmonic_mean_component_size",
    "num_components_excluding_isolated",
    "num_nodes_excluding_isolated",
    "num_isolated_nodes",
    "num_nodes_degree_above_1",
    "num_nodes_degree_above_2",
    "num_nodes_degree_above_3",
]

LINE_RE = re.compile(r"^\s*([a-zA-Z0-9_]+):\s*([-\w.]+)\s*$")


def parse_metrics_txt(path: Path) -> dict:
    d = {}
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = LINE_RE.match(line.strip())
            if not m:
                continue
            k, v = m.group(1), m.group(2)
            if v.lower() == "inf":
                d[k] = float("inf")
            else:
                try:
                    d[k] = float(v)
                except:
                    pass
    return d


def pick_latest_per_novel(paths):
    """
    同一个 Novel 可能有多个 14B indexing 文件（重复跑/不同 embedding）。
    这里默认取 mtime 最新的那个。
    """
    by_novel = {}
    for p in paths:
        # p: results/hipporag2/Novel-xxxx/eval/indexing_....txt
        # novel_dir = p.parents[1] -> Novel-xxxx
        novel_dir = p.parents[1].name
        cur = by_novel.get(novel_dir)
        if cur is None or p.stat().st_mtime > cur.stat().st_mtime:
            by_novel[novel_dir] = p
    return by_novel


def main():
    all_paths = sorted(RESULTS_ROOT.glob(FILE_GLOB))
    if not all_paths:
        print(f"[ERROR] No 14B indexing files found with glob: {RESULTS_ROOT / FILE_GLOB}")
        return

    latest_map = pick_latest_per_novel(all_paths)

    rows = []
    for novel_name, txt_path in sorted(latest_map.items()):
        m = parse_metrics_txt(txt_path)
        row = {
            "corpus_name": novel_name,
            "metrics_path": str(txt_path),
            "model_key": MODEL_KEY,
        }
        for k in METRICS:
            row[k] = m.get(k, None)
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"[OK] Loaded {len(df)} novels (filtered by {MODEL_KEY}).")

    # 1) 每个 Novel 一行明细
    out_csv = Path("novel14b_indexing_per_novel.csv")
    df.to_csv(out_csv, index=False)
    print(f"[OK] Saved per-novel metrics table to: {out_csv.resolve()}")

    # 数值列
    num_cols = [c for c in METRICS if c in df.columns]

    # 2) 全局统计：mean / median / p90（以及一些附加分位）
    desc = df[num_cols].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).T
    desc = desc.rename(columns={
        "50%": "median",
        "10%": "p10",
        "25%": "p25",
        "75%": "p75",
        "90%": "p90",
    })
    desc_out = Path("novel14b_indexing_global_stats.csv")
    desc.to_csv(desc_out)
    print(f"[OK] Saved global stats to: {desc_out.resolve()}")

    # 终端摘要（重点指标）
    key_metrics = [
        "num_nodes",
        "num_edges",
        "average_degree",
        "density",
        "num_components",
        "largest_component_size",
        "average_clustering_coefficient",
        "num_isolated_nodes",
    ]
    key_metrics = [m for m in key_metrics if m in df.columns]

    print("\n===== Novel 14B Indexing Global Summary (key metrics) =====")
    for m in key_metrics:
        s = df[m].dropna()
        if len(s) == 0:
            continue
        print(
            f"{m:32s} "
            f"mean={s.mean():.4f}  "
            f"median={s.median():.4f}  "
            f"p90={s.quantile(0.9):.4f}"
        )

    # Outliers
    print("\n===== Outliers / Interesting Cases (14B) =====")

    if "num_isolated_nodes" in df.columns:
        print("\nTop 5 by num_isolated_nodes (largest):")
        print(df.sort_values("num_isolated_nodes", ascending=False)[
            ["corpus_name", "num_isolated_nodes", "num_nodes", "metrics_path"]
        ].head(5).to_string(index=False))

    if "num_components" in df.columns:
        print("\nTop 5 by num_components (largest):")
        print(df.sort_values("num_components", ascending=False)[
            ["corpus_name", "num_components", "largest_component_size", "metrics_path"]
        ].head(5).to_string(index=False))

    if "average_degree" in df.columns:
        print("\nBottom 5 by average_degree (smallest):")
        print(df.sort_values("average_degree", ascending=True)[
            ["corpus_name", "average_degree", "num_edges", "num_nodes", "metrics_path"]
        ].head(5).to_string(index=False))

    if "average_clustering_coefficient" in df.columns:
        print("\nBottom 5 by average_clustering_coefficient (smallest):")
        print(df.sort_values("average_clustering_coefficient", ascending=True)[
            ["corpus_name", "average_clustering_coefficient", "metrics_path"]
        ].head(5).to_string(index=False))

    print("\nDone.")


if __name__ == "__main__":
    main()
