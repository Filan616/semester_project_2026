# save as: make_indexing_summary_table.py
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

IN_CSV = Path("./novel14b_indexing_per_novel.csv")
OUT_CSV = Path("./novel14b_indexing_summary_mean_median_p90.csv")
OUT_PNG = Path("./novel14b_indexing_summary_mean_median_p90.png")

# 你想展示的指标（可增减）
METRICS = [
    ("num_nodes", "#Nodes"),
    ("num_edges", "#Edges"),
    ("average_degree", "Avg. Degree"),
    ("density", "Density"),
    ("num_components", "#Components"),
    ("largest_component_size", "Largest Component"),
    ("average_clustering_coefficient", "Clustering Coef."),
    ("num_isolated_nodes", "Isolated Nodes"),
]

def fmt_value(metric_key: str, x: float) -> str:
    """控制显示格式：整数 / 小数位数"""
    if pd.isna(x):
        return "NA"
    # 这些指标通常更像“整数”
    if metric_key in {"num_nodes", "num_edges", "num_components", "largest_component_size", "num_isolated_nodes"}:
        return f"{x:.0f}"
    # density 一般很小，保留 4 位
    if metric_key == "density":
        return f"{x:.4f}"
    # 其他默认 2 位
    return f"{x:.2f}"

def main():
    if not IN_CSV.exists():
        raise FileNotFoundError(f"Cannot find {IN_CSV.resolve()}")

    df = pd.read_csv(IN_CSV)

    rows = []
    for key, display in METRICS:
        if key not in df.columns:
            continue
        s = pd.to_numeric(df[key], errors="coerce").dropna()
        mean = s.mean()
        median = s.median()
        p90 = s.quantile(0.9)
        rows.append({
            "Metric": display,
            "Mean": fmt_value(key, mean),
            "Median": fmt_value(key, median),
            "P90": fmt_value(key, p90),
        })

    out_df = pd.DataFrame(rows, columns=["Metric", "Mean", "Median", "P90"])
    out_df.to_csv(OUT_CSV, index=False)
    print(f"[OK] Saved CSV -> {OUT_CSV.resolve()}")

    # --- render as a nice table image ---
    fig_h = max(2.2, 0.55 * (len(out_df) + 1))
    fig, ax = plt.subplots(figsize=(9, fig_h), dpi=200)
    ax.axis("off")

    table = ax.table(
        cellText=out_df.values.tolist(),
        colLabels=out_df.columns.tolist(),
        cellLoc="center",
        colLoc="center",
        loc="center"
    )

    # 字体/缩放
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.5)

    # 表头加粗
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_text_props(weight="bold")

    plt.tight_layout()
    plt.savefig(OUT_PNG, bbox_inches="tight")
    print(f"[OK] Saved PNG -> {OUT_PNG.resolve()}")

if __name__ == "__main__":
    main()
