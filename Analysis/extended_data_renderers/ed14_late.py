"""Faithful matplotlib renderers for Extended Data Fig. 14 panels e, h, i, j.

Each renderer reads ONLY the corresponding tidy Source Data xlsx workbook.
Use: python panel_renderers.py render ED14e <workbook.xlsx> <out.png>
Or import render_panel(panel_id, workbook_path, out_png).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

HERE = Path(__file__).resolve().parent
DEFAULT_RENDERS = HERE / "renders"
WB = HERE / "source_data"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def _ensure_out(out_png):
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _ed14e(wb, out_png):
    summary = pd.read_excel(wb, sheet_name="Summary")
    obs = pd.read_excel(wb, sheet_name="ED14e_Observations")
    label = summary["label"].tolist()
    dist = summary["predicted_change_normalized"].to_numpy(float)
    colors = summary["color"].tolist()
    data = [obs.loc[obs["condition"] == lab, "logFC_D30_over_D0"].to_numpy(float)
            for lab in label]

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.0), gridspec_kw={"height_ratios": [1, 1.45]})
    ax0, ax1 = axes

    ax0.plot(range(len(label)), dist, color="black", linewidth=1.8)
    for i, val in enumerate(dist):
        ax0.scatter(i, val, color=colors[i], s=42, zorder=5)
    ax0.set_title("Predicted variation vs ground truth activity", fontsize=12)
    ax0.set_ylabel("Change", fontsize=10)
    ax0.set_xticks([])
    ax0.set_yticks([0.0, 1.0], ["0", "1"])
    ax0.set_ylim([-0.1, 1.1])
    ax0.axhline(0, color="black", linewidth=0.8)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    flierprops = dict(marker=".", markerfacecolor="blue", markersize=3,
                      markeredgecolor="black", markeredgewidth=0.4)
    sns.boxplot(data=data, ax=ax1, flierprops=flierprops, palette=colors,
                width=0.62, linewidth=0.9, boxprops={"alpha": 0.9})
    ax1.set_ylabel("Editing effect (LogFC D30/D0)", fontsize=10)
    ax1.set_xticks(range(len(label)))
    ax1.set_xticklabels(["CRE " + x.replace("_", " ") for x in label], rotation=90, ha="center", fontsize=9)
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_ylim(-4.2, 2.3)
    ax1.set_xlim(-0.7, len(label) - 0.3)

    # category braces matching the paper (Independent / Additive / Synergistic)
    for start, end, text in [(0, 4, "Independent"), (5, 6, "Additive"), (7, 8, "Synergistic")]:
        ax1.plot([start, start, end, end], [-3.30, -3.50, -3.50, -3.30], color="#555555", lw=0.9,
                 clip_on=False)
        ax1.text((start + end) / 2, -3.62, text, ha="center", va="top", fontsize=9)

    fig.subplots_adjust(hspace=0.06)
    fig.savefig(_ensure_out(out_png))
    plt.close(fig)


def _ed14h(wb, out_png):
    rank = pd.read_excel(wb, sheet_name="ED14h_Ranked")
    threshold = 1.31
    x = rank["rank"].to_numpy(int)
    y = rank["log_score_plot"].to_numpy(float)
    highlight = rank["above_threshold"].astype(bool).to_numpy()

    plt.figure(figsize=(6.2, 3.2))
    plt.scatter(x[~highlight], y[~highlight], facecolors="none", edgecolors="#b2bec3",
                s=48, linewidths=0.6, label="Below threshold")
    plt.scatter(x[highlight], y[highlight], facecolors="none", edgecolors="#e17055",
                s=48, linewidths=1.0, label="Above threshold")
    label_offsets = {
        "non-functional": (8, 28), "AML_TFRC-E34": (10, 14),
        "AML_TFRC-E37": (12, 12), "AML_TFRC-E43": (12, 12),
        "AML_TFRC-E38": (12, 12), "AML_TFRC-E46": (12, 12),
    }
    label_rows = rank[rank["labeled_in_source"].astype(bool)]
    annotations = []
    for _, row in label_rows.iterrows():
        ann = plt.annotate(
            row["id"], xy=(row["rank"], row["log_score_plot"]),
            xytext=label_offsets.get(row["id"], (9, 9)), textcoords="offset points",
            ha="left", va="bottom", fontsize=6.5,
            arrowprops=dict(arrowstyle="->", color="#636e72", lw=0.6, shrinkA=0, shrinkB=0,
                            connectionstyle="angle3,angleA=0,angleB=45"),
        )
        annotations.append(ann)
    plt.axhline(y=threshold, linestyle="--", linewidth=1, color="gray")
    plt.text(62, threshold + 0.15, "threshold 1.31", ha="right", va="bottom", fontsize=7, color="gray")
    plt.xlabel("Rank", fontsize=10)
    plt.ylabel(r"$-\log_{10}$(MAGeCK neg|score)", fontsize=10)
    plt.xlim(0, 64)
    plt.ylim([-0.5, 9.0])
    plt.yticks([0, 2, 4, 6, 8])
    plt.title("TFRC dual-SpCas9", fontsize=11)
    plt.tight_layout()
    plt.savefig(_ensure_out(out_png))
    plt.close()


def _ed14i(wb, out_png):
    df = pd.read_excel(wb, sheet_name="ED14i_PCC")
    groups = ["CRISPRi (FACS)", "CRISPRi (Proliferation)", "dual-SpCas9"]
    xlabels = ["FACS", "Proliferation", "dual-SpCas9"]
    # paper colors: High orange, Low blue, Day0 salmon, Day28 pale yellow
    colors = {
        ("CRISPRi (FACS)", "High"): "#F28E2B",
        ("CRISPRi (FACS)", "Low"): "#4E79A7",
        ("CRISPRi (Proliferation)", "Day 0"): "#E9978C",
        ("CRISPRi (Proliferation)", "Day 28"): "#F5D99B",
        ("dual-SpCas9", "Day 0"): "#E9978C",
        ("dual-SpCas9", "Day 28"): "#F5D99B",
    }
    legend_labels = {"High": "#F28E2B", "Low": "#4E79A7",
                     "Day 0": "#E9978C", "Day 28": "#F5D99B"}
    x = np.arange(len(groups))
    width = 0.34

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for k, group in enumerate(groups):
        sub = df[df["assay"] == group].sort_values("condition")
        for j, (_, row) in enumerate(sub.iterrows()):
            offset = (j - 0.5) * width
            ax.bar(x[k] + offset, row["pcc"], width, color=colors[(group, row["condition"])],
                   edgecolor="none")
            ax.text(x[k] + offset, row["pcc"] + 0.015, f"{row['pcc']:.2f}",
                    ha="center", va="bottom", fontsize=8.5)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in legend_labels.values()]
    ax.legend(handles, list(legend_labels.keys()), loc="upper left", bbox_to_anchor=(1.01, 0.95),
              frameon=False, fontsize=9, title="Condition", title_fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=10)
    ax.set_ylabel("Pearson's R", fontsize=10)
    ax.set_title("Correlation between biological replicates\n(3 experiment groups)", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.0, 0.4, 0.8])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(_ensure_out(out_png))
    plt.close(fig)


def _ed14j(wb, out_png):
    heat = pd.read_excel(wb, sheet_name="ED14j_Heatmap")
    cols = ["FACSi", "Proi", "ProDko"]
    mat = heat[cols].to_numpy(float)
    ids = heat["id"].str.replace("AML_TFRC-", "", regex=False).tolist()

    fig, ax = plt.subplots(figsize=(4.6, 6.6))
    cmap = matplotlib.colors.ListedColormap(["white", "#E88B70"])
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(cols)), ["FACS", "Proliferation", "Proliferation"], fontsize=9)
    ax.set_yticks(range(len(ids)), ids, fontsize=8)
    ax.set_yticklabels(ids, fontsize=8)
    for tick, text in zip(ax.get_yticklabels(), ids):
        if text == "E37":
            tick.set_color("#D62728")
            tick.set_fontweight("bold")
        else:
            tick.set_color("#333333")
    ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ids), 1), minor=True)
    ax.grid(which="minor", color="#DDDDDD", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Overlap of Top Hits", fontsize=11, pad=10)
    ax.set_xlabel("Experiment", fontsize=9, labelpad=6)
    fig.subplots_adjust(bottom=0.14, top=0.94, left=0.13, right=0.98)
    fig.savefig(_ensure_out(out_png))
    plt.close(fig)


RENDERERS = {
    "ED14E": (_ed14e, "Source_Data_Extended_Data_Fig14e.xlsx", "ED14e.png"),
    "ED14H": (_ed14h, "Source_Data_Extended_Data_Fig14hj.xlsx", "ED14h.png"),
    "ED14I": (_ed14i, "Source_Data_Extended_Data_Fig14i.xlsx", "ED14i.png"),
    "ED14J": (_ed14j, "Source_Data_Extended_Data_Fig14hj.xlsx", "ED14j.png"),
}


def render_panel(panel_id, workbook_path, out_png):
    """Read only workbook_path and write the panel figure to out_png."""
    key = str(panel_id).strip().upper().replace("EXTENDED DATA FIG. ", "").replace("FIG. ", "")
    if key not in RENDERERS:
        raise ValueError(f"Unknown panel_id {panel_id!r}; expected one of {sorted(RENDERERS)}")
    fn, _, _ = RENDERERS[key]
    fn(workbook_path, out_png)
    return Path(out_png)


def main():
    import sys
    if len(sys.argv) != 4 or sys.argv[1] != "render":
        print("usage: python panel_renderers.py render ED14e|ED14h|ED14i|ED14j <workbook.xlsx> <out.png>")
        sys.exit(2)
    render_panel(sys.argv[2], sys.argv[3], sys.argv[4])


if __name__ == "__main__":
    main()
