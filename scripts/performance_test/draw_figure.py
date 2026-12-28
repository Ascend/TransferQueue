#!/usr/bin/env python3
# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2026 The TransferQueue Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Plot TransferQueue multi-backend PUT / GET / Total throughput comparisons."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

if TYPE_CHECKING:
    from matplotlib.axes import Axes

try:
    import seaborn as sns
except ImportError:
    sns = None

REQUIRED_COLUMNS = {
    "label",
    "workload",
    "size_label",
    "total_data_size_gb",
    "put_gbit_per_sec",
    "get_gbit_per_sec",
    "total_gbit_per_sec",
}

WORKLOAD_ORDER = ["Simple", "Complex"]
SIZE_ORDER = ["Small", "Medium", "Large"]
PREFERRED_LABEL_ORDER = [
    "Ray",
    "SimpleStorage (ZMQ)",
    "SimpleStorage (MooncakeTE TCP)",
    "SimpleStorage (MooncakeTE RDMA)",
    "openYuanrong",
    "MooncakeStore (TCP)",
    "MooncakeStore (RDMA)",
    "MooncakeStore (GDR)",
]

METRICS = [
    ("put_gbit_per_sec", "PUT Throughput", "Client -> Storage"),
    ("get_gbit_per_sec", "GET Throughput", "Storage -> Client"),
    ("total_gbit_per_sec", "Total Round-Trip Throughput", "2 × Data Size / (PUT + GET)"),
]

# Nature Publishing Group (NPG) scientific palette; Ray baseline uses cool slate gray.
NPG_BASELINE_COLOR = "#94A3B8"
NPG_PALETTE = [
    "#4DBBD5",  # sky cyan
    "#E64B35",  # vermilion
    "#00A087",  # emerald teal
    "#3C5488",  # deep indigo
    "#F39B7F",  # warm salmon
    "#8491B4",  # slate periwinkle
    "#91D1C2",  # mint
    "#DC0000",  # crimson
    "#7E6148",  # umber
    "#B09C85",  # sand
]

GROUP_COLS = ["workload", "group", "size_label", "label"]


def _display_label(label: str) -> str:
    """Distinguish standalone Ray from TQ configurations without changing CSV or comparison keys."""
    if label == "Ray":
        return "Ray (baseline)"
    if label in {"ZMQ", "MooncakeTE", "NIXL"}:
        return f"TQ · SimpleStorage ({label})"
    if label.startswith(("SimpleStorage", "MooncakeStore")) or label == "openYuanrong":
        return f"TQ · {label}"
    return label


def format_size(size_gb: float) -> str:
    """Format a data size in GiB to a human-readable string with appropriate unit."""
    if size_gb >= 1.0:
        return f"{size_gb:.2f} GiB"
    size_mb = size_gb * 1024
    if size_mb >= 1.0:
        return f"{size_mb:.2f} MiB"
    size_kb = size_mb * 1024
    return f"{size_kb:.2f} KiB"


def format_value(value: float) -> str:
    """Format throughput values cleanly according to magnitude."""
    if value >= 100.0:
        return f"{value:.0f}"
    if value >= 10.0:
        return f"{value:.1f}"
    return f"{value:.2f}"


def format_badge(target: float, baseline: float) -> tuple[str, bool]:
    """Return ``(badge_text, is_improvement)`` comparing ``target`` against ``baseline``."""
    if baseline <= 0:
        return "", False
    ratio = target / baseline
    pct = (ratio - 1.0) * 100.0
    if ratio >= 2.0:
        return f"{ratio:.1f}×", True
    if abs(pct) < 0.5:
        return "0%", False
    if pct >= 1.5:
        return f"+{pct:.0f}%", True
    if pct <= -1.5:
        return f"{pct:.0f}%", False
    return f"{pct:+.0f}%", False


def _ordered_sizes(df_group: pd.DataFrame) -> list[str]:
    """Order sizes by ``SIZE_ORDER`` first, then ascending ``total_data_size_gb``."""
    present = list(dict.fromkeys(df_group["size_label"].tolist()))
    known = [s for s in SIZE_ORDER if s in present]
    custom = [s for s in present if s not in known]
    custom.sort(key=lambda s: float(df_group[df_group["size_label"] == s]["total_data_size_gb"].max()))
    return known + custom


def _ordered_unique(values: list[str], preferred: list[str]) -> list[str]:
    present = list(dict.fromkeys(values))
    ordered = [v for v in preferred if v in present]
    ordered.extend(v for v in present if v not in ordered)
    return ordered


def load_results(results_dir: Path, drop_worst: int = 0) -> tuple[pd.DataFrame, bool]:
    """Load per-run CSV files from ``results_dir`` and optionally drop the N slowest iterations per config.

    Returns:
        ``(dataframe, dropped_any)`` where ``dropped_any`` is True if at least one
        ``(workload, group, size_label, label)`` group had rows excluded by ``drop_worst``.
    """
    if drop_worst < 0:
        raise ValueError(f"drop_worst must be >= 0, got {drop_worst}")

    csv_files = sorted(results_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {results_dir}")

    dfs = []
    seen_sources: dict[tuple[str, str, str, str], list[str]] = {}
    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(
                f"{csv_file.name} is missing required columns {sorted(missing)} "
                f"(expected perftest CSV with columns {sorted(REQUIRED_COLUMNS)})"
            )
        if "group" not in df.columns:
            df["group"] = ""
        else:
            df["group"] = df["group"].fillna("").astype(str)
        df["label"] = df["label"].astype(str)
        df["workload"] = df["workload"].astype(str)
        df["size_label"] = df["size_label"].astype(str)

        for key in df[GROUP_COLS].drop_duplicates().itertuples(index=False, name=None):
            seen_sources.setdefault(key, []).append(csv_file.name)
        dfs.append(df)

    for key, files in seen_sources.items():
        if len(files) > 1:
            print(
                f"Warning: config {key} appears in multiple CSV files {files}; rows will be combined.",
                file=sys.stderr,
            )

    combined = pd.concat(dfs, ignore_index=True)
    if drop_worst == 0:
        return combined, False

    dropped_any = False
    trimmed = []
    for _, grp_df in combined.groupby(GROUP_COLS, sort=False):
        if len(grp_df) > drop_worst:
            trimmed.append(grp_df.sort_values("total_gbit_per_sec").iloc[drop_worst:])
            dropped_any = True
        else:
            trimmed.append(grp_df)
    return pd.concat(trimmed, ignore_index=True), dropped_any


def _style_axis(ax: Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#BDBDBD")
    ax.spines["bottom"].set_color("#BDBDBD")
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="#CCCCCC", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=10.5, colors="#333333")
    ax.tick_params(axis="x", labelsize=10.5, colors="#222222", length=0, pad=6)


def _plot_panel(
    ax: Axes,
    df_row: pd.DataFrame,
    metric_col: str,
    labels: list[str],
    colors: dict[str, Any],
    *,
    title: str,
    subtitle: str,
    ylabel: str,
    compare: tuple[str, str] | None,
    group_order: list[str],
) -> None:
    groups = _ordered_unique(df_row["group"].tolist(), group_order)
    has_groups = len(groups) > 1

    x_keys: list[tuple[str, str]] = []
    for grp in groups:
        sub = df_row[df_row["group"] == grp]
        for sz in _ordered_sizes(sub):
            x_keys.append((grp, sz))

    # Build x positions with extra breathing room between groups when multi-group.
    x_pos: list[float] = []
    divider_positions: list[float] = []
    group_spans: list[tuple[str, float]] = []
    cursor = 0.0
    prev_grp: str | None = None
    grp_xs: list[float] = []
    for grp, _ in x_keys:
        if prev_grp is not None and grp != prev_grp:
            group_spans.append((prev_grp, float(np.mean(grp_xs))))
            divider_positions.append(cursor - 0.5 + 0.18)
            cursor += 0.36
            grp_xs = []
        x_pos.append(cursor)
        grp_xs.append(cursor)
        cursor += 1.0
        prev_grp = grp
    if prev_grp is not None and grp_xs:
        group_spans.append((prev_grp, float(np.mean(grp_xs))))

    x = np.array(x_pos, dtype=float)
    n_groups = len(x_keys)
    n_bars = len(labels)
    total_w = min(0.84, 0.24 * n_bars + 0.06)
    bar_w = total_w / max(n_bars, 1)
    offsets = (np.arange(n_bars) - (n_bars - 1) / 2.0) * bar_w

    stats = {
        label: rows.groupby(["group", "size_label"])[metric_col].agg(["median", "min", "max"]).reindex(x_keys)
        for label, rows in df_row.groupby("label")
    }
    headroom = 1.44 if (compare or has_groups) else 1.24
    y_max = max(float(df_row[metric_col].max()) * headroom, 1.0)
    ax.set_ylim(0, y_max)

    for b_idx, b_label in enumerate(labels):
        if b_label not in stats:
            continue
        values = stats[b_label]
        xpos = x[values["median"].notna()] + offsets[b_idx]
        median, low, high = values.dropna().to_numpy().T
        ax.bar(
            xpos,
            median,
            width=bar_w * 0.92,
            color=colors[b_label],
            edgecolor="white",
            linewidth=0.8,
            yerr=(median - low, high - median),
            capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#444444", "capthick": 1.0},
            label=b_label,
            zorder=3,
        )
        val_fontsize = 7.8 if n_bars >= 5 else (8.6 if n_bars == 4 else 9.2)
        for xi, mid, top in zip(xpos, median, high, strict=True):
            ax.text(
                xi,
                top + y_max * 0.015,
                format_value(mid),
                ha="center",
                va="bottom",
                fontsize=val_fontsize,
                fontweight="bold",
                color="#222222",
                zorder=5,
            )

    if compare is not None and compare[0] in stats and compare[1] in stats:
        base_label, target_label = compare
        t_idx = labels.index(target_label)
        for i in range(n_groups):
            base_v = stats[base_label]["median"].iat[i]
            tgt_v = stats[target_label]["median"].iat[i]
            if np.isnan(base_v) or np.isnan(tgt_v):
                continue
            badge, is_gain = format_badge(tgt_v, base_v)
            if not badge:
                continue
            # Anchor directly above the target bar so non-adjacent comparisons never overlap other bars.
            target_x = x[i] + offsets[t_idx]
            pill_y = stats[target_label]["max"].iat[i] + y_max * 0.095
            ax.text(
                target_x,
                pill_y,
                badge,
                ha="center",
                va="bottom",
                fontsize=8.4,
                fontweight="bold",
                color="#1B7A2F" if is_gain else "#52606D",
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": "#EDF7ED" if is_gain else "#F2F4F7",
                    "edgecolor": "#81C784" if is_gain else "#CBD2D9",
                    "linewidth": 0.9,
                },
                zorder=6,
            )

    if has_groups:
        for div_x in divider_positions:
            ax.axvline(div_x, color="#BDBDBD", linestyle="--", linewidth=1.1, zorder=2)
        for grp_name, cx in group_spans:
            ax.text(
                cx,
                y_max * 0.96,
                grp_name or "Default",
                ha="center",
                va="top",
                fontsize=9.6,
                fontweight="bold",
                color="#334155",
            )

    x_tick_labels = []
    for grp, sz in x_keys:
        size_gb = float(df_row[(df_row["group"] == grp) & (df_row["size_label"] == sz)]["total_data_size_gb"].max())
        x_tick_labels.append(f"{sz}\n({format_size(size_gb)})")
    ax.set_xticks(x)
    ax.set_xticklabels(x_tick_labels)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=11, fontweight="bold", color="#222222")
    if title:
        ax.set_title(title, fontsize=12.5, fontweight="bold", color="#1A202C", pad=18 if subtitle else 10)
        if subtitle:
            ax.text(
                0.5, 1.02, subtitle, transform=ax.transAxes, ha="center", va="bottom", fontsize=9.0, color="#666666"
            )
    _style_axis(ax)


def print_markdown_summary(
    df: pd.DataFrame,
    workloads: list[str],
    labels: list[str],
    group_order: list[str],
) -> None:
    """Print throughput medians and the observed range in each group."""
    print("\nThroughput in Gibit/s, median [min, max]\n")
    print("| Workload | Group | Size | Configuration | Runs | PUT | GET | Total |")
    print("|---|---|---|---|---:|---:|---:|---:|")
    for wk in workloads:
        sub_wk = df[df["workload"] == wk]
        for grp in _ordered_unique(sub_wk["group"].tolist(), group_order):
            sub_g = sub_wk[sub_wk["group"] == grp]
            for sz in _ordered_sizes(sub_g):
                size_gb = float(sub_g[sub_g["size_label"] == sz]["total_data_size_gb"].max())
                sz_disp = f"{sz} ({format_size(size_gb)})"
                for lbl in labels:
                    rows = sub_g[(sub_g["size_label"] == sz) & (sub_g["label"] == lbl)]
                    if rows.empty:
                        continue
                    cols = []
                    for col, _, _ in METRICS:
                        values = rows[col]
                        cell = f"{values.median():.2f}"
                        if len(values) > 1:
                            cell += f" [{values.min():.2f}, {values.max():.2f}]"
                        cols.append(cell)
                    name = _display_label(lbl)
                    print(f"| {wk} | {grp or '-'} | {sz_disp} | {name} | {len(rows)} | {' | '.join(cols)} |")


def _build_colors(labels: list[str], palette_name: str, plt_module: Any) -> dict[str, Any]:
    """Map each display label to a color (defaults to the Nature/NPG scientific palette)."""
    if palette_name == "npg":
        colors: dict[str, Any] = {}
        idx = 0
        for lbl in labels:
            if lbl.lower().startswith("ray"):
                colors[lbl] = NPG_BASELINE_COLOR
            else:
                colors[lbl] = NPG_PALETTE[idx % len(NPG_PALETTE)]
                idx += 1
        return colors

    n_colors = len(labels)
    if sns is not None:
        pal = [tuple(c[:3]) for c in sns.color_palette(palette_name, n_colors=n_colors)]
    else:
        cmap = plt_module.get_cmap(palette_name)
        if hasattr(cmap, "colors") and len(cmap.colors) >= n_colors:
            pal = [tuple(c[:3]) for c in cmap.colors[:n_colors]]
        else:
            pal = [tuple(cmap(i / max(n_colors, 1))[:3]) for i in range(n_colors)]
    return dict(zip(labels, pal, strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot TransferQueue PUT / GET / Total throughput comparison")
    parser.add_argument(
        "--results_dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="Directory containing perftest CSV files (default: ./results)",
    )
    parser.add_argument(
        "--drop_worst",
        type=int,
        default=0,
        help="Exclude the N lowest total_gbit_per_sec iterations per config group when rows > N (default: 0)",
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default="performance_comparison",
        help="Output filename stem without extension; saves .png and .pdf (default: performance_comparison)",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="TransferQueue Storage Throughput Comparison",
        help="Main figure title",
    )
    parser.add_argument(
        "--subtitle",
        type=str,
        default="",
        help="Optional subtitle describing hardware and topology",
    )
    parser.add_argument(
        "--palette",
        type=str,
        default="npg",
        help="Color palette: 'npg' (default Nature scientific palette) or any matplotlib/seaborn palette name",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE", "TARGET"),
        default=None,
        help="Optional pair of labels to annotate with speedup badges (TARGET vs BASELINE)",
    )
    parser.add_argument(
        "--group_order",
        nargs="+",
        default=None,
        help="Optional left-to-right ordering for multi-group section headers",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        default=False,
        help="Display the plot interactively after saving",
    )
    args = parser.parse_args()

    df, dropped_any = load_results(args.results_dir, drop_worst=args.drop_worst)
    workloads = _ordered_unique(df["workload"].tolist(), WORKLOAD_ORDER)
    labels = _ordered_unique(df["label"].tolist(), PREFERRED_LABEL_ORDER)
    group_order = list(args.group_order) if args.group_order else []
    if group_order:
        present_groups = set(df["group"].tolist())
        missing_groups = [grp for grp in group_order if grp not in present_groups]
        if missing_groups:
            raise ValueError(
                f"--group_order group(s) {missing_groups} not found in CSV groups: {sorted(present_groups)}"
            )

    compare_pair = tuple(args.compare) if args.compare else None
    if compare_pair is not None:
        missing_labels = [lbl for lbl in compare_pair if lbl not in labels]
        if missing_labels:
            raise ValueError(f"--compare label(s) {missing_labels} not found in CSV labels: {labels}")

    # Select headless Agg backend before importing pyplot so stale DISPLAY env vars cannot fail import.
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = _build_colors(labels, args.palette, plt)

    n_rows = len(workloads)
    n_cols = len(METRICS)
    max_x_groups = max(df[df["workload"] == wk][["group", "size_label"]].drop_duplicates().shape[0] for wk in workloads)
    fig_w = max(17.5, 4.4 * n_cols + 0.9 * max_x_groups * n_cols)
    fig_h = 5.4 if n_rows == 1 else 4.7 * n_rows

    if sns is not None:
        sns.set_theme(style="white")
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), dpi=300, squeeze=False)
    fig.patch.set_facecolor("white")

    for r_idx, wk in enumerate(workloads):
        df_row = df[df["workload"] == wk]
        row_ylabel = f"{wk}\nBandwidth (Gibit/s)" if n_rows > 1 else "Bandwidth (Gibit/s)"
        for c_idx, (metric_col, col_title, col_sub) in enumerate(METRICS):
            _plot_panel(
                axes[r_idx, c_idx],
                df_row,
                metric_col,
                labels,
                colors,
                title=col_title if r_idx == 0 else "",
                subtitle=col_sub if r_idx == 0 else "",
                ylabel=row_ylabel if c_idx == 0 else "",
                compare=compare_pair,
                group_order=group_order,
            )

    handles = [
        Patch(facecolor=colors[lbl], edgecolor="white", linewidth=0.8, label=_display_label(lbl)) for lbl in labels
    ]
    n_leg = len(labels)
    legend_ncol = n_leg if n_leg <= 5 else (n_leg + 1) // 2
    legend_rows = (n_leg + legend_ncol - 1) // legend_ncol

    notes = [args.subtitle, "Bars show medians, whiskers show min–max"]
    if dropped_any:
        notes.append(f"Excluded {args.drop_worst} lowest totals per eligible group")
    if compare_pair:
        notes.append(f"Badges = {_display_label(compare_pair[1])} vs {_display_label(compare_pair[0])}")
    subtitle_text = " · ".join(filter(None, notes))

    top_title_y = 0.985 if n_rows > 1 else 0.98
    subtitle_y = 0.944 if n_rows > 1 else 0.915
    legend_y = 0.915 if n_rows > 1 else 0.865
    rect_top = (0.875 if n_rows > 1 else 0.80) - 0.03 * max(0, legend_rows - 1)

    fig.suptitle(args.title, fontsize=16, fontweight="bold", color="#111827", y=top_title_y)
    fig.text(0.5, subtitle_y, subtitle_text, ha="center", fontsize=10.5, color="#555555")

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, legend_y),
        ncol=legend_ncol,
        frameon=True,
        facecolor="white",
        edgecolor="#D9D9D9",
        fontsize=11,
        columnspacing=1.6,
        handlelength=1.8,
    )

    plt.tight_layout(rect=[0.01, 0.01, 0.99, rect_top])
    png_path = args.results_dir / f"{args.output_name}.png"
    pdf_path = args.results_dir / f"{args.output_name}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    if args.show:
        plt.show()
    else:
        plt.close(fig)

    print(f"Performance comparison plots saved to '{png_path}' and '{pdf_path}'")
    print_markdown_summary(df, workloads, labels, group_order)


if __name__ == "__main__":
    main()
