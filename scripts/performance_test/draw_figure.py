#!/usr/bin/env python3
# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2025 The TransferQueue Team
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

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

SIZE_ORDER = ["Small", "Medium", "Large"]

# Filename -> display name mapping for backends.
# All normalization lives here so the shell script keeps simple lowercase names.
BACKEND_DISPLAY_NAMES = {
    "simplestorage": "SimpleStorage",
    "yuanrong": "openYuanrong",
    "mooncakestore": "MooncakeStore",
    "ray_baseline": "Ray",
}

PREFERRED_BACKEND_ORDER = ["Ray", "SimpleStorage", "openYuanrong", "MooncakeStore"]


def format_size(size_gb: float) -> str:
    """Format a data size in GB to a human-readable string with appropriate unit."""
    if size_gb >= 1.0:
        return f"{size_gb:.2f} GB"
    size_mb = size_gb * 1024
    if size_mb >= 1.0:
        return f"{size_mb:.2f} MB"
    size_kb = size_mb * 1024
    return f"{size_kb:.2f} KB"


def load_results(results_dir: Path, drop_worst: int = 0) -> pd.DataFrame:
    """Load per-backend CSV results, optionally excluding the lowest-throughput iterations."""
    if drop_worst < 0:
        raise ValueError(f"drop_worst must be >= 0, got {drop_worst}")

    csv_files = sorted(results_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {results_dir}")

    dfs = []
    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        # Parse size label and backend from filename: {backend}_{size_label}.csv
        # e.g. "simplestorage_small.csv" -> backend_key="simplestorage", size_label="Small"
        # e.g. "ray_baseline_small.csv"  -> backend_key="ray_baseline", size_label="Small"
        parts = csv_file.stem.rsplit("_", 1)
        if len(parts) != 2:
            print(f"Warning: skipping {csv_file.name}, unexpected filename format")
            continue
        raw_backend, raw_size = parts
        size_label = raw_size.capitalize()
        if size_label not in SIZE_ORDER:
            print(f"Warning: skipping {csv_file.name}, unrecognized size label '{raw_size}'")
            continue
        if drop_worst > 0 and len(df) > drop_worst:
            df = df.sort_values("total_gbit_per_sec").iloc[drop_worst:].copy()
        df["backend_parsed"] = BACKEND_DISPLAY_NAMES.get(raw_backend, raw_backend)
        df["size_label"] = size_label
        dfs.append(df)

    if not dfs:
        raise FileNotFoundError(f"No valid benchmark CSV files found in {results_dir}")

    return pd.concat(dfs, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot TransferQueue performance comparison results")
    parser.add_argument(
        "--results_dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="Directory containing per-backend CSV files (default: ./results)",
    )
    parser.add_argument(
        "--drop_worst",
        type=int,
        default=0,
        help="Exclude the N lowest-throughput iterations per CSV when rows > N (default: 0)",
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default="performance_comparison",
        help="Output filename stem without extension; saves .pdf and .jpeg (default: performance_comparison)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        default=False,
        help="Display the plot interactively after saving",
    )
    args = parser.parse_args()

    results_dir = args.results_dir
    df = load_results(results_dir, drop_worst=args.drop_worst)

    existing_sizes = [s for s in SIZE_ORDER if s in df["size_label"].unique()]

    # Use max() so deterministic full-size labels are kept even if an NPU fallback row reports slightly less.
    size_to_gb = df.groupby("size_label")["total_data_size_gb"].max().to_dict()

    def make_xlabel(size_label: str) -> str:
        return f"{size_label}\n{format_size(size_to_gb.get(size_label, 0))}"

    df["X_label"] = df["size_label"].apply(make_xlabel)
    df["X_label"] = pd.Categorical(
        df["X_label"],
        categories=[make_xlabel(s) for s in existing_sizes],
        ordered=True,
    )

    df["Bandwidth"] = df["total_gbit_per_sec"]
    df["Scenario"] = df["backend_parsed"]

    # Maintain preferred display order for backends present in the data, appending any extras.
    actual_backends = df["Scenario"].unique().tolist()
    backend_order = [b for b in PREFERRED_BACKEND_ORDER if b in actual_backends]
    backend_order += [b for b in actual_backends if b not in PREFERRED_BACKEND_ORDER]
    df["Scenario"] = pd.Categorical(df["Scenario"], categories=backend_order, ordered=True)

    # ========== Plotting ==========
    sns.set_theme(style="white", palette="husl")

    fig, ax = plt.subplots(figsize=(12, 7))

    palette = sns.color_palette("Set2", n_colors=len(backend_order))
    sns.barplot(data=df, x="X_label", y="Bandwidth", hue="Scenario", ax=ax, alpha=0.8, palette=palette)

    # Move legend above the plot
    handles, labels = ax.get_legend_handles_labels()
    ax.get_legend().remove()
    fig.legend(
        handles,
        labels,
        bbox_to_anchor=(0.5, 1.0),
        loc="upper center",
        ncol=len(handles),
        title="",
        frameon=True,
        fancybox=True,
        shadow=True,
        fontsize=13,
    )

    # Annotations on bars
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(
                f"{height:.3f}",
                (p.get_x() + p.get_width() / 2.0, height),
                ha="center",
                va="bottom",
                fontsize=11,
                rotation=0,
            )

    # Axis formatting
    ax.set_title("Performance Comparison (Total Throughput)", fontsize=16, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Bandwidth (Gbps)", fontsize=16)

    # Adjust y range to leave room for annotations
    y_max = df["Bandwidth"].max() * 1.15
    ax.set_ylim(0, y_max)

    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", labelsize=14)
    ax.tick_params(axis="y", labelsize=13)

    # Unified x-label at the bottom
    fig.text(0.5, 0.02, "Data Volume", ha="center", fontsize=20)

    plt.tight_layout(rect=[0, 0.04, 1, 0.95])  # room for legend + x-label
    pdf_path = results_dir / f"{args.output_name}.pdf"
    jpeg_path = results_dir / f"{args.output_name}.jpeg"
    plt.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.savefig(jpeg_path, dpi=300, bbox_inches="tight")
    if args.show:
        plt.show()
    else:
        plt.close(fig)

    print(f"Performance comparison plots saved as '{pdf_path.name}' and '{jpeg_path.name}'")


if __name__ == "__main__":
    main()
