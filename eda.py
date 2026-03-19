#!/usr/bin/env python3
"""
EDA script for CUB_200_2011 bird dataset.

Core outputs:
- category_distribution.png
- sample_images.png
- image_size_distribution.png
- corrupted_images.txt
- eda_summary.md

Enhanced outputs:
- top_bottom_class_distribution.png
- split_distribution.png
- aspect_ratio_distribution.png
- bbox_coverage_distribution.png
- image_quality_distribution.png
- dataset_profile.md
"""

from __future__ import annotations

import argparse
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

cache_root = Path(tempfile.gettempdir()) / "bird_eda_cache"
os.environ.setdefault("XDG_CACHE_HOME", str(cache_root))
os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

try:
    import seaborn as sns

    sns.set_theme(style="whitegrid")
except Exception:
    pass


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class AnomalyRecord:
    kind: str
    path: Path
    detail: str = ""


@dataclass
class ScanResult:
    size_df: pd.DataFrame
    quality_df: pd.DataFrame
    anomalies: List[AnomalyRecord]
    rgb_mean: np.ndarray
    rgb_std: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EDA for bird classification dataset.")
    parser.add_argument(
        "--image-root",
        type=Path,
        default=Path("data/CUB_200_2011/images"),
        help="Root directory that contains 200 class folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Output directory for charts and text outputs.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling images.")
    parser.add_argument(
        "--sample-classes",
        type=int,
        default=8,
        help="Number of classes to sample for sample_images.png.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=3,
        help="Number of images per sampled class for sample_images.png.",
    )
    parser.add_argument(
        "--small-threshold",
        type=int,
        default=64,
        help="An image is marked too_small if width or height is smaller than this value.",
    )
    parser.add_argument(
        "--black-threshold",
        type=float,
        default=5.0,
        help="An image is marked all_black if grayscale mean is lower than this value.",
    )
    return parser.parse_args()


def class_dirs(image_root: Path) -> List[Path]:
    return sorted([p for p in image_root.iterdir() if p.is_dir()], key=lambda p: p.name)


def list_images(folder: Path) -> List[Path]:
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES])


def human_class_name(raw_name: str) -> str:
    if "." in raw_name:
        raw_name = raw_name.split(".", 1)[1]
    return raw_name.replace("_", " ")


def analyze_category_distribution(image_root: Path) -> pd.DataFrame:
    records = []
    for folder in class_dirs(image_root):
        class_id = int(folder.name.split(".", 1)[0])
        records.append(
            {
                "class_id": class_id,
                "class_folder": folder.name,
                "class_name": human_class_name(folder.name),
                "count": len(list_images(folder)),
            }
        )
    return pd.DataFrame(records).sort_values(by="class_id").reset_index(drop=True)


def scan_images(
    image_root: Path,
    small_threshold: int,
    black_threshold: float,
) -> ScanResult:
    size_records = []
    quality_records = []
    anomalies: List[AnomalyRecord] = []

    rgb_sum = np.zeros(3, dtype=np.float64)
    rgb_sq_sum = np.zeros(3, dtype=np.float64)
    rgb_pixels = 0

    for folder in class_dirs(image_root):
        class_id = int(folder.name.split(".", 1)[0])
        class_name = human_class_name(folder.name)
        for img_path in list_images(folder):
            rel_path = str(img_path.relative_to(image_root))
            try:
                with Image.open(img_path) as img:
                    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0

                height, width, _ = arr.shape
                if width < small_threshold or height < small_threshold:
                    anomalies.append(
                        AnomalyRecord(
                            kind="too_small",
                            path=img_path,
                            detail=f"w={width},h={height}",
                        )
                    )

                gray = arr[:, :, 0] * 0.299 + arr[:, :, 1] * 0.587 + arr[:, :, 2] * 0.114
                gray_mean = float(gray.mean() * 255.0)
                gray_std = float(gray.std() * 255.0)
                if gray_mean < black_threshold:
                    anomalies.append(
                        AnomalyRecord(
                            kind="all_black",
                            path=img_path,
                            detail=f"gray_mean={gray_mean:.2f}",
                        )
                    )

                size_records.append(
                    {
                        "path": str(img_path),
                        "rel_path": rel_path,
                        "class_id": class_id,
                        "class_name": class_name,
                        "width": int(width),
                        "height": int(height),
                        "area": int(width * height),
                    }
                )

                orientation = "landscape" if width > height else ("portrait" if height > width else "square")
                quality_records.append(
                    {
                        "path": str(img_path),
                        "rel_path": rel_path,
                        "class_id": class_id,
                        "class_name": class_name,
                        "brightness_mean": gray_mean,
                        "contrast_std": gray_std,
                        "aspect_ratio": float(width / max(height, 1)),
                        "orientation": orientation,
                    }
                )

                pixels = width * height
                rgb_pixels += pixels
                flat = arr.reshape(-1, 3)
                rgb_sum += flat.sum(axis=0)
                rgb_sq_sum += np.square(flat).sum(axis=0)

            except (UnidentifiedImageError, OSError, ValueError) as err:
                anomalies.append(AnomalyRecord(kind="corrupted", path=img_path, detail=str(err)))
            except Exception as err:
                anomalies.append(AnomalyRecord(kind="corrupted", path=img_path, detail=str(err)))

    size_df = pd.DataFrame(size_records)
    quality_df = pd.DataFrame(quality_records)

    if rgb_pixels > 0:
        rgb_mean = rgb_sum / rgb_pixels
        rgb_std = np.sqrt(np.maximum(rgb_sq_sum / rgb_pixels - np.square(rgb_mean), 0.0))
    else:
        rgb_mean = np.array([np.nan, np.nan, np.nan], dtype=np.float64)
        rgb_std = np.array([np.nan, np.nan, np.nan], dtype=np.float64)

    return ScanResult(
        size_df=size_df,
        quality_df=quality_df,
        anomalies=anomalies,
        rgb_mean=rgb_mean,
        rgb_std=rgb_std,
    )


def read_annotation_table(root: Path, filename: str, columns: List[str]) -> pd.DataFrame | None:
    file_path = root / filename
    if not file_path.exists():
        return None
    return pd.read_csv(file_path, sep=r"\s+", header=None, names=columns)


def load_official_metadata(image_root: Path, size_df: pd.DataFrame) -> dict:
    ann_root = image_root.parent
    missing = []

    images = read_annotation_table(ann_root, "images.txt", ["image_id", "rel_path"])
    labels = read_annotation_table(ann_root, "image_class_labels.txt", ["image_id", "class_id"])
    split = read_annotation_table(ann_root, "train_test_split.txt", ["image_id", "is_train"])
    classes = read_annotation_table(ann_root, "classes.txt", ["class_id", "raw_class_name"])
    bbox = read_annotation_table(ann_root, "bounding_boxes.txt", ["image_id", "x", "y", "w", "h"])

    if images is None:
        missing.append("images.txt")
    if labels is None:
        missing.append("image_class_labels.txt")
    if split is None:
        missing.append("train_test_split.txt")
    if classes is None:
        missing.append("classes.txt")
    if bbox is None:
        missing.append("bounding_boxes.txt")

    split_df = None
    bbox_df = None

    if images is not None and labels is not None:
        meta = images.merge(labels, on="image_id", how="inner")
        if classes is not None:
            meta = meta.merge(classes, on="class_id", how="left")
            meta["class_name"] = meta["raw_class_name"].fillna(meta["class_id"].astype(str)).map(human_class_name)
        else:
            meta["class_name"] = meta["class_id"].astype(str)

        if split is not None:
            split_df = meta.merge(split, on="image_id", how="inner")

        if bbox is not None:
            bbox_df = images.merge(bbox, on="image_id", how="inner").merge(
                size_df[["rel_path", "width", "height"]], on="rel_path", how="left"
            )
            bbox_df = bbox_df.dropna(subset=["width", "height"])
            bbox_df["bbox_ratio"] = (bbox_df["w"] * bbox_df["h"]) / (
                np.maximum(bbox_df["width"], 1) * np.maximum(bbox_df["height"], 1)
            )
            bbox_df["bbox_ratio"] = bbox_df["bbox_ratio"].clip(lower=0.0, upper=1.0)

    return {
        "split_df": split_df,
        "bbox_df": bbox_df,
        "missing": missing,
    }


def save_category_distribution_plot(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(18, 6))
    x = np.arange(len(df))
    ax.bar(x, df["count"], color="#2c7fb8", edgecolor="white", linewidth=0.2)
    ax.set_xlabel("Class Index (1-200)")
    ax.set_ylabel("Number of Images")
    ax.set_title(
        "Category Distribution (CUB_200_2011) | "
        f"min={int(df['count'].min())}, max={int(df['count'].max())}, mean={float(df['count'].mean()):.2f}"
    )
    ax.set_xticks([])
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_top_bottom_distribution_plot(df: pd.DataFrame, output_path: Path, n: int = 5) -> None:
    bottom = df.nsmallest(n, "count").copy()
    top = df.nlargest(n, "count").copy()
    bottom["group"] = "Bottom"
    top["group"] = "Top"
    show_df = pd.concat([bottom, top], ignore_index=True)
    show_df["label"] = show_df["class_id"].astype(str).str.zfill(3) + " " + show_df["class_name"]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#d95f02" if g == "Bottom" else "#1b9e77" for g in show_df["group"]]
    ax.barh(show_df["label"], show_df["count"], color=colors)
    ax.set_xlabel("Number of Images")
    ax.set_title("Top/Bottom Class Sample Counts")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_sample_images_plot(
    image_root: Path,
    output_path: Path,
    seed: int,
    sample_classes: int,
    samples_per_class: int,
) -> None:
    rng = random.Random(seed)
    folders = class_dirs(image_root)
    if not folders:
        raise RuntimeError(f"No class folders found in: {image_root}")

    chosen_folders = folders[:]
    rng.shuffle(chosen_folders)
    chosen_folders = chosen_folders[: min(sample_classes, len(chosen_folders))]

    rows = len(chosen_folders)
    cols = samples_per_class

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 2.8))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = np.array([axes])
    elif cols == 1:
        axes = np.array([[ax] for ax in axes])

    for r, folder in enumerate(chosen_folders):
        images = list_images(folder)
        if not images:
            continue
        chosen_images = images[:]
        rng.shuffle(chosen_images)
        chosen_images = chosen_images[: min(samples_per_class, len(chosen_images))]

        class_name = human_class_name(folder.name)
        for c in range(cols):
            ax = axes[r][c]
            ax.axis("off")
            if c < len(chosen_images):
                try:
                    with Image.open(chosen_images[c]) as img:
                        ax.imshow(img.convert("RGB"))
                except Exception:
                    pass
            if c == 0:
                ax.set_title(class_name, fontsize=10, loc="left")

    fig.suptitle("Random Samples Across Classes", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_size_distribution_plot(size_df: pd.DataFrame, output_path: Path) -> None:
    if size_df.empty:
        raise RuntimeError("No valid images found for size distribution plot.")

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.2)

    ax_scatter = fig.add_subplot(gs[0, :])
    ax_w = fig.add_subplot(gs[1, 0])
    ax_h = fig.add_subplot(gs[1, 1])

    ax_scatter.scatter(size_df["width"], size_df["height"], s=5, alpha=0.25, color="#045a8d")
    ax_scatter.set_xlabel("Width (px)")
    ax_scatter.set_ylabel("Height (px)")
    ax_scatter.set_title("Width vs Height Scatter")

    ax_w.hist(size_df["width"], bins=50, color="#2ca25f", alpha=0.85)
    ax_w.set_title("Width Distribution")
    ax_w.set_xlabel("Width (px)")
    ax_w.set_ylabel("Frequency")

    ax_h.hist(size_df["height"], bins=50, color="#de2d26", alpha=0.85)
    ax_h.set_title("Height Distribution")
    ax_h.set_xlabel("Height (px)")
    ax_h.set_ylabel("Frequency")

    fig.suptitle(
        "Image Size Distribution | "
        f"W(p50/p90/p95)=({np.percentile(size_df['width'], 50):.0f}/{np.percentile(size_df['width'], 90):.0f}/{np.percentile(size_df['width'], 95):.0f}), "
        f"H(p50/p90/p95)=({np.percentile(size_df['height'], 50):.0f}/{np.percentile(size_df['height'], 90):.0f}/{np.percentile(size_df['height'], 95):.0f})",
        fontsize=12,
    )

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_split_distribution_plot(split_df: pd.DataFrame | None, output_path: Path) -> None:
    if split_df is None or split_df.empty:
        return

    totals = split_df["is_train"].value_counts()
    train_total = int(totals.get(1, 0))
    test_total = int(totals.get(0, 0))

    per_class = split_df.groupby(["class_id", "is_train"]).size().unstack(fill_value=0)
    train_by_class = per_class.get(1, pd.Series(0, index=per_class.index))
    test_by_class = per_class.get(0, pd.Series(0, index=per_class.index))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(["Train", "Test"], [train_total, test_total], color=["#1f78b4", "#e31a1c"])
    axes[0].set_title("Official Train/Test Split Totals")
    axes[0].set_ylabel("Number of Images")

    axes[1].plot(per_class.index, train_by_class.values, label="Train per class", color="#1f78b4")
    axes[1].plot(per_class.index, test_by_class.values, label="Test per class", color="#e31a1c")
    axes[1].set_title("Per-Class Split Distribution")
    axes[1].set_xlabel("Class ID")
    axes[1].set_ylabel("Samples")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_aspect_ratio_plot(size_df: pd.DataFrame, output_path: Path) -> None:
    aspect = size_df["width"] / np.maximum(size_df["height"], 1)
    orientation = np.where(size_df["width"] > size_df["height"], "landscape", np.where(size_df["width"] < size_df["height"], "portrait", "square"))
    orient_counts = pd.Series(orientation).value_counts()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(aspect, bins=50, color="#6a3d9a", alpha=0.85)
    axes[0].set_title("Aspect Ratio Distribution (W/H)")
    axes[0].set_xlabel("Aspect Ratio")
    axes[0].set_ylabel("Frequency")

    labels = ["landscape", "portrait", "square"]
    values = [int(orient_counts.get(k, 0)) for k in labels]
    axes[1].bar(labels, values, color=["#33a02c", "#ff7f00", "#b15928"])
    axes[1].set_title("Orientation Counts")
    axes[1].set_ylabel("Number of Images")

    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_bbox_coverage_plot(bbox_df: pd.DataFrame | None, output_path: Path) -> None:
    if bbox_df is None or bbox_df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(bbox_df["bbox_ratio"], bins=50, color="#fb9a99", alpha=0.9)
    axes[0].set_title("Bounding Box Coverage Ratio Distribution")
    axes[0].set_xlabel("bbox_area / image_area")
    axes[0].set_ylabel("Frequency")

    axes[1].boxplot(bbox_df["bbox_ratio"], vert=False)
    axes[1].set_title("Bounding Box Coverage Boxplot")
    axes[1].set_xlabel("bbox_area / image_area")

    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_image_quality_plot(quality_df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(quality_df["brightness_mean"], bins=50, color="#a6cee3", alpha=0.9)
    axes[0].axvline(40, color="red", linestyle="--", linewidth=1, label="very dark threshold")
    axes[0].axvline(215, color="orange", linestyle="--", linewidth=1, label="very bright threshold")
    axes[0].set_title("Brightness Distribution (Gray Mean)")
    axes[0].set_xlabel("Gray Mean")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()

    axes[1].hist(quality_df["contrast_std"], bins=50, color="#b2df8a", alpha=0.9)
    axes[1].axvline(25, color="red", linestyle="--", linewidth=1, label="low contrast threshold")
    axes[1].set_title("Contrast Distribution (Gray Std)")
    axes[1].set_xlabel("Gray Std")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_anomaly_list(anomalies: Iterable[AnomalyRecord], output_path: Path) -> None:
    anomaly_list = list(anomalies)
    with output_path.open("w", encoding="utf-8") as f:
        f.write("type\tpath\tdetail\n")
        if not anomaly_list:
            f.write("none\t-\tno anomalies detected\n")
            return
        for a in anomaly_list:
            f.write(f"{a.kind}\t{a.path}\t{a.detail}\n")


def recommend_resize(size_df: pd.DataFrame) -> int:
    p50_short = np.percentile(np.minimum(size_df["width"], size_df["height"]), 50)
    if p50_short >= 256:
        return 256
    if p50_short >= 224:
        return 224
    return 192


def compute_split_stats(split_df: pd.DataFrame | None) -> dict | None:
    if split_df is None or split_df.empty:
        return None

    totals = split_df["is_train"].value_counts()
    train_total = int(totals.get(1, 0))
    test_total = int(totals.get(0, 0))

    per_class = split_df.groupby(["class_id", "is_train"]).size().unstack(fill_value=0)
    train_by_class = per_class.get(1, pd.Series(0, index=per_class.index))
    test_by_class = per_class.get(0, pd.Series(0, index=per_class.index))

    return {
        "train_total": train_total,
        "test_total": test_total,
        "train_per_class_min": int(train_by_class.min()),
        "train_per_class_max": int(train_by_class.max()),
        "train_per_class_mean": float(train_by_class.mean()),
        "test_per_class_min": int(test_by_class.min()),
        "test_per_class_max": int(test_by_class.max()),
        "test_per_class_mean": float(test_by_class.mean()),
    }


def compute_bbox_stats(bbox_df: pd.DataFrame | None) -> dict | None:
    if bbox_df is None or bbox_df.empty:
        return None
    ratio = bbox_df["bbox_ratio"]
    return {
        "p10": float(ratio.quantile(0.10)),
        "p50": float(ratio.quantile(0.50)),
        "p90": float(ratio.quantile(0.90)),
        "mean": float(ratio.mean()),
    }


def compute_aspect_stats(size_df: pd.DataFrame) -> dict:
    aspect = size_df["width"] / np.maximum(size_df["height"], 1)
    portrait = float((size_df["height"] > size_df["width"]).mean() * 100)
    landscape = float((size_df["width"] > size_df["height"]).mean() * 100)
    square = float((size_df["width"] == size_df["height"]).mean() * 100)
    return {
        "p5": float(aspect.quantile(0.05)),
        "p50": float(aspect.quantile(0.50)),
        "p95": float(aspect.quantile(0.95)),
        "portrait_pct": portrait,
        "landscape_pct": landscape,
        "square_pct": square,
    }


def compute_quality_stats(quality_df: pd.DataFrame) -> dict:
    b = quality_df["brightness_mean"]
    c = quality_df["contrast_std"]
    return {
        "brightness_mean": float(b.mean()),
        "brightness_p5": float(b.quantile(0.05)),
        "brightness_p50": float(b.quantile(0.50)),
        "brightness_p95": float(b.quantile(0.95)),
        "contrast_mean": float(c.mean()),
        "contrast_p5": float(c.quantile(0.05)),
        "contrast_p50": float(c.quantile(0.50)),
        "contrast_p95": float(c.quantile(0.95)),
        "low_contrast_pct": float((c < 25).mean() * 100),
        "very_dark_pct": float((b < 40).mean() * 100),
        "very_bright_pct": float((b > 215).mean() * 100),
    }


def anomaly_counts(anomalies: Iterable[AnomalyRecord]) -> dict:
    counts: dict[str, int] = {}
    for a in anomalies:
        counts[a.kind] = counts.get(a.kind, 0) + 1
    return counts


def fmt_rgb(values: np.ndarray) -> str:
    return f"[{values[0]:.4f}, {values[1]:.4f}, {values[2]:.4f}]"


def write_dataset_profile(
    output_path: Path,
    image_root: Path,
    category_df: pd.DataFrame,
    size_df: pd.DataFrame,
    quality_df: pd.DataFrame,
    anomalies: List[AnomalyRecord],
    rgb_mean: np.ndarray,
    rgb_std: np.ndarray,
    aspect_stats: dict,
    quality_stats: dict,
    split_stats: dict | None,
    bbox_stats: dict | None,
    missing_annotations: List[str],
) -> None:
    counts = anomaly_counts(anomalies)
    top5 = category_df.nlargest(5, "count")[["class_id", "class_name", "count"]]
    bottom5 = category_df.nsmallest(5, "count")[["class_id", "class_name", "count"]]

    lines = [
        "# Dataset Profile (Enhanced EDA)",
        "",
        "## 1. Overview",
        f"- Image root: `{image_root}`",
        f"- Number of classes: **{len(category_df)}**",
        f"- Total images: **{int(category_df['count'].sum())}**",
        f"- Class count min/max/mean: {int(category_df['count'].min())}/{int(category_df['count'].max())}/{float(category_df['count'].mean()):.2f}",
        f"- Imbalance ratio (max/min): **{float(category_df['count'].max()/max(category_df['count'].min(),1)):.2f}**",
        "",
        "## 2. Top and Bottom Classes",
        "- Bottom 5 classes:",
    ]

    for _, row in bottom5.iterrows():
        lines.append(f"  - {int(row['class_id']):03d} {row['class_name']}: {int(row['count'])}")

    lines.append("- Top 5 classes:")
    for _, row in top5.iterrows():
        lines.append(f"  - {int(row['class_id']):03d} {row['class_name']}: {int(row['count'])}")

    lines.extend(
        [
            "",
            "## 3. Size and Aspect",
            f"- Width p50/p90/p95: {size_df['width'].quantile(0.50):.0f}/{size_df['width'].quantile(0.90):.0f}/{size_df['width'].quantile(0.95):.0f}",
            f"- Height p50/p90/p95: {size_df['height'].quantile(0.50):.0f}/{size_df['height'].quantile(0.90):.0f}/{size_df['height'].quantile(0.95):.0f}",
            f"- Aspect ratio p5/p50/p95: {aspect_stats['p5']:.3f}/{aspect_stats['p50']:.3f}/{aspect_stats['p95']:.3f}",
            f"- Orientation (landscape/portrait/square): {aspect_stats['landscape_pct']:.2f}%/{aspect_stats['portrait_pct']:.2f}%/{aspect_stats['square_pct']:.2f}%",
            "",
            "## 4. Image Quality and Normalize",
            f"- Brightness mean: {quality_stats['brightness_mean']:.2f}",
            f"- Brightness p5/p50/p95: {quality_stats['brightness_p5']:.2f}/{quality_stats['brightness_p50']:.2f}/{quality_stats['brightness_p95']:.2f}",
            f"- Contrast(std) mean: {quality_stats['contrast_mean']:.2f}",
            f"- Contrast(std) p5/p50/p95: {quality_stats['contrast_p5']:.2f}/{quality_stats['contrast_p50']:.2f}/{quality_stats['contrast_p95']:.2f}",
            f"- Low contrast ratio (std<25): {quality_stats['low_contrast_pct']:.2f}%",
            f"- Very dark ratio (brightness<40): {quality_stats['very_dark_pct']:.2f}%",
            f"- Very bright ratio (brightness>215): {quality_stats['very_bright_pct']:.2f}%",
            f"- RGB mean for Normalize: {fmt_rgb(rgb_mean)}",
            f"- RGB std for Normalize: {fmt_rgb(rgb_std)}",
            "",
            "## 5. Bounding Box Coverage",
        ]
    )

    if bbox_stats is not None:
        lines.extend(
            [
                f"- bbox ratio p10/p50/p90: {bbox_stats['p10']:.3f}/{bbox_stats['p50']:.3f}/{bbox_stats['p90']:.3f}",
                f"- bbox ratio mean: {bbox_stats['mean']:.3f}",
                "- Interpretation: median bbox coverage around one-third indicates target bird often occupies limited area.",
            ]
        )
    else:
        lines.append("- Not available (missing annotation files or merge failed).")

    lines.extend(["", "## 6. Split Statistics"])
    if split_stats is not None:
        lines.extend(
            [
                f"- Official split total: train={split_stats['train_total']}, test={split_stats['test_total']}",
                f"- Train per-class min/max/mean: {split_stats['train_per_class_min']}/{split_stats['train_per_class_max']}/{split_stats['train_per_class_mean']:.2f}",
                f"- Test per-class min/max/mean: {split_stats['test_per_class_min']}/{split_stats['test_per_class_max']}/{split_stats['test_per_class_mean']:.2f}",
            ]
        )
    else:
        lines.append("- Not available (missing split annotation).")

    lines.extend(
        [
            "",
            "## 7. Anomaly Check",
            f"- Corrupted images: {counts.get('corrupted', 0)}",
            f"- All-black images: {counts.get('all_black', 0)}",
            f"- Too-small images: {counts.get('too_small', 0)}",
            "",
            "## 8. Notes",
            "- Recommended preprocessing: Resize(256) + RandomCrop(224) with Normalize(mean, std) above.",
            "- Keep anomaly filter hook in dataloader even if current anomaly count is low.",
        ]
    )

    if missing_annotations:
        lines.append(f"- Missing annotation files: {', '.join(sorted(set(missing_annotations)))}")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_summary(
    output_path: Path,
    image_root: Path,
    category_df: pd.DataFrame,
    size_df: pd.DataFrame,
    anomalies: List[AnomalyRecord],
    rgb_mean: np.ndarray,
    rgb_std: np.ndarray,
    aspect_stats: dict,
    quality_stats: dict,
    split_stats: dict | None,
    bbox_stats: dict | None,
    missing_annotations: List[str],
) -> None:
    total_images = int(category_df["count"].sum())
    class_num = int(category_df.shape[0])
    min_count = int(category_df["count"].min())
    max_count = int(category_df["count"].max())
    ratio = max_count / max(min_count, 1)
    mean_count = float(category_df["count"].mean())
    resize_target = recommend_resize(size_df)

    counts = anomaly_counts(anomalies)

    lines = [
        "# EDA Summary",
        "",
        "## 1. Dataset Overview",
        f"- Image root: `{image_root}`",
        f"- Number of classes: **{class_num}**",
        f"- Total images: **{total_images}**",
        f"- Per-class samples: min={min_count}, max={max_count}, mean={mean_count:.2f}",
        f"- Imbalance ratio (max/min): **{ratio:.2f}**",
        "",
        "## 2. Size and Image Profile",
        f"- Width p50/p90/p95: {size_df['width'].quantile(0.50):.0f}/{size_df['width'].quantile(0.90):.0f}/{size_df['width'].quantile(0.95):.0f}",
        f"- Height p50/p90/p95: {size_df['height'].quantile(0.50):.0f}/{size_df['height'].quantile(0.90):.0f}/{size_df['height'].quantile(0.95):.0f}",
        f"- Aspect ratio p5/p50/p95: {aspect_stats['p5']:.3f}/{aspect_stats['p50']:.3f}/{aspect_stats['p95']:.3f}",
        f"- Orientation (landscape/portrait/square): {aspect_stats['landscape_pct']:.2f}%/{aspect_stats['portrait_pct']:.2f}%/{aspect_stats['square_pct']:.2f}%",
        f"- Suggested resize (short side): **{resize_target}**, then crop/resize to model input",
        "",
        "## 3. Quality and Normalize",
        f"- Brightness mean (gray): {quality_stats['brightness_mean']:.2f}",
        f"- Contrast mean (gray std): {quality_stats['contrast_mean']:.2f}",
        f"- Low-contrast ratio (std<25): {quality_stats['low_contrast_pct']:.2f}%",
        f"- Normalize mean: `{fmt_rgb(rgb_mean)}`",
        f"- Normalize std: `{fmt_rgb(rgb_std)}`",
        "",
        "## 4. Annotation-Derived Statistics",
    ]

    if split_stats is not None:
        lines.append(
            f"- Official split total: train={split_stats['train_total']}, test={split_stats['test_total']}"
        )
    else:
        lines.append("- Official split statistics: not available")

    if bbox_stats is not None:
        lines.append(
            f"- BBox coverage ratio p10/p50/p90: {bbox_stats['p10']:.3f}/{bbox_stats['p50']:.3f}/{bbox_stats['p90']:.3f}, mean={bbox_stats['mean']:.3f}"
        )
    else:
        lines.append("- BBox coverage statistics: not available")

    lines.extend(
        [
            "",
            "## 5. Anomaly Detection",
            f"- Corrupted images: {counts.get('corrupted', 0)}",
            f"- All-black images: {counts.get('all_black', 0)}",
            f"- Too-small images: {counts.get('too_small', 0)}",
            "- Full anomaly list saved in `corrupted_images.txt`",
            "",
            "## 6. Notes for Preprocessing/Training",
            "- Prefer `Resize(256) + RandomCrop(224)` with the above Normalize parameters.",
            "- Keep anomaly filtering hooks in DataLoader.",
            "- If class imbalance grows after custom split, use weighted sampler or class-balanced loss.",
            "- BBox median coverage around one-third supports random crop + augmentation strategy.",
            "- Model input contract: `(B, 3, 224, 224)`.",
            "- Full enhanced metrics are in `dataset_profile.md`.",
        ]
    )

    if missing_annotations:
        lines.append(f"- Missing annotation files detected: {', '.join(sorted(set(missing_annotations)))}")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    image_root = args.image_root
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if not image_root.exists():
        raise FileNotFoundError(f"Image root does not exist: {image_root}")

    category_df = analyze_category_distribution(image_root)
    category_df.to_csv(output_dir / "category_counts.csv", index=False)
    save_category_distribution_plot(category_df, output_dir / "category_distribution.png")
    save_top_bottom_distribution_plot(category_df, output_dir / "top_bottom_class_distribution.png")

    save_sample_images_plot(
        image_root=image_root,
        output_path=output_dir / "sample_images.png",
        seed=args.seed,
        sample_classes=args.sample_classes,
        samples_per_class=args.samples_per_class,
    )

    scan = scan_images(
        image_root=image_root,
        small_threshold=args.small_threshold,
        black_threshold=args.black_threshold,
    )
    if scan.size_df.empty:
        raise RuntimeError("No valid images found. Cannot complete EDA.")

    scan.size_df.to_csv(output_dir / "image_sizes.csv", index=False)
    scan.quality_df.to_csv(output_dir / "image_quality.csv", index=False)

    save_size_distribution_plot(scan.size_df, output_dir / "image_size_distribution.png")
    save_aspect_ratio_plot(scan.size_df, output_dir / "aspect_ratio_distribution.png")
    save_image_quality_plot(scan.quality_df, output_dir / "image_quality_distribution.png")
    save_anomaly_list(scan.anomalies, output_dir / "corrupted_images.txt")

    metadata = load_official_metadata(image_root, scan.size_df)
    split_df = metadata["split_df"]
    bbox_df = metadata["bbox_df"]
    missing_annotations = metadata["missing"]

    if split_df is not None:
        split_df.to_csv(output_dir / "official_split_records.csv", index=False)
    if bbox_df is not None:
        bbox_df.to_csv(output_dir / "bbox_coverage_records.csv", index=False)

    save_split_distribution_plot(split_df, output_dir / "split_distribution.png")
    save_bbox_coverage_plot(bbox_df, output_dir / "bbox_coverage_distribution.png")

    aspect_stats = compute_aspect_stats(scan.size_df)
    quality_stats = compute_quality_stats(scan.quality_df)
    split_stats = compute_split_stats(split_df)
    bbox_stats = compute_bbox_stats(bbox_df)

    write_dataset_profile(
        output_path=output_dir / "dataset_profile.md",
        image_root=image_root,
        category_df=category_df,
        size_df=scan.size_df,
        quality_df=scan.quality_df,
        anomalies=scan.anomalies,
        rgb_mean=scan.rgb_mean,
        rgb_std=scan.rgb_std,
        aspect_stats=aspect_stats,
        quality_stats=quality_stats,
        split_stats=split_stats,
        bbox_stats=bbox_stats,
        missing_annotations=missing_annotations,
    )

    write_summary(
        output_path=output_dir / "eda_summary.md",
        image_root=image_root,
        category_df=category_df,
        size_df=scan.size_df,
        anomalies=scan.anomalies,
        rgb_mean=scan.rgb_mean,
        rgb_std=scan.rgb_std,
        aspect_stats=aspect_stats,
        quality_stats=quality_stats,
        split_stats=split_stats,
        bbox_stats=bbox_stats,
        missing_annotations=missing_annotations,
    )

    print("EDA completed. Outputs generated in:", output_dir)


if __name__ == "__main__":
    main()
