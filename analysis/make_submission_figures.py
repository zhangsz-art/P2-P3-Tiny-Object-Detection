"""Draw the paper figures at their physical manuscript width."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

mpl.use("Agg")
import matplotlib.pyplot as plt

from audit_panel_alignment import require_matplotlib_panel_alignment

ROOT = Path(__file__).resolve().parent

from build_paired_stats import (
    BASE_STEPS, BUCKETS, ERRORS, METRIC_NAMES, METRICS, MODELS, SPLITS, VIEWS,
    load_evidence, model_values,
)

FIG_WIDTH_MM = 163.068
WIDTH = FIG_WIDTH_MM / 25.4
INK = "#222831"
DARK = "#56636C"
MUTED = "#647179"
GRID = "#DDE2E5"
TEAL = "#137570"
BLUE = "#3C5F92"
AMBER = "#995C14"
WARM = "#FCF2DF"
COOL = "#E5F1EF"
SLATE = "#EDF1F7"
NEUTRAL = "#F3F5F6"
VIEW_STYLES = {
    "640": (TEAL, "o", "-"),
    "1280": (BLUE, "s", "--"),
    "1280+TTA": (AMBER, "^", ":"),
}


def configure() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": DARK,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.65,
        "xtick.color": DARK,
        "ytick.color": DARK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def export(fig, output: Path, name: str, panels: dict | None = None) -> None:
    fig.canvas.draw()
    if panels:
        require_matplotlib_panel_alignment(
            fig, panel_ids=panels, json_out=output / f"{name}.alignment.json",
            require_panel_labels=True, strict=True,
        )
    mpl.rcParams["ps.fonttype"] = 42
    fig.savefig(output / f"{name}.eps")
    fig.savefig(output / f"{name}.pdf")
    fig.savefig(output / f"{name}.svg")
    fig.savefig(output / f"{name}.png", dpi=720)
    fig.savefig(output / f"{name}.tiff", dpi=720, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def label(ax, letter: str, title: str) -> None:
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-13, 5),
                textcoords="offset points", fontsize=10, fontweight="bold", va="bottom")
    ax.set_title(title, loc="left", fontweight="bold", pad=5)


def diagram_node(ax, x, y, w, h, text, *, fill=NEUTRAL, edge=DARK) -> None:
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.002,rounding_size=0.015",
        linewidth=0.75, edgecolor=edge, facecolor=fill, zorder=2,
    ))
    ax.text(x, y, text, ha="center", va="center", fontsize=8.25, linespacing=1.22, zorder=3)


def arrow(ax, start, end, *, color=DARK, connection="arc3", dashed=False) -> None:
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=8, linewidth=1.15,
        color=color, linestyle="--" if dashed else "-", connectionstyle=connection,
        shrinkA=1, shrinkB=1, zorder=1,
    ))


def routing(output: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 2.80), gridspec_kw={"hspace": 0.34})
    fig.subplots_adjust(left=0.047, right=0.982, bottom=0.036, top=0.91)
    for ax, letter, title in zip(axes, ("a", "b"), ("Bare stride-4 branch (E1)", "Bidirectional routing (E2)")):
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_axis_off()
        label(ax, letter, title)
        ax.text(0.006, 0.74, "Stride 4", ha="left", va="center", color=MUTED)
        ax.text(0.006, 0.24, "Stride 8", ha="left", va="center", color=MUTED)
        points = [
            (0.213, 0.74, "Backbone B₂", NEUTRAL, DARK),
            (0.435, 0.74, "Initial P₂⁰", COOL, TEAL),
            (0.213, 0.24, "Top-down P₃ᵛ", SLATE, BLUE),
        ]
        arrow(ax, (0.295, 0.74), (0.352, 0.74), color=TEAL)
        arrow(ax, (0.275, 0.35), (0.375, 0.63), color=BLUE)
        if letter == "a":
            points.extend(((0.866, 0.74, "P₂ prediction", COOL, TEAL), (0.866, 0.24, "P₃ prediction", SLATE, BLUE)))
            arrow(ax, (0.517, 0.74), (0.783, 0.74), color=TEAL)
            arrow(ax, (0.295, 0.24), (0.783, 0.24), color=BLUE)
        else:
            points.extend(((0.650, 0.24, "Enhanced P₃ʳ", SLATE, BLUE), (0.866, 0.74, "P₂ʳ prediction", COOL, TEAL),
                           (0.866, 0.24, "P₃ prediction", SLATE, BLUE)))
            arrow(ax, (0.295, 0.24), (0.566, 0.24), color=BLUE)
            arrow(ax, (0.490, 0.62), (0.586, 0.35), color=TEAL)
            arrow(ax, (0.714, 0.35), (0.804, 0.63), color=BLUE)
            arrow(ax, (0.517, 0.74), (0.783, 0.74), color=TEAL)
            arrow(ax, (0.732, 0.24), (0.783, 0.24), color=BLUE)
            ax.text(0.557, 0.50, "Down", color=TEAL, va="center")
            ax.text(0.798, 0.49, "Up", color=BLUE, va="center")
        for x, y, text, fill, color in points:
            diagram_node(ax, x, y, 0.164, 0.23, text, fill=fill, edge=color)
    export(fig, output, "Fig1", dict(zip(axes, ("a", "b"))))


def adapter(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(WIDTH, 3.3))
    fig.subplots_adjust(left=0.014, right=0.986, top=0.98, bottom=0.03)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    ax.text(0.025, 0.955, "Cross-scale context", fontweight="bold", fontsize=9, va="top")
    ax.text(0.025, 0.37, "Fine-level calibration", fontweight="bold", fontsize=9, va="top")
    ax.axhline(0.435, xmin=0.025, xmax=0.975, color=GRID, linewidth=0.75)
    nodes = [
        (0.083, 0.81, 0.115, 0.116, "B₃ · s8", SLATE, BLUE),
        (0.083, 0.665, 0.115, 0.116, "B₄ · s16", SLATE, BLUE),
        (0.083, 0.52, 0.115, 0.116, "C₅ · s32", SLATE, BLUE),
        (0.279, 0.665, 0.198, 0.235, "16 channels each\nAlign at stride 16\nMix to 32 channels", NEUTRAL, DARK),
        (0.54, 0.665, 0.216, 0.235, "16 adaptive anchors\n4 × 4 pooled values\nSemantic map S", COOL, TEAL),
        (0.833, 0.773, 0.275, 0.132, "ΔC₅  ·  After SPPF\nBefore attention block", WARM, AMBER),
        (0.833, 0.553, 0.275, 0.132, "ΔP₃  ·  Top-down node\nBefore ring fusion", WARM, AMBER),
        (0.083, 0.192, 0.115, 0.126, "B₂ · s4", COOL, TEAL),
        (0.279, 0.192, 0.198, 0.126, "Depthwise detail R₂", COOL, TEAL),
        (0.54, 0.192, 0.216, 0.126, "S₂ + G₂ ⊙ R₂", COOL, TEAL),
        (0.833, 0.192, 0.275, 0.126, "ΔP₂  ·  Final ring feature", WARM, AMBER),
    ]
    for x, y, w, h, text, fill, edge in nodes:
        diagram_node(ax, x, y, w, h, text, fill=fill, edge=edge)
    for y, end_y in ((0.81, 0.735), (0.665, 0.665), (0.52, 0.595)):
        arrow(ax, (0.143, y), (0.179, end_y), color=BLUE)
    arrow(ax, (0.379, 0.665), (0.431, 0.665))
    arrow(ax, (0.65, 0.733), (0.695, 0.773), color=AMBER)
    arrow(ax, (0.65, 0.597), (0.695, 0.553), color=AMBER)
    arrow(ax, (0.54, 0.546), (0.54, 0.256), color=TEAL)
    ax.text(0.557, 0.338, "Bilinear upsampling to S₂", fontsize=8.0, color=TEAL, va="center")
    arrow(ax, (0.142, 0.192), (0.178, 0.192), color=TEAL)
    arrow(ax, (0.379, 0.192), (0.43, 0.192), color=TEAL)
    arrow(ax, (0.65, 0.192), (0.695, 0.192), color=AMBER)
    ax.text(0.698, 0.078, "ΔC₅, ΔP₃, ΔP₂ start at zero", color=MUTED, fontsize=8.0)
    export(fig, output, "Fig2")


def plot_values(ax, values, y, color, marker) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    center = values.mean()
    spread = values.std(ddof=1)
    ax.scatter(values, y + np.array([-0.048, 0, 0.048]), s=16, facecolor="white",
               edgecolor=color, linewidth=0.8, marker=marker, zorder=3)
    ax.errorbar(center, y, xerr=spread, fmt=marker, markersize=4.2, color=color,
                capsize=2, elinewidth=1, zorder=4)
    return min(center - spread, *values), max(center + spread, *values)


def setup_effect_axis(ax, *, pad=0.1) -> None:
    ax.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
    ax.grid(axis="x", color=GRID, linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.margins(y=pad)


def xlimits(bounds, pad=0.13) -> tuple[float, float]:
    low, high = min(0, *bounds), max(0, *bounds)
    margin = max(0.1, (high - low) * pad)
    return low - margin, high + margin


def view_legend(ax, views=VIEWS, **settings) -> None:
    handles = [
        Line2D([], [], color=color, marker=marker, linestyle=linestyle, markersize=4, label=view)
        for view, (color, marker, linestyle) in VIEW_STYLES.items() if view in views
    ]
    ax.legend(handles=handles, ncol=len(handles), columnspacing=1.18, handlelength=1.8, **settings)


def results(evidence: dict, output: Path) -> None:
    data = evidence["main"]
    models = MODELS if evidence["e4_ready"] else MODELS[:-1]
    contrasts = BASE_STEPS + (("E3", "E4"),) if evidence["e4_ready"] else BASE_STEPS
    fig = plt.figure(figsize=(WIDTH, 4.05))
    grid = fig.add_gridspec(2, 2, height_ratios=(1.02, 1.15), hspace=0.54, wspace=0.39)
    top = fig.add_subplot(grid[0, :])
    val = fig.add_subplot(grid[1, 0])
    test = fig.add_subplot(grid[1, 1])
    fig.subplots_adjust(left=0.137, right=0.978, top=0.897, bottom=0.106)
    label(top, "a", "VisDrone validation")
    view_shift = (-0.12, 0, 0.12)
    for shift, (view, (color, marker, linestyle)) in zip(view_shift, VIEW_STYLES.items()):
        frame = data[data["split"].eq("val") & data["view"].eq(view)]
        points = [model_values(frame, model, "mAP50_95").mul(100).to_numpy() for model in models]
        positions = np.arange(len(models)) + shift
        for x, values in zip(positions, points):
            top.scatter(x + np.array([-0.045, 0, 0.045]), values, s=12, marker=marker,
                        facecolors="white", edgecolors=color, alpha=0.68, linewidth=0.7, zorder=3)
        top.errorbar(positions, np.mean(points, axis=1), yerr=np.std(points, ddof=1, axis=1),
                      color=color, marker=marker, linestyle=linestyle,
                      linewidth=1.2, markersize=4.3, capsize=2, zorder=4)
    top.set(xticks=np.arange(len(models)), xticklabels=models, ylabel="mAP50–95 (%)")
    top.grid(axis="y", color=GRID, linewidth=0.55)
    top.set_axisbelow(True)
    view_legend(top, loc="lower right", bbox_to_anchor=(1.0, 1.04), borderaxespad=0)

    bounds = []
    for ax, letter, split, title in zip((val, test), ("b", "c"), SPLITS, ("Validation contrasts", "Test-dev contrasts")):
        label(ax, letter, title)
        split_rows = data[data["split"].eq(split)]
        for index, (first, second) in enumerate(contrasts):
            for offset, (view, (color, marker, _)) in zip((-0.24, 0, 0.24), VIEW_STYLES.items()):
                frame = split_rows[split_rows["view"].eq(view)]
                differences = model_values(frame, second, "mAP50_95") - model_values(frame, first, "mAP50_95")
                bounds.extend(plot_values(ax, differences * 100, index + offset, color, marker))
        ax.set(yticks=np.arange(len(contrasts)),
               yticklabels=[f"{second}−{first}" for first, second in contrasts],
               ylim=(len(contrasts) - 0.5, -0.5), xlabel="Δ mAP50–95 (points)")
        setup_effect_axis(ax)
    for ax in (val, test):
        ax.set_xlim(xlimits(bounds))
    export(fig, output, "Fig3", {top: "a", val: "b", test: "c"})


def diagnostics(evidence: dict, output: Path) -> None:
    sizes = evidence["size"]
    errors = evidence["error"]
    transfer = evidence["uavdt"]
    fig = plt.figure(figsize=(WIDTH, 5.18 if transfer is not None else 2.82))
    grid = fig.add_gridspec(2 if transfer is not None else 1, 2, hspace=0.62, wspace=0.43)
    size_axis = fig.add_subplot(grid[0, 0])
    error_axis = fig.add_subplot(grid[0, 1])
    fig.subplots_adjust(left=0.17, right=0.976, top=0.89, bottom=0.10 if transfer is not None else 0.21)
    label(size_axis, "a", "VisDrone recall by size")
    label(error_axis, "b", "Detection errors at 1280")
    size_bounds, error_bounds = [], []
    for view, offset in zip((640, 1280), (-0.15, 0.15)):
        color, marker, _ = VIEW_STYLES[str(view)]
        for index, bucket in enumerate(BUCKETS):
            group = sizes[sizes["imgsz"].eq(view) & sizes["bucket"].eq(bucket)]
            paired = model_values(group, "E4", "recall") - model_values(group, "E3", "recall")
            if paired.notna().all():
                size_bounds.extend(plot_values(size_axis, paired * 100, index + offset, color, marker))
            else:
                size_axis.text(0, index + offset, "No boxes", ha="center", va="center", color=MUTED)
    error_group = errors[errors["imgsz"].eq(1280)]
    error_styles = (("E0", "E1", AMBER, "^"), ("E1", "E2", BLUE, "s"))
    for offset, (before, after, color, marker) in zip((-0.15, 0.15), error_styles):
        reference = model_values(error_group, before, "ground_truth")
        for index, kind in enumerate(ERRORS):
            paired = model_values(error_group, after, kind) - model_values(error_group, before, kind)
            error_bounds.extend(plot_values(error_axis, paired / reference * 100, index + offset, color, marker))
    size_axis.set(yticks=np.arange(len(BUCKETS)), yticklabels=[b.replace("-", "–") for b in BUCKETS],
                  ylim=(len(BUCKETS) - 0.46, -0.52), xlim=xlimits(size_bounds),
                  xlabel="Δ recall (points)")
    error_axis.set(yticks=np.arange(len(ERRORS)), yticklabels=["Localization", "Duplicate", "Background", "Missed"],
                   ylim=(len(ERRORS) - 0.46, -0.52), xlim=xlimits(error_bounds),
                   xlabel="Δ errors per 100 boxes")
    view_legend(size_axis, ("640", "1280"), loc="lower right", bbox_to_anchor=(1, 1.13), borderaxespad=0)
    error_axis.legend(handles=[
        Line2D([], [], marker=marker, markersize=5, color=color, label=f"{after}−{before}")
        for before, after, color, marker in error_styles
    ], loc="lower right", bbox_to_anchor=(1, 1.13), ncol=2, borderaxespad=0)
    setup_effect_axis(size_axis)
    setup_effect_axis(error_axis)
    axes = {size_axis: "a", error_axis: "b"}
    if transfer is not None:
        ax = fig.add_subplot(grid[1, :])
        label(ax, "c", "UAVDT vehicle transfer")
        groups = [(split, size) for split in ("val", "test") for size in (640, 1280)]
        bounds = []
        for index, (split, view) in enumerate(groups):
            group = transfer[transfer["split"].eq(split) & transfer["imgsz"].eq(view)]
            for offset, metric, color, marker in zip((-0.16, 0.16), METRICS, (BLUE, TEAL), ("s", "o")):
                difference = model_values(group, "E4", metric) - model_values(group, "E3", metric)
                bounds.extend(plot_values(ax, difference * 100, index + offset, color, marker))
        ax.set(yticks=np.arange(len(groups)), yticklabels=[f"{s.capitalize()} · {v}" for s, v in groups],
               ylim=(len(groups) - 0.48, -0.52), xlim=xlimits(bounds), xlabel="Δ average precision (points)")
        setup_effect_axis(ax)
        ax.legend(handles=[
            Line2D([], [], marker=marker, linestyle="", markersize=5, color=color, label=METRIC_NAMES[metric].replace("mAP", "AP"))
            for metric, color, marker in zip(METRICS, (BLUE, TEAL), ("s", "o"))
        ], loc="lower right", bbox_to_anchor=(1, 1.04), ncol=2, borderaxespad=0)
        axes[ax] = "c"
    export(fig, output, "Fig4", axes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures_revised")
    parser.add_argument("--require-final", action="store_true")
    args = parser.parse_args()
    evidence = load_evidence(args.data_dir, require_final=args.require_final)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure()
    routing(args.output_dir)
    adapter(args.output_dir)
    results(evidence, args.output_dir)
    if evidence["size"] is not None and evidence["error"] is not None:
        diagnostics(evidence, args.output_dir)
    (args.output_dir / "evidence_status.json").write_text(
        json.dumps({"pending": evidence["missing"]}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
