#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

# Design size in inches. Final size in LaTeX is ~1.6in (0.25\linewidth),
# so everything is scaled by ~1.6 / FIG_SIZE. Lower FIG_SIZE = relatively bigger text.
FIG_SIZE = 4.5


def set_publication_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.weight": "bold",
        "font.size": 22,

        "axes.labelsize": 15,
        "axes.labelweight": "bold",
        "axes.titlesize": 28,
        "axes.titleweight": "bold",
        "axes.linewidth": 2.5,

        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "xtick.major.width": 2.5,
        "ytick.major.width": 2.5,
        "xtick.major.size": 8,
        "ytick.major.size": 8,
        "xtick.major.pad": 5,
        "ytick.major.pad": 5,

        "lines.linewidth": 4.0,
        "lines.markersize": 12,

        "mathtext.fontset": "dejavusans",
        "mathtext.default": "bf",

        "legend.fontsize": 12,
        "legend.frameon": False,
        "legend.handlelength": 1.2,
        "legend.labelspacing": 0.3,
        "legend.borderaxespad": 0.2,

        "axes.grid": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",

        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def style_axes(ax, xlocator=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out")
    ax.grid(axis="y", alpha=0.25, linewidth=1.5)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    if xlocator:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight("normal")


def save_publication_figure(fig, output_dir, name):
    fig.savefig(output_dir / f"{name}.png", dpi=600)
    fig.savefig(output_dir / f"{name}.pdf")
    fig.savefig(output_dir / f"{name}.svg")
    plt.close(fig)


def compress_boxplot_lambdas(results, tolerance=1.0):
    """Group the initial consecutive lambdas with similar median neighbors."""

    lambdas = sorted(results)

    reference = np.median([
        run["mean_neighbors"] for run in results[lambdas[0]]
    ])

    last_idx = 0

    for i, l in enumerate(lambdas[1:], start=1):
        median = np.median([
            run["mean_neighbors"] for run in results[l]
        ])

        if abs(median - reference) <= tolerance:
            last_idx = i
        else:
            break

    if last_idx == 0:
        return [
            (fr"${l:.1f}$", [l])
            for l in lambdas
        ]

    grouped = lambdas[:last_idx + 1]

    groups = [
        (f"≤{grouped[-1]:.1f}", grouped)
    ]

    groups.extend(
        (f"{l:.1f}", [l])
        for l in lambdas[last_idx + 1:]
    )

    return groups


def compress_temporal_lambdas(results, tolerance=1.0):
    """
    Group initial consecutive lambdas whose mean temporal
    trajectories remain within tolerance of lambda=0.
    """

    lambdas = sorted(results)

    reference_runs = [
        run["mean_neighbors_over_time"]
        for run in results[lambdas[0]]
    ]

    reference_length = min(map(len, reference_runs))
    reference = np.mean(
        [r[:reference_length] for r in reference_runs],
        axis=0,
    )

    last_idx = 0

    for i, l in enumerate(lambdas[1:], start=1):
        runs = [
            run["mean_neighbors_over_time"]
            for run in results[l]
        ]

        n = min(reference_length, min(map(len, runs)))

        trajectory = np.mean(
            [r[:n] for r in runs],
            axis=0,
        )

        difference = np.max(
            np.abs(trajectory - reference[:n])
        )

        if difference <= tolerance:
            last_idx = i
        else:
            break

    if last_idx == 0:
        return [
            (fr"$\lambda={l:.1f}$", [l])
            for l in lambdas
        ]

    grouped = lambdas[:last_idx + 1]

    groups = [
        (fr"$\lambda\leq{grouped[-1]:.1f}$", grouped)
    ]

    groups.extend(
        (fr"$\lambda={l:.1f}$", [l])
        for l in lambdas[last_idx + 1:]
    )

    return groups


def load_summaries(root: Path):
    results = {}

    for lambda_dir in sorted(root.glob("lambda_*")):
        if not lambda_dir.is_dir():
            continue

        try:
            lambda_value = float(lambda_dir.name.replace("lambda_", ""))
        except ValueError:
            continue

        summaries = []

        for run_dir in sorted(lambda_dir.glob("run_*")):
            summary_path = run_dir / "run_summary.npz"

            if not summary_path.exists():
                print(f"WARNING: Missing {summary_path}")
                continue

            with np.load(summary_path) as data:
                summaries.append({
                    "mean_neighbors": float(data["mean_neighbors"]),
                    "mean_neighbors_last_half": float(
                        data["mean_neighbors_last_half"]
                    ),
                    "max_neighbors": float(data["max_neighbors"]),
                    "max_population_mean": float(
                        data["max_population_mean"]
                    ),
                    "mean_neighbors_over_time":
                        data["mean_neighbors_over_time"].copy(),
                })

        if summaries:
            results[lambda_value] = summaries

    return results


def plot_boxplots(results, output_dir):
    groups = compress_boxplot_lambdas(results, tolerance=1.0)

    print("\nBoxplot compression:")
    for label, ls in groups:
        print(f"  {label}: {ls}")

    metrics = [
        ("mean_neighbors",           r"$\nu$"),
        ("mean_neighbors_last_half", r"$\nu^{half}$"),
        ("max_neighbors",            r"$\nu^{max,ind}$"),
        ("max_population_mean",      r"$\nu^{max}$"),
    ]

    for metric, ylabel in metrics:

        values = []

        for _, group_lambdas in groups:
            group_values = []

            for l in group_lambdas:
                group_values.extend(
                    run[metric] for run in results[l]
                )

            values.append(group_values)

        labels = [label for label, _ in groups]

        fig, ax = plt.subplots(figsize=(FIG_SIZE, FIG_SIZE))

        bp = ax.boxplot(
            values,
            tick_labels=labels,
            widths=0.65,
            patch_artist=True,
            showmeans=True,
            meanprops=dict(
                marker="D",
                markerfacecolor="white",
                markeredgecolor="black",
                markeredgewidth=2,
                markersize=10,
            ),
            medianprops=dict(color="black", linewidth=3.5),
            whiskerprops=dict(linewidth=2.5),
            capprops=dict(linewidth=2.5),
            flierprops=dict(
                marker="o",
                markersize=7,
                markerfacecolor="gray",
                markeredgecolor="gray",
                alpha=0.6,
            ),
        )

        for box in bp["boxes"]:
            box.set_facecolor("lightgray")
            box.set_edgecolor("black")
            box.set_linewidth(2.5)

        ax.set_xlabel(r"$\lambda$")
        ax.set_ylabel(ylabel)

        style_axes(ax, xlocator=False)

        plt.setp(
            ax.get_xticklabels(),
            rotation=45,
            ha="right",
            rotation_mode="anchor",
        )

        fig.tight_layout()
        save_publication_figure(fig, output_dir, metric)


def find_steady_state(
        mean,
        threshold_fraction=0.01,
        persistence_fraction=0.05,
        smoothing_fraction=0.01,
):
    """
    Detect the first sustained period of low temporal improvement.

    Improvement = absolute change in population mean neighbors.
    The improvement is smoothed using a short rolling window.

    Steady state is reached when the smoothed improvement stays
    below threshold_fraction * maximum improvement for at least
    persistence_fraction of the simulation.
    """

    n_steps = len(mean)

    if n_steps < 2:
        return None

    improvements = np.abs(np.diff(mean))

    smooth_window = 100

    kernel = np.ones(smooth_window) / smooth_window
    smoothed = np.convolve(improvements, kernel, mode="valid")

    max_improvement = smoothed.max()

    if max_improvement <= 0:
        return None

    threshold = threshold_fraction * max_improvement

    persistence = max(
        1,
        int(np.ceil(persistence_fraction * n_steps))
    )

    below_threshold = smoothed < threshold

    for i in range(len(below_threshold) - persistence + 1):
        if np.all(below_threshold[i:i + persistence]):
            return i + smooth_window

    return None


def plot_temporal_evolution(results, output_dir):
    groups = compress_temporal_lambdas(results, tolerance=1.0)

    print("\nTemporal plot compression:")
    for label, ls in groups:
        print(f"  {label}: {ls}")

    fig, ax = plt.subplots(figsize=(FIG_SIZE, FIG_SIZE))

    steady_state_found = False

    for label, group_lambdas in groups:

        runs = []

        for l in group_lambdas:
            runs.extend([
                run["mean_neighbors_over_time"]
                for run in results[l]
            ])

        min_steps = min(map(len, runs))
        runs = np.array([r[:min_steps] for r in runs])

        mean = runs.mean(axis=0)
        std = runs.std(axis=0)

        time = np.arange(min_steps)

        line, = ax.plot(
            time,
            mean,
            linewidth=4.0,
            label=label,
        )

        ax.fill_between(
            time,
            mean - std,
            mean + std,
            color=line.get_color(),
            alpha=0.35,        # more opaque fill
            linewidth=0,
            zorder=1,          # keep the band behind the mean line
        )

        # thin outline along the band edges
        for edge in (mean - std, mean + std):
            ax.plot(time, edge, color=line.get_color(),
                    linewidth=1.5, alpha=0.7, zorder=2)

        steady_step = find_steady_state(mean)

        if steady_step is not None:
            ax.scatter(
                steady_step,
                mean[steady_step],
                color=line.get_color(),
                edgecolors="black",
                linewidths=2.5,
                s=260,
                zorder=5,
            )

            steady_state_found = True

            print(f"{label}: steady state at timestep {steady_step}")
        else:
            print(f"{label}: steady state not reached")

    ax.set_xlabel("Timestep")
    ax.set_ylabel(r"$\nu$")      # was "Mean number of neighbors"

    style_axes(ax)

    handles, _ = ax.get_legend_handles_labels()

    if steady_state_found:
        handles.append(
            Line2D(
                [0], [0],
                marker="o",
                color="gray",
                markerfacecolor="gray",
                markeredgecolor="black",
                markeredgewidth=2,
                linestyle="None",
                markersize=14,
                label="Steady-state onset",
            )
        )

    ax.legend(handles=handles, ncol=1, loc="lower right", bbox_to_anchor=(0.9, 0.1), handletextpad=0.4)

    fig.tight_layout()

    save_publication_figure(
        fig,
        output_dir,
        "neighbors_over_time",
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)

    args = parser.parse_args()

    output_dir = args.output or args.root / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = load_summaries(args.root)

    if not results:
        raise RuntimeError("No valid run summaries found.")

    print(f"Found {len(results)} lambda configurations.")

    for l, runs in sorted(results.items()):
        print(f"lambda={l:.2f}: {len(runs)} runs")

    set_publication_style()

    plot_boxplots(results, output_dir)
    plot_temporal_evolution(results, output_dir)

    print(f"\nPlots saved to {output_dir}")


if __name__ == "__main__":
    main()