import os
import math

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), ".mpl-cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

import numpy as np

# This file only draws figures, it does not compute anything about the experiment
# All the experiment settings live in experiment.py, so we import them from there
# That way there is a single place to edit when we add a new error tolerance, state type, or estimator
from experiment import OBSERVABLE_COUNTS, PRECISIONS, STATES, ESTIMATORS, LABELS, COLORS, LINE_STYLES, MARKERS


def _format_decimal_tick(value, _position):
    return f"{value:.12f}".rstrip("0").rstrip(".")


def _plot_threshold_figures(thresholds, state_thresholds, output_dir, normalized=False):

    # Select the vertical-axis quantity.
    if normalized:
        value_function = lambda row: (
            row["N_interpolated"] * row["epsilon"] ** 2 / row["m"] ** 2
        )
        ylabel = r"Estimated critical $\tau_{2/3}$"
        title = r"Normalized threshold $\tau_{2/3}$"
        filename = "threshold_tau"
    else:
        value_function = lambda row: (
            row["N_interpolated"] * row["epsilon"] ** 2
        )
        ylabel = r"Empirical threshold $N_{2/3}\varepsilon^2$"
        title = r"Empirical threshold $N_{2/3}\varepsilon^2$"
        filename = "threshold_N_epsilon2"

    # Shared legend for the estimators.
    handles = [
        Line2D(
            [0], [0],
            color=COLORS[estimator],
            linestyle=LINE_STYLES[estimator],
            marker=MARKERS[estimator],
            linewidth=1.3,
            markersize=5,
            label=LABELS[estimator],
        )
        for estimator in ESTIMATORS
    ]

    # ---------------------------------------------------------
    # Figure 1: Separate thresholds for each state.
    # Rows = state types; columns = epsilon values.
    # So the grid has len(STATES) rows and len(PRECISIONS) columns.
    # ---------------------------------------------------------

    figure, axes = plt.subplots(
        len(STATES), len(PRECISIONS),
        figsize=(13 / 3 * len(PRECISIONS), 11 / 3 * len(STATES)), # Every panel keeps the size it had in the original 3x3 grid
        sharex=True,
        layout="constrained",
        squeeze=False, # This makes axes a two-dimensional array even when there is a single row or a single column
    )

    for i, state in enumerate(STATES):
        for j, epsilon in enumerate(PRECISIONS):
            ax = axes[i, j]

            for estimator in ESTIMATORS:
                cells = [
                    row for row in state_thresholds
                    if row["state"] == state
                    and row["epsilon"] == epsilon
                    and row["estimator"] == estimator
                    and math.isfinite(row["N_interpolated"])
                ]

                cells = sorted(cells, key=lambda row: row["m"])

                x = np.array([row["m"] for row in cells])
                y = np.array([value_function(row) for row in cells])

                ax.plot(
                    x,
                    y,
                    color=COLORS[estimator],
                    linestyle=LINE_STYLES[estimator],
                    marker=MARKERS[estimator],
                    markersize=4,
                    linewidth=1.2,
                    label=LABELS[estimator],
                )

            # Theoretical m^2 reference, only for the raw threshold.
            if not normalized:
                sizes = np.array(OBSERVABLE_COUNTS)
                ax.plot(
                    sizes,
                    sizes ** 2,
                    color="0.3",
                    linestyle="--",
                    linewidth=1,
                )

            ax.set(
                xscale="log",
                title=f"{state.capitalize()}, " + rf"$\varepsilon={epsilon:g}$",
            )
            ax.xaxis.set_major_formatter(FuncFormatter(_format_decimal_tick))
            ax.xaxis.set_minor_formatter(FuncFormatter(_format_decimal_tick))

            if normalized:
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(FuncFormatter(_format_decimal_tick))
                ax.yaxis.set_minor_formatter(FuncFormatter(_format_decimal_tick))

            ax.grid(alpha=0.2)

            if i == len(STATES) - 1: # Only the bottom row gets an x-axis label
                ax.set_xlabel(r"Observables $m$")

            if j == 0:
                ax.set_ylabel(ylabel)

    if not normalized:
        handles.append(
            Line2D(
                [0], [0],
                color="0.3",
                linestyle="--",
                label=r"$m^2$ reference",
            )
        )

    figure.legend(
        handles=handles,
        loc="outside upper center",
        bbox_to_anchor=(0.5, 1.035),
        ncol=len(handles),
    )

    figure.suptitle(f"{title} — separated by state type", y=1.065)

    figure.savefig(
        f"{output_dir}/{filename}_split_states.png",
        dpi=210,
        bbox_inches="tight",
    )

    plt.close(figure)

    # ---------------------------------------------------------
    # Figure 2: Worst of the tested states.
    # One panel per epsilon, so a single row with len(PRECISIONS) columns.
    # ---------------------------------------------------------

    figure, axes = plt.subplots(
        1, len(PRECISIONS),
        figsize=(14 / 3 * len(PRECISIONS), 4.8), # Every panel keeps the size it had in the original 1x3 grid
        sharex=True,
        layout="constrained",
        squeeze=False, # Same reason as in Figure 1, so here axes has shape (1, len(PRECISIONS))
    )

    for j, epsilon in enumerate(PRECISIONS):
        ax = axes[0, j]

        for estimator in ESTIMATORS:
            cells = [
                row for row in thresholds
                if row["epsilon"] == epsilon
                and row["estimator"] == estimator
                and math.isfinite(row["N_interpolated"])
            ]

            cells = sorted(cells, key=lambda row: row["m"])

            x = np.array([row["m"] for row in cells])
            y = np.array([value_function(row) for row in cells])

            ax.plot(
                x,
                y,
                color=COLORS[estimator],
                linestyle=LINE_STYLES[estimator],
                marker=MARKERS[estimator],
                markersize=4,
                linewidth=1.2,
                label=LABELS[estimator],
            )

        if not normalized:
            sizes = np.array(OBSERVABLE_COUNTS)
            ax.plot(
                sizes,
                sizes ** 2,
                color="0.3",
                linestyle="--",
                linewidth=1,
            )

        ax.set(
            xscale="log",
            title=rf"$\varepsilon={epsilon:g}$",
            xlabel=r"Observables $m$",
        )
        ax.xaxis.set_major_formatter(FuncFormatter(_format_decimal_tick))
        ax.xaxis.set_minor_formatter(FuncFormatter(_format_decimal_tick))

        if normalized:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(_format_decimal_tick))
            ax.yaxis.set_minor_formatter(FuncFormatter(_format_decimal_tick))

        ax.grid(alpha=0.2)

    axes[0, 0].set_ylabel(ylabel)

    figure.legend(
        handles=handles,
        loc="outside upper center",
        bbox_to_anchor=(0.5, 1.075),
        ncol=len(handles),
    )

    figure.suptitle(f"{title} — worst of center, hypercube, and boundary states", y=1.125)

    figure.savefig(
        f"{output_dir}/{filename}_three_radii.png",
        dpi=210,
        bbox_inches="tight",
    )

    plt.close(figure)


def make_mse_figures(rows, output_dir):
    """
    Generate one analytical-vs-empirical MSE figure for each state type.

    Each figure contains a grid with:
        - Rows: epsilon values
        - Columns: the estimators that have an analytical MSE formula

    The x-axis is the analytical MSE, and the y-axis is the
    empirical MSE. The dashed diagonal represents perfect agreement.
    """

    # Only these estimators have an analytical MSE formula to compare against, projection does not have one
    estimators = ("mean", "cs_shrinkage", "rt_shrinkage")

    # Assign a consistent color to each value of m.
    palette = plt.get_cmap("viridis")(
        np.linspace(0.1, 0.85, len(OBSERVABLE_COUNTS))
    )
    colors = dict(zip(OBSERVABLE_COUNTS, palette))

    for state in STATES:
        # Select all data belonging to this state and the two estimators.
        state_rows = [
            row for row in rows
            if row["state"] == state
            and row["estimator"] in estimators
            and math.isfinite(row["analytic_mse"])
        ]

        # Use common axis limits across all panels in this figure.
        all_mse = [
            value
            for row in state_rows
            for value in (row["analytic_mse"], row["mse"])
        ]
        axis_max = max(all_mse) * 1.05

        figure, axes = plt.subplots(
            len(PRECISIONS), len(estimators),
            figsize=(5 * len(estimators), 4 * len(PRECISIONS)), # Every panel keeps the size it had in the original 3x2 grid
            sharex=True,
            sharey=True,
            layout="constrained",
            squeeze=False, # This makes axes a two-dimensional array even when there is a single row or a single column
        )

        for i, epsilon in enumerate(PRECISIONS):
            for j, estimator in enumerate(estimators):
                ax = axes[i, j]

                cells = [
                    row for row in state_rows
                    if row["epsilon"] == epsilon
                    and row["estimator"] == estimator
                ]

                for m in OBSERVABLE_COUNTS:
                    m_cells = [row for row in cells if row["m"] == m]

                    analytical = np.array([
                        row["analytic_mse"] for row in m_cells
                    ])
                    empirical = np.array([
                        row["mse"] for row in m_cells
                    ])

                    ax.scatter(
                        analytical,
                        empirical,
                        color=colors[m],
                        marker="o",
                        s=25,
                        alpha=0.8,
                    )

                # Perfect agreement between analytical and empirical MSE.
                ax.plot(
                    [0, axis_max],
                    [0, axis_max],
                    color="0.3",
                    linestyle="--",
                    linewidth=1,
                )

                ax.set_xlim(0, axis_max)
                ax.set_ylim(0, axis_max)
                ax.set_title(
                    f"{LABELS[estimator]}, "
                    rf"$\varepsilon={epsilon:g}$"
                )
                ax.grid(alpha=0.2)

                if i == len(PRECISIONS) - 1: # Only the bottom row gets an x-axis label
                    ax.set_xlabel("Analytical MSE")
                if j == 0:
                    ax.set_ylabel("Empirical MSE")

        # One shared legend for the different values of m.
        handles = [
            Line2D(
                [0], [0],
                marker="o",
                color=colors[m],
                linestyle="none",
                label=f"m={m}",
            )
            for m in OBSERVABLE_COUNTS
        ]
        handles.append(
            Line2D(
                [0], [0],
                color="0.3",
                linestyle="--",
                label="Perfect agreement",
            )
        )

        figure.legend(
            handles=handles,
            loc="outside upper center",
            ncol=len(handles),
        )

        figure.suptitle(
            f"Analytical vs. empirical MSE — {state.capitalize()} states"
        )

        figure.savefig(
            f"{output_dir}/mse_comparison_{state}.png",
            dpi=210,
            bbox_inches="tight",
        )
        plt.close(figure)


def make_failure_rate_figure(rows, output_dir):
    """
    Generate a grid of failure-probability plots.

    Rows correspond to state types.
    Columns correspond to error tolerances epsilon.

    Each panel shows all tested values of m and all three estimators.
    Estimators are distinguished by color and line style.
    Values of m are distinguished by marker shape.
    Markers are staggered across estimators to make overlapping
    curves identifiable.
    """

    # Different markers identify the number of observables.
    marker_list = ("o", "s", "^", "D", "v", "P", "X", "*")
    m_values = sorted(set(row["m"] for row in rows))
    markers = {
        m: marker_list[i % len(marker_list)]
        for i, m in enumerate(m_values)
    }

    # One row of panels per state; one column per epsilon.
    figure, axes = plt.subplots(
        len(STATES), len(PRECISIONS),
        figsize=(5 * len(PRECISIONS), 4 * len(STATES)), # Every panel keeps the size it had in the original 3x3 grid
        sharex=True,
        sharey=True,
        layout="constrained",
        squeeze=False, # This makes axes a two-dimensional array even when there is a single row or a single column
    )

    for i, state in enumerate(STATES):
        for j, epsilon in enumerate(PRECISIONS):
            ax = axes[i, j]

            for estimator_index, estimator in enumerate(ESTIMATORS):
                for m in m_values:
                    cells = [
                        row for row in rows
                        if row["state"] == state
                        and row["epsilon"] == epsilon
                        and row["estimator"] == estimator
                        and row["m"] == m
                    ]

                    if not cells:
                        continue

                    # Sort by actual tau to ensure lines are plotted
                    # in increasing measurement-budget order.
                    cells = sorted(cells, key=lambda row: row["tau_actual"])

                    x = np.array([row["tau_actual"] for row in cells])
                    y = np.array([row["failure_probability"] for row in cells])
                    lower = np.array([row["failure_ci_lower"] for row in cells])
                    upper = np.array([row["failure_ci_upper"] for row in cells])

                    color = COLORS[estimator]

                    ax.plot(
                        x,
                        y,
                        color=color,
                        linestyle=LINE_STYLES[estimator],
                        marker=markers[m],
                        markersize=3.5,
                        linewidth=1.2,
                        markevery=(estimator_index, len(ESTIMATORS)),
                        alpha=0.9,
                    )

                    # Keep confidence intervals subtle to avoid
                    # overwhelming the many curves in each panel.
                    ax.fill_between(
                        x,
                        lower,
                        upper,
                        color=color,
                        alpha=0.035,
                    )

            # Target failure probability.
            ax.axhline(
                1 / 3,
                color="0.25",
                linestyle="--",
                linewidth=1,
                zorder=0,
            )

            # Explicitly include 1/3 as a labeled y-axis tick.
            y_ticks = sorted(set(list(np.arange(0, 1.01, 0.2)) + [1 / 3]))
            y_labels = ["1/3" if np.isclose(tick, 1 / 3) else f"{tick:g}" for tick in y_ticks]
            ax.set_yticks(y_ticks, y_labels)

            ax.set(
                xscale="log",
                ylim=(-0.02, 1.02),
                title=f"{state.capitalize()}, " + rf"$\varepsilon={epsilon:g}$",
            )
            ax.xaxis.set_major_formatter(FuncFormatter(_format_decimal_tick))
            ax.xaxis.set_minor_formatter(FuncFormatter(_format_decimal_tick))

            ax.grid(alpha=0.2)

            if i == len(STATES) - 1: # Only the bottom row gets an x-axis label
                ax.set_xlabel(
                    r"Scaled copies $\tau = N\varepsilon^2/m^2$"
                )

            if j == 0:
                ax.set_ylabel("Failure probability")

    # Legend for estimators: color and line style.
    estimator_handles = [
        Line2D(
            [0], [0],
            color=COLORS[estimator],
            linestyle=LINE_STYLES[estimator],
            linewidth=1.5,
            label=LABELS[estimator],
        )
        for estimator in ESTIMATORS
    ]

    # Legend for m: marker shape.
    m_handles = [
        Line2D(
            [0], [0],
            color="0.3",
            marker=markers[m],
            linestyle="none",
            markersize=5,
            label=f"m={m}",
        )
        for m in m_values
    ]

    # One combined figure legend.
    figure.legend(
        handles=estimator_handles + m_handles,
        loc="outside upper center",
        ncol=len(ESTIMATORS) + len(m_values),
        fontsize=8,
        bbox_to_anchor=(0.5, 1.0215)
    )

    figure.suptitle("Failure probability across states, error tolerances, and estimators", y=1.035)

    figure.savefig(
        f"{output_dir}/failure_rate_all_states.png",
        dpi=210,
        bbox_inches="tight",
    )


def make_empirical_threshold_figure(thresholds, state_thresholds, output_dir):
    """
    Generate figures of N_{2/3} * epsilon^2 versus m.

    Produces:
        1. A grid with state-specific thresholds (one row per state type, one column per epsilon).
        2. A single row of panels (one per epsilon) using the worst of the tested state types.
    """
    _plot_threshold_figures(
        thresholds,
        state_thresholds,
        output_dir,
        normalized=False,
    )


def make_tau_threshold_figure(thresholds, state_thresholds, output_dir):
    """
    Generate figures of tau_{2/3} versus m.

    Produces:
        1. A grid with state-specific thresholds (one row per state type, one column per epsilon).
        2. A single row of panels (one per epsilon) using the worst of the tested state types.
    """
    _plot_threshold_figures(
        thresholds,
        state_thresholds,
        output_dir,
        normalized=True,
    )