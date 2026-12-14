# def _plot_threshold_figures_separate(thresholds, state_thresholds, output_dir, normalized=False):

#     from matplotlib.lines import Line2D

#     states = ("center", "hypercube", "boundary")
#     estimators = ("mean", "shrinkage", "projection")

#     estimator_markers = {
#         "mean": "o",
#         "shrinkage": "s",
#         "projection": "^",
#     }

#     estimator_labels = {
#         "mean": "Sample mean",
#         "shrinkage": "Shrinkage",
#         "projection": "Projection",
#     }

#     line_styles = {
#         "mean": "-",
#         "shrinkage": "--",
#         "projection": ":",
#     }

#     # Select the vertical-axis quantity.
#     if normalized:
#         value_function = lambda row: (
#             row["N_interpolated"] * row["epsilon"] ** 2 / row["m"] ** 2
#         )
#         ylabel = r"Estimated critical $\tau_{2/3}$"
#         title = r"Normalized threshold $\tau_{2/3}$"
#         filename = "threshold_tau"
#     else:
#         value_function = lambda row: (
#             row["N_interpolated"] * row["epsilon"] ** 2
#         )
#         ylabel = r"Empirical threshold $N_{2/3}\varepsilon^2$"
#         title = r"Empirical threshold $N_{2/3}\varepsilon^2$"
#         filename = "threshold_N_epsilon2"

#     # Shared estimator legend handles.
#     handles = [
#         Line2D(
#             [0], [0],
#             color=COLORS[estimator],
#             linestyle=line_styles[estimator],
#             marker=estimator_markers[estimator],
#             linewidth=1.3,
#             markersize=5,
#             label=estimator_labels[estimator],
#         )
#         for estimator in estimators
#     ]

#     # Add the m^2 reference to the legend for raw thresholds.
#     if not normalized:
#         handles.append(
#             Line2D(
#                 [0], [0],
#                 color="0.3",
#                 linestyle="--",
#                 label=r"$m^2$ reference",
#             )
#         )

#     # =========================================================
#     # Figure 1: Separate thresholds for each state and epsilon.
#     # Produces 9 individual figures.
#     # =========================================================

#     for state in states:
#         for epsilon in PRECISIONS:

#             figure, ax = plt.subplots(
#                 figsize=(6, 4.5),
#                 layout="constrained",
#             )

#             for estimator in estimators:
#                 cells = [
#                     row for row in state_thresholds
#                     if row["state"] == state
#                     and row["epsilon"] == epsilon
#                     and row["estimator"] == estimator
#                     and math.isfinite(row["N_interpolated"])
#                 ]

#                 cells = sorted(cells, key=lambda row: row["m"])

#                 x = np.array([row["m"] for row in cells])
#                 y = np.array([value_function(row) for row in cells])

#                 ax.plot(
#                     x,
#                     y,
#                     color=COLORS[estimator],
#                     linestyle=line_styles[estimator],
#                     marker=estimator_markers[estimator],
#                     markersize=4,
#                     linewidth=1.2,
#                     label=estimator_labels[estimator],
#                 )

#             # Theoretical m^2 reference, only for raw thresholds.
#             if not normalized:
#                 sizes = np.array(OBSERVABLE_COUNTS)
#                 ax.plot(
#                     sizes,
#                     sizes ** 2,
#                     color="0.3",
#                     linestyle="--",
#                     linewidth=1,
#                     label=r"$m^2$ reference",
#                 )

#             ax.set(
#                 xscale="log",
#                 xlabel=r"Observables $m$",
#                 ylabel=ylabel,
#                 title=f"{state.capitalize()}, " + rf"$\varepsilon={epsilon:g}$",
#             )

#             ax.xaxis.set_major_formatter(FuncFormatter(_format_decimal_tick))
#             ax.xaxis.set_minor_formatter(FuncFormatter(_format_decimal_tick))

#             if normalized:
#                 ax.set_yscale("log")
#                 ax.yaxis.set_major_formatter(FuncFormatter(_format_decimal_tick))
#                 ax.yaxis.set_minor_formatter(FuncFormatter(_format_decimal_tick))

#             ax.grid(alpha=0.2)

#             # Legend below the figure title.
#             ax.legend(
#                 handles=handles,
#                 loc="best",
#                 # bbox_to_anchor=(0.5, 1.015),
#                 ncol=min(len(ESTIMATORS) + len(OBSERVABLE_COUNTS), 3),
#                 fontsize=8,
#             )

#             figure.suptitle(title, y=1.08)

#             figure.savefig(
#                 f"{output_dir}/threshold/"
#                 f"{filename}_{state}_epsilon-{epsilon:g}.png",
#                 dpi=210,
#                 bbox_inches="tight",
#             )

#             plt.close(figure)

#     # =========================================================
#     # Figure 2: Worst of the three states.
#     # Produces 3 individual figures, one per epsilon.
#     # =========================================================

#     for epsilon in PRECISIONS:

#         figure, ax = plt.subplots(
#             figsize=(6, 4.5),
#             layout="constrained",
#         )

#         for estimator in estimators:
#             cells = [
#                 row for row in thresholds
#                 if row["epsilon"] == epsilon
#                 and row["estimator"] == estimator
#                 and math.isfinite(row["N_interpolated"])
#             ]

#             cells = sorted(cells, key=lambda row: row["m"])

#             x = np.array([row["m"] for row in cells])
#             y = np.array([value_function(row) for row in cells])

#             ax.plot(
#                 x,
#                 y,
#                 color=COLORS[estimator],
#                 linestyle=line_styles[estimator],
#                 marker=estimator_markers[estimator],
#                 markersize=4,
#                 linewidth=1.2,
#                 label=estimator_labels[estimator],
#             )

#         if not normalized:
#             sizes = np.array(OBSERVABLE_COUNTS)
#             ax.plot(
#                 sizes,
#                 sizes ** 2,
#                 color="0.3",
#                 linestyle="--",
#                 linewidth=1,
#                 label=r"$m^2$ reference",
#             )

#         ax.set(
#             xscale="log",
#             xlabel=r"Observables $m$",
#             ylabel=ylabel,
#             title=rf"$\varepsilon={epsilon:g}$",
#         )

#         ax.xaxis.set_major_formatter(FuncFormatter(_format_decimal_tick))
#         ax.xaxis.set_minor_formatter(FuncFormatter(_format_decimal_tick))

#         if normalized:
#             ax.set_yscale("log")
#             ax.yaxis.set_major_formatter(FuncFormatter(_format_decimal_tick))
#             ax.yaxis.set_minor_formatter(FuncFormatter(_format_decimal_tick))

#         ax.grid(alpha=0.2)

#         ax.legend(
#             handles=handles,
#             loc="best",
#             # bbox_to_anchor=(0.5, 1.015),
#             ncol=min(len(ESTIMATORS) + len(OBSERVABLE_COUNTS), 3),
#             fontsize=8,
#         )

#         figure.suptitle(
#             f"{title} — worst of center, hypercube, and boundary states",
#             y=1.08,
#         )

#         figure.savefig(
#             f"{output_dir}/threshold/"
#             f"{filename}_three_radii_epsilon-{epsilon:g}.png",
#             dpi=210,
#             bbox_inches="tight",
#         )


# def make_failure_rate_figure_separate(rows, output_dir):
#     """
#     Generate one failure-probability figure for each state and epsilon.

#     Each figure shows all tested values of m and all three estimators.
#     Estimators are distinguished by color and line style.
#     Values of m are distinguished by marker shape.
#     """

#     line_styles = {
#         "mean": "-",
#         "shrinkage": "--",
#         "projection": ":",
#     }

#     marker_list = ("o", "s", "^", "D", "v", "P", "X", "*")
#     m_values = sorted(set(row["m"] for row in rows))
#     markers = {
#         m: marker_list[i % len(marker_list)]
#         for i, m in enumerate(m_values)
#     }

#     # Legend for estimators: color and line style.
#     estimator_handles = [
#         Line2D(
#             [0], [0],
#             color=COLORS[estimator],
#             linestyle=line_styles[estimator],
#             linewidth=1.5,
#             label=LABELS[estimator],
#         )
#         for estimator in ESTIMATORS
#     ]

#     # Legend for m: marker shape.
#     m_handles = [
#         Line2D(
#             [0], [0],
#             color="0.3",
#             marker=markers[m],
#             linestyle="none",
#             markersize=5,
#             label=f"m={m}",
#         )
#         for m in m_values
#     ]

#     for state in STATES:
#         for epsilon in PRECISIONS:

#             figure, ax = plt.subplots(
#                 figsize=(7, 5),
#                 layout="constrained",
#             )

#             for estimator_index, estimator in enumerate(ESTIMATORS):
#                 for m in m_values:
#                     cells = [
#                         row for row in rows
#                         if row["state"] == state
#                         and row["epsilon"] == epsilon
#                         and row["estimator"] == estimator
#                         and row["m"] == m
#                     ]

#                     if not cells:
#                         continue

#                     cells = sorted(cells, key=lambda row: row["tau_actual"])

#                     x = np.array([row["tau_actual"] for row in cells])
#                     y = np.array([row["failure_probability"] for row in cells])
#                     lower = np.array([row["failure_ci_lower"] for row in cells])
#                     upper = np.array([row["failure_ci_upper"] for row in cells])

#                     color = COLORS[estimator]

#                     ax.plot(
#                         x,
#                         y,
#                         color=color,
#                         linestyle=line_styles[estimator],
#                         marker=markers[m],
#                         markersize=4,
#                         linewidth=1.2,
#                         markevery=(estimator_index, len(ESTIMATORS)),
#                         alpha=0.9,
#                     )

#                     ax.fill_between(
#                         x,
#                         lower,
#                         upper,
#                         color=color,
#                         alpha=0.035,
#                     )

#             # Target failure probability.
#             ax.axhline(
#                 1 / 3,
#                 color="0.25",
#                 linestyle="--",
#                 linewidth=1,
#                 zorder=0,
#                 label=r"Target $1/3$",
#             )

#             # Explicitly include 1/3 as a labeled y-axis tick.
#             y_ticks = sorted(set(list(np.arange(0, 1.01, 0.2)) + [1 / 3]))
#             y_labels = [
#                 "1/3" if np.isclose(tick, 1 / 3) else f"{tick:g}"
#                 for tick in y_ticks
#             ]
#             ax.set_yticks(y_ticks, y_labels)

#             ax.set(
#                 xscale="log",
#                 ylim=(-0.02, 1.02),
#                 title=f"{state.capitalize()}, " + rf"$\varepsilon={epsilon:g}$",
#                 xlabel=r"Scaled copies $\tau = N\varepsilon^2/m^2$",
#                 ylabel="Failure probability",
#             )

#             ax.xaxis.set_major_formatter(FuncFormatter(_format_decimal_tick))
#             ax.xaxis.set_minor_formatter(FuncFormatter(_format_decimal_tick))
#             ax.grid(alpha=0.2)

#             # Use multiple columns and let Matplotlib choose a low-overlap location.
#             ax.legend(
#                 handles=estimator_handles + m_handles,
#                 loc="best",
#                 ncol=min(len(ESTIMATORS) + len(m_values), 3),
#                 fontsize=8,
#             )

#             # figure.suptitle("Failure probability", y=1.085)

#             # Save each state/epsilon combination separately.
#             filename = (
#                 f"{output_dir}/failure/"
#                 f"failure_rate_{state}_epsilon-{epsilon:g}.png"
#             )

#             figure.savefig(
#                 filename,
#                 dpi=210,
#                 bbox_inches="tight",
#             )

