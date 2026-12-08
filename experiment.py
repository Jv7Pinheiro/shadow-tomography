import csv
import json
import math
import os
import time


os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), ".mpl-cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from pathlib import Path
import numpy as np
np.set_printoptions(threshold=np.inf, linewidth=200)

OBSERVABLE_COUNTS = (3, 5, 9, 17, 33, 65)
# Different number of m
# These particular m's have been chosen for m = 2n+1 for n number of qubits (1,2,4,8,16)
# The value 2n + 1 is not arbitrary, it is the maximum group size for the anticommuting group for n qubits

PRECISIONS = (0.05, 0.075, 0.10)      # Different error tolerances ε
TAUS = (0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.6, 2.0, 3.0, 4.0) # Different constants on N = Θ(m^2/ε^2)
STATES = ("center", "hypercube", "boundary") # Different types of states ρ, they are all the maximally mixed state I/d, what changes in each is the θ
# Recall that we define ρ = ρ0 + 1/d Σi \θi Qi. Then:
# - center: Corresponds to \θi = 0 for all i
# - hypercube: States with coordianates of equal magnitude, chosen to correspond to the hypercube construction in the theoretical lower bound
# - boundary: States lying on the boundary of the allowed parameter ball
# Specifically, we define θi = (q/\sqrt{m}) * si with si \in {+1, -1} being a fied alternating sign pattern, and q is:
# - center: 0 (no perturbation)
# - hypercube: 4\epsilon
# - boundary: 0.5
# Notice something important:
# ||θ||_2 = \sqrt{ \sum_{i=1}^m \frac{q^2}{m} si^2 } = \sqrt{\frac{q}{m} m} = q
# So q is exactly the Euclidean distance from the center of the parameter ball

# Can introducing bias reduce the number of copies needed to estimate theta with accuracy ε?
ESTIMATORS = ("mean", "shrinkage", "projection")
LABELS = {"mean": "Sample mean",     # Idea: Estimate every coordinate using its observed frequencies, Biased: No
          "shrinkage": "Shrinkage",  # Idea: Multiply the sample mean by a number smaller than one, Biased: Yes
          "projection": "Projection" # Idea: Project the sample mean onto the allowed parameter ball, Biased: Generally yes
          }
COLORS = {"mean": "#245b99", 
          "shrinkage": "#bd5532", 
          "projection": "#328060"
          }
RADIUS = 0.5 # This is our r. It establishes the parameter constraint ||θ||_2 \leq RADIUS

# This construction is known as a Jordan–Wigner-style construction of generators of a Clifford algebra
def anticommuting_strings(n):
    pauli_strings = []
    for site in range(n):
        for axis in "XY":
            pauli_strings.append("Z" * site + axis + "I" * (n - site - 1))
    return pauli_strings + ["Z" * n]


def verify_measurement_model():
    """Check symbolic anticommutation at all sizes and dense Born laws up to 4 qubits."""
    paulis = {
        "I": np.array([[1, 0], [0, 1]], dtype=complex),
        "X": np.array([[0, 1], [1, 0]], dtype=complex),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
        "Z": np.array([[1, 0], [0, -1]], dtype=complex),
    }
    maximum_probability_error = 0.0
    for m in OBSERVABLE_COUNTS:
        n = (m - 1) // 2 # Because m = 2n + 1
        pauli_strings = anticommuting_strings(n)
        assert len(pauli_strings) == m

        # The for loop below asserts that all of the pauli strings are anticommutative with one another
        for j, left in enumerate(pauli_strings):
            for right in pauli_strings[j + 1:]:
                # We verify anticommutativity cleverly. The commutative rule for two Pauli strings are:
                # 1 - If one of the two entries is I, that position contributes no anticommutation
                # 2 - If both entries are the same nonidentity Pauli matrix, that position also contributes no anticommutation
                # 3 - If both entries are nonidentity and different, that position contributes one anticommutation
                # So we go about one matrix at a time for both Pauli strings comparing them using the above rules
                odd_sites = sum(a != b and a != "I" and b != "I" for a, b in zip(left, right))

                # We have added each whether each entry contributes to commutativity +0, or anticommutativity +1
                # If the total sum is even, then the two strings commute
                # If the total sum is odd, then the two strings anticommute
                # We care about anticommutativity, hence we assert for an odd sum
                assert odd_sites % 2 == 1

        # The above anticommutativity check is cheap, so we run it for all observable counts
        # Below we perform some numerics test, so we perform them for small matrices
        # This is because the matrices are 2^n x 2^n
        if n > 4:
            continue

        # Explicitly construct all Pauli string observables numerically
        observables = []
        for string in pauli_strings:
            observable = np.array([[1.0]], dtype=complex)
            for matrix in string:
                observable = np.kron(observable, paulis[matrix])
            observables.append(observable)

        # for i in range(m):
        #     eigenvalues = np.linalg.eigvals(observables[i])
        #     print(f"[DEBUG] m = {m}, eigenvalues = {eigenvalues}")
        
        d = 2 ** n
        for q in (0.0, 0.2, 0.3, 0.4, 0.5): # These are different radius for theta
            # Construct theta
            sign_array = np.where(np.arange(m) % 2, -1, 1)
            theta = q * sign_array / math.sqrt(m)
            # print(f"[DEBUG] m: {m}, q: {q}, s: {sign_array}")
            # print(f"[DEBUG] theta = {theta}")

            # Construct rho
            rho = np.eye(d, dtype=complex) # This is rho_0, this is our maximally mixed state
            for i in range(m):
                rho += theta[i] * observables[i]
            rho /= d # normalize
            # print(f"[DEBUG] rho = \n{rho}\n\n")

            # Verify the eigenvalues of rho. Since rho is a density matrix, we want to certify that
            # 1 - rho is Hermitian
            # 2 - Rho is positive semidefinite
            # 3 - Rho has trace 1
            eigenvalues = np.linalg.eigvalsh(rho)
            np.testing.assert_allclose(eigenvalues[0], (1 - q) / d, atol=1e-16) # Assert smallest eigenvalue
            np.testing.assert_allclose(eigenvalues[-1], (1 + q) / d, atol=1e-16) # Assert largest eigenvalue

            # Verify the Born probabilities
            for i in range(m):
                for sign in (-1, 1):
                    # This projector is the same as the projector in shadow.py
                    # It is the projector we use to measure our state and see the odds of measuring all qubits +1 and all qubits -1
                    projector = (np.eye(d) + sign * observables[i]) / 2

                    # Now we calculate Pr(s | rho, observables[i])
                    # In words, the probability of outcome s when measuring rho with observables[i]
                    born = np.trace(rho @ projector).real # The value is already real, we add the .real for object purposes

                    maximum_probability_error = max(maximum_probability_error, abs(born - (1 + sign * theta[i]) / 2))

    # print(f"[DEBUG] maximum_probability_error = {maximum_probability_error}")
    assert maximum_probability_error < 1e-16


def wilson_interval(count, trials):
    z = 1.959963984540054
    fraction = count / trials
    denominator = 1 + z * z / trials
    center = (fraction + z * z / (2 * trials)) / denominator
    width = z * math.sqrt(fraction * (1 - fraction) / trials + z * z / (4 * trials * trials)) / denominator
    return center - width, center + width


def write_csv(path, rows):
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_sweep(repetitions, seed):
    rows = []
    N_values = np.zeros([len(OBSERVABLE_COUNTS), len(PRECISIONS), len(TAUS), 2])
    for obs_index, m in enumerate(OBSERVABLE_COUNTS):
        for precision_index, epsilon in enumerate(PRECISIONS):
            for state_index, state in enumerate(STATES):
                # Construct theta
                q = 0.0 # state == center
                if state == "hypercube":
                    q = 4 * epsilon
                elif state == "boundary":
                    q = RADIUS
                sign_array = np.where(np.arange(m) % 2, -1, 1)
                theta = q * sign_array / math.sqrt(m)

                # Loop over different number of "measurements" N via tau since N = tau*(m^2/ε^2)
                for tau_index, tau in enumerate(TAUS):
                    # Generate an rng seed for this test specifications
                    rng = np.random.default_rng(np.random.SeedSequence([seed, m, precision_index, state_index, tau_index]))

                    # Obtain N
                    N_per_observable = math.ceil(tau * m / epsilon ** 2)
                    N = m * N_per_observable # equal-allocation measurement strategy
                    N_values[obs_index, precision_index, tau_index, :] = [N_per_observable, N]
                    # print(f"[DEBUG] m = {m}, state = {state}, tau = {tau}, N_per = {N_per_observable}, N_total = {N}")

                    # We now measure rho with each observable N_per_observable times
                    # Probability of obtaining +1 is (1 + theta) / 2
                    # So counts is an array of length m, each entry is how many times we measures +1 for that obsevable
                    # We repeat this experiment "repetitions" many times,
                    # This is for our understanding, in practice we only get N_per_observable copies for that observable
                    # So counts is actually of size (repetitions, m)
                    counts = rng.binomial(N_per_observable, (1 + theta) / 2, size=(repetitions, m))
                    # print(f"[DEBUG] counts = \n{counts}")
                    
                    # mean has the same shape of counts, but whereas before each entry was the number of +1 measurements,
                    # now each entry is our empirical estimate for \theta_i
                    # This is our sampled-mean estimator
                    mean = 2 * counts / N_per_observable - 1
                    # print(f"[DEBUG] mean = \n{mean}")

                    baseline_errors = np.sum((mean - theta) ** 2, axis=1) # This is the error for all i in m, for each repetition. That is, each entry of baseline_error is a repetition
                    # print(f"[DEBUG] baseline_errors = {baseline_errors}")
                    baseline_risk = (m ** 2 - m * q ** 2) / N

                    # This is for the shrinkage estimator
                    # Our mean does not take advantage of the fact that ||θ||_2 \leq RADIUS
                    # So we shrink our estimate towards the zero vector
                    # For example:
                    # If shrinkage = 1, don't shrink at all
                    # If shrinkage = 0.9, reduce each coordinate by 10%
                    # If shirnkage = 0.5, reduce each coordinate by half
                    # If shrinkage is very close to zero, we pull the estimate strongly towards the origin
                    shrinkage = N*RADIUS**2 / (N*RADIUS**2 + m**2)
                    # This is an estimate of the actual shrink parameter. The true parameter would be N*RADIUS**2 / (N*RADIUS**2 + m**2 - mq**2)
                    # We, however, would not know q in the real world scenario, so we ignore it in the computation

                    # This is for the projection estimator
                    # The idea is similar to the shrinkage estimator, but now instead of shrinking everything towards the zero vector
                    # We only shrink thetas towards the zero vector if ||θ_est||_2 > RADIUS
                    # How much we srhink by (if that is the case) os RADIUS/||θ_est||_2
                    # So the idea behing projection estimation is to project the sampled mean onto the parameter ball
                    norms = np.linalg.norm(mean, axis=1) 
                    scales = np.minimum(1.0, RADIUS / np.maximum(norms, np.finfo(float).tiny)) # we just have np.maximum(norms, np.finfo(float).tiny) in case norms is 0 so we don't divide by 0
                    # print(f"[DEBUG] norms = \n{norms}")
                    # print(f"[DEBUG] scales = \n{scales}")
                    
                    estimates = {
                        "mean": mean,
                        "shrinkage": shrinkage * mean,
                        "projection": mean * scales[:, None] # The [:, None] part reshapes the one-dimensional array of scales into a column, so NumPy can multiply each row by its own scale.
                        }

                    for estimator in ESTIMATORS:
                        estimate = estimates[estimator]

                        empirical_mse = np.sum((estimate - theta) ** 2, axis=1)
                        # print(f"[DEBUG] estimator = {estimator}, epsilon^2 = {epsilon ** 2}, errors = {empirical_mse}")
                        failures = int(np.count_nonzero(empirical_mse > epsilon ** 2))
                        # print(f"[DEBUG] estimator = {estimator}, number of failures = {failures}")

                        lower, upper = wilson_interval(failures, repetitions)
                        
                        analytic_mse = 0.0
                        if estimator == "mean":
                            analytic_mse = baseline_risk
                        elif estimator == "shrinkage":
                            analytic_mse = shrinkage ** 2 * baseline_risk + (1 - shrinkage) ** 2 * q ** 2
                        else:
                            analytic_mse = math.nan
                            assert np.all(empirical_mse <= baseline_errors + 1e-12)

                        rows.append({
                            "m": m, "qubits": (m - 1) // 2, "epsilon": epsilon,
                            "state": state, "q": q, "tau_requested": tau, "tau_actual": N * epsilon ** 2 / m ** 2,
                            "N_per_observable": N_per_observable, "N_total": N, 
                            "repetitions": repetitions, "estimator": estimator, 
                            "failures": failures, "failure_probability": failures / repetitions,
                            "failure_ci_lower": lower, "failure_ci_upper": upper,
                            "mse": float(np.mean(empirical_mse)), # Mean squared error
                            "mse_se": float(np.std(empirical_mse, ddof=1) / math.sqrt(repetitions)), # Mean squared error standard error
                            "analytic_mse": analytic_mse,
                            "paired_mse_difference": float(np.mean(empirical_mse - baseline_errors)),
                            "paired_mse_difference_se": float(np.std(empirical_mse - baseline_errors, ddof=1) / math.sqrt(repetitions)),
                            "projection_fraction": float(np.mean(norms > RADIUS)) if estimator == "projection" else math.nan,
                            "shrinkage_factor": shrinkage if estimator == "shrinkage" else math.nan,
                            "blah": 0.0
                        })
        table = [
            f"Completed m={m}",
            "Each cell: (N_per_observable, N_total)",
        ]
        headers = ["tau", *(f"epsilon={epsilon:g}" for epsilon in PRECISIONS)]
        data_rows = []
        for tau_index, tau in enumerate(TAUS):
            cells = [
                f"({n_per_observable:.0f}, {n_total:.0f})"
                for n_per_observable, n_total
                in N_values[obs_index, :, tau_index, :]
            ]
            data_rows.append([f"{tau:g}", *cells])

        formatted_rows = [headers, *data_rows]
        column_widths = [
            max(len(row[column]) for row in formatted_rows)
            for column in range(len(headers))
        ]
        table.extend(
            " | ".join(cell.rjust(width) for cell, width in zip(row, column_widths))
            for row in formatted_rows
        )
        print("\n".join(table), flush=True)
        print("\n")
    return rows


def estimate_thresholds(rows):
    thresholds = []
    for m in OBSERVABLE_COUNTS:
        for epsilon in PRECISIONS:
            for estimator in ESTIMATORS:
                curve = []
                for tau in TAUS:
                    cells = [row for row in rows if row["m"] == m and row["epsilon"] == epsilon and row["estimator"] == estimator and row["tau_requested"] == tau]
                    worst = max(cells, key=lambda row: row["failure_probability"])
                    curve.append((worst["N_total"], worst["failure_probability"], worst["state"], max(row["failure_ci_upper"] for row in cells)))
                passing_index = next((index for index, cell in enumerate(curve) if cell[1] <= 1 / 3), None)
                if passing_index is None or passing_index == 0:
                    raise RuntimeError("Budget grid does not bracket the success threshold")
                previous = curve[passing_index - 1]
                current = curve[passing_index]
                fraction = (previous[1] - 1 / 3) / (previous[1] - current[1])
                crossing = math.exp(math.log(previous[0]) + fraction * math.log(current[0] / previous[0]))
                confidence_index = next((index for index, cell in enumerate(curve) if cell[3] <= 1 / 3), None)
                thresholds.append({
                    "m": m, "epsilon": epsilon, "estimator": estimator,
                    "N_interpolated": crossing,
                    # Interpolated estimate of the critical total number of copies N*
                    # at which the worst observed failure probability reaches 1/3.

                    "tau_interpolated": crossing * epsilon ** 2 / m ** 2, # Threshold normalized by m**2/e**2
                    # Normalized critical sample budget N* ε²/m².
                    # Equivalently, estimates the critical τ in N ≈ τ m²/ε²,
                    # i.e., the multiplicative constant in the proposed sample-complexity scaling.

                    "N_last_failing_grid": previous[0], # Largest tested budget that failed
                    "N_first_passing_grid": current[0], # Smallest tested budget that failed
                    "worst_state_at_first_pass": current[2], # State with the largest observed failure at the first passing point
                    "N_first_pointwise_ci_pass": curve[confidence_index][0] if confidence_index is not None else math.nan, # First tested budget largest upper confidence bound is at most 1/3
                })
    return thresholds


def estimate_state_thresholds(rows):
    """
    Estimate N_{2/3} separately for each state type.

    Uses the same first-crossing and log-N interpolation procedure
    as estimate_thresholds(), but does not maximize over states.
    """
    state_thresholds = []

    states = ("center", "hypercube", "boundary")

    for state in states:
        for m in OBSERVABLE_COUNTS:
            for epsilon in PRECISIONS:
                for estimator in ESTIMATORS:

                    cells = [
                        row for row in rows
                        if row["state"] == state
                        and row["m"] == m
                        and row["epsilon"] == epsilon
                        and row["estimator"] == estimator
                    ]

                    cells = sorted(
                        cells,
                        key=lambda row: row["tau_requested"]
                    )

                    passing_index = next(
                        (
                            index for index, row in enumerate(cells)
                            if row["failure_probability"] <= 1 / 3
                        ),
                        None,
                    )

                    crossing = math.nan

                    if passing_index is not None and passing_index > 0:
                        previous = cells[passing_index - 1]
                        current = cells[passing_index]

                        fraction = (
                            previous["failure_probability"] - 1 / 3
                        ) / (
                            previous["failure_probability"]
                            - current["failure_probability"]
                        )
                        
                        if previous["N_total"] <= 0 or current["N_total"] <= 0:
                            print("Invalid measurement budget:")
                            print("State:", state)
                            print("m:", m)
                            print("epsilon:", epsilon)
                            print("estimator:", estimator)
                            print("Previous:", previous)
                            print("Current:", current)
                            raise ValueError("Measurement budget must be positive")

                        crossing = math.exp(
                            math.log(previous["N_total"])
                            + fraction * math.log(
                                current["N_total"] / previous["N_total"]
                            )
                        )

                    state_thresholds.append({
                        "state": state,
                        "m": m,
                        "epsilon": epsilon,
                        "estimator": estimator,
                        "N_interpolated": crossing,
                        "tau_interpolated": (
                            crossing * epsilon ** 2 / m ** 2
                        ),
                    })

    return state_thresholds


def _format_decimal_tick(value, _position):
    return f"{value:.12f}".rstrip("0").rstrip(".")


def _plot_threshold_figures(thresholds, state_thresholds, output_dir,
                            normalized=False):

    from matplotlib.lines import Line2D

    states = ("center", "hypercube", "boundary")
    estimators = ("mean", "shrinkage", "projection")

    estimator_markers = {
        "mean": "o",
        "shrinkage": "s",
        "projection": "^",
    }

    estimator_labels = {
        "mean": "Sample mean",
        "shrinkage": "Shrinkage",
        "projection": "Projection",
    }

    line_styles = {
        "mean": "-",
        "shrinkage": "--",
        "projection": ":",
    }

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
            linestyle=line_styles[estimator],
            marker=estimator_markers[estimator],
            linewidth=1.3,
            markersize=5,
            label=estimator_labels[estimator],
        )
        for estimator in estimators
    ]

    # ---------------------------------------------------------
    # Figure 1: Separate thresholds for each state (3x3 grid).
    # Rows = state types; columns = epsilon values.
    # ---------------------------------------------------------

    figure, axes = plt.subplots(
        3, 3,
        figsize=(13, 11),
        sharex=True,
        layout="constrained",
    )

    for i, state in enumerate(states):
        for j, epsilon in enumerate(PRECISIONS):
            ax = axes[i, j]

            for estimator in estimators:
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
                    linestyle=line_styles[estimator],
                    marker=estimator_markers[estimator],
                    markersize=4,
                    linewidth=1.2,
                    label=estimator_labels[estimator],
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

            if i == 2:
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
    # Figure 2: Worst of the three states (3x1 grid).
    # One panel per epsilon.
    # ---------------------------------------------------------

    figure, axes = plt.subplots(
        1, 3,
        figsize=(14, 4.8),
        sharex=True,
        layout="constrained",
    )

    for j, epsilon in enumerate(PRECISIONS):
        ax = axes[j]

        for estimator in estimators:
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
                linestyle=line_styles[estimator],
                marker=estimator_markers[estimator],
                markersize=4,
                linewidth=1.2,
                label=estimator_labels[estimator],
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

    axes[0].set_ylabel(ylabel)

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

    Each figure contains a 3x2 grid:
        - Rows: epsilon values
        - Columns: mean and shrinkage estimators

    The x-axis is the analytical MSE, and the y-axis is the
    empirical MSE. The dashed diagonal represents perfect agreement.
    """

    states = ("center", "hypercube", "boundary")
    estimators = ("mean", "shrinkage")
    estimator_labels = {
        "mean": "Sample mean",
        "shrinkage": "Shrinkage",
    }

    # Assign a consistent color to each value of m.
    palette = plt.get_cmap("viridis")(
        np.linspace(0.1, 0.85, len(OBSERVABLE_COUNTS))
    )
    colors = dict(zip(OBSERVABLE_COUNTS, palette))

    for state in states:
        # Select all data belonging to this state and the two estimators.
        state_rows = [
            row for row in rows
            if row["state"] == state
            and row["estimator"] in estimators
            and math.isfinite(row["analytic_mse"])
        ]

        # Use common axis limits across all six panels in this figure.
        all_mse = [
            value
            for row in state_rows
            for value in (row["analytic_mse"], row["mse"])
        ]
        axis_max = max(all_mse) * 1.05

        figure, axes = plt.subplots(
            3, 2,
            figsize=(10, 12),
            sharex=True,
            sharey=True,
            layout="constrained",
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
                    f"{estimator_labels[estimator]}, "
                    rf"$\varepsilon={epsilon:g}$"
                )
                ax.grid(alpha=0.2)

                if i == 2:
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
    Generate a 3x3 grid of failure-probability plots.

    Rows correspond to state types.
    Columns correspond to error tolerances epsilon.

    Each panel shows all tested values of m and all three estimators.
    Estimators are distinguished by color and line style.
    Values of m are distinguished by marker shape.
    Markers are staggered across estimators to make overlapping
    curves identifiable.
    """

    # Different line styles identify the estimators.
    line_styles = {
        "mean": "-",
        "shrinkage": "--",
        "projection": ":",
    }

    # Different markers identify the number of observables.
    marker_list = ("o", "s", "^", "D", "v", "P", "X", "*")
    m_values = sorted(set(row["m"] for row in rows))
    markers = {
        m: marker_list[i % len(marker_list)]
        for i, m in enumerate(m_values)
    }

    # One row of panels per state; one column per epsilon.
    figure, axes = plt.subplots(
        3, 3,
        figsize=(15, 12),
        sharex=True,
        sharey=True,
        layout="constrained",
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
                        linestyle=line_styles[estimator],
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

            if i == 2:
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
            linestyle=line_styles[estimator],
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


def make_empirical_threshold_figure(rows, thresholds, output_dir):
    """
    Generate figures of N_{2/3} * epsilon^2 versus m.

    Produces:
        1. A 3x3 grid with state-specific thresholds.
        2. A 3x1 grid using the worst of the three state types.
    """
    state_thresholds = estimate_state_thresholds(rows)

    _plot_threshold_figures(
        thresholds,
        state_thresholds,
        output_dir,
        normalized=False,
    )


def make_tau_threshold_figure(rows, thresholds, output_dir):
    """
    Generate figures of tau_{2/3} versus m.

    Produces:
        1. A 3x3 grid with state-specific thresholds.
        2. A 3x1 grid using the worst of the three state types.
    """
    state_thresholds = estimate_state_thresholds(rows)

    _plot_threshold_figures(
        thresholds,
        state_thresholds,
        output_dir,
        normalized=True,
    )


def summarize(rows, thresholds, elapsed, repetitions, seed):
    analytic_rows = [row for row in rows if math.isfinite(row["analytic_mse"])]
    z_scores = [(row["mse"] - row["analytic_mse"]) / row["mse_se"] for row in analytic_rows]
    relative_errors = [abs(row["mse"] / row["analytic_mse"] - 1) for row in analytic_rows]
    fits = []
    for estimator in ESTIMATORS:
        selected = [row for row in thresholds if row["estimator"] == estimator]
        design = np.array([[1, math.log(row["m"]), math.log(1 / row["epsilon"])] for row in selected])
        coefficients = np.linalg.lstsq(design, np.log([row["N_interpolated"] for row in selected]), rcond=None)[0]
        fits.append({"estimator": estimator, "m_exponent": float(coefficients[1]), "inverse_epsilon_exponent": float(coefficients[2]), "scaled_tau_threshold_min": min(row["tau_interpolated"] for row in selected), "scaled_tau_threshold_max": max(row["tau_interpolated"] for row in selected)})
    return {
        "seed": seed, "radius": RADIUS,
        "m_values": OBSERVABLE_COUNTS, "epsilons": PRECISIONS, "taus": TAUS,
        "repetitions_per_cell": repetitions, "measurement_cells": len(rows) // len(ESTIMATORS),
        "independent_measurement_repetitions": repetitions * len(rows) // len(ESTIMATORS),
        "estimators_paired_on_identical_data": True,
        "elapsed_seconds": elapsed,
        "analytic_risk_check": {"comparisons": len(z_scores), "maximum_absolute_standardized_error": max(abs(z) for z in z_scores), "maximum_relative_error": max(relative_errors)},
        "threshold_method": "First grid crossing of maximum empirical failure across three radii; log-N interpolation. CIs are pointwise Wilson intervals, not simultaneous coverage.",
        "scaling_fits": fits,
    }


def main():
    # print(anticommuting_strings(6))

    output_dir = "data"
    repetitions = 5000
    seed = 5678
    
    # verify_measurement_model() # No need to run this every time
    

    start_time = time.perf_counter()
    rows = run_sweep(repetitions, seed)
    thresholds = estimate_thresholds(rows)
    # state_thresholds = estimate_state_thresholds(rows)
    end_time = time.perf_counter()

    write_csv(f"{output_dir}/results.csv", rows)
    write_csv(f"{output_dir}/thresholds.csv", thresholds)
    
    make_mse_figures(rows, output_dir)
    make_failure_rate_figure(rows, output_dir)
    make_empirical_threshold_figure(rows, thresholds, output_dir)
    make_tau_threshold_figure(rows, thresholds, output_dir)

    summary = summarize(rows, thresholds, end_time - start_time, repetitions, seed)
    
    with open(os.path.join(output_dir, "summary.json"), "w") as stream:
        stream.write(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
