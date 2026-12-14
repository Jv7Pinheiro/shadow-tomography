import csv
import json
import math
import os
import time

import numpy as np
np.set_printoptions(threshold=np.inf, linewidth=200)

OBSERVABLE_COUNTS = (3, 5, 9, 17, 33, 65, 129)
# Different number of m
# These particular m's have been chosen for m = 2n+1 for n number of qubits (1,2,4,8,16,32,64)
# The value 2n + 1 is not arbitrary, it is the maximum group size for the anticommuting group for n qubits

PRECISIONS = [0.05, 0.075, 0.10]      # Different error tolerances ε
# TAUS = (0.25, 0.4, 0.6, 0.8, 1.0, 1.1, 1.17, 1.25, 1.6, 2.0, 3.0, 4.0) # Different constants on N = Θ(m^2/ε^2)
TAUS = (0.25, 0.4, 0.6, 0.8, 1.0, 1.025, 1.05, 1.1, 1.125, 1.15, 1.16, 1.165, 1.17, 1.25, 1.6, 2.0, 3.0, 4.0) # Different constants on N = Θ(m^2/ε^2)
STATES = ["center", "hypercube", "boundary", "axis"] # Different types of states ρ, they are all the maximally mixed state I/d, what changes in each is the θ 
# Recall that we define ρ = ρ0 + 1/d Σi \θi Qi. Then:
# - center: Corresponds to \θi = 0 for all i
# - hypercube: States with coordianates of equal magnitude, chosen to correspond to the hypercube construction in the theoretical lower bound
# - boundary: States lying on the boundary of the allowed parameter ball
# - axis: States that also lie on the boundary of the allowed parameter ball, but with all of the perturbation placed on a single observable
# Specifically, for center, hypercube, and boundary we define θi = (q/\sqrt{m}) * si with si \in {+1, -1} being an alternating sign pattern, and q is:
# - center: 0 (no perturbation)
# - hypercube: 4\epsilon
# - boundary: radius (one of the values in RADII below)
# For axis we instead define θ = (q, 0, ..., 0) with q = radius
# It does not matter which observable gets the q. All of our estimators treat every observable in the same way, so (q, 0, ..., 0) and (0, ..., 0, q) give the same error distribution
# So boundary and axis have the same norm, they are the two extreme ways of distributing that norm: evenly over all observables, or all of it on one observable
# Notice something important:
# ||θ||_2 = \sqrt{ \sum_{i=1}^m \frac{q^2}{m} si^2 } = \sqrt{\frac{q}{m} m} = q
# So q is exactly the Euclidean distance from the center of the parameter ball (for axis we also have ||θ||_2 = q)

# Can introducing bias reduce the number of copies needed to estimate theta with accuracy ε?
ESTIMATORS = ("mean", "cs_shrinkage", "rt_shrinkage", "projection")
LABELS = {"mean": "Sample mean",                     # Idea: Estimate every coordinate using its observed frequencies, Biased: No
          "cs_shrinkage": "Constant-risk Shrinkage", # Idea: Multiply the sample mean by a number smaller than one that only depends on the number of measurements, Biased: Yes
          "rt_shrinkage": "Radius-tuned Shrinkage",  # Idea: Multiply the sample mean by a number smaller than one that is chosen using the radius, Biased: Yes
          "projection": "Projection"                 # Idea: Project the sample mean onto the allowed parameter ball, Biased: Generally yes
          }
COLORS = {"mean": "#245b99", 
          "cs_shrinkage": "#9a6fb0", 
          "rt_shrinkage": "#bd5532", 
          "projection": "#328060"
          }
# The two dictionaries below are only used for plotting, just like COLORS
# Every estimator gets its own line style and its own marker, so the curves can still be told apart when two colors look alike
LINE_STYLES = {"mean": "-", 
               "cs_shrinkage": "-.", 
               "rt_shrinkage": "--", 
               "projection": ":"
               }
MARKERS = {"mean": "o", 
           "cs_shrinkage": "D", 
           "rt_shrinkage": "s", 
           "projection": "^"
           }
RADII = (0.4, 0.5, 0.8) # These are our r. Each radius establishes the parameter constraint ||θ||_2 \leq radius, and each radius gets its own full sweep
# These particular radii have been chosen for three reasons:
# - 0.5 is the radius of all of our previous experiments, so we can compare against them
# - 0.4 is the smallest radius we can use, because the hypercube state has ||θ||_2 = 4ε and it must stay inside the ball for our largest ε = 0.10
# - 0.8 is twice 0.4, so (ε = 0.05, r = 0.4) and (ε = 0.10, r = 0.8) have the same ratio ε/r. If the gain from bias only depends on ε/r, these two must agree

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


def run_sweep(repetitions, seed, radius):
    rows = []
    N_values = np.zeros([len(OBSERVABLE_COUNTS), len(PRECISIONS), len(TAUS), 2])
    for obs_index, m in enumerate(OBSERVABLE_COUNTS):
        for precision_index, epsilon in enumerate(PRECISIONS):
            for state_index, state in enumerate(STATES):
                # Construct theta
                q = 0.0 # state == center
                if state == "hypercube":
                    q = 4 * epsilon
                elif state == "boundary" or state == "axis":
                    q = radius
                sign_array = np.where(np.arange(m) % 2, -1, 1)
                theta = q * sign_array / math.sqrt(m)
                if state == "axis":
                    # For axis, all of the perturbation goes to the first observable and the other observables get zero
                    theta = np.zeros(m)
                    theta[0] = q

                # Loop over different number of "measurements" N via tau since N = tau*(m^2/ε^2)
                for tau_index, tau in enumerate(TAUS):
                    # Generate an rng seed for this test specifications
                    # Notice that radius is not part of the seed, so the sweeps of different radii reuse the same random numbers
                    # In particular, center and hypercube do not depend on the radius, so their measurements are exactly the same for every radius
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

                    # This is for the radius-tuned shrinkage estimator
                    # Our mean does not take advantage of the fact that ||θ||_2 \leq radius
                    # So we shrink our estimate towards the zero vector
                    # For example:
                    # If shrinkage = 1, don't shrink at all
                    # If shrinkage = 0.9, reduce each coordinate by 10%
                    # If shirnkage = 0.5, reduce each coordinate by half
                    # If shrinkage is very close to zero, we pull the estimate strongly towards the origin
                    rt_shrinkage = N*radius**2 / (N*radius**2 + m**2)
                    # This is an estimate of the actual shrink parameter. The true parameter would be N*radius**2 / (N*radius**2 + m**2 - mq**2)
                    # We, however, would not know q in the real world scenario, so we ignore it in the computation

                    # This is for the constant-risk shrinkage estimator
                    # Just like the radius-tuned shrinkage estimator above, we multiply the sample mean by a number smaller than one
                    # The difference is how that number is chosen. Here it only depends on the number of measurements per observable, it does not use radius at all
                    # It is called constant-risk because with this choice the part of the variance that depends on q and the squared bias cancel each other exactly
                    # So its mean squared error is m / (sqrt(N_per_observable) + 1)^2 for every theta, no matter what q is
                    cs_shrinkage = math.sqrt(N_per_observable) / (math.sqrt(N_per_observable) + 1)

                    # This is for the projection estimator
                    # The idea is similar to the shrinkage estimator, but now instead of shrinking everything towards the zero vector
                    # We only shrink thetas towards the zero vector if ||θ_est||_2 > radius
                    # How much we srhink by (if that is the case) os radius/||θ_est||_2
                    # So the idea behing projection estimation is to project the sampled mean onto the parameter ball
                    norms = np.linalg.norm(mean, axis=1) 
                    scales = np.minimum(1.0, radius / np.maximum(norms, np.finfo(float).tiny)) # we just have np.maximum(norms, np.finfo(float).tiny) in case norms is 0 so we don't divide by 0
                    # print(f"[DEBUG] norms = \n{norms}")
                    # print(f"[DEBUG] scales = \n{scales}")
                    
                    estimates = {
                        "mean": mean,
                        "cs_shrinkage": cs_shrinkage * mean,
                        "rt_shrinkage": rt_shrinkage * mean,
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
                        shrinkage_factor = math.nan # Only the two shrinkage estimators have a shrinkage factor, for the others it stays nan
                        if estimator == "mean":
                            analytic_mse = baseline_risk
                        elif estimator == "cs_shrinkage":
                            shrinkage_factor = cs_shrinkage
                            analytic_mse = cs_shrinkage ** 2 * baseline_risk + (1 - cs_shrinkage) ** 2 * q ** 2 # This simplifies to m / (sqrt(N_per_observable) + 1)^2
                        elif estimator == "rt_shrinkage":
                            shrinkage_factor = rt_shrinkage
                            analytic_mse = rt_shrinkage ** 2 * baseline_risk + (1 - rt_shrinkage) ** 2 * q ** 2
                        else:
                            analytic_mse = math.nan
                            assert np.all(empirical_mse <= baseline_errors + 1e-12)

                        rows.append({
                            "radius": radius, "m": m, "qubits": (m - 1) // 2, "epsilon": epsilon,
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
                            "projection_fraction": float(np.mean(norms > radius)) if estimator == "projection" else math.nan,
                            "shrinkage_factor": shrinkage_factor,
                            "blah": 0.0
                        })
        table = [
            f"Completed m={m}, radius={radius:g}",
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


def estimate_thresholds(rows, radius):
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
                    "radius": radius, "m": m, "epsilon": epsilon, "estimator": estimator,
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


def estimate_state_thresholds(rows, radius):
    """
    Estimate N_{2/3} separately for each state type.

    Uses the same first-crossing and log-N interpolation procedure
    as estimate_thresholds(), but does not maximize over states.
    """
    state_thresholds = []

    for state in STATES:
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
                        "radius": radius,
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


def summarize(rows, thresholds, elapsed, repetitions, seed, radius):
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
        "seed": seed, "radius": radius,
        "m_values": OBSERVABLE_COUNTS, "epsilons": PRECISIONS, "taus": TAUS,
        "repetitions_per_cell": repetitions, "measurement_cells": len(rows) // len(ESTIMATORS),
        "independent_measurement_repetitions": repetitions * len(rows) // len(ESTIMATORS),
        "estimators_paired_on_identical_data": True,
        "elapsed_seconds": elapsed,
        "analytic_risk_check": {"comparisons": len(z_scores), "maximum_absolute_standardized_error": max(abs(z) for z in z_scores), "maximum_relative_error": max(relative_errors)},
        "threshold_method": "First grid crossing of maximum empirical failure across the tested states; log-N interpolation. CIs are pointwise Wilson intervals, not simultaneous coverage.",
        "scaling_fits": fits,
    }


def main():
    # print(anticommuting_strings(6))

    output_dir = "data"
    repetitions = 10000
    seed = 5678
    
    # verify_measurement_model() # No need to run this every time

    # The hypercube state has ||θ||_2 = 4ε, so it only lies inside the parameter ball if 4ε <= radius
    # Also, rho is only a valid density matrix if ||θ||_2 <= 1, so every radius has to be smaller than 1
    assert 4 * max(PRECISIONS) <= min(RADII) + 1e-12 and max(RADII) < 1

    # Every radius gets its own full sweep
    # We keep the results of all the radii in the same lists, every row remembers which radius it belongs to
    all_rows = []
    all_thresholds = []
    all_state_thresholds = []
    summaries = []
    for radius in RADII:
        start_time = time.perf_counter()
        rows = run_sweep(repetitions, seed, radius)
        thresholds = estimate_thresholds(rows, radius)
        state_thresholds = estimate_state_thresholds(rows, radius)
        end_time = time.perf_counter()

        summaries.append(summarize(rows, thresholds, end_time - start_time, repetitions, seed, radius))
        all_rows.extend(rows)
        all_thresholds.extend(thresholds)
        all_state_thresholds.extend(state_thresholds)

    write_csv(f"{output_dir}/results.csv", all_rows)
    write_csv(f"{output_dir}/thresholds.csv", all_thresholds)
    
    with open(os.path.join(output_dir, "summary.json"), "w") as stream:
        stream.write(json.dumps(summaries, indent=2) + "\n")
    print(json.dumps(summaries, indent=2), flush=True)

    # Everything above this point computes the experiment, everything below only draws figures from its results
    # We import plotting.py here instead of at the top of this file because plotting.py itself imports the experiment settings (PRECISIONS, STATES, ESTIMATORS, ...) from this file
    # If the two files imported each other at the top, Python would be in the middle of loading one of them when the other one asks for it
    import plotting

    for radius in RADII:
        # Select the results that belong to this radius
        rows = [row for row in all_rows if row["radius"] == radius]
        thresholds = [row for row in all_thresholds if row["radius"] == radius]
        state_thresholds = [row for row in all_state_thresholds if row["radius"] == radius]

        plotting.make_mse_figures(rows, radius, output_dir)
        plotting.make_failure_rate_figure(rows, radius, output_dir)
        plotting.make_empirical_threshold_figure(thresholds, state_thresholds, radius, output_dir)
        plotting.make_tau_threshold_figure(thresholds, state_thresholds, radius, output_dir)
        plotting.make_worst_case_mse_figure(rows, radius, output_dir)

    # This figure compares the radii against each other, so it needs the thresholds of all the radii at once
    plotting.make_gain_figure(all_thresholds, output_dir)


if __name__ == "__main__":
    main()