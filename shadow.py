import numpy as np
from itertools import product

################
## Parameters ##
################
n = 2         # Number of qubits
d = 2**n      # Space dimension
m = d**2 - 1  # Number of operators (max is d**2 - 1)
h = 100000    # Number of times we measure each operator
N = m * h     # Total measurements
q = 1/2
verbose = False

# assert m is on the right range
if not (1 <= m <= d**2 - 1):
    raise ValueError("Invalid number of observables")

#########################
## One Qubit Operators ##
#########################
I = np.array([[1, 0], [0, 1]], dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
eye = np.eye(2**n)

ops = [I, X, Y, Z]

##########################
## Generate Pauli Basis ##
##########################
pauli_basis = []
for indices in product(range(4), repeat=n):
    # Exclude the identity operator I ⊗ ... ⊗ I
    if all(i == 0 for i in indices):
        continue

    P = ops[indices[0]]
    for i in indices[1:]:
        P = np.kron(P, ops[i])

    pauli_basis.append(P)

# There should be d^2 - 1 traceless Pauli strings
assert len(pauli_basis) == d**2 - 1

#######################
## Construct O, Q, T ##
#######################
# Select m linearly independent observables
O = pauli_basis[:m]

# Since Tr(O_i O_j) = d * delta_ij:
Q = O.copy()

# Remaining operators complete the traceless Hermitian basis
T = pauli_basis[m:]

###########################
## Verify the Conditions ##
###########################

# Tr(O_i Q_a) = d * delta_ia
for i in range(m):
    for a in range(m):
        value = np.trace(O[i] @ Q[a])
        expected = d if i == a else 0
        assert np.isclose(value, expected)

# Tr(O_i T_b) = 0
for i in range(m):
    for Tb in T:
        assert np.isclose(np.trace(O[i] @ Tb), 0)

if verbose: print("All dual-basis conditions verified.")

#################################
## Define theta, phi, and rho0 ##
#################################

seed = 69
rng = np.random.default_rng(seed) # Create seeded default rng

theta = (q/np.sqrt(m))*np.array(rng.uniform(-1, 1, size=len(Q)), dtype=complex)
phi = np.array(rng.uniform(-1, 1, size=len(T)), dtype=complex)
rho0 = (1/2**n)*np.eye(2**n, 2**n, dtype=complex) # For the time being, rho0 is the identity normalized

# Compute rho given parameters
rho = rho0
for a in range(len(Q)):
    rho += (1/d) * theta[a] * Q[a]
for b in range(len(T)):
    rho += (1/d) * phi[b] * T[b]

if verbose:
    print(f"theta = {theta}")
    print(f"phi = {phi}")
    print(f"rho0 = \n{rho0}")
    print(f"rho = \n{rho}\n")


#############
## Compute ##
#############

# Below what we mean by probabiliy is, when measuring ρ,
#   prob_up is the probability that all qubits are measured up
#   prob_down is the probability that all qubits are measured down

# The arrays below holds the true probabilities computed numerically
v = np.zeros(m)              # True v(ρ)
true_prob = np.zeros([m, 2]) # True probabilities

dataset = np.zeros([m, 2])  # This is where we store our measurements
vhat = np.zeros(m)          # Estimated \hat{v}(ρ)
est_prob = np.zeros([m, 2]) # Estimated probabilities

v_error = np.zeros(m)
prob_up_error = np.zeros(m)
prob_down_error = np.zeros(m)

for i in range(m):
    # Obtain true v_i(ρ)
    v[i] = float(np.real(np.trace(rho @ O[i])))

    # intermediate step to obtain probabilities so we can sample them
    proj_up = (1/2)*(eye + O[i])
    proj_down = (1/2)*(eye - O[i])

    prob_up = float(np.real(np.trace(proj_up @ rho)))
    prob_down = float(np.real(np.trace(proj_down @ rho)))

    true_prob[i] = [prob_up, prob_down]

    # Sample these probabilities h times
    # Our strategy is to measure each observable equally
    samples = rng.choice([0, 1], size=h, p=true_prob[i]) # Arrays of 0's and 1's
    # Counring how many times 0's and 1's were measured
    count = np.bincount(samples, minlength=2) #count[0] is the number of 0 outcomes (+1 measurements), count[1] is the number of 1 outcomes (-1 measurements)
    dataset[i] = count

    # Given our samples and our counts of them, 
    est_prob_up = dataset[i, 0]/h
    est_prob_down = dataset[i, 1]/h

    est_prob[i] = [est_prob_up, est_prob_down]

    # Expected value of the measurement from -1 to 1
    vhat[i] = est_prob_up - est_prob_down

    v_error[i] = abs(v[i] - vhat[i])
    prob_up_error[i] = abs(true_prob[i][0] - est_prob[i][0])
    prob_down_error[i] = abs(true_prob[i][1] - est_prob[i][1])

headers = [
    "i",
    "v(rho)",
    "vhat(rho)",
    "|v - vhat|",
    "true p(+1)",
    "est p(+1)",
    "|p(+1) error|",
    "true p(-1)",
    "est p(-1)",
    "|p(-1) error|",
]
rows = [
    [
        i,
        v[i],
        vhat[i],
        v_error[i],
        true_prob[i][0],
        est_prob[i][0],
        prob_up_error[i],
        true_prob[i][1],
        est_prob[i][1],
        prob_down_error[i],
    ]
    for i in range(m)
]

formatted_rows = [
    [f"{value:d}" if column == 0 else f"{value:.3f}" for column, value in enumerate(row)]
    for row in rows
]
widths = [
    max(len(headers[column]), *(len(row[column]) for row in formatted_rows))
    for column in range(len(headers))
]
separator = "+-" + "-+-".join("-" * width for width in widths) + "-+"

print(separator)
print("| " + " | ".join(header.ljust(widths[column]) for column, header in enumerate(headers)) + " |")
print(separator)
for row in formatted_rows:
    print("| " + " | ".join(value.rjust(widths[column]) for column, value in enumerate(row)) + " |")
print(separator)
print(f"Average |v - vhat| error:      {np.mean(v_error):.3g}")
print(f"Average p(+1) error:           {np.mean(prob_up_error):.3g}")
print(f"Average p(-1) error:           {np.mean(prob_down_error):.3g}")