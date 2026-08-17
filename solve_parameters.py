import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, least_squares


# FLAM PARAMETRIC CURVE - PARAMETER ESTIMATION

DATA_FILE = "UVCE_BTech_Flam_Resource.csv"

# Assignment constraints
THETA_MIN = 0.0
THETA_MAX = 50.0

M_MIN = -0.05
M_MAX = 0.05

X_MIN = 0.0
X_MAX = 100.0

T_MIN = 6.0
T_MAX = 60.0


# 1. LOAD DATA

data = pd.read_csv(DATA_FILE)

x = data["x"].to_numpy(dtype=float)
y = data["y"].to_numpy(dtype=float)

print("=" * 65)
print("FLAM PARAMETRIC CURVE PARAMETER ESTIMATION")
print("=" * 65)

print(f"\nDataset       : {DATA_FILE}")
print(f"Number points : {len(data)}")
print(f"Columns       : {list(data.columns)}")


# 2. IMPORTANT GEOMETRIC TRANSFORMATION

def calculate_hidden_t(theta_degrees, X):

    theta = np.deg2rad(theta_degrees)

    t = (
        (x - X) * np.cos(theta)
        + (y - 42.0) * np.sin(theta)
    )

    return t


def perpendicular_residuals(params):

    theta_degrees, M, X = params

    theta = np.deg2rad(theta_degrees)

    # Recover hidden t from the geometric projection.
    t = calculate_hidden_t(theta_degrees, X)

    # Perpendicular coordinate.
    v = (
        -(x - X) * np.sin(theta)
        + (y - 42.0) * np.cos(theta)
    )

    # Expected perpendicular component.
    expected_v = (
        np.exp(M * np.abs(t))
        * np.sin(0.3 * t)
    )

    residual = v - expected_v

    # Penalize points whose recovered t falls outside
    # the assignment's valid interval.
    lower_violation = np.maximum(T_MIN - t, 0.0)
    upper_violation = np.maximum(t - T_MAX, 0.0)

    penalty = 10.0 * (
        lower_violation + upper_violation
    )

    return np.concatenate(
        [residual, penalty]
    )


def objective(params):

    residual = perpendicular_residuals(params)

    return np.mean(residual ** 2)


# 3. GLOBAL SEARCH

print("\nSearching parameter space...")

global_result = differential_evolution(
    objective,
    bounds=[
        (THETA_MIN, THETA_MAX),
        (M_MIN, M_MAX),
        (X_MIN, X_MAX)
    ],
    seed=42,
    popsize=20,
    maxiter=1000,
    tol=1e-10,
    polish=True
)

global_guess = global_result.x

print("\nGlobal search result:")
print(f"theta = {global_guess[0]:.10f}")
print(f"M     = {global_guess[1]:.10f}")
print(f"X     = {global_guess[2]:.10f}")


# 4. LOCAL REFINEMENT

print("\nRefining solution...")

lower_bounds = [
    THETA_MIN,
    M_MIN,
    X_MIN
]

upper_bounds = [
    THETA_MAX,
    M_MAX,
    X_MAX
]

refined_result = least_squares(
    perpendicular_residuals,
    x0=global_guess,
    bounds=(lower_bounds, upper_bounds),
    max_nfev=50000,
    xtol=1e-14,
    ftol=1e-14,
    gtol=1e-14
)

theta_estimated = refined_result.x[0]
M_estimated = refined_result.x[1]
X_estimated = refined_result.x[2]


# 5. RECOVER t VALUES

t_recovered = calculate_hidden_t(
    theta_estimated,
    X_estimated
)


# 6. RECONSTRUCT ORIGINAL CURVE

theta = np.deg2rad(theta_estimated)

wave = (
    np.exp(M_estimated * np.abs(t_recovered))
    * np.sin(0.3 * t_recovered)
)

x_predicted = (
    t_recovered * np.cos(theta)
    - wave * np.sin(theta)
    + X_estimated
)

y_predicted = (
    42.0
    + t_recovered * np.sin(theta)
    + wave * np.cos(theta)
)


# 7. L1 DISTANCE

x_error = np.abs(x_predicted - x)
y_error = np.abs(y_predicted - y)

total_L1 = np.sum(
    x_error + y_error
)

mean_L1 = np.mean(
    x_error + y_error
)


# 8. DISPLAY RESULTS

print("\n" + "=" * 65)
print("FINAL ESTIMATED PARAMETERS")
print("=" * 65)

print(
    f"\ntheta = {theta_estimated:.10f} degrees"
)

print(
    f"M     = {M_estimated:.10f}"
)

print(
    f"X     = {X_estimated:.10f}"
)

print("\n" + "=" * 65)
print("FIT QUALITY")
print("=" * 65)

print(
    f"\nTotal L1 distance : {total_L1:.10f}"
)

print(
    f"Mean L1 distance  : {mean_L1:.10f}"
)

print(
    f"Maximum coordinate error : "
    f"{max(np.max(x_error), np.max(y_error)):.10f}"
)

print("\n" + "=" * 65)
print("RECOVERED t RANGE")
print("=" * 65)

print(
    f"\nMinimum t = {np.min(t_recovered):.10f}"
)

print(
    f"Maximum t = {np.max(t_recovered):.10f}"
)

print("\n" + "=" * 65)


# 9. SAVE RESULTS

with open(
    "results.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "FLAM Parametric Curve Assignment\n"
    )

    file.write("=" * 60 + "\n\n")

    file.write(
        "Estimated Unknown Parameters\n"
    )

    file.write("-" * 60 + "\n")

    file.write(
        f"theta = {theta_estimated:.10f} degrees\n"
    )

    file.write(
        f"M = {M_estimated:.10f}\n"
    )

    file.write(
        f"X = {X_estimated:.10f}\n"
    )

    file.write("\n")

    file.write(
        "Rounded submission values\n"
    )

    file.write("-" * 60 + "\n")

    file.write(
        f"theta = {theta_estimated:.4f} degrees\n"
    )

    file.write(
        f"M = {M_estimated:.6f}\n"
    )

    file.write(
        f"X = {X_estimated:.4f}\n"
    )

    file.write("\n")

    file.write(
        "Fit Quality\n"
    )

    file.write("-" * 60 + "\n")

    file.write(
        f"Total L1 distance = {total_L1:.10f}\n"
    )

    file.write(
        f"Mean L1 distance = {mean_L1:.10f}\n"
    )

    file.write(
        f"Maximum coordinate error = "
        f"{max(np.max(x_error), np.max(y_error)):.10f}\n"
    )

    file.write("\n")

    file.write(
        "Recovered t range\n"
    )

    file.write("-" * 60 + "\n")

    file.write(
        f"Minimum t = {np.min(t_recovered):.10f}\n"
    )

    file.write(
        f"Maximum t = {np.max(t_recovered):.10f}\n"
    )

print("\nResults saved to: results.txt")