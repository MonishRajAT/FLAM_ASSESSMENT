import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# FLAM PARAMETRIC CURVE VISUALIZATION

DATA_FILE = "UVCE_BTech_Flam_Resource.csv"

# Estimated parameters from solve_parameters.py
THETA = 29.9999729321
M = 0.0299999969
X = 54.9999982128


# 1. LOAD DATASET

data = pd.read_csv(DATA_FILE)

x_observed = data["x"].to_numpy(dtype=float)
y_observed = data["y"].to_numpy(dtype=float)


# 2. RECOVER HIDDEN t VALUES

theta = np.deg2rad(THETA)

t = (
    (x_observed - X) * np.cos(theta)
    + (y_observed - 42.0) * np.sin(theta)
)


# 3. RECONSTRUCT CURVE

wave = (
    np.exp(M * np.abs(t))
    * np.sin(0.3 * t)
)

x_predicted = (
    t * np.cos(theta)
    - wave * np.sin(theta)
    + X
)

y_predicted = (
    42.0
    + t * np.sin(theta)
    + wave * np.cos(theta)
)


# 4. SORT FOR CLEAN PLOT

order = np.argsort(t)

t_sorted = t[order]
x_predicted_sorted = x_predicted[order]
y_predicted_sorted = y_predicted[order]


# 5. CREATE PLOT

plt.figure(figsize=(10, 7))

plt.scatter(
    x_observed,
    y_observed,
    s=10,
    alpha=0.5,
    label="Company Dataset"
)

plt.plot(
    x_predicted_sorted,
    y_predicted_sorted,
    linewidth=2,
    label="Fitted Parametric Curve"
)

plt.xlabel("x")
plt.ylabel("y")

plt.title(
    "FLAM Parametric Curve — Observed vs Fitted"
)

plt.legend()

plt.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    "fit_plot.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("Plot saved as: fit_plot.png")