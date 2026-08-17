# FLAM — Parametric Curve Parameter Estimation

## 1. Objective

The objective of this assignment is to determine the unknown parameters `θ`, `M`, and `X` in the given parametric curve using the supplied `(x, y)` dataset.

The parameter constraints specified in the assignment are:

* `0° < θ < 50°`
* `-0.05 < M < 0.05`
* `0 < X < 100`
* `6 < t < 60`

---

## 2. Parametric Equation

The given curve is:

```text
x = t*cos(θ) - exp(M|t|)*sin(0.3t)*sin(θ) + X

y = 42 + t*sin(θ) + exp(M|t|)*sin(0.3t)*cos(θ)
```

The supplied dataset contains the observed `x` and `y` coordinates, while the parameter `t` is not explicitly provided.

---

## 3. Dataset

The analysis was performed using the company-provided:

```text
UVCE_BTech_Flam_Resource.csv
```

The dataset contains:

* 1500 data points
* 2 columns: `x` and `y`

No synthetic or externally generated dataset was used for the parameter estimation.

---

## 4. Approach

A direct assumption that the rows of the CSV correspond to uniformly increasing values of `t` does not work because the dataset does not provide `t` and the points are not necessarily ordered by parameter value.

Instead, the geometry of the parametric equation can be used to recover the hidden parameter `t`.

Starting from:

```text
x = t*cos(θ) - E*sin(θ) + X

y = 42 + t*sin(θ) + E*cos(θ)
```

where:

```text
E = exp(M|t|)*sin(0.3t)
```

Consider the projection:

```text
t = (x - X)*cos(θ) + (y - 42)*sin(θ)
```

The oscillatory terms cancel because:

```text
-E*sin(θ)*cos(θ) + E*cos(θ)*sin(θ) = 0
```

Therefore, for a candidate `θ` and `X`, the corresponding hidden `t` value can be recovered directly from every observed point.

The perpendicular component is then:

```text
-(x - X)*sin(θ) + (y - 42)*cos(θ)
```

which should satisfy:

```text
exp(M|t|)*sin(0.3t)
```

This gives a nonlinear parameter estimation problem involving only the three unknowns:

```text
θ, M, X
```

---

## 5. Optimization

A two-stage optimization procedure was used.

### Stage 1 — Global Search

Differential Evolution was used to search the complete allowed parameter space:

```text
0 < θ < 50
-0.05 < M < 0.05
0 < X < 100
```

This reduces the possibility of getting trapped in an incorrect local solution.

### Stage 2 — Local Refinement

The result from the global search was used as the initial point for bounded nonlinear least-squares optimization using `scipy.optimize.least_squares`.

The final parameters were selected by minimizing the residual between the observed data and the curve represented by the estimated parameters.

---

## 6. Estimated Parameters

The optimizer produced:

```text
θ = 29.9999729321°
M = 0.0299999969
X = 54.9999982128
```

These values are effectively:

```text
θ = 30°
M = 0.03
X = 55
```

Therefore, the final answer is:

```text
(θ, M, X) = (30°, 0.03, 55)
```

---

## 7. Fit Quality

Using the estimated parameters, the reconstruction produced:

```text
Total L1 distance        = 0.0052451377
Mean L1 distance         = 0.0000034968
Maximum coordinate error = 0.0000152551
```

The recovered hidden parameter range was:

```text
Minimum t = 6.0494054727
Maximum t = 59.9951707023
```

which lies within the assignment's specified interval.

---

## 8. Visualization

The repository includes `fit_plot.png`, which compares the supplied company dataset with the reconstructed parametric curve.

The observed points and fitted curve overlap almost completely, consistent with the very small L1 error.

---

## 9. Files

```text
FLAM_ASSESSMENT/
│
├── UVCE_BTech_Flam_Resource.csv
├── requirements.txt
├── solve_parameters.py
├── plot_curve.py
├── results.txt
├── fit_plot.png
└── README.md
```

### File descriptions

| File                           | Purpose                                     |
| ------------------------------ | ------------------------------------------- |
| `UVCE_BTech_Flam_Resource.csv` | Company-provided dataset                    |
| `requirements.txt`             | Required Python libraries                   |
| `solve_parameters.py`          | Parameter estimation and error calculation  |
| `plot_curve.py`                | Generates the observed-vs-fitted curve plot |
| `results.txt`                  | Numerical results produced by the solver    |
| `fit_plot.png`                 | Visualization of the fitted curve           |
| `README.md`                    | Explanation of methodology and final result |

---

## 10. How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the parameter estimation:

```bash
python solve_parameters.py
```

Then generate the visualization:

```bash
python plot_curve.py
```

The estimated parameters are also saved automatically in:

```text
results.txt
```

---

## 11. Final Submission

The estimated unknown variables are:

```text
θ = 30°
M = 0.03
X = 55
```

These satisfy all parameter constraints specified in the assignment.
