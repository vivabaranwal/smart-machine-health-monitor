# Smart Machine Health Monitor

### Predictive Maintenance & Anomaly Detection for Industrial Telemetry

An end-to-end machine learning system that simulates real-time sensor telemetry from a
fleet of industrial machines, detects anomalies with an unsupervised Isolation Forest
model, and reports detection performance across the fleet.

**Team:** Arnab Mishra · Viva Baranwal · Aarohi Bhakuni · Deepthi Appana

---

## Overview

Unplanned machine failure is expensive. This project demonstrates a monitoring pipeline
that flags degrading equipment *before* it fails, giving maintenance teams a lead time
window to act.

The system has three layers:

1. **Data Simulator** — generates synthetic multi-sensor telemetry for 10 machines with
   deliberately injected failure events, so detection accuracy can be measured against
   known ground truth.
2. **ML Engine** — an Isolation Forest trained on eight telemetry features performs
   unsupervised anomaly detection without needing labelled failure data.
3. **Reporting Layer** — a performance matrix plus five charts covering catch rate,
   detection lead time, fleet stability, and diagnostic comparisons.

## Results

| Metric | Value |
|---|---|
| Machines monitored | 10 |
| Telemetry records | 5,000 |
| Actual failure events | 110 |
| Anomalies detected | 100 |
| Overall detection rate | **91.11%** |
| Average model confidence | **90.50%** |

Per-machine detection rates cluster tightly in the 86–94% band, indicating the model
generalises consistently across the fleet rather than overfitting to a few machines.

## Dataset

`predictive_maintenance_dataset.csv` — 5,000 rows × 16 columns, spanning
2024-01-01 to 2024-04-14 at 30-minute intervals.

**Sensor features**

| Column | Description |
|---|---|
| `temperature_C` | Operating temperature in Celsius |
| `vibration_mm_s` | Vibration amplitude in mm/s |
| `pressure_bar` | Internal pressure in bar |
| `rpm` | Rotational speed |
| `oil_level_pct` | Lubricant level as a percentage |
| `humidity_pct` | Ambient humidity |
| `current_draw_A` | Electrical current draw in amperes |
| `operating_load_hours` | Cumulative load hours |

**Derived / target columns**

| Column | Description |
|---|---|
| `health_index` | Composite health score (0–100) |
| `remaining_useful_life_hours` | Estimated hours until failure |
| `anomaly_score` | Model-assigned anomaly score |
| `anomaly_flag` | Binary anomaly indicator |
| `failure_event` | Ground-truth failure marker |
| `detection_lead_time_hours` | Warning time ahead of failure |

The dataset is regenerated deterministically by the notebook (`SEED = 42`), so results
are fully reproducible.

## Models

### Unsupervised — anomaly detection

**Isolation Forest** — chosen because failure data is scarce and expensive to label in
real industrial settings. The algorithm isolates outliers by random partitioning,
requiring no failure labels at training time.

```
IsolationForest(n_estimators=200, contamination=0.08, random_state=42)
```

Trained on the eight raw sensor features plus `health_index`.

### Supervised — regression and classification

Three supervised models are trained on the same eight features with an 80/20 split and
standardised inputs.

| Model | Task | Target | Key result |
|---|---|---|---|
| Linear Regression | Regression | `remaining_useful_life_hours` | R² = 0.120, MAE = 11.19 h |
| Bayesian Logistic Regression | Classification | `failure_event` | ROC-AUC = 0.986, recall = 1.000 |
| SVM (RBF kernel) | Classification | `failure_event` | ROC-AUC = 0.982, recall = 0.909 |

**On the imbalanced classes.** Only 2.2% of records are failure events, so a model that
always predicts "no failure" would score 97.8% accuracy while catching nothing. Both
classifiers therefore use `class_weight='balanced'` with stratified splits, and are
evaluated on precision, recall and ROC-AUC rather than accuracy.

**On the regression result.** The low R² is a property of the data rather than a
modelling error: the simulator defines RUL as a countdown to the next scheduled failure
timestamp, so it is driven by the event schedule rather than by sensor physics. The
fitted coefficients remain physically sensible — `health_index` increases predicted
life while vibration and temperature reduce it.

**On the Bayesian treatment.** A Gaussian prior over the weights makes the MAP estimate
equivalent to L2-regularised logistic regression; a Laplace approximation around that
estimate recovers the posterior covariance, yielding 95% credible intervals per
feature. These show that `health_index`, `pressure_bar` and `oil_level_pct` carry
genuine evidence about failure, while `rpm` and `operating_load_hours` do not.

## Visualisations

| File | Chart |
|---|---|
| `slide5_donut.png` | Aggregate anomaly catch rate |
| `slide6_scatter.png` | Detection lead time vs operating load |
| `slide7_line.png` | Fleet-wide detection stability |
| `slide8_histogram.png` | Statistical distribution of detection rates |
| `slide9_bar.png` | Actual failures vs captured anomalies |
| `linear_regression_diagnostics.png` | Predicted vs actual RUL, residual distribution |
| `classifier_comparison.png` | ROC curves and confusion matrices for both classifiers |

## Getting Started

```bash
git clone https://github.com/vivabaranwal/smart-machine-health-monitor.git
cd smart-machine-health-monitor

pip install -r requirements.txt

jupyter notebook Predictive_Maintenance_System.ipynb
```

Run all cells top to bottom. The notebook regenerates the dataset, trains the model,
and reproduces every chart.

## Project Structure

```
smart-machine-health-monitor/
├── Predictive_Maintenance_System.ipynb   # Full pipeline
├── predictive_maintenance_dataset.csv    # Generated telemetry
├── requirements.txt
├── slide5_donut.png
├── slide6_scatter.png
├── slide7_line.png
├── slide8_histogram.png
├── slide9_bar.png
├── linear_regression_diagnostics.png     # Regression diagnostics
└── classifier_comparison.png             # Classifier ROC + confusion matrices
```

## Tech Stack

Python · pandas · NumPy · scikit-learn · SciPy · Matplotlib · Jupyter
