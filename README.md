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

## Model

**Isolation Forest** — chosen because failure data is scarce and expensive to label in
real industrial settings. The algorithm isolates outliers by random partitioning,
requiring no failure labels at training time.

```
IsolationForest(n_estimators=200, contamination=0.08, random_state=42)
```

Trained on the eight raw sensor features plus `health_index`.

## Visualisations

| File | Chart |
|---|---|
| `slide5_donut.png` | Aggregate anomaly catch rate |
| `slide6_scatter.png` | Detection lead time vs operating load |
| `slide7_line.png` | Fleet-wide detection stability |
| `slide8_histogram.png` | Statistical distribution of detection rates |
| `slide9_bar.png` | Actual failures vs captured anomalies |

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
└── slide9_bar.png
```

## Tech Stack

Python · pandas · NumPy · scikit-learn · SciPy · Matplotlib · Jupyter
