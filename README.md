# TabPFN for quadrotor crash-imminent prediction

**Advent of TabPFN — Door 17: Robotics, Control & Sensing**

A quadrotor motor fails mid-flight. This entry uses TabPFN to detect the fault from sliding-window telemetry and trigger emergency hover before the spin becomes unrecoverable.

TabPFN achieves ROC-AUC 0.884 and average precision 0.597 on 5-fold group CV, ahead of XGBoost (0.858 / 0.533) and SVM (0.825 / 0.340). In the demo simulation, the probability crosses the 0.70 threshold 200 ms after the motor fails.

---

## Problem

A complete rotor loss causes a quadrotor to spin uncontrollably. Standard SE3 controllers can't compensate for it. If a classifier can fire early enough, the flight controller can switch to an emergency hover setpoint and reduce descent rate before the spin gets worse.

Task: given 100 ms of drone telemetry (velocity, angular velocity, motor commands), predict whether the drone will crash in the next 2 seconds.

---

## Dataset

160 RotorPy simulations (Crazyflie parameters):

| Split | Count | Description |
|---|---|---|
| Safe flights | 80 | Lissajous trajectories, no fault |
| Fault flights | 80 | Motor failure at random time t ∈ [3, 7]s, random rotor |

Simulations run at 50 Hz for 10 s. Features are extracted every 15 steps (300 ms) using a 5-step (100 ms) look-back window:

| Feature group | Features |
|---|---|
| Velocity statistics | mean + std of v_x, v_y, v_z (6) |
| Angular velocity | mean + std of ‖ω‖ (2) |
| Position drift | Δx, Δy, Δz from start (3) |
| Current angular velocity | ω_x, ω_y, ω_z (3) |
| Motor imbalance | variance of cmd_motor_speeds (1) |
| **Total** | **15 features** |

Labels use actual crash time (z < 0), not fault injection time. This matters: a window labeled against fault time would be 0 after the fault starts, even though that's exactly when the high angular velocity and motor speed variance appear. Using crash time means post-fault windows get label 1 when they should.

4,695 windows total: 532 crash-imminent (11.3%), 4,163 safe (88.7%).

```
data/telemetry_windows.csv   (4695 × 17: 15 features + crash_imminent + sim_id)
```

---

## Methods

Three classifiers, 5-fold group cross-validation (GroupKFold on sim_id — windows from the same simulation stay in the same fold):

| Model | Configuration |
|---|---|
| TabPFN v2 | `tabpfn-v2-classifier.ckpt`, n_estimators=4, CPU |
| XGBoost | n_estimators=200, max_depth=6, scale_pos_weight for class imbalance |
| SVM | RBF kernel, C=10, class_weight='balanced' + StandardScaler |

GroupKFold prevents the same flight from contributing both training and test windows. This matters: each simulation produces ~30 consecutive windows that are highly correlated. StratifiedKFold would split them naively and inflate scores.

---

## Results

| Model | ROC-AUC | Average Precision | F1 |
|---|---|---|---|
| **TabPFN** | **0.884 ± 0.009** | **0.597 ± 0.020** | **0.460** |
| XGBoost | 0.858 ± 0.013 | 0.533 ± 0.025 | 0.406 |
| SVM | 0.825 ± 0.014 | 0.340 ± 0.030 | 0.089 |

TabPFN leads on both threshold-free metrics. The average precision gap (0.597 vs 0.533) is the more informative number here: with 11% positive rate, the operating point that matters is high recall at acceptable precision, not overall AUC.

XGBoost needed manual `scale_pos_weight` tuning to handle the class imbalance. TabPFN got the same result without it, and led by 2.6 AUC points.

![ROC and PR curves](results/fig_roc.png)
![Model comparison](results/fig_summary.png)

---

## Demo

A single fault simulation runs to completion. TabPFN, trained on all 4,695 windows, computes crash probability at each 300 ms window in batch. The first time P(crash) > 0.70 is the simulated intervention point.

The probability stays low through t = 3.9 s, then crosses the 0.70 threshold at t = 4.20 s — 200 ms after fault onset. With a 50 Hz simulation and windows extracted every 15 steps (300 ms), t = 4.20 s is the first post-fault window.

![Demo figure](results/fig_demo.png)

`results/animation.gif` shows the top-down trajectory with the real-time probability bar.

---

## Why this setup

TabPFN fits the problem in a few concrete ways:

**Scale.** 530 positive examples is a small dataset. TabPFN is designed for this range; XGBoost needed class weighting and still trailed by 2.6 AUC points.

**No retraining for new conditions.** New flight regimes (wind, payload changes, different trajectories) can be added to the context at inference time. No gradient steps required.

**Tabular features, not sequences.** Windowed IMU statistics are naturally tabular. There's no need for an LSTM or temporal convolutional network; TabPFN handles the 15-feature vectors directly.

---

## Limitations

Standard TabPFN v2 on CPU takes about 150 s to train on 4,695 samples. Real-time closed-loop inference at 50 Hz is not feasible without either GPU inference, a much smaller context (subsampled to ~500 examples), or the faster gated model weights.

All data is from RotorPy simulation. Real-world transfer would need validation against hardware flight logs, where sensor noise and motor nonlinearities look different.

Only complete rotor loss was tested. Partial degradation or gradual bearing wear would need different features and probably different labeling.

---

## How to run

```bash
# install
python3.12 -m venv .venv && source .venv/bin/activate
pip install rotorpy tabpfn xgboost scikit-learn matplotlib pandas

# collect data (~3 min)
python 01_collect_data.py

# evaluate (~6 min, runs each model in a subprocess to avoid segfaults)
python 02_train_evaluate.py

# run demo
python 03_demo_loop.py

# generate figures and GIF
python 04_plot.py
```

Requires Python 3.12. TabPFN v2 weights download automatically from HuggingFace on first run. No API key required.

---

## File structure

```
door-17-robotics/
├── 01_collect_data.py      # 160 simulations → telemetry_windows.csv
├── 02_train_evaluate.py    # 5-fold CV: TabPFN vs XGBoost vs SVM
├── 03_demo_loop.py         # batch crash-probability demo with intervention
├── 04_plot.py              # ROC/PR curves, demo figure, animation GIF
├── data/
│   └── telemetry_windows.csv
└── results/
    ├── metrics.json
    ├── fig_roc.png
    ├── fig_demo.png
    ├── fig_summary.png
    └── animation.gif
```
