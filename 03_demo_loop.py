"""
Demo: TabPFN crash-imminent prediction driving emergency hover.

Runs one fault simulation, extracts all telemetry windows, then runs
TabPFN in batch to compute crash probability at each time step.
Identifies the first step where P(crash) > THRESHOLD as the simulated
intervention point, plots the trajectory and probability curve.

Saves:
  results/demo_trajectory.npz   -- time, position, tabpfn_proba, intervention_t
  results/demo_trajectory.png   -- 3-panel figure
"""

import os
os.environ['TABPFN_ALLOW_CPU_LARGE_DATASET'] = '1'

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from tabpfn import TabPFNClassifier

from rotorpy.vehicles.crazyflie_params import quad_params
from rotorpy.vehicles.multirotor import Multirotor
from rotorpy.controllers.quadrotor_control import SE3Control
from rotorpy.trajectories.lissajous_traj import TwoDLissajous

Path('results').mkdir(exist_ok=True)

THRESHOLD = 0.70
T_FAULT = 4.0
ROTOR_IDX = 0
T_END = 8.0
DT = 0.02   # match training timestep (T_STEP=0.02 in 01_collect_data.py)
WINDOW_K = 5
SUBSAMPLE = 15


class FaultController:
    def __init__(self, base, t_fault, rotor_idx):
        self.base = base
        self.t_fault = t_fault
        self.rotor_idx = rotor_idx

    def update(self, t, state, flat_output):
        cmd = self.base.update(t, state, flat_output)
        if t >= self.t_fault:
            speeds = cmd['cmd_motor_speeds'].copy()
            speeds[self.rotor_idx] = 0.0
            cmd = dict(cmd)
            cmd['cmd_motor_speeds'] = speeds
        return cmd


def extract_window_features(state_buf, cmd_buf, pos_start):
    vels = np.array([s['v'] for s in state_buf])
    omegas = np.array([s['w'] for s in state_buf])
    motor_cmds = np.array(cmd_buf)  # commanded speeds, shape (K, 4)

    omega_mags = np.linalg.norm(omegas, axis=1)
    pos_drift = state_buf[-1]['x'] - pos_start  # cumulative drift from sim start

    return np.array([
        vels[:, 0].mean(), vels[:, 1].mean(), vels[:, 2].mean(),
        vels[:, 0].std(),  vels[:, 1].std(),  vels[:, 2].std(),
        omega_mags.mean(), omega_mags.std(),
        pos_drift[0], pos_drift[1], pos_drift[2],
        omegas[-1, 0], omegas[-1, 1], omegas[-1, 2],
        float(motor_cmds[-1].var()),  # variance of 4 commanded motor speeds at current step
    ], dtype=np.float32)


def run_simulation():
    """Run fault simulation, return all states, times, and commanded motor speeds."""
    traj = TwoDLissajous(
        A=1.5, B=1.5, a=1.0, b=2.0,
        delta=0, x_offset=0, y_offset=0, height=1.5,
        yaw_bool=False
    )
    base_ctrl = SE3Control(quad_params)
    fault_ctrl = FaultController(base_ctrl, T_FAULT, ROTOR_IDX)
    quad = Multirotor(quad_params)

    state = {
        'x': np.array([0.0, 0.0, 1.5]),
        'v': np.zeros(3),
        'q': np.array([0.0, 0.0, 0.0, 1.0]),
        'w': np.zeros(3),
        'wind': np.zeros(3),
        'rotor_speeds': np.array([1788.5, 1788.5, 1788.5, 1788.5]),
    }

    n_steps = int(T_END / DT)
    states = []
    times = []
    cmd_speeds = []  # commanded motor speeds at each step

    for i in range(n_steps):
        t = i * DT
        flat = traj.update(t)
        cmd = fault_ctrl.update(t, state, flat)
        cmd_speeds.append(cmd['cmd_motor_speeds'].copy())  # store before step
        state = quad.step(state, cmd, DT)
        states.append({k: v.copy() for k, v in state.items()})
        times.append(t)

        # Stop if crashed
        if state['x'][2] < -0.1:
            print(f"  Crash at t={t:.2f}s (z={state['x'][2]:.2f})")
            break

    return np.array(times), states, cmd_speeds


def compute_probabilities(clf, states, cmd_speeds, pos_start):
    """Batch extract features from all windows, run TabPFN once."""
    feature_rows = []
    step_indices = []

    state_buf = []
    cmd_buf = []
    for i, (s, cs) in enumerate(zip(states, cmd_speeds)):
        state_buf.append(s)
        cmd_buf.append(cs)
        if len(state_buf) > WINDOW_K:
            state_buf.pop(0)
            cmd_buf.pop(0)
        if len(state_buf) == WINDOW_K and i % SUBSAMPLE == 0:
            feats = extract_window_features(state_buf, cmd_buf, pos_start)
            feature_rows.append(feats)
            step_indices.append(i)

    if not feature_rows:
        return np.zeros(len(states)), np.array([])

    X_demo = np.array(feature_rows)
    print(f"  Running TabPFN on {len(X_demo)} windows in batch...")
    probas_at_steps = clf.predict_proba(X_demo)[:, 1]

    # Expand back to per-step array (fill between subsample points)
    probas = np.zeros(len(states))
    for idx, proba in zip(step_indices, probas_at_steps):
        probas[idx] = proba
    # Forward-fill between subsample points
    last = 0.0
    for i in range(len(probas)):
        if probas[i] > 0:
            last = probas[i]
        else:
            probas[i] = last

    return probas, probas_at_steps


def plot_demo(times, positions, probas, intervention_t):
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    fig.suptitle('TabPFN Crash-Imminent Prediction — Emergency Hover Demo', fontsize=13)

    ax = axes[0]
    ax.plot(times, positions[:, 2], 'b-', lw=1.5, label='Altitude (z)')
    ax.axvline(T_FAULT, color='red', ls='--', lw=1.2, label=f'Motor failure (t={T_FAULT}s)')
    if intervention_t is not None:
        ax.axvline(intervention_t, color='darkorange', ls='-', lw=2.0,
                   label=f'Emergency hover triggered (t={intervention_t:.2f}s)')
    ax.set_ylabel('z [m]')
    ax.legend(fontsize=8)
    ax.set_ylim(-0.2, 2.5)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(times, positions[:, 0], 'b-', lw=1.2, label='x')
    ax.plot(times, positions[:, 1], 'g-', lw=1.2, label='y')
    ax.axvline(T_FAULT, color='red', ls='--', lw=1.2)
    if intervention_t is not None:
        ax.axvline(intervention_t, color='darkorange', ls='-', lw=2.0)
    ax.set_ylabel('x, y [m]')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.fill_between(times, 0, probas, color='purple', alpha=0.3, label='P(crash imminent)')
    ax.plot(times, probas, 'purple', lw=1.5)
    ax.axhline(THRESHOLD, color='darkorange', ls=':', lw=1.5, label=f'Threshold={THRESHOLD}')
    ax.axvline(T_FAULT, color='red', ls='--', lw=1.2, label='Motor failure')
    if intervention_t is not None:
        ax.axvline(intervention_t, color='darkorange', ls='-', lw=2.0,
                   label=f'Intervention (t={intervention_t:.2f}s)')
    ax.set_ylabel('P(crash)')
    ax.set_xlabel('Time [s]')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/demo_trajectory.png', dpi=150, bbox_inches='tight')
    print("Saved results/demo_trajectory.png")
    plt.close()


def main():
    # Train on full dataset
    print("Loading dataset...")
    df = pd.read_csv('data/telemetry_windows.csv')
    X_train = df.drop(columns=['crash_imminent', 'sim_id'], errors='ignore').values.astype(np.float32)
    y_train = df['crash_imminent'].values.astype(int)
    print(f"  {len(y_train)} windows, {y_train.sum()} crash-imminent")

    print("Training TabPFN on full dataset...")
    clf = TabPFNClassifier(
        model_path='tabpfn-v2-classifier.ckpt',
        device='cpu', n_estimators=4,
        ignore_pretraining_limits=True,
    )
    clf.fit(X_train, y_train)
    print("  Done.")

    # Run fault simulation
    print("\nRunning fault simulation...")
    times, states, cmd_speeds = run_simulation()
    positions = np.array([s['x'] for s in states])
    pos_start = positions[0]
    print(f"  {len(times)} steps, final z={positions[-1, 2]:.2f}m")

    # Batch-compute crash probabilities
    print("\nComputing crash probabilities (batch)...")
    probas, _ = compute_probabilities(clf, states, cmd_speeds, pos_start)

    # Find intervention point
    intervention_t = None
    fault_step = int(T_FAULT / DT)
    for i in range(fault_step, len(times)):
        if probas[i] >= THRESHOLD:
            intervention_t = times[i]
            break

    if intervention_t is not None:
        reaction_time = intervention_t - T_FAULT
        print(f"\nResult: Emergency hover triggered at t={intervention_t:.2f}s "
              f"(fault at t={T_FAULT}s, reaction time {reaction_time:.2f}s)")
    else:
        print("\nResult: No emergency triggered (crash probability stayed below threshold)")

    np.savez('results/demo_trajectory.npz',
             times=times, positions=positions, probas=probas,
             intervention_t=np.array([intervention_t if intervention_t else np.nan]),
             fault_t=np.array([T_FAULT]))

    plot_demo(times, positions, probas, intervention_t)
    print("Done.")


if __name__ == '__main__':
    main()
