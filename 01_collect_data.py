"""
Collect training data: safe flights and motor-fault flights with Crazyflie.

For each simulation we extract time-windowed features from telemetry and label
each window: 1 if the drone crashes within the next HORIZON seconds, 0 otherwise.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from rotorpy.vehicles.multirotor import Multirotor
from rotorpy.vehicles.crazyflie_params import quad_params
from rotorpy.controllers.quadrotor_control import SE3Control
from rotorpy.trajectories.lissajous_traj import TwoDLissajous
from rotorpy.wind.default_winds import NoWind
from rotorpy.world import World
from rotorpy.simulate import simulate
from rotorpy.sensors.imu import Imu
from rotorpy.sensors.external_mocap import MotionCapture
from rotorpy.estimators.nullestimator import NullEstimator

T_STEP = 0.02      # 50 Hz simulation
T_TOTAL = 10.0     # seconds per simulation
N_SAFE = 80        # number of safe simulations
N_FAULT = 80       # number of fault simulations
FAULT_MIN = 3.0    # earliest motor fault time
FAULT_MAX = 7.0    # latest motor fault time
HORIZON = 2.0      # seconds: predict crash within this window
WINDOW_K = 5       # past steps to include in feature vector
SUBSAMPLE = 15     # sample every N-th timestep as a training window


def make_world():
    return World.empty((-4, 4, -4, 4, -0.1, 4))


def make_initial_state(rng):
    x0 = np.zeros(3)
    x0[2] = 1.0
    return {
        'x': x0,
        'v': np.zeros(3),
        'q': np.array([0., 0., 0., 1.]),
        'w': np.zeros(3),
        'wind': np.zeros(3),
        'rotor_speeds': np.array([1788.53] * 4),
    }


def make_trajectory(rng):
    A = rng.uniform(0.5, 1.5)
    B = rng.uniform(0.5, 1.5)
    return TwoDLissajous(A=A, B=B, a=1, b=2, delta=rng.uniform(0, np.pi),
                         x_offset=0, y_offset=0, height=1.0)


class FaultController:
    """SE3Control wrapper that kills one rotor at t_fault."""

    def __init__(self, base, t_fault, rotor_idx):
        self.base = base
        self.t_fault = t_fault
        self.rotor_idx = rotor_idx
        self.fault_active = False

    def update(self, t, state, flat_output):
        cmd = self.base.update(t, state, flat_output)
        if t >= self.t_fault:
            self.fault_active = True
            speeds = cmd['cmd_motor_speeds'].copy()
            speeds[self.rotor_idx] = 0.0
            cmd = dict(cmd)
            cmd['cmd_motor_speeds'] = speeds
        return cmd


def run_sim_proper(controller, vehicle, traj, rng, wind=None):
    world = make_world()
    init_state = make_initial_state(rng)
    if wind is None:
        wind = NoWind()
    imu = Imu()
    mocap = MotionCapture(sampling_rate=100)
    estimator = NullEstimator()

    result = simulate(
        world, init_state, vehicle, controller, traj, wind,
        imu, mocap, estimator,
        t_final=T_TOTAL, t_step=T_STEP,
        safety_margin=0.3, use_mocap=False, terminate=False,
    )
    return result


def crashed(state, t, world_z_min=-0.05):
    """Return True if the drone hit the ground at any point."""
    return np.any(state['x'][:, 2] < world_z_min)


def find_crash_time(state, t_arr, world_z_min=-0.05):
    """Return first timestamp where z < world_z_min, or None."""
    z = state['x'][:, 2]
    idx = np.where(z < world_z_min)[0]
    return t_arr[idx[0]] if len(idx) > 0 else None


def extract_features(state, ctrl, t_arr, crash_t=None):
    """
    For each timestep, extract a fixed-length feature vector and assign a label.

    Features at step i (uses window of WINDOW_K past steps):
        - mean and std of x-velocity over window (2)
        - mean and std of y-velocity over window (2)
        - mean and std of z-velocity over window (2)
        - mean and std of angular-velocity magnitude over window (2)
        - current position deviation from t=0 (3)
        - current angular velocity (3)
        - motor speed variance (1)
    Total: 15 features

    Label:
        1 if crash_t is known and the drone will crash within HORIZON seconds
        (i.e., t_now < crash_t and crash_t - t_now <= HORIZON)
    """
    n = len(t_arr)
    rows = []

    x_pos = state['x']        # (N, 3)
    v_vel = state['v']        # (N, 3)
    w_ang = state['w']        # (N, 3)
    motors = ctrl['cmd_motor_speeds']  # (N, 4)

    for i in range(WINDOW_K, n, SUBSAMPLE):
        window_v = v_vel[i - WINDOW_K:i]       # (K, 3)
        window_w = w_ang[i - WINDOW_K:i]       # (K, 3)
        w_mag = np.linalg.norm(window_w, axis=1)  # (K,)

        feat = np.concatenate([
            window_v.mean(axis=0),              # 3
            window_v.std(axis=0),               # 3
            w_mag.mean(keepdims=True),          # 1
            w_mag.std(keepdims=True),           # 1
            x_pos[i] - x_pos[0],               # 3 position drift
            w_ang[i],                           # 3 current angular vel
            [motors[i].var()],                  # 1 motor imbalance
        ])

        t_now = t_arr[i]
        if crash_t is not None and t_now < crash_t and crash_t - t_now <= HORIZON:
            label = 1
        else:
            label = 0

        rows.append(np.append(feat, label))

    return np.array(rows)  # (n_windows, n_features+1)


def main():
    rng = np.random.default_rng(42)
    all_rows = []
    all_sim_ids = []
    n_crashed = 0
    sim_id = 0

    print(f"Generating {N_SAFE} safe simulations...")
    for i in range(N_SAFE):
        vehicle = Multirotor(quad_params)
        ctrl = SE3Control(quad_params)
        traj = make_trajectory(rng)
        result = run_sim_proper(ctrl, vehicle, traj, rng)
        t_arr, state, cmd, flat, *_ = result

        if crashed(state, t_arr):
            # safe sim crashed unexpectedly — skip
            continue

        rows = extract_features(state, cmd, t_arr, crash_t=None)
        all_rows.append(rows)
        all_sim_ids.extend([sim_id] * len(rows))
        sim_id += 1

        if (i + 1) % 20 == 0:
            print(f"  safe: {i+1}/{N_SAFE}")

    print(f"Generating {N_FAULT} fault simulations...")
    for i in range(N_FAULT):
        vehicle = Multirotor(quad_params)
        base_ctrl = SE3Control(quad_params)
        t_fault = rng.uniform(FAULT_MIN, FAULT_MAX)
        rotor_idx = rng.integers(0, 4)
        ctrl = FaultController(base_ctrl, t_fault, rotor_idx)
        traj = make_trajectory(rng)
        result = run_sim_proper(ctrl, vehicle, traj, rng)
        t_arr, state, cmd, flat, *_ = result

        # Only use if the drone actually crashes after the fault
        if crashed(state, t_arr):
            n_crashed += 1
            crash_t = find_crash_time(state, t_arr)
            rows = extract_features(state, cmd, t_arr, crash_t=crash_t)
            all_rows.append(rows)
        else:
            # Fault didn't cause crash — all windows are safe
            rows = extract_features(state, cmd, t_arr, crash_t=None)
            all_rows.append(rows)
        all_sim_ids.extend([sim_id] * len(rows))
        sim_id += 1

        if (i + 1) % 20 == 0:
            print(f"  fault: {i+1}/{N_FAULT} ({n_crashed} crashed)")

    data = np.vstack(all_rows)
    n_features = data.shape[1] - 1
    feature_names = (
        ['v_mean_x', 'v_mean_y', 'v_mean_z']
        + ['v_std_x', 'v_std_y', 'v_std_z']
        + ['w_mag_mean', 'w_mag_std']
        + ['dx', 'dy', 'dz']
        + ['wx', 'wy', 'wz']
        + ['motor_var']
    )
    assert len(feature_names) == n_features, f"{len(feature_names)} != {n_features}"

    df = pd.DataFrame(data, columns=feature_names + ['crash_imminent'])
    df['crash_imminent'] = df['crash_imminent'].astype(int)
    df['sim_id'] = all_sim_ids

    Path('data').mkdir(exist_ok=True)
    df.to_csv('data/telemetry_windows.csv', index=False)

    pos = int(df['crash_imminent'].sum())
    neg = len(df) - pos
    print(f"\nDataset: {len(df)} windows, {pos} crash-imminent (+), {neg} safe (-)")
    print(f"Crashes induced: {n_crashed}/{N_FAULT}")
    print("Saved: data/telemetry_windows.csv")


if __name__ == '__main__':
    main()
