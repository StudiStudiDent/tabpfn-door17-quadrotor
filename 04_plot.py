"""
Generate publication-quality figures:
  results/fig_roc.png       -- ROC + PR curves for all models
  results/fig_demo.png      -- demo trajectory with crash probability
  results/fig_features.png  -- feature importance (XGBoost)
  results/animation.gif     -- animated 3D trajectory (optional, slow)
"""

import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation, PillowWriter
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, auc
from pathlib import Path

Path('results').mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})

COLORS = {
    'TabPFN':  '#2563eb',   # blue
    'XGBoost': '#16a34a',   # green
    'SVM':     '#dc2626',   # red
}


def fig_roc():
    data = np.load('results/roc_curves.npz')
    y_true = data['y_true']
    model_preds = {
        'TabPFN':  data['tabpfn'],
        'XGBoost': data['xgboost'],
        'SVM':     data['svm'],
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ROC
    ax = axes[0]
    for name, preds in model_preds.items():
        fpr, tpr, _ = roc_curve(y_true, preds)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, color=COLORS[name], label=f'{name} (AUC={roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.4, label='Random')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2)

    # PR
    ax = axes[1]
    baseline = y_true.mean()
    for name, preds in model_preds.items():
        prec, rec, _ = precision_recall_curve(y_true, preds)
        ap = auc(rec, prec)
        ax.plot(rec, prec, lw=2, color=COLORS[name], label=f'{name} (AP={ap:.3f})')
    ax.axhline(baseline, ls='--', color='k', lw=1, alpha=0.4, label=f'Random ({baseline:.2f})')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2)

    plt.suptitle('Crash-Imminent Prediction — 5-Fold CV', fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig('results/fig_roc.png', dpi=150, bbox_inches='tight')
    print('Saved results/fig_roc.png')
    plt.close()


def fig_demo():
    data = np.load('results/demo_trajectory.npz', allow_pickle=True)
    times = data['times']
    positions = data['positions']
    probas = data['probas']
    intervention_t = float(data['intervention_t'][0])
    fault_t = float(data['fault_t'][0])

    fig = plt.figure(figsize=(12, 9))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

    # 3D trajectory
    ax3d = fig.add_subplot(gs[:, 0], projection='3d')
    # Color by time segment: pre-fault, post-fault, post-intervention
    idx_fault = np.searchsorted(times, fault_t)
    idx_int = np.searchsorted(times, intervention_t) if not np.isnan(intervention_t) else len(times)

    ax3d.plot(positions[:idx_fault, 0], positions[:idx_fault, 1], positions[:idx_fault, 2],
              'b-', lw=1.5, label='Normal flight', alpha=0.8)
    ax3d.plot(positions[idx_fault:idx_int, 0], positions[idx_fault:idx_int, 1],
              positions[idx_fault:idx_int, 2], 'r-', lw=2, label='Fault (before intervention)')
    if idx_int < len(times):
        ax3d.plot(positions[idx_int:, 0], positions[idx_int:, 1], positions[idx_int:, 2],
                  color='darkorange', lw=2, label='Post-intervention', alpha=0.8)
    ax3d.set_xlabel('x [m]'); ax3d.set_ylabel('y [m]'); ax3d.set_zlabel('z [m]')
    ax3d.set_title('Drone Trajectory (3D)')
    ax3d.legend(fontsize=8, loc='upper right')
    ax3d.set_zlim(0, positions[:, 2].max() + 0.5)

    # Altitude
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(times, positions[:, 2], color='steelblue', lw=1.5)
    ax.axvline(fault_t, color='red', ls='--', lw=1.5, label=f'Motor failure (t={fault_t:.1f}s)')
    if not np.isnan(intervention_t):
        ax.axvline(intervention_t, color='darkorange', ls='-', lw=2,
                   label=f'Emergency hover (t={intervention_t:.2f}s)')
    ax.set_ylabel('Altitude z [m]')
    ax.set_title('Altitude over time')
    ax.legend(fontsize=8)
    ax.set_ylim(-0.2, positions[:, 2].max() + 0.5)
    ax.grid(True, alpha=0.2)

    # XY position
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(times, positions[:, 0], color='royalblue', lw=1.2, label='x')
    ax.plot(times, positions[:, 1], color='seagreen', lw=1.2, label='y')
    ax.axvline(fault_t, color='red', ls='--', lw=1.5)
    if not np.isnan(intervention_t):
        ax.axvline(intervention_t, color='darkorange', ls='-', lw=2)
    ax.set_ylabel('x, y [m]')
    ax.set_title('Horizontal position')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    # Crash probability
    ax = fig.add_subplot(gs[2, 1])
    ax.fill_between(times, 0, probas, color='#7c3aed', alpha=0.25)
    ax.plot(times, probas, color='#7c3aed', lw=2, label='P(crash imminent) — TabPFN')
    ax.axhline(0.70, color='darkorange', ls=':', lw=1.5, label='Decision threshold (0.70)')
    ax.axvline(fault_t, color='red', ls='--', lw=1.5, label=f'Motor failure')
    if not np.isnan(intervention_t):
        ax.axvline(intervention_t, color='darkorange', ls='-', lw=2,
                   label=f'Intervention Δt={intervention_t - fault_t:.2f}s after fault')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('P(crash)')
    ax.set_title('TabPFN crash probability')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=7.5)
    ax.grid(True, alpha=0.2)

    plt.suptitle('TabPFN Crash-Imminent Prediction — Emergency Hover Demo', fontsize=13)
    plt.savefig('results/fig_demo.png', dpi=150, bbox_inches='tight')
    print('Saved results/fig_demo.png')
    plt.close()


def fig_summary():
    with open('results/metrics.json') as f:
        results = json.load(f)

    models = [r['model'] for r in results]
    aucs = [r['roc_auc_mean'] for r in results]
    auc_stds = [r['roc_auc_std'] for r in results]
    aps = [r['avg_precision_mean'] for r in results]
    ap_stds = [r['avg_precision_std'] for r in results]
    colors = [COLORS[m] for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(models))
    width = 0.5

    ax = axes[0]
    bars = ax.bar(x, aucs, width, yerr=auc_stds, capsize=5,
                  color=colors, alpha=0.85, edgecolor='white')
    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylabel('ROC-AUC')
    ax.set_title('ROC-AUC (5-fold CV ± std)')
    ax.set_ylim(0.75, 0.95)
    ax.grid(True, axis='y', alpha=0.3)
    for bar, val in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                f'{val:.3f}', ha='center', va='bottom', fontsize=10)

    ax = axes[1]
    bars = ax.bar(x, aps, width, yerr=ap_stds, capsize=5,
                  color=colors, alpha=0.85, edgecolor='white')
    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylabel('Average Precision')
    ax.set_title('Average Precision (5-fold CV ± std)')
    ax.set_ylim(0.2, 0.75)
    ax.grid(True, axis='y', alpha=0.3)
    for bar, val in zip(bars, aps):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', va='bottom', fontsize=10)

    plt.suptitle('Crash-Imminent Prediction Performance', fontsize=13)
    plt.tight_layout()
    plt.savefig('results/fig_summary.png', dpi=150, bbox_inches='tight')
    print('Saved results/fig_summary.png')
    plt.close()


def make_gif():
    """Animate the drone trajectory as a 2D top-down + altitude view."""
    data = np.load('results/demo_trajectory.npz', allow_pickle=True)
    times = data['times']
    positions = data['positions']
    probas = data['probas']
    intervention_t = float(data['intervention_t'][0])
    fault_t = float(data['fault_t'][0])

    # Subsample for GIF speed
    step = 5
    t_sub = times[::step]
    pos_sub = positions[::step]
    prob_sub = probas[::step]
    n = len(t_sub)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.patch.set_facecolor('#1a1a2e')
    for ax in axes:
        ax.set_facecolor('#16213e')
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_edgecolor('#334155')

    # Top-down trajectory
    ax1 = axes[0]
    trail_len = 40
    traj_line, = ax1.plot([], [], 'w-', lw=1, alpha=0.5)
    drone_dot, = ax1.plot([], [], 'o', ms=10, color='cyan')
    ax1.set_xlim(-2.5, 2.5); ax1.set_ylim(-2.5, 2.5)
    ax1.set_xlabel('x [m]', color='white'); ax1.set_ylabel('y [m]', color='white')
    ax1.set_title('Top-down view', color='white')
    ax1.set_aspect('equal')

    # Probability bar
    ax2 = axes[1]
    prob_bar = ax2.barh(['P(crash)'], [0], color='#7c3aed', height=0.4)
    ax2.set_xlim(0, 1)
    ax2.axvline(0.70, color='darkorange', ls='--', lw=2)
    ax2.set_xlabel('Crash probability', color='white')
    ax2.set_title('TabPFN prediction', color='white')
    ax2.yaxis.set_tick_params(labelcolor='white')
    time_text = ax2.text(0.05, 0.85, '', transform=ax2.transAxes, color='white', fontsize=11)
    status_text = ax2.text(0.05, 0.75, '', transform=ax2.transAxes, fontsize=11)

    def update(frame):
        i = frame
        trail_start = max(0, i - trail_len)
        traj_line.set_data(pos_sub[trail_start:i, 0], pos_sub[trail_start:i, 1])
        drone_dot.set_data([pos_sub[i, 0]], [pos_sub[i, 1]])
        p = prob_sub[i]
        prob_bar[0].set_width(p)
        bar_color = '#ef4444' if p >= 0.70 else ('#f59e0b' if p >= 0.40 else '#7c3aed')
        prob_bar[0].set_color(bar_color)
        drone_dot.set_color('#ef4444' if t_sub[i] >= fault_t else 'cyan')
        time_text.set_text(f't = {t_sub[i]:.2f}s')
        if t_sub[i] < fault_t:
            status_text.set_text('Status: Normal')
            status_text.set_color('#4ade80')
        elif not np.isnan(intervention_t) and t_sub[i] >= intervention_t:
            status_text.set_text('EMERGENCY HOVER')
            status_text.set_color('#f97316')
        else:
            status_text.set_text('FAULT DETECTED')
            status_text.set_color('#ef4444')
        return traj_line, drone_dot, prob_bar[0], time_text, status_text

    ani = FuncAnimation(fig, update, frames=n, interval=50, blit=True)
    writer = PillowWriter(fps=20)
    ani.save('results/animation.gif', writer=writer)
    print('Saved results/animation.gif')
    plt.close()


def make_comparison_gif():
    """Side-by-side comparison: Sim A (crash) vs Sim B (TabPFN hover) vs Sim C (timer baseline)."""
    data = np.load('results/demo_closedloop.npz', allow_pickle=True)
    times_a = data['times_a']
    positions_a = data['positions_a']
    probas = data['probas']
    times_b = data['times_b']
    positions_b = data['positions_b']
    times_c = data['times_c'] if 'times_c' in data else None
    positions_c = data['positions_c'] if 'positions_c' in data else None
    intervention_t = float(data['intervention_t'][0])
    fault_t = float(data['fault_t'][0])

    # Pad shorter trajectory to match length for synchronized animation
    t_max_list = [times_a[-1], times_b[-1]]
    if times_c is not None:
        t_max_list.append(times_c[-1])
    t_max = max(t_max_list)
    step = 5  # subsample

    # Compute dynamic y-limit from actual flight data
    pos_list = [positions_a, positions_b]
    if positions_c is not None:
        pos_list.append(positions_c)
    z_max = max(p[:, 2].max() for p in pos_list)
    alt_ylim = (-0.3, z_max + 0.5)
    PROB_SCALE = z_max  # maps P∈[0,1] to [0, z_max] on altitude axis

    t_sub_a = times_a[::step]
    pos_sub_a = positions_a[::step]
    prob_sub_a = probas[::step]

    t_sub_b = times_b[::step]
    pos_sub_b = positions_b[::step]

    t_sub_c = times_c[::step] if times_c is not None else None
    pos_sub_c = positions_c[::step] if positions_c is not None else None

    n_frames = max(len(t_sub_a), len(t_sub_b))
    if t_sub_c is not None:
        n_frames = max(n_frames, len(t_sub_c))
    # Pad with last position
    if len(t_sub_a) < n_frames:
        pad = n_frames - len(t_sub_a)
        t_sub_a = np.concatenate([t_sub_a, np.full(pad, t_sub_a[-1])])
        pos_sub_a = np.concatenate([pos_sub_a, np.tile(pos_sub_a[-1], (pad, 1))])
        prob_sub_a = np.concatenate([prob_sub_a, np.full(pad, prob_sub_a[-1])])
    if len(t_sub_b) < n_frames:
        pad = n_frames - len(t_sub_b)
        t_sub_b = np.concatenate([t_sub_b, np.full(pad, t_sub_b[-1])])
        pos_sub_b = np.concatenate([pos_sub_b, np.tile(pos_sub_b[-1], (pad, 1))])
    if t_sub_c is not None and len(t_sub_c) < n_frames:
        pad = n_frames - len(t_sub_c)
        t_sub_c = np.concatenate([t_sub_c, np.full(pad, t_sub_c[-1])])
        pos_sub_c = np.concatenate([pos_sub_c, np.tile(pos_sub_c[-1], (pad, 1))])

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.patch.set_facecolor('#1a1a2e')
    fig.suptitle('Without TabPFN                      |                      With TabPFN Intervention',
                 color='white', fontsize=12, y=0.98)

    for ax in axes.flat:
        ax.set_facecolor('#16213e')
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_edgecolor('#334155')

    ax_traj_a, ax_traj_b = axes[0, 0], axes[0, 1]
    ax_alt_a,  ax_alt_b  = axes[1, 0], axes[1, 1]

    trail_len = 40
    lim = 2.5

    for ax, title in [(ax_traj_a, 'No intervention'), (ax_traj_b, 'Emergency hover')]:
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_xlabel('x [m]', color='white'); ax.set_ylabel('y [m]', color='white')
        ax.set_title(title, color='white', fontsize=10)
        ax.set_aspect('equal')

    trail_a, = ax_traj_a.plot([], [], 'w-', lw=1, alpha=0.5)
    dot_a,   = ax_traj_a.plot([], [], 'o', ms=10, color='cyan')
    status_a  = ax_traj_a.text(0.05, 0.92, '', transform=ax_traj_a.transAxes,
                                fontsize=9, color='#4ade80')

    trail_b, = ax_traj_b.plot([], [], 'w-', lw=1, alpha=0.5)
    dot_b,   = ax_traj_b.plot([], [], 'o', ms=10, color='cyan')
    status_b  = ax_traj_b.text(0.05, 0.92, '', transform=ax_traj_b.transAxes,
                                fontsize=9, color='#4ade80')

    # Altitude panels
    for ax, title in [(ax_alt_a, 'Altitude — no intervention'),
                      (ax_alt_b, 'Altitude — emergency hover')]:
        ax.set_xlim(0, t_max + 0.2)
        ax.set_ylim(*alt_ylim)
        ax.set_xlabel('Time [s]', color='white')
        ax.set_ylabel('z [m]', color='white')
        ax.set_title(title, color='white', fontsize=10)
        ax.axvline(fault_t, color='red', ls='--', lw=1.2, alpha=0.7)
        ax.axhline(0, color='#334155', lw=1)
        ax.grid(True, alpha=0.15, color='#334155')

    ax_alt_b.axvline(intervention_t, color='darkorange', ls='-', lw=1.5, alpha=0.7)

    alt_line_a, = ax_alt_a.plot([], [], color='steelblue', lw=1.5)
    alt_line_b, = ax_alt_b.plot([], [], color='#f97316', lw=1.5, label='TabPFN trigger')
    alt_line_c, = ax_alt_b.plot([], [], color='#22d3ee', lw=1.2, ls='--',
                                 label='Timer baseline (same t, no TabPFN)')
    prob_line,  = ax_alt_b.plot([], [], color='#a855f7', lw=1.2, ls=':')
    ax_alt_b.axhline(0.70 * PROB_SCALE, color='#a855f7', ls=':', lw=0.5, alpha=0.4)
    ax_alt_b.legend(fontsize=7, loc='upper right', labelcolor='white',
                    facecolor='#1a1a2e', edgecolor='#334155')

    time_text = ax_traj_a.text(0.95, 0.05, '', transform=ax_traj_a.transAxes,
                                color='white', fontsize=9, ha='right')

    def update(frame):
        i = frame
        t = t_sub_a[i]

        # Sim A trail
        s = max(0, i - trail_len)
        trail_a.set_data(pos_sub_a[s:i, 0], pos_sub_a[s:i, 1])
        dot_a.set_data([pos_sub_a[i, 0]], [pos_sub_a[i, 1]])
        dot_a.set_color('#ef4444' if t >= fault_t else 'cyan')

        if t < fault_t:
            status_a.set_text('Normal'); status_a.set_color('#4ade80')
        elif t >= times_a[-1] - 0.02 * step:
            status_a.set_text('CRASH ✗'); status_a.set_color('#ef4444')
        else:
            status_a.set_text('FAULT'); status_a.set_color('#ef4444')

        # Sim B trail
        trail_b.set_data(pos_sub_b[s:i, 0], pos_sub_b[s:i, 1])
        dot_b.set_data([pos_sub_b[i, 0]], [pos_sub_b[i, 1]])
        dot_b.set_color('#f97316' if t >= intervention_t else
                        ('#ef4444' if t >= fault_t else 'cyan'))

        if t < fault_t:
            status_b.set_text('Normal'); status_b.set_color('#4ade80')
        elif t >= intervention_t:
            z = pos_sub_b[i, 2]
            status_b.set_text(f'EMERGENCY HOVER  z={z:.2f}m')
            status_b.set_color('#f97316')
        else:
            status_b.set_text('FAULT'); status_b.set_color('#ef4444')

        # Altitude lines
        alt_line_a.set_data(t_sub_a[:i], pos_sub_a[:i, 2])
        alt_line_b.set_data(t_sub_b[:i], pos_sub_b[:i, 2])
        if t_sub_c is not None:
            alt_line_c.set_data(t_sub_c[:i], pos_sub_c[:i, 2])

        # Probability curve (scaled to z axis for visual comparison)
        prob_line.set_data(t_sub_a[:i], prob_sub_a[:i] * PROB_SCALE)

        time_text.set_text(f't = {t:.2f}s')

        return (trail_a, dot_a, status_a, trail_b, dot_b, status_b,
                alt_line_a, alt_line_b, alt_line_c, prob_line, time_text)

    ani = FuncAnimation(fig, update, frames=n_frames, interval=50, blit=True)
    writer = PillowWriter(fps=20)
    ani.save('results/animation_comparison.gif', writer=writer)
    print('Saved results/animation_comparison.gif')
    plt.close()


if __name__ == '__main__':
    fig_roc()
    fig_demo()
    fig_summary()
    print('\nGenerating GIF...')
    make_gif()
    if Path('results/demo_closedloop.npz').exists():
        print('Generating comparison GIF...')
        make_comparison_gif()
    print('All figures saved.')
