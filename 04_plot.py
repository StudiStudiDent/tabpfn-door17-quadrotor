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
    ax3d.set_zlim(0, 2.5)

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
    ax.set_ylim(-0.2, 2.5)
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


if __name__ == '__main__':
    fig_roc()
    fig_demo()
    fig_summary()
    print('\nGenerating GIF...')
    make_gif()
    print('All figures saved.')
