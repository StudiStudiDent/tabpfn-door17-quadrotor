"""
Train and evaluate TabPFN, XGBoost, and SVM on crash-imminent prediction.
Each model runs in a subprocess to avoid memory conflicts.
Saves results/metrics.json and results/roc_curves.npz.
"""

import json
import subprocess
import sys
import tempfile
import numpy as np
from pathlib import Path

Path('results').mkdir(exist_ok=True)

WORKER = '''
import os, sys, json, warnings, numpy as np, pandas as pd
os.environ['TABPFN_ALLOW_CPU_LARGE_DATASET'] = '1'
warnings.filterwarnings('ignore')
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
import time

model_name = sys.argv[1]
out_path = sys.argv[2]

df = pd.read_csv('data/telemetry_windows.csv')
X = df.drop(columns=['crash_imminent', 'sim_id']).values.astype(np.float32)
y = df['crash_imminent'].values.astype(int)
groups = df['sim_id'].values

gkf = GroupKFold(n_splits=5)
auc_scores, ap_scores, f1_scores = [], [], []
fold_preds = np.zeros(len(y))
t0 = time.time()

for fold, (tr, te) in enumerate(gkf.split(X, y, groups)):
    X_tr, X_te = X[tr], X[te]
    y_tr, y_te = y[tr], y[te]

    if model_name == 'TabPFN':
        from tabpfn import TabPFNClassifier
        clf = TabPFNClassifier(model_path='tabpfn-v2-classifier.ckpt',
                               device='cpu', n_estimators=4,
                               ignore_pretraining_limits=True)
    elif model_name == 'XGBoost':
        from xgboost import XGBClassifier
        spw = (y_tr == 0).sum() / (y_tr == 1).sum()
        clf = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                            scale_pos_weight=spw,
                            random_state=42, eval_metric='auc', verbosity=0)
    elif model_name == 'SVM':
        from sklearn.svm import SVC
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        clf = Pipeline([('sc', StandardScaler()),
                        ('clf', SVC(kernel='rbf', probability=True, C=10,
                                    gamma='scale', class_weight='balanced',
                                    random_state=42))])

    clf.fit(X_tr, y_tr)
    p = clf.predict_proba(X_te)[:, 1]
    fold_preds[te] = p

    auc_scores.append(roc_auc_score(y_te, p))
    ap_scores.append(average_precision_score(y_te, p))
    thresholds_f1 = np.linspace(0, 1, 100)
    f1s = [f1_score(y_te, (p >= t).astype(int), zero_division=0) for t in thresholds_f1]
    f1_scores.append(max(f1s))
    print(f"  {model_name} fold {fold+1}: AUC={auc_scores[-1]:.3f} AP={ap_scores[-1]:.3f}", flush=True)

elapsed = time.time() - t0
result = {
    'model': model_name,
    'roc_auc_mean': float(np.mean(auc_scores)),
    'roc_auc_std': float(np.std(auc_scores)),
    'avg_precision_mean': float(np.mean(ap_scores)),
    'avg_precision_std': float(np.std(ap_scores)),
    'f1_mean': float(np.mean(f1_scores)),
    'f1_std': float(np.std(f1_scores)),
    'elapsed_s': round(elapsed, 2),
    'fold_preds': fold_preds.tolist(),
    'y_true': y.tolist(),
}
with open(out_path, 'w') as f:
    json.dump(result, f)
print(f"  {model_name} -> AUC {result['roc_auc_mean']:.3f}+/-{result['roc_auc_std']:.3f} AP {result['avg_precision_mean']:.3f} ({elapsed:.0f}s)", flush=True)
'''


def run_model(model_name: str) -> dict:
    print(f"\n{model_name}:")
    with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
        out_path = f.name
    with tempfile.NamedTemporaryFile(suffix='.py', delete=False, mode='w') as f:
        f.write(WORKER)
        script_path = f.name

    result = subprocess.run(
        [sys.executable, script_path, model_name, out_path],
        capture_output=False,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"{model_name} subprocess failed (exit {result.returncode})")

    with open(out_path) as f:
        data = json.load(f)
    return data


def main():
    df_len = sum(1 for _ in open('data/telemetry_windows.csv')) - 1
    print(f"Dataset: {df_len} windows")

    results = []
    preds = {}
    y_true = None

    for name in ['TabPFN', 'XGBoost', 'SVM']:
        data = run_model(name)
        preds[name] = np.array(data.pop('fold_preds'))
        if y_true is None:
            y_true = np.array(data.pop('y_true'))
        else:
            data.pop('y_true')
        results.append(data)

    with open('results/metrics.json', 'w') as f:
        json.dump(results, f, indent=2)

    np.savez('results/roc_curves.npz',
             y_true=y_true,
             tabpfn=preds['TabPFN'],
             xgboost=preds['XGBoost'],
             svm=preds['SVM'])

    print("\n=== Summary ===")
    for r in results:
        print(f"{r['model']:12s}  AUC {r['roc_auc_mean']:.3f}+/-{r['roc_auc_std']:.3f}  "
              f"AP {r['avg_precision_mean']:.3f}  F1 {r['f1_mean']:.3f}  ({r['elapsed_s']:.0f}s)")

    print("\nSaved results/metrics.json and results/roc_curves.npz")


if __name__ == '__main__':
    main()
