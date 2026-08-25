# ============================================================
# RIGOR UPGRADE PIPELINE — paste as NEW CELLS at the end of
# your existing Colab notebook (after all your current cells
# have already run, so X1_te_sc, y1_te, X2_te_sc, y2_te,
# model_v1/v2/v3, sc1, sc2, best_threshold, t1_results,
# t2_results are already in memory).
#
# Produces the numbers needed to make the paper's statistical
# claims defensible for a top-tier reviewer:
#   1. Bootstrap 95% CIs for MTL ensemble (Task1 AUROC, Task2 Macro F1)
#   2. Paired bootstrap significance test: MTL vs. best baseline (RF)
#   3. DeLong test for AUROC difference (Task 1)
#   4. Calibration (reliability curve + Brier score) for Task 1
#   5. CatBoost as an additional, stronger baseline for both tasks
#   6. Saves everything to results_rigor_upgrade.json so you can
#      send it back and I fold the numbers into the paper.
# ============================================================

!pip install catboost -q

import json
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, f1_score, brier_score_loss
from sklearn.calibration import calibration_curve
from catboost import CatBoostClassifier

rng = np.random.RandomState(42)
N_BOOT = 2000
results = {}

# ------------------------------------------------------------
# Helper: get MTL ensemble probabilities on the test sets
# (reuses your existing trained models — adjust names if yours differ)
# ------------------------------------------------------------
def mtl_probs_task1(X_sc):
    X_t = torch.tensor(X_sc, dtype=torch.float32)
    probs = []
    for m in [model_v1, model_v2, model_v3]:
        m.eval()
        with torch.no_grad():
            out1, _ = m(X_t)
            p = torch.softmax(out1, dim=1)[:, 1].numpy()
        probs.append(p)
    return np.mean(probs, axis=0)

def mtl_probs_task2(X_sc):
    X_t = torch.tensor(X_sc, dtype=torch.float32)
    probs = []
    for m in [model_v1, model_v2, model_v3]:
        m.eval()
        with torch.no_grad():
            _, out2 = m(X_t)
            p = torch.softmax(out2, dim=1).numpy()
        probs.append(p)
    return np.mean(probs, axis=0)

p1_mtl = mtl_probs_task1(X1_te_sc)              # shape (n,)
p2_mtl = mtl_probs_task2(X2_te_sc)              # shape (n, 4)
pred2_mtl = np.argmax(p2_mtl, axis=1)

# ============================================================
# 1) BOOTSTRAP 95% CIs for MTL ensemble metrics
# ============================================================
def bootstrap_ci_auroc(y_true, y_prob, n_boot=N_BOOT):
    n = len(y_true)
    stats = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        stats.append(roc_auc_score(y_true[idx], y_prob[idx]))
    stats = np.array(stats)
    return np.percentile(stats, 2.5), np.percentile(stats, 97.5), stats.mean()

def bootstrap_ci_macrof1(y_true, y_pred, n_boot=N_BOOT):
    n = len(y_true)
    stats = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        stats.append(f1_score(y_true[idx], y_pred[idx], average='macro'))
    stats = np.array(stats)
    return np.percentile(stats, 2.5), np.percentile(stats, 97.5), stats.mean()

lo1, hi1, mean1 = bootstrap_ci_auroc(y1_te, p1_mtl)
lo2, hi2, mean2 = bootstrap_ci_macrof1(y2_te, pred2_mtl)

results['mtl_task1_auroc_ci'] = {'mean': mean1, 'lo95': lo1, 'hi95': hi1}
results['mtl_task2_macrof1_ci'] = {'mean': mean2, 'lo95': lo2, 'hi95': hi2}
print(f"Task1 AUROC: {mean1:.4f}  95% CI [{lo1:.4f}, {hi1:.4f}]")
print(f"Task2 Macro F1: {mean2:.4f}  95% CI [{lo2:.4f}, {hi2:.4f}]")

# ============================================================
# 2) PAIRED BOOTSTRAP SIGNIFICANCE TEST: MTL vs. Random Forest
#    (re-fits RF once on the same train split you already used)
# ============================================================
from sklearn.ensemble import RandomForestClassifier

rf1 = RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced')
rf1.fit(X1_tr_sc, y1_tr)
p1_rf = rf1.predict_proba(X1_te_sc)[:, 1]

rf2 = RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced')
rf2.fit(X2_tr_sc, y2_tr)
pred2_rf = rf2.predict(X2_te_sc)

def paired_bootstrap_pvalue_auroc(y_true, p_a, p_b, n_boot=N_BOOT):
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y_true[idx], p_a[idx]) - roc_auc_score(y_true[idx], p_b[idx]))
    diffs = np.array(diffs)
    p_value = 2 * min((diffs > 0).mean(), (diffs < 0).mean())
    return diffs.mean(), p_value

def paired_bootstrap_pvalue_f1(y_true, pred_a, pred_b, n_boot=N_BOOT):
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        diffs.append(
            f1_score(y_true[idx], pred_a[idx], average='macro') -
            f1_score(y_true[idx], pred_b[idx], average='macro')
        )
    diffs = np.array(diffs)
    p_value = 2 * min((diffs > 0).mean(), (diffs < 0).mean())
    return diffs.mean(), p_value

diff1, p1 = paired_bootstrap_pvalue_auroc(y1_te, p1_mtl, p1_rf)
diff2, p2 = paired_bootstrap_pvalue_f1(y2_te, pred2_mtl, pred2_rf)

results['sig_test_task1_mtl_vs_rf'] = {'mean_diff_auroc': diff1, 'p_value': p1}
results['sig_test_task2_mtl_vs_rf'] = {'mean_diff_macrof1': diff2, 'p_value': p2}
print(f"Task1 MTL-RF AUROC diff: {diff1:.4f}, p={p1:.4f}")
print(f"Task2 MTL-RF MacroF1 diff: {diff2:.4f}, p={p2:.4f}")

# ============================================================
# 3) DeLong test for AUROC (Task 1) — analytic alternative to bootstrap
# ============================================================
def delong_test(y_true, p_a, p_b):
    # Compact DeLong implementation (Sun & Xu, 2014)
    def compute_midrank(x):
        J = np.argsort(x)
        Z = x[J]
        N = len(x)
        T = np.zeros(N, dtype=float)
        i = 0
        while i < N:
            j = i
            while j < N and Z[j] == Z[i]:
                j += 1
            T[i:j] = 0.5 * (i + j - 1) + 1
            i = j
        T2 = np.empty(N, dtype=float)
        T2[J] = T
        return T2

    def fast_delong(preds_list, y_true):
        m = int(np.sum(y_true == 1))
        n = int(np.sum(y_true == 0))
        pos = np.array([p[y_true == 1] for p in preds_list])
        neg = np.array([p[y_true == 0] for p in preds_list])
        k = len(preds_list)
        tx = np.empty([k, m])
        ty = np.empty([k, n])
        tz = np.empty([k, m + n])
        for r in range(k):
            tx[r] = compute_midrank(pos[r])
            ty[r] = compute_midrank(neg[r])
            tz[r] = compute_midrank(np.concatenate([pos[r], neg[r]]))
        aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1) / (2 * n)
        v01 = (tz[:, :m] - tx[:, :]) / n
        v10 = 1 - (tz[:, m:] - ty[:, :]) / m
        sx = np.cov(v01)
        sy = np.cov(v10)
        s = sx / m + sy / n
        return aucs, s

    aucs, s = fast_delong([p_a, p_b], y_true)
    l = np.array([1, -1])
    z = (l @ aucs) / np.sqrt(l @ s @ l.T + 1e-12)
    from scipy.stats import norm
    p_value = 2 * (1 - norm.cdf(abs(z)))
    return aucs[0], aucs[1], z, p_value

auc_mtl, auc_rf, z_stat, p_delong = delong_test(y1_te, p1_mtl, p1_rf)
results['delong_task1_mtl_vs_rf'] = {
    'auc_mtl': auc_mtl, 'auc_rf': auc_rf, 'z': z_stat, 'p_value': p_delong
}
print(f"DeLong test — AUC_MTL={auc_mtl:.4f}, AUC_RF={auc_rf:.4f}, z={z_stat:.3f}, p={p_delong:.4f}")

# ============================================================
# 4) CALIBRATION — reliability curve + Brier score (Task 1)
# ============================================================
brier = brier_score_loss(y1_te, p1_mtl)
frac_pos, mean_pred = calibration_curve(y1_te, p1_mtl, n_bins=10)
results['calibration_task1'] = {
    'brier_score': brier,
    'fraction_of_positives': frac_pos.tolist(),
    'mean_predicted_value': mean_pred.tolist()
}
print(f"Brier score (Task 1): {brier:.4f}")

import matplotlib.pyplot as plt
plt.figure(figsize=(4,4))
plt.plot(mean_pred, frac_pos, 'o-', label='MTL Ensemble')
plt.plot([0,1],[0,1],'--', color='gray', label='Perfectly calibrated')
plt.xlabel('Mean predicted probability')
plt.ylabel('Fraction of positives')
plt.title(f'Calibration Curve — Task 1 (Brier={brier:.3f})')
plt.legend()
plt.tight_layout()
plt.savefig('calibration_task1.png', dpi=200)
plt.show()

# ============================================================
# 5) CATBOOST — stronger, modern gradient-boosting baseline
# ============================================================
cb1 = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05,
                          verbose=0, random_state=42, class_weights=[1,1])
cb1.fit(X1_tr_sc, y1_tr)
p1_cb = cb1.predict_proba(X1_te_sc)[:, 1]
auc_cb1 = roc_auc_score(y1_te, p1_cb)
f1_cb1 = f1_score(y1_te, cb1.predict(X1_te_sc))

cb2 = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05,
                          verbose=0, random_state=42, loss_function='MultiClass')
cb2.fit(X2_tr_sc, y2_tr)
pred2_cb = cb2.predict(X2_te_sc).flatten()
f1_cb2 = f1_score(y2_te, pred2_cb, average='macro')

results['catboost_baseline'] = {
    'task1_auroc': auc_cb1, 'task1_f1': f1_cb1, 'task2_macrof1': f1_cb2
}
print(f"CatBoost — Task1 AUROC={auc_cb1:.4f}, F1={f1_cb1:.4f} | Task2 MacroF1={f1_cb2:.4f}")

# ============================================================
# SAVE EVERYTHING
# ============================================================
with open('results_rigor_upgrade.json', 'w') as f:
    json.dump(results, f, indent=2)

print("\n✅ Saved results_rigor_upgrade.json and calibration_task1.png")
print("   Download both and send them back — I'll fold the numbers into the paper.")
