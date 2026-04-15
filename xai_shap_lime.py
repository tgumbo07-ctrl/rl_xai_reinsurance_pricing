# -*- coding: utf-8 -*-
"""
xai_shap_lime.py
================
Takudzwa Jeffrey Gumbo (R227544R) — University of Zimbabwe
Dissertation: Optimizing Dynamic Reinsurance Pricing Using RL with XAI

Module 5: Explainability layer.
  - SHAP global feature importance applied to the GLM (Table 4.5,
    Figures 4.4, 4.5)
  - LIME local explanations applied directly to the PPO policy network
    (Figure 4.8)

Depends on: preprocessing.py, glm_model.py, rl_environment.py,
            ppo_training.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

import shap
from lime.lime_tabular import LimeTabularExplainer

from preprocessing import (
    X_train, X_test, df_test,
    FEATURE_COLS, SEED, OUTPUT_DIR, save_fig, styled_display
)
from glm_model import glm_model
from rl_environment import (
    X_train_rl, X_test_rl,
    PRICE_ACTIONS, N_STATIC, N_STATE
)
from ppo_training import rl_model


# ─────────────────────────────────────────────────────────────────────────
# SECTION 1 — SHAP global feature importance (GLM)
# Chapter 3 Section 3.4 / Chapter 4 Section 4.3.3
#
# LinearExplainer is used because the Tweedie GLM is a linear model.
# SHAP values are analytically exact: phi_j = coef_j * (x_j - E[x_j]).
# Sum of all phi_j = model prediction - intercept.
# ─────────────────────────────────────────────────────────────────────────

glm_explainer = shap.LinearExplainer(
    glm_model, X_train,
    feature_perturbation='interventional'
)
shap_values = glm_explainer.shap_values(X_test)

# Figure 4.4 — SHAP bar plot (global importance)
plt.figure(figsize=(9, 5.5))
shap.summary_plot(shap_values, X_test, plot_type='bar',
                  feature_names=FEATURE_COLS, show=False)
plt.title('SHAP Global Feature Importance — GLM\n'
          '(Mean absolute SHAP value across test portfolio)')
save_fig('Figure_4_4_SHAP_GLM_Global.png')

# Figure 4.5 — SHAP beeswarm (direction + magnitude)
plt.figure(figsize=(9, 6))
shap.summary_plot(shap_values, X_test,
                  feature_names=FEATURE_COLS, show=False)
plt.title('SHAP Beeswarm — GLM Feature Direction and Magnitude')
save_fig('Figure_4_5_SHAP_GLM_Beeswarm.png')

# Table 4.5 — Mean absolute SHAP values
MACRO_FEATURES  = {'ZiG_Introduced', 'Exchange_Rate_Idx', 'Monthly_Inflation'}
mean_shap = pd.DataFrame({
    'Feature':          FEATURE_COLS,
    'Mean |SHAP|':      np.abs(shap_values).mean(axis=0).round(4),
    'GLM Coefficient':  glm_model.coef_.round(4),
    'Feature Group':    ['Macroeconomic' if f in MACRO_FEATURES
                         else 'Cedant/Treaty' for f in FEATURE_COLS],
}).sort_values('Mean |SHAP|', ascending=False).reset_index(drop=True)

styled_display(
    mean_shap,
    title='Table 4.5: SHAP Global Feature Importance — GLM '
          '(LinearExplainer, Test Set)'
)
mean_shap.to_csv(
    os.path.join(OUTPUT_DIR, 'Table_4_5_SHAP_GLM_Importance.csv'),
    index=False
)

# Portfolio-level attribution summary
macro_shap  = mean_shap[mean_shap['Feature Group'] == 'Macroeconomic']['Mean |SHAP|'].sum()
cedant_shap = mean_shap[mean_shap['Feature Group'] == 'Cedant/Treaty']['Mean |SHAP|'].sum()
total_shap  = macro_shap + cedant_shap

print(f'\nPortfolio-level SHAP attribution:')
print(f'  Macroeconomic : {macro_shap:.4f}  ({macro_shap/total_shap*100:.1f}%)')
print(f'  Cedant/Treaty : {cedant_shap:.4f}  ({cedant_shap/total_shap*100:.1f}%)')


# ─────────────────────────────────────────────────────────────────────────
# SECTION 2 — LIME local explanations (PPO policy)
# Chapter 3 Section 3.4 / Chapter 4 Section 4.6
#
# LIME is applied directly to the PPO policy network, NOT a surrogate.
# Dynamic portfolio state (capital_ratio, rolling_LR) is held at neutral
# values [1.0, 0.5] so LIME isolates the effect of the 11 static features.
# ─────────────────────────────────────────────────────────────────────────

NEUTRAL_DYNAMIC = np.array([1.0, 0.5], dtype=np.float32)


def ppo_predict_proba(X_scaled_features: np.ndarray) -> np.ndarray:
    """
    Maps a batch of 11-dim scaled feature vectors to the PPO policy's
    6-class action probability distribution.
    Dynamic state fixed at NEUTRAL_DYNAMIC to isolate feature effects.
    """
    probs_batch = []
    for x in X_scaled_features:
        obs = np.concatenate(
            [x.astype(np.float32), NEUTRAL_DYNAMIC]
        ).reshape(1, -1)
        obs_t = torch.FloatTensor(obs)
        with torch.no_grad():
            dist  = rl_model.policy.get_distribution(obs_t)
            probs = dist.distribution.probs.numpy()[0]
        probs_batch.append(probs)
    return np.array(probs_batch)


lime_explainer = LimeTabularExplainer(
    training_data         = X_train_rl,
    feature_names         = FEATURE_COLS,
    class_names           = [f'\u00d7{a:.2f}' for a in PRICE_ACTIONS],
    mode                  = 'classification',
    discretize_continuous = True,
    random_state          = SEED,
)

# Identify three case-study cedants
lr_test    = df_test['Loss_Ratio'].reset_index(drop=True).values
sorted_idx = np.argsort(lr_test)

case_studies = {
    'High-risk cedant (highest loss ratio)':    int(np.argmax(lr_test)),
    'Medium-risk cedant (median loss ratio)':   int(sorted_idx[len(sorted_idx) // 2]),
    'Low-risk cedant (zero claims)':            int(sorted_idx[0]),
}

# Figure 4.8 — LIME case studies
fig, axes  = plt.subplots(1, 3, figsize=(18, 6))
lime_exps  = {}

for ax, (case_label, idx_c) in zip(axes, case_studies.items()):
    instance   = X_test_rl[idx_c]
    probs      = ppo_predict_proba(instance.reshape(1, -1))[0]
    top_action = int(np.argmax(probs))
    top_mult   = PRICE_ACTIONS[top_action]

    exp = lime_explainer.explain_instance(
        instance,
        ppo_predict_proba,
        num_features = len(FEATURE_COLS),
        num_samples  = 800,
        labels       = list(range(len(PRICE_ACTIONS))),
    )
    lime_exps[case_label] = exp

    feat_imp = exp.as_list(label=top_action)[:8]
    names    = [f[0][:38] for f in feat_imp]
    weights  = [f[1]      for f in feat_imp]
    colors   = ['#2196F3' if w > 0 else '#F44336' for w in weights]

    ax.barh(names[::-1], weights[::-1], color=colors[::-1])
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('LIME Weight')
    short_label = case_label.split('(')[0].strip()
    ax.set_title(
        f'{short_label}\nLoss ratio = {lr_test[idx_c]:.3f}  →  '
        f'PPO action: \u00d7{top_mult:.2f}',
        fontsize=9
    )

    print(f'\n── {case_label} ──')
    print(f'   Loss ratio : {lr_test[idx_c]:.4f}')
    print(f'   PPO action : \u00d7{top_mult:.2f}  (prob={probs[top_action]:.3f})')
    print('   Top LIME features:')
    for feat, wt in feat_imp[:6]:
        arrow = '\u25b2' if wt > 0 else '\u25bc'
        print(f'     {arrow}  {feat:<45}  weight={wt:+.4f}')

fig.suptitle(
    'LIME Local Explanations — PPO Policy Applied Directly\n'
    '(Blue = increases action probability  |  Red = decreases)',
    fontsize=12, y=1.01
)
plt.tight_layout()
save_fig('Figure_4_8_LIME_CaseStudies.png')

# Save individual LIME HTML reports for dissertation appendix
for case_label, exp in lime_exps.items():
    safe_name = (case_label.replace(' ', '_')
                            .replace('(', '').replace(')', '')
                            .replace('/', ''))
    html_path = os.path.join(OUTPUT_DIR, f'LIME_{safe_name}.html')
    with open(html_path, 'w') as f:
        f.write(exp.as_html())

print('\nLIME HTML reports saved.')
print('xai_shap_lime.py loaded successfully.')
