# -*- coding: utf-8 -*-
"""
glm_model.py
============
Takudzwa Jeffrey Gumbo (R227544R) — University of Zimbabwe
Dissertation: Optimizing Dynamic Reinsurance Pricing Using RL with XAI

Module 2: GLM baseline model (Tweedie, power=1.5, alpha=0.2, log link),
          Random Forest and XGBoost benchmarks.
          Produces Tables 4.3, 4.4 and Figures 4.2b–4.2d, 4.3.

Depends on: preprocessing.py (must be run first)
"""

import os, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import TweedieRegressor
from xgboost import XGBRegressor

# Import shared objects from preprocessing
from preprocessing import (
    X_train, X_test, y_train, y_test, df_train, df_test,
    FEATURE_COLS, SEED, OUTPUT_DIR, save_fig, styled_display
)


# ─────────────────────────────────────────────────────────────────────────
# SECTION 1 — Model estimation
# Chapter 3 Section 3.6: GLM specification — Tweedie power=1.5, alpha=0.2
# ─────────────────────────────────────────────────────────────────────────

y_train_log = np.log1p(y_train)
y_test_log  = np.log1p(y_test)

# GLM — Tweedie pure premium model
glm_model = TweedieRegressor(
    power=1.5, alpha=0.2, link='log', max_iter=3000
)
glm_model.fit(X_train, y_train + 1e-6)

# Random Forest
rf_model = RandomForestRegressor(
    n_estimators=400, max_depth=10, min_samples_leaf=5,
    random_state=SEED, n_jobs=-1
)
rf_model.fit(X_train, y_train_log)

# XGBoost
xgb_model = XGBRegressor(
    n_estimators=500, learning_rate=0.04, max_depth=5,
    subsample=0.9, colsample_bytree=0.9,
    objective='reg:squarederror', random_state=SEED, n_jobs=-1
)
xgb_model.fit(X_train, y_train_log)

# Predictions on test set
glm_pred = np.clip(glm_model.predict(X_test),  0, None)
rf_pred  = np.clip(np.expm1(rf_model.predict(X_test)),  0, None)
xgb_pred = np.clip(np.expm1(xgb_model.predict(X_test)), 0, None)

print('All three static models fitted.')


# ─────────────────────────────────────────────────────────────────────────
# SECTION 2 — Table 4.3: Predictive accuracy
# ─────────────────────────────────────────────────────────────────────────

def reg_metrics(y_true, y_pred, name):
    return {
        'Model':    name,
        'MAE':      round(mean_absolute_error(y_true, y_pred), 4),
        'RMSE':     round(math.sqrt(mean_squared_error(y_true, y_pred)), 4),
        'R2 Score': round(r2_score(y_true, y_pred), 4),
    }

table_43_accuracy = pd.DataFrame([
    reg_metrics(y_test, glm_pred,  'Classical GLM (Tweedie, power=1.5, α=0.2)'),
    reg_metrics(y_test, rf_pred,   'Random Forest (400 trees, max depth=10)'),
    reg_metrics(y_test, xgb_pred,  'XGBoost (500 estimators, lr=0.04)'),
]).set_index('Model')

styled_display(
    table_43_accuracy,
    title='Table 4.3: Predictive Accuracy of Static Models (Test Set, n = 1,288)'
)
table_43_accuracy.to_csv(
    os.path.join(OUTPUT_DIR, 'Table_4_3_Static_Model_Performance.csv'))


# ─────────────────────────────────────────────────────────────────────────
# SECTION 3 — Table 4.4: GLM coefficients
# ─────────────────────────────────────────────────────────────────────────

glm_coef = pd.DataFrame({
    'Feature':     FEATURE_COLS,
    'Coefficient': glm_model.coef_,
    'exp(β)':      np.exp(glm_model.coef_).round(4),
})
glm_coef = (
    glm_coef
    .reindex(glm_coef['Coefficient'].abs().sort_values(ascending=False).index)
    .reset_index(drop=True)
)

styled_display(
    glm_coef,
    title='Table 4.4: GLM Coefficient Estimates '
          '(Tweedie, power=1.5, α = 0.2, log link)'
)
glm_coef.to_csv(
    os.path.join(OUTPUT_DIR, 'Table_4_4_GLM_Coefficients.csv'), index=False)


# ─────────────────────────────────────────────────────────────────────────
# SECTION 4 — Figure 4.3: Premium vs net claim severity
# ─────────────────────────────────────────────────────────────────────────

premium_vals = df_train['Base_Premium'].copy()
claim_vals   = df_test.loc[df_test['Net_Claim_Cost'] > 0, 'Net_Claim_Cost'].copy()

log_premium = np.log10(premium_vals[premium_vals > 0])
log_claim   = np.log10(claim_vals[claim_vals > 0])

plt.figure(figsize=(9, 5.5))
ph, pb = np.histogram(log_premium, bins=40, density=True)
ch, cb = np.histogram(log_claim,   bins=40, density=True)
plt.plot((pb[:-1]+pb[1:])/2, ph, linewidth=2.5, label='Premium')
plt.plot((cb[:-1]+cb[1:])/2, ch, linewidth=2.5, label='Net Claim Cost')
plt.xlabel('log\u2081\u2080(Amount)')
plt.ylabel('Density')
plt.title('Premium versus Net Claim Severity Distribution')
plt.legend(frameon=True)
save_fig('Figure_4_3_Premium_vs_NetClaim.png')


# ─────────────────────────────────────────────────────────────────────────
# SECTION 5 — Figures 4.2b–4.2d: Residual and exposure diagnostics
# ─────────────────────────────────────────────────────────────────────────

residuals = y_test.values - rf_pred

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].hist(residuals, bins=50, color='#2196F3', alpha=0.8, edgecolor='white')
axes[0].axvline(0, color='black', linestyle='--', linewidth=1)
axes[0].set_xlabel('Residual (Actual \u2212 Predicted)')
axes[0].set_ylabel('Frequency')
axes[0].set_title('RF Residual Distribution')

axes[1].scatter(df_test['Sum_Insured'], df_test['Net_Claim_Cost'],
                alpha=0.2, s=12, color='#FF9800')
axes[1].set_xlabel('Sum Insured')
axes[1].set_ylabel('Net Claim Cost')
axes[1].set_title('Sum Insured vs Net Claim Cost')

axes[2].scatter(glm_pred, y_test.values, alpha=0.2, s=12, color='#4CAF50')
mx = max(glm_pred.max(), y_test.max())
axes[2].plot([0, mx], [0, mx], 'r--', linewidth=1.5, label='Perfect fit')
axes[2].set_xlabel('GLM Predicted')
axes[2].set_ylabel('Actual Net Claim Cost')
axes[2].set_title('GLM Actual vs Predicted')
axes[2].legend()

save_fig('Figure_4_2bcd_Diagnostics.png')


print('glm_model.py loaded successfully.')
print(f'  GLM MAE  : {table_43_accuracy.loc["Classical GLM (Tweedie, power=1.5, α=0.2)", "MAE"]}')
print(f'  RF  MAE  : {table_43_accuracy.loc["Random Forest (400 trees, max depth=10)", "MAE"]}')
print(f'  XGB MAE  : {table_43_accuracy.loc["XGBoost (500 estimators, lr=0.04)", "MAE"]}')
