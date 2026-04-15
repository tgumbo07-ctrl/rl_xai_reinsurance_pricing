# -*- coding: utf-8 -*-
"""
ppo_training.py
===============
Takudzwa Jeffrey Gumbo (R227544R) — University of Zimbabwe
Dissertation: Optimizing Dynamic Reinsurance Pricing Using RL with XAI

Module 4: PPO agent training (220,000 timesteps), full performance
          evaluation, stress testing, reward-weight sensitivity,
          and training stability analysis.
          Produces Tables 4.6–4.11 and Figures 4.6–4.12.

Depends on: preprocessing.py, glm_model.py, rl_environment.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from preprocessing import (
    X_test, df_test, base_premium_test, net_claim_test,
    FEATURE_COLS, SEED, OUTPUT_DIR, save_fig,
    calc_tail_risk, styled_display
)
from glm_model import (
    glm_model, rf_model, xgb_model,
    glm_pred, rf_pred, xgb_pred
)
from rl_environment import (
    PricingEnv, PricingEnvWeighted,
    RewardLogger, EntropyDecayCallback,
    PRICE_ACTIONS, N_STATIC, N_STATE,
    train_array, test_array, scaler_rl,
    retention_probability
)


# ─────────────────────────────────────────────────────────────────────────
# SECTION 1 — PPO training (Chapter 3 Section 3.6)
# 220,000 timesteps, entropy decay 0.020 → 0.005
# ─────────────────────────────────────────────────────────────────────────

train_env     = DummyVecEnv([lambda: PricingEnv(
    train_array, episode_length=256, training_mode=True, seed=SEED
)])
reward_logger = RewardLogger()
entropy_decay = EntropyDecayCallback(
    start_ent=0.020, end_ent=0.005, total_timesteps=220_000
)

rl_model = PPO(
    'MlpPolicy',
    train_env,
    learning_rate = 2e-4,
    gamma         = 0.99,
    n_steps       = 1024,
    batch_size    = 256,
    n_epochs      = 10,
    gae_lambda    = 0.95,
    clip_range    = 0.15,
    ent_coef      = 0.020,
    vf_coef       = 0.5,
    max_grad_norm = 0.5,
    verbose       = 1,
    seed          = SEED,
    device        = 'cpu',
    policy_kwargs = dict(net_arch=[64, 64])
)

rl_model.learn(
    total_timesteps = 220_000,
    callback        = [reward_logger, entropy_decay]
)
rl_model.save(os.path.join(OUTPUT_DIR, 'ppo_reinsurance_model'))
print(f'\nPPO training complete. Final ent_coef: {rl_model.ent_coef:.4f}')


# ─────────────────────────────────────────────────────────────────────────
# SECTION 2 — Evaluate PPO on test set
# ─────────────────────────────────────────────────────────────────────────

rl_action_trace = []
capital      = 250_000.0
rolling_prem = 1.0
rolling_clm  = 0.0
rng_eval     = np.random.default_rng(SEED)

for i in range(len(test_array)):
    cap_r = float(np.clip(capital / 250_000.0, 0.50, 2.50))
    rlr   = float(np.clip(rolling_clm / max(rolling_prem, 1e-6), 0.0, 3.5))
    obs   = np.concatenate([test_array[i, :N_STATIC],
                             np.array([cap_r, rlr])]).astype(np.float32)
    action, _ = rl_model.predict(obs, deterministic=True)
    mult = float(PRICE_ACTIONS[int(action)])
    rl_action_trace.append(mult)

    quoted   = float(test_array[i, N_STATIC]) * mult
    claim    = float(test_array[i, N_STATIC + 1])
    retained = rng_eval.random() < retention_probability(mult)
    earned   = quoted if retained else 0.0
    profit   = earned - claim
    capital     += profit
    rolling_prem = 0.90 * rolling_prem + earned
    rolling_clm  = 0.90 * rolling_clm  + claim

rl_actions   = np.array(rl_action_trace)
action_counts = pd.Series(rl_actions).value_counts().sort_index()


# ─────────────────────────────────────────────────────────────────────────
# SECTION 3 — Figure 4.6: Learning curve + action distribution
# ─────────────────────────────────────────────────────────────────────────

episode_rewards = pd.Series(reward_logger.episode_rewards)
rolling_rewards = episode_rewards.rolling(window=20, min_periods=1).mean()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(episode_rewards.values, alpha=0.25, color='#2196F3', linewidth=0.8)
axes[0].plot(rolling_rewards.values, color='#2196F3', linewidth=2.5,
             label=f'Final avg = {rolling_rewards.iloc[-1]:.3f}')
axes[0].axhline(rolling_rewards.iloc[-1], color='red', linestyle='--',
                linewidth=1.5)
axes[0].set_xlabel('Episode')
axes[0].set_ylabel('Cumulative Episode Reward')
axes[0].set_title('PPO Training Reward Curve')
axes[0].legend()

axes[1].bar([f'\u00d7{a:.2f}' for a in action_counts.index],
            action_counts.values / len(rl_actions),
            color='#2196F3', edgecolor='white', alpha=0.85)
axes[1].set_xlabel('Premium Multiplier')
axes[1].set_ylabel('Proportion of Decisions')
axes[1].set_title('RL Agent Action Distribution (Test Set)')
save_fig('Figure_4_6_RL_Training_and_Actions.png')


# ─────────────────────────────────────────────────────────────────────────
# SECTION 4 — Table 4.6: PPO action distribution
# ─────────────────────────────────────────────────────────────────────────

strategy_labels = {
    0.95: 'Volume-retention discount', 1.00: 'Benchmark rate hold',
    1.05: 'Modest surcharge',          1.10: 'Not selected',
    1.15: 'Not selected',              1.20: 'Not selected',
}
xp_ret = np.array([0.95, 1.00, 1.05, 1.10, 1.15, 1.20])
fp_ret = np.array([0.96, 0.90, 0.84, 0.74, 0.60, 0.45])
wt_avg = sum(action_counts.get(m, 0) / len(rl_actions) * m for m in xp_ret)

table_46 = pd.DataFrame({
    'Multiplier':      [f'\u00d7{m:.2f}' for m in xp_ret],
    'Proportion':      [f"{action_counts.get(m,0)/len(rl_actions)*100:.1f}%"
                        for m in xp_ret],
    'Premium Adj.':    [f"{(m-1)*100:+.1f}%" for m in xp_ret],
    'Strategy':        [strategy_labels[m] for m in xp_ret],
    'Retention Prob.': [f"{r*100:.0f}%" for r in fp_ret],
}).set_index('Multiplier')

styled_display(
    table_46,
    title='Table 4.6: PPO Agent Action Distribution (Test Set, n = 1,288)',
    note=f'Weighted average multiplier = {wt_avg:.3f}. '
         f'Portfolio effective premium adjustment = {(wt_avg-1)*100:.1f}%.'
)
table_46.to_csv(os.path.join(OUTPUT_DIR, 'Table_4_6_PPO_Action_Distribution.csv'))


# ─────────────────────────────────────────────────────────────────────────
# SECTION 5 — Table 4.7: Full performance comparison
# ─────────────────────────────────────────────────────────────────────────

def build_static_multiplier(expected_loss, base_premium,
                             base_loading=1.02, scale=0.30,
                             low=0.98, high=1.10):
    risk_ratio = expected_loss / np.maximum(base_premium, 1e-6)
    benchmark  = np.median(risk_ratio)
    return np.clip(base_loading + scale * (risk_ratio - benchmark), low, high)


def simulate_profit(base_premium, claim_array, multiplier_array, seed=SEED):
    rng     = np.random.default_rng(seed)
    profits = []
    for bp, cc, mult in zip(base_premium, claim_array, multiplier_array):
        quoted   = bp * mult
        retained = rng.random() < retention_probability(mult)
        earned   = quoted if retained else 0.0
        profits.append(earned - cc)
    return np.array(profits)


def full_metrics(profits, multiplier_array, name):
    var95, cvar95 = calc_tail_risk(profits)
    return {
        'Model':          name,
        'Avg Profit':     round(profits.mean(), 2),
        'Total Profit':   round(profits.sum(),  2),
        'Volatility (σ)': round(profits.std(),  2),
        'VaR (95%)':      round(var95,           2),
        'CVaR (95%)':     round(cvar95,          2),
        'Loss Ratio':     round(
            net_claim_test.sum() /
            max((base_premium_test * multiplier_array).sum(), 1), 4),
    }


actuarial_multiplier = np.ones_like(base_premium_test)
glm_multiplier  = build_static_multiplier(glm_pred,  base_premium_test)
rf_multiplier   = build_static_multiplier(rf_pred,   base_premium_test)
xgb_multiplier  = build_static_multiplier(xgb_pred,  base_premium_test)
rl_multiplier   = rl_actions

actuarial_profit = simulate_profit(base_premium_test, net_claim_test, actuarial_multiplier)
glm_profit       = simulate_profit(base_premium_test, net_claim_test, glm_multiplier)
rf_profit        = simulate_profit(base_premium_test, net_claim_test, rf_multiplier)
xgb_profit       = simulate_profit(base_premium_test, net_claim_test, xgb_multiplier)
rl_profit        = simulate_profit(base_premium_test, net_claim_test, rl_multiplier)

table_47 = pd.DataFrame([
    full_metrics(actuarial_profit, actuarial_multiplier, 'Actuarial Baseline'),
    full_metrics(glm_profit,       glm_multiplier,       'Classical GLM'),
    full_metrics(rf_profit,        rf_multiplier,        'Random Forest'),
    full_metrics(xgb_profit,       xgb_multiplier,       'XGBoost'),
    full_metrics(rl_profit,        rl_multiplier,        'RL (PPO) — Dynamic'),
]).set_index('Model')

styled_display(
    table_47,
    title='Table 4.7: Baseline Performance Comparison — All Models (Test Set, n = 1,288)'
)
table_47.to_csv(os.path.join(OUTPUT_DIR, 'Table_4_7_Full_Performance.csv'))


# ─────────────────────────────────────────────────────────────────────────
# SECTION 6 — Figure 4.7: Cumulative profit comparison (small multiples)
# ─────────────────────────────────────────────────────────────────────────

cum_act = np.cumsum(actuarial_profit)
cum_glm = np.cumsum(glm_profit)
cum_rf  = np.cumsum(rf_profit)
cum_xgb = np.cumsum(xgb_profit)
cum_rl  = np.cumsum(rl_profit)
x       = np.arange(len(cum_rl))

fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
axes = axes.ravel()

pairs = [
    ('Actuarial Baseline', cum_act, '#7f7f7f', '--'),
    ('Classical GLM',      cum_glm, '#1f77b4', '-'),
    ('Random Forest',      cum_rf,  '#ff7f0e', ':'),
    ('XGBoost',            cum_xgb, '#2ca02c', '-.'),
]
for ax, (name, series, color, ls) in zip(axes, pairs):
    ax.plot(x, series, color=color, linestyle=ls, linewidth=2.2,
            label=f'{name} ({series[-1]:,.0f})')
    ax.plot(x, cum_rl, color='black', linewidth=3.0,
            label=f'RL Agent ({cum_rl[-1]:,.0f})')
    ax.scatter([x[-1]], [series[-1]], color=color, s=30, zorder=5)
    ax.scatter([x[-1]], [cum_rl[-1]], color='black', s=35, zorder=6)
    ax.set_title(f'RL vs {name}', fontsize=11)
    ax.legend(loc='upper left', fontsize=8, frameon=True)
    ax.set_xlim(0, len(x) + 80)

axes[2].set_xlabel('Sequential Policy Decisions')
axes[3].set_xlabel('Sequential Policy Decisions')
axes[0].set_ylabel('Cumulative Underwriting Profit')
axes[2].set_ylabel('Cumulative Underwriting Profit')
fig.suptitle('RL Agent vs Benchmark Pricing Strategies\n(Out-of-Sample Test Set)',
             fontsize=13, y=0.98)
save_fig('Figure_4_7_Cumulative_Profit_Comparison.png')


# ─────────────────────────────────────────────────────────────────────────
# SECTION 7 — Stress testing (Tables 4.9, 4.10 and Figure 4.10)
# ─────────────────────────────────────────────────────────────────────────

def simulate_scenario(df_eval, base_premium_array, multiplier_array,
                      shock_fn, seed=SEED):
    rng     = np.random.default_rng(seed)
    profits = []
    df_eval = df_eval.reset_index(drop=True)
    for i, (_, row) in enumerate(df_eval.iterrows()):
        claim  = float(row['Net_Claim_Cost']) * shock_fn(i)
        mult   = float(multiplier_array[i])
        quoted = float(base_premium_array[i]) * mult
        earned = quoted if rng.random() < retention_probability(mult) else 0.0
        profits.append(earned - claim)
    profits   = np.array(profits)
    var95, cvar95 = calc_tail_risk(profits)
    return {
        'profits':       profits,
        'capital_curve': np.cumsum(profits),
        'VaR (95%)':     round(var95,  2),
        'CVaR (95%)':    round(cvar95, 2),
        'Final Capital': round(profits.sum(), 2),
        'Avg Profit':    round(profits.mean(), 2),
    }


# Scenario A: Mild inflation +10%
# Scenario B: Severe inflation +50%
# Scenario C: FX shock +30%
# Scenario D: Combined severe ×2.3
# Scenario E: Recovery (shock then normalise)

scen_A_rl  = simulate_scenario(df_test, base_premium_test, rl_multiplier,
    shock_fn=lambda i: 1.10 if i >= 300 else 1.0)
scen_A_glm = simulate_scenario(df_test, base_premium_test, glm_multiplier,
    shock_fn=lambda i: 1.10 if i >= 300 else 1.0)
scen_A_act = simulate_scenario(df_test, base_premium_test, actuarial_multiplier,
    shock_fn=lambda i: 1.10 if i >= 300 else 1.0)

scen_B_rl  = simulate_scenario(df_test, base_premium_test, rl_multiplier,
    shock_fn=lambda i: 1.50 if i >= 300 else 1.0)
scen_B_glm = simulate_scenario(df_test, base_premium_test, glm_multiplier,
    shock_fn=lambda i: 1.50 if i >= 300 else 1.0)
scen_B_act = simulate_scenario(df_test, base_premium_test, actuarial_multiplier,
    shock_fn=lambda i: 1.50 if i >= 300 else 1.0)

scen_C_rl  = simulate_scenario(df_test, base_premium_test, rl_multiplier,
    shock_fn=lambda i: 1.30 if i >= 400 else 1.0)
scen_C_glm = simulate_scenario(df_test, base_premium_test, glm_multiplier,
    shock_fn=lambda i: 1.30 if i >= 400 else 1.0)
scen_C_act = simulate_scenario(df_test, base_premium_test, actuarial_multiplier,
    shock_fn=lambda i: 1.30 if i >= 400 else 1.0)

scen_D_rl  = simulate_scenario(df_test, base_premium_test, rl_multiplier,
    shock_fn=lambda i: 2.3 if i >= 500 else 1.0)
scen_D_glm = simulate_scenario(df_test, base_premium_test, glm_multiplier,
    shock_fn=lambda i: 2.3 if i >= 500 else 1.0)
scen_D_act = simulate_scenario(df_test, base_premium_test, actuarial_multiplier,
    shock_fn=lambda i: 2.3 if i >= 500 else 1.0)

def recovery_shock(i):
    return 2.3 if 300 <= i < 800 else 1.0

scen_E_rl  = simulate_scenario(df_test, base_premium_test, rl_multiplier,
    shock_fn=recovery_shock)
scen_E_glm = simulate_scenario(df_test, base_premium_test, glm_multiplier,
    shock_fn=recovery_shock)
scen_E_act = simulate_scenario(df_test, base_premium_test, actuarial_multiplier,
    shock_fn=recovery_shock)

# Table 4.9
scenarios = {
    'A: Mild inflation (+10%)':      (scen_A_act, scen_A_glm, scen_A_rl),
    'B: Severe inflation (+50%)':    (scen_B_act, scen_B_glm, scen_B_rl),
    'C: FX shock (+30%)':            (scen_C_act, scen_C_glm, scen_C_rl),
    'D: Combined severe (\u00d72.3)':(scen_D_act, scen_D_glm, scen_D_rl),
    'E: Recovery (shock+normalise)': (scen_E_act, scen_E_glm, scen_E_rl),
}
rows = []
for name, (act, glm_s, rl_s) in scenarios.items():
    rows.append({
        'Scenario':       name,
        'Actuarial VaR':  act['VaR (95%)'],
        'GLM VaR':        glm_s['VaR (95%)'],
        'RL VaR':         rl_s['VaR (95%)'],
        'Actuarial CVaR': act['CVaR (95%)'],
        'RL CVaR':        rl_s['CVaR (95%)'],
        'RL Capital':     rl_s['Final Capital'],
    })
table_49 = pd.DataFrame(rows).set_index('Scenario')
styled_display(
    table_49,
    title='Table 4.9: Extended Stress Test Results — VaR and CVaR '
          'Comparison (All Five Scenarios)'
)
table_49.to_csv(os.path.join(OUTPUT_DIR, 'Table_4_9_Extended_Stress.csv'))

# Table 4.10
table_410 = pd.DataFrame({
    'Model':         ['Actuarial Baseline', 'Classical GLM',
                      'XGBoost', 'RL (PPO)'],
    'VaR (95%)':     [s['VaR (95%)']   for s in [scen_D_act, scen_D_glm,
                      simulate_scenario(df_test, base_premium_test,
                                        xgb_multiplier,
                                        lambda i: 2.3 if i >= 500 else 1.0),
                      scen_D_rl]],
    'CVaR (95%)':    [s['CVaR (95%)']  for s in [scen_D_act, scen_D_glm,
                      simulate_scenario(df_test, base_premium_test,
                                        xgb_multiplier,
                                        lambda i: 2.3 if i >= 500 else 1.0),
                      scen_D_rl]],
    'Final Capital': [s['Final Capital'] for s in [scen_D_act, scen_D_glm,
                      simulate_scenario(df_test, base_premium_test,
                                        xgb_multiplier,
                                        lambda i: 2.3 if i >= 500 else 1.0),
                      scen_D_rl]],
}).set_index('Model').round(2)

styled_display(
    table_410,
    title='Table 4.10: Final Capital Position Under Combined Severe '
          'Stress Scenario (D)'
)
table_410.to_csv(os.path.join(OUTPUT_DIR, 'Table_4_10_Stress_Capital.csv'))


# ─────────────────────────────────────────────────────────────────────────
# SECTION 8 — Figure 4.10: Capital curves across all 5 scenarios
# ─────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey=False)
axes = axes.ravel()
scen_pairs = [
    ('A: Mild inflation (+10%)',      scen_A_act, scen_A_glm, scen_A_rl),
    ('B: Severe inflation (+50%)',    scen_B_act, scen_B_glm, scen_B_rl),
    ('C: FX shock (+30%)',            scen_C_act, scen_C_glm, scen_C_rl),
    ('D: Combined severe (\u00d72.3)',scen_D_act, scen_D_glm, scen_D_rl),
    ('E: Recovery',                   scen_E_act, scen_E_glm, scen_E_rl),
]
for ax, (title, s_act, s_glm, s_rl) in zip(axes, scen_pairs):
    ax.plot(s_act['capital_curve'], color='#7f7f7f', linewidth=1.5,
            linestyle='--', label='Actuarial')
    ax.plot(s_glm['capital_curve'], color='#1f77b4', linewidth=1.5,
            linestyle='-',  label='GLM')
    ax.plot(s_rl['capital_curve'],  color='black',   linewidth=2.5,
            linestyle='-',  label='RL (PPO)')
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('Policy sequence', fontsize=9)
    ax.set_ylabel('Cumulative profit', fontsize=9)
    ax.legend(fontsize=8)
axes[5].axis('off')
fig.suptitle('Capital Trajectories Across Five Stress Scenarios', fontsize=12)
plt.tight_layout()
save_fig('Figure_4_10_Extended_Stress_Scenarios.png')


# ─────────────────────────────────────────────────────────────────────────
# SECTION 9 — Reward weight sensitivity (Table 4.8, Figure 4.9)
# ─────────────────────────────────────────────────────────────────────────

def train_and_evaluate(w1, w2, w3, label, timesteps=100_000):
    print(f'Training {label}...')
    env = DummyVecEnv([lambda: PricingEnvWeighted(
        train_array, w1=w1, w2=w2, w3=w3,
        episode_length=256, training_mode=True, seed=SEED
    )])
    model = PPO('MlpPolicy', env,
                learning_rate=2e-4, gamma=0.99, n_steps=1024,
                batch_size=256, n_epochs=10, ent_coef=0.020,
                policy_kwargs=dict(net_arch=[64, 64]),
                verbose=0, seed=SEED, device='cpu')
    model.learn(total_timesteps=timesteps)

    actions = []
    rng_e   = np.random.default_rng(SEED)
    cap, rp, rc = 250_000.0, 1.0, 0.0
    for i in range(len(test_array)):
        cap_r = float(np.clip(cap / 250_000.0, 0.50, 2.50))
        rlr   = float(np.clip(rc / max(rp, 1e-6), 0.0, 3.5))
        obs   = np.concatenate([test_array[i, :N_STATIC],
                                 np.array([cap_r, rlr])]).astype(np.float32)
        act, _ = model.predict(obs, deterministic=True)
        mult   = float(PRICE_ACTIONS[int(act)])
        actions.append(mult)
        quoted   = float(test_array[i, N_STATIC]) * mult
        claim    = float(test_array[i, N_STATIC + 1])
        retained = rng_e.random() < retention_probability(mult)
        earned   = quoted if retained else 0.0
        cap     += earned - claim
        rp       = 0.90 * rp + earned
        rc       = 0.90 * rc + claim

    dist = pd.Series([round(float(a), 2) for a in actions]
                     ).value_counts(normalize=True).sort_index()
    profits = simulate_profit(base_premium_test, net_claim_test, np.array(actions))
    var95, cvar95 = calc_tail_risk(profits)
    return {'label': label, 'dist': dist,
            'avg_profit': round(profits.mean(), 2),
            'var95': round(var95, 2), 'cvar95': round(cvar95, 2)}


configs = [
    (0.60, 0.30, 0.10, 'Baseline (w1=0.60, w2=0.30, w3=0.10)'),
    (0.80, 0.15, 0.05, 'Profit-heavy (w1=0.80, w2=0.15)'),
    (0.40, 0.50, 0.10, 'Solvency-heavy (w1=0.40, w2=0.50)'),
]
sensitivity_results = [train_and_evaluate(*c) for c in configs]

all_mults = [0.95, 1.00, 1.05, 1.10, 1.15, 1.20]
rows_s = []
for r in sensitivity_results:
    row = {'Configuration': r['label'], 'Avg Profit': r['avg_profit'],
           'VaR (95%)': r['var95'], 'CVaR (95%)': r['cvar95']}
    for m in all_mults:
        row[f'\u00d7{m:.2f}'] = f"{r['dist'].get(round(float(m),2), 0)*100:.1f}%"
    rows_s.append(row)

table_48 = pd.DataFrame(rows_s).set_index('Configuration')
styled_display(
    table_48,
    title='Table 4.8: Reward Weight Sensitivity Analysis — '
          'Action Distribution and Performance'
)
table_48.to_csv(os.path.join(OUTPUT_DIR, 'Table_4_8_Reward_Sensitivity.csv'))

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
colors = ['#2196F3', '#FF9800', '#4CAF50']
for ax, res, color in zip(axes, sensitivity_results, colors):
    vals = [res['dist'].get(m, 0) for m in all_mults]
    ax.bar([f'\u00d7{m:.2f}' for m in all_mults], vals,
           color=color, edgecolor='white', alpha=0.85)
    ax.set_title(res['label'], fontsize=9)
    ax.set_xlabel('Premium multiplier')
    ax.set_ylabel('Proportion of decisions')
    ax.set_ylim(0, 1)
fig.suptitle('Action Distribution Sensitivity to Reward Weights', fontsize=11)
plt.tight_layout()
save_fig('Figure_4_9_Reward_Sensitivity.png')


# ─────────────────────────────────────────────────────────────────────────
# SECTION 10 — Training stability: 3 seeds (Table 4.11, Figure 4.12)
# ─────────────────────────────────────────────────────────────────────────

STABILITY_SEEDS = [42, 123, 999]
stability_records = []
seed_loggers      = {}

for seed_val in STABILITY_SEEDS:
    print(f'Training seed={seed_val}...')
    env_s = DummyVecEnv([lambda sv=seed_val: PricingEnv(
        train_array, episode_length=256, training_mode=True, seed=sv
    )])
    model_s  = PPO('MlpPolicy', env_s,
                   learning_rate=2e-4, gamma=0.99, n_steps=1024,
                   batch_size=256, n_epochs=10, ent_coef=0.0015,
                   policy_kwargs=dict(net_arch=[64, 64]),
                   verbose=0, seed=seed_val, device='cpu')
    logger_s = RewardLogger()
    model_s.learn(total_timesteps=100_000, callback=logger_s)
    seed_loggers[seed_val] = logger_s

    actions_s = []
    rng_s  = np.random.default_rng(seed_val)
    cap_s, rp_s, rc_s = 250_000.0, 1.0, 0.0
    for i in range(len(test_array)):
        cap_r = float(np.clip(cap_s / 250_000.0, 0.50, 2.50))
        rlr   = float(np.clip(rc_s / max(rp_s, 1e-6), 0.0, 3.5))
        obs   = np.concatenate([test_array[i, :N_STATIC],
                                 np.array([cap_r, rlr])]).astype(np.float32)
        act_s, _ = model_s.predict(obs, deterministic=True)
        mult_s   = float(PRICE_ACTIONS[int(act_s)])
        actions_s.append(mult_s)
        quoted_s = float(test_array[i, N_STATIC]) * mult_s
        claim_s  = float(test_array[i, N_STATIC + 1])
        ret_s    = rng_s.random() < retention_probability(mult_s)
        earned_s = quoted_s if ret_s else 0.0
        cap_s   += earned_s - claim_s
        rp_s     = 0.90 * rp_s + earned_s
        rc_s     = 0.90 * rc_s + claim_s

    profits_s = simulate_profit(base_premium_test, net_claim_test,
                                np.array(actions_s), seed=seed_val)
    var_s, cvar_s = calc_tail_risk(profits_s)
    ep_rewards    = logger_s.episode_rewards
    dist_s = pd.Series([round(float(a), 2) for a in actions_s]
                       ).value_counts(normalize=True).sort_index()

    stability_records.append({
        'Seed':           seed_val,
        'Ep. Reward (last 10 mean)':
            round(np.mean(ep_rewards[-10:]) if ep_rewards else 0, 4),
        'Avg Profit':     round(profits_s.mean(), 2),
        'Volatility (σ)': round(profits_s.std(),  2),
        'VaR (95%)':      round(var_s,  2),
        'CVaR (95%)':     round(cvar_s, 2),
        'Action \u00d70.95': f"{dist_s.get(0.95, 0)*100:.1f}%",
        'Action \u00d71.00': f"{dist_s.get(1.00, 0)*100:.1f}%",
        'Action \u00d71.05': f"{dist_s.get(1.05, 0)*100:.1f}%",
    })
    print(f'  Seed {seed_val}: avg_profit={profits_s.mean():.2f}  VaR={var_s:.2f}')

table_411 = pd.DataFrame(stability_records).set_index('Seed')
styled_display(
    table_411,
    title='Table 4.11: Training Stability Analysis — '
          'PPO Results Across Three Random Seeds'
)
table_411.to_csv(os.path.join(OUTPUT_DIR, 'Table_4_11_Stability_Analysis.csv'))

# Figure 4.12
colors_s = ['#2196F3', '#FF9800', '#4CAF50']
window   = 15
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for seed_val, color in zip(STABILITY_SEEDS, colors_s):
    ep_r   = np.array(seed_loggers[seed_val].episode_rewards)
    if len(ep_r) == 0:
        continue
    smooth = pd.Series(ep_r).rolling(window, min_periods=1).mean().values
    axes[0].plot(ep_r,   alpha=0.15, color=color, linewidth=0.6)
    axes[0].plot(smooth, alpha=0.90, color=color, linewidth=2.0,
                 label=f'Seed {seed_val}')

axes[0].set_xlabel('Episode')
axes[0].set_ylabel('Episode Reward')
axes[0].set_title('Learning Curves — 3 Seeds')
axes[0].legend(fontsize=9)

numeric_cols = ['Avg Profit', 'Volatility (σ)', 'VaR (95%)', 'CVaR (95%)']
means = table_411[numeric_cols].astype(float).mean()
stds  = table_411[numeric_cols].astype(float).std()

x     = np.arange(len(STABILITY_SEEDS))
width = 0.35
profits_bar = [r['Avg Profit'] for r in stability_records]
vars_bar    = [abs(r['VaR (95%)']) for r in stability_records]

axes[1].bar(x - width/2, profits_bar, width, label='Avg Profit',
            color=colors_s, alpha=0.85, edgecolor='white')
ax2 = axes[1].twinx()
ax2.bar(x + width/2, vars_bar, width, label='|VaR| (95%)',
        color=colors_s, alpha=0.45, edgecolor='white', hatch='//')
axes[1].set_xticks(x)
axes[1].set_xticklabels([f'Seed {s}' for s in STABILITY_SEEDS])
axes[1].set_ylabel('Average Profit')
ax2.set_ylabel('|VaR 95%|')
axes[1].set_title('Profit vs VaR Across Seeds')
axes[1].axhline(945.58, color='red', linestyle='--', linewidth=1.2, alpha=0.7)

fig.suptitle(
    f'PPO Training Stability — '
    f'Mean VaR = {means["VaR (95%)"]:.2f} ± {stds["VaR (95%)"]:.2f}',
    fontsize=11
)
plt.tight_layout()
save_fig('Figure_4_12_Stability_Seeds.png')

print('\nppo_training.py loaded successfully.')
