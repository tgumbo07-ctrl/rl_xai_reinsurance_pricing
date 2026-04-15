# -*- coding: utf-8 -*-
"""
streamlit_app.py
================
Takudzwa Jeffrey Gumbo (R227544R) — University of Zimbabwe
Dissertation: Optimizing Dynamic Reinsurance Pricing Using RL with XAI

Module 6: Interactive Streamlit deployment application.
          Integrates the trained PPO policy, macroeconomic feature layer,
          and LIME-based local explanation interface into a single session.

Run from terminal:
    streamlit run streamlit_app.py

Dependencies: streamlit, stable-baselines3, lime, torch, numpy, pandas
The trained model file 'ppo_reinsurance_model.zip' must be in the same
directory, or update MODEL_PATH below.
"""

import os
import numpy as np
import pandas as pd
import torch
import streamlit as st

from stable_baselines3 import PPO
from lime.lime_tabular import LimeTabularExplainer
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────

MODEL_PATH = os.path.join(os.path.dirname(__file__),
                          'chapter4_outputs', 'ppo_reinsurance_model')

PRICE_ACTIONS = np.array([0.95, 1.00, 1.05, 1.10, 1.15, 1.20], dtype=np.float32)

FEATURE_COLS = [
    'Log_Sum_Insured', 'Log_Base_Premium', 'Policy_Tenure_Days',
    'Txn_Count', 'Is_Renewal', 'Is_Fleet', 'Branch', 'Month',
    'Monthly_Inflation', 'Exchange_Rate_Idx', 'ZiG_Introduced',
]

# Official RBZ/ZIMSTAT macroeconomic data — Jan–Dec 2024
MACRO = {
    1:  {'label': 'January 2024',   'inflation':  0.066, 'fx_idx': 1.0000, 'zig': 0},
    2:  {'label': 'February 2024',  'inflation':  0.054, 'fx_idx': 1.4689, 'zig': 0},
    3:  {'label': 'March 2024',     'inflation':  0.027, 'fx_idx': 2.1724, 'zig': 0},
    4:  {'label': 'April 2024',     'inflation':  0.000, 'fx_idx': 3.3054, 'zig': 1},
    5:  {'label': 'May 2024',       'inflation': -0.006, 'fx_idx': 3.2783, 'zig': 1},
    6:  {'label': 'June 2024',      'inflation': -0.002, 'fx_idx': 3.3719, 'zig': 1},
    7:  {'label': 'July 2024',      'inflation': -0.001, 'fx_idx': 3.3940, 'zig': 1},
    8:  {'label': 'August 2024',    'inflation':  0.004, 'fx_idx': 3.4088, 'zig': 1},
    9:  {'label': 'September 2024', 'inflation':  0.019, 'fx_idx': 6.1235, 'zig': 1},
    10: {'label': 'October 2024',   'inflation':  0.073, 'fx_idx': 7.0588, 'zig': 1},
    11: {'label': 'November 2024',  'inflation':  0.022, 'fx_idx': 6.2638, 'zig': 1},
    12: {'label': 'December 2024',  'inflation':  0.011, 'fx_idx': 6.3499, 'zig': 1},
}

_RET_X = np.array([0.95, 1.00, 1.05, 1.10, 1.15, 1.20])
_RET_P = np.array([0.96, 0.90, 0.84, 0.74, 0.60, 0.45])

N_STATIC = len(FEATURE_COLS)
N_STATE  = N_STATIC + 2   # + capital_ratio + rolling_loss_ratio


# ─────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────

def retention_probability(multiplier: float) -> float:
    return float(np.interp(float(np.clip(multiplier, 0.95, 1.20)),
                           _RET_X, _RET_P))


@st.cache_resource
def load_model():
    return PPO.load(MODEL_PATH)


@st.cache_resource
def build_lime_explainer():
    """
    Build a dummy LIME explainer using synthetic training data.
    In production, pass the actual X_train_rl array here.
    """
    rng = np.random.default_rng(42)
    dummy_train = rng.standard_normal((500, N_STATIC)).astype(np.float32)
    return LimeTabularExplainer(
        training_data         = dummy_train,
        feature_names         = FEATURE_COLS,
        class_names           = [f'\u00d7{a:.2f}' for a in PRICE_ACTIONS],
        mode                  = 'classification',
        discretize_continuous = True,
        random_state          = 42,
    )


def ppo_predict_proba(model, X_features: np.ndarray,
                      neutral_dynamic: np.ndarray) -> np.ndarray:
    probs_batch = []
    for x in X_features:
        obs = np.concatenate([x.astype(np.float32),
                               neutral_dynamic]).reshape(1, -1)
        obs_t = torch.FloatTensor(obs)
        with torch.no_grad():
            dist  = model.policy.get_distribution(obs_t)
            probs = dist.distribution.probs.numpy()[0]
        probs_batch.append(probs)
    return np.array(probs_batch)


def build_observation(feature_vector, capital_ratio, rolling_loss_ratio):
    dynamic = np.array([
        float(np.clip(capital_ratio,      0.50, 2.50)),
        float(np.clip(rolling_loss_ratio, 0.00, 3.50)),
    ], dtype=np.float32)
    return np.concatenate([feature_vector.astype(np.float32),
                           dynamic]).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────
# App layout
# ─────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title='Dynamic Reinsurance Pricing System',
    page_icon='\U0001f4c8',
    layout='wide'
)

st.title('\U0001f4c8 Dynamic Reinsurance Pricing System')
st.caption(
    'Takudzwa J. Gumbo (R227544R) · University of Zimbabwe · '
    'BSc Hons Data Science & Systems · April 2026'
)

# Load model
try:
    rl_model = load_model()
    st.success('PPO model loaded successfully.')
except Exception as e:
    st.error(f'Could not load model: {e}')
    st.stop()

lime_explainer = build_lime_explainer()


# ── Layer 1: Macroeconomic snapshot ──────────────────────────────────────

st.header('Layer 1 — Macroeconomic Environment')

col1, col2 = st.columns([1, 2])

with col1:
    month_labels = {v['label']: k for k, v in MACRO.items()}
    selected_month_label = st.selectbox(
        'Select pricing period',
        list(month_labels.keys()),
        index=9   # Default: October 2024
    )
    selected_month = month_labels[selected_month_label]
    macro_row = MACRO[selected_month]

with col2:
    m1, m2, m3 = st.columns(3)
    m1.metric('Monthly Inflation',
              f"{macro_row['inflation']*100:.1f}%",
              delta='ZiG deflation' if macro_row['inflation'] < 0 else None)
    m2.metric('Exchange Rate Index',
              f"{macro_row['fx_idx']:.4f}",
              delta='vs Jan 2024 = 1.000')
    m3.metric('ZiG Introduced',
              'Yes' if macro_row['zig'] else 'No')

    if macro_row['fx_idx'] > 5.0:
        st.warning(
            '\u26a0\ufe0f  Devaluation shock period: exchange rate index '
            f'{macro_row["fx_idx"]:.2f}x above January 2024 baseline.'
        )


# ── Layer 2: Cedant and policy inputs ────────────────────────────────────

st.header('Layer 2 — Cedant & Policy Inputs')

col3, col4 = st.columns(2)

with col3:
    st.subheader('Policy characteristics')
    sum_insured   = st.number_input('Sum Insured (ZiG)', min_value=2_000,
                                    max_value=3_000_000, value=50_000, step=1_000)
    base_premium  = st.number_input('Base Premium (ZiG)', min_value=10,
                                    max_value=500_000, value=1_000, step=100)
    policy_tenure = st.slider('Policy Tenure (days)', 30, 730, 270)
    txn_count     = st.slider('Transaction Count', 1, 10, 2)
    is_renewal    = st.checkbox('Renewal policy', value=False)
    is_fleet      = st.checkbox('Fleet policy (TFL/FLEET)', value=False)
    branch        = st.selectbox('Branch', ['Bulawayo (BYO)', 'Harare (HRE)'])

with col4:
    st.subheader('Portfolio state')
    capital_ratio      = st.slider('Capital Ratio (current / initial)',
                                   0.50, 2.50, 1.00, step=0.05)
    rolling_loss_ratio = st.slider('Rolling Loss Ratio',
                                   0.00, 3.50, 0.50, step=0.05)

    st.markdown('---')
    st.subheader('Macroeconomic (auto-populated)')
    st.write(f"**Month**: {selected_month}")
    st.write(f"**Inflation**: {macro_row['inflation']*100:.1f}%")
    st.write(f"**FX Index**: {macro_row['fx_idx']:.4f}")
    st.write(f"**ZiG**: {'Yes' if macro_row['zig'] else 'No'}")


# ── Layer 3: Pricing recommendation ──────────────────────────────────────

if st.button('\U0001f4b0  Get Pricing Recommendation', type='primary'):

    # Build feature vector
    feature_vector = np.array([
        np.log1p(sum_insured),
        np.log1p(base_premium),
        float(policy_tenure),
        float(txn_count),
        float(int(is_renewal)),
        float(int(is_fleet)),
        float(1 if 'HRE' in branch else 0),
        float(selected_month),
        macro_row['inflation'],
        macro_row['fx_idx'],
        float(macro_row['zig']),
    ], dtype=np.float32)

    obs = build_observation(feature_vector, capital_ratio, rolling_loss_ratio)
    action, _ = rl_model.predict(obs.reshape(1, -1), deterministic=True)
    recommended_mult = float(PRICE_ACTIONS[int(action)])
    adjusted_premium = base_premium * recommended_mult
    ret_prob         = retention_probability(recommended_mult)

    # Action probability distribution
    obs_t = torch.FloatTensor(obs.reshape(1, -1))
    with torch.no_grad():
        dist  = rl_model.policy.get_distribution(obs_t)
        probs = dist.distribution.probs.numpy()[0]

    st.header('Layer 3 — Pricing Recommendation')
    st.success(
        f'**Recommended multiplier: \u00d7{recommended_mult:.2f}**  '
        f'→  Adjusted premium: **ZiG {adjusted_premium:,.2f}**  '
        f'→  Estimated retention: **{ret_prob*100:.0f}%**'
    )

    # Action probability bar chart
    prob_df = pd.DataFrame({
        'Multiplier': [f'\u00d7{a:.2f}' for a in PRICE_ACTIONS],
        'Probability': probs,
    })
    st.bar_chart(prob_df.set_index('Multiplier'))

    # LIME local explanation
    st.subheader('LIME Explanation — Feature Contributions')
    neutral = np.array([capital_ratio, rolling_loss_ratio], dtype=np.float32)

    def _predict_fn(X):
        return ppo_predict_proba(rl_model, X, neutral)

    with st.spinner('Generating LIME explanation...'):
        exp = lime_explainer.explain_instance(
            feature_vector,
            _predict_fn,
            num_features = N_STATIC,
            num_samples  = 500,
            labels       = list(range(len(PRICE_ACTIONS))),
        )

    feat_imp = exp.as_list(label=int(action))[:8]

    imp_df = pd.DataFrame(feat_imp, columns=['Feature', 'LIME Weight'])
    imp_df['Direction'] = imp_df['LIME Weight'].apply(
        lambda w: '\u25b2 Increases probability' if w > 0
                  else '\u25bc Decreases probability'
    )
    st.dataframe(
        imp_df.sort_values('LIME Weight', ascending=False)
              .reset_index(drop=True),
        use_container_width=True
    )

    st.caption(
        'LIME explanation shows which features most influenced the '
        f'recommended \u00d7{recommended_mult:.2f} action. '
        'Blue = increases action probability; Red = decreases it. '
        'Dynamic portfolio state held at neutral for feature isolation.'
    )

    # Audit trail
    with st.expander('\U0001f4cb Full audit trail (IPEC/RBZ compliance)'):
        audit = {
            'Pricing Period':       selected_month_label,
            'Monthly Inflation':    f"{macro_row['inflation']*100:.1f}%",
            'Exchange Rate Index':  f"{macro_row['fx_idx']:.4f}",
            'ZiG Introduced':       'Yes' if macro_row['zig'] else 'No',
            'Sum Insured (ZiG)':    f"{sum_insured:,}",
            'Base Premium (ZiG)':   f"{base_premium:,}",
            'Policy Tenure (days)': policy_tenure,
            'Transaction Count':    txn_count,
            'Is Renewal':           is_renewal,
            'Is Fleet':             is_fleet,
            'Branch':               branch,
            'Capital Ratio':        capital_ratio,
            'Rolling Loss Ratio':   rolling_loss_ratio,
            'Recommended Multiplier': f'\u00d7{recommended_mult:.2f}',
            'Adjusted Premium (ZiG)': f"{adjusted_premium:,.2f}",
            'Estimated Retention':  f"{ret_prob*100:.0f}%",
            'Model':                'PPO (220,000 timesteps, seed=42)',
            'Policy Network':       '2 hidden layers, 64 units each',
        }
        st.json(audit)


# ─────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────

st.markdown('---')
st.caption(
    'This application is a research prototype developed for academic purposes. '
    'It is not a licensed financial product. All pricing recommendations are '
    'for evaluation and governance demonstration only.'
)
