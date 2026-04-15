# Optimizing Dynamic Reinsurance Pricing Using Reinforcement Learning with Explainable AI

**Takudzwa Jeffrey Gumbo (R227544R)**  
BSc Honours in Data Science and Systems  
University of Zimbabwe — Faculty of Science  
Department of Mathematics and Computational Sciences  
April 2026

---

## Overview

This repository contains the full Python implementation for the dissertation *Optimizing Dynamic Reinsurance Pricing Using Reinforcement Learning with Explainable AI*. The study develops and evaluates a dynamic reinsurance pricing framework for Zimbabwe's volatile macroeconomic environment, comparing a classical Generalised Linear Model (GLM) actuarial benchmark against a Proximal Policy Optimisation (PPO) reinforcement learning agent enhanced with SHAP and LIME explainability.

The RL–XAI framework achieves a **54.1% improvement in Value-at-Risk** over the actuarial baseline under normal conditions and a **16.4% average advantage** across five macroeconomic stress scenarios.

---

## Repository Structure

```
.
├── README.md                  # This file
├── preprocessing.py           # Data loading, cleaning, feature engineering
├── glm_model.py               # GLM, Random Forest, and XGBoost baselines
├── rl_environment.py          # Custom Gymnasium environment (PricingEnv)
├── ppo_training.py            # PPO agent training and evaluation
├── xai_shap_lime.py           # SHAP global + LIME local explanations
└── streamlit_app.py           # Interactive dashboard (Streamlit)
```

---

## File Descriptions

### `preprocessing.py`
Loads the motor reinsurance portfolio Excel workbook (premium and claims sheets), merges and aggregates policy-level data, derives risk variables (loss ratio, policy tenure, log transforms), and attaches the three macroeconomic features sourced from official RBZ and ZIMSTAT publications:

- **Monthly inflation** — ZIMSTAT CPI bulletins, January–December 2024 (ZiG-weighted from April 2024)
- **Exchange rate index** — RBZ end-period USD/ZWL and USD/ZiG rates, normalised to January 2024 = 1.000
- **ZiG introduction indicator** — binary flag for the ZiG currency launch on 5 April 2024

Outputs a clean modelling dataset of 6,439 observations (after outlier removal at the 99th percentile) with 11 features (8 cedant/treaty + 3 macroeconomic).

### `glm_model.py`
Fits and evaluates three static baseline models on an 80/20 stratified train/test split:

- **Tweedie GLM** (power=1.5, α=0.2, log link) — the classical actuarial benchmark
- **Random Forest** (400 trees, max depth 10)
- **XGBoost** (500 estimators, learning rate 0.04)

Exports predictive accuracy metrics (MAE, RMSE, R²), GLM coefficient table, and simulated profit/loss distributions.

### `rl_environment.py`
Implements `PricingEnv`, a custom [Gymnasium](https://gymnasium.farama.org/) environment defining the MDP for dynamic reinsurance pricing:

- **State space** — 11 scaled features + capital ratio + rolling loss ratio (dim = 13)
- **Action space** — 6 discrete premium multipliers: {×0.95, ×1.00, ×1.05, ×1.10, ×1.15, ×1.20}
- **Reward function** — weighted combination of underwriting profit (w₁=0.60), capital adequacy (w₂=0.30), and regulatory penalty (w₃=0.10), per Equation 2.14 in Chapter 2
- **Macroeconomic shock simulation** — stochastic inflation and FX shocks during training (2% probability of severe shock, 8% moderate shock)
- **Retention probability** — calibrated price-sensitivity curve modelling cedant elasticity

### `ppo_training.py`
Trains the PPO agent (Stable-Baselines3) for 220,000 timesteps with:

- Network architecture: two hidden layers of 64 units each
- Entropy decay callback (0.020 → 0.005) to prevent single-action collapse
- Reward logger callback for learning curve tracking
- Deterministic policy evaluation on the test set
- Extended stress testing across five macroeconomic scenarios (mild inflation, severe inflation, FX shock, combined severe, recovery)
- Reward weight sensitivity analysis (baseline, profit-heavy, solvency-heavy configurations)
- Training stability analysis across three random seeds (42, 123, 999)

Exports all results tables (Tables 4.6–4.11) and figures as CSV and PNG files.

### `xai_shap_lime.py`
Provides both global and local explainability for the pricing models:

- **SHAP** (LinearExplainer) — global feature importance for the GLM, quantifying the relative contribution of macroeconomic versus cedant/treaty features across the full test portfolio
- **LIME** (LimeTabularExplainer) — local policy-level explanations applied directly to the PPO policy network for three case studies: high-risk, medium-risk, and low-risk cedants
- Exports SHAP summary and beeswarm plots, LIME bar charts, and individual LIME HTML reports

### `streamlit_app.py`
An interactive web dashboard built with [Streamlit](https://streamlit.io/) for exploring the results. Features include model performance comparison, stress scenario visualisation, macroeconomic timeline, GLM coefficient and SHAP importance charts, PPO action distribution explorer, and reward sensitivity analysis.

To launch locally:
```bash
streamlit run streamlit_app.py
```

---

## Installation

### Requirements
- Python 3.9+
- Google Colab (recommended) or a local environment with GPU/CPU

### Install Dependencies
```bash
pip install stable-baselines3[extra] gymnasium shap lime openpyxl \
            xgboost statsmodels scikit-learn pandas numpy matplotlib \
            streamlit torch
```

### Data
Place the portfolio Excel file at the path specified in `preprocessing.py`:
```
/content/drive/MyDrive/Dissertation/Dataset/Cumulative.xlsx
```
The workbook must contain two sheets: `Cumulative` (premium transactions) and `Cumulative Claims` (claims bordereaux). The dataset covers January–December 2024, comprising 6,439 motor reinsurance policy observations from a Zimbabwean cedant portfolio.

---

## Reproducibility

All experiments use a fixed global seed (`SEED = 42`) applied to Python `random`, NumPy, and PyTorch. Training stability is verified across three seeds (42, 123, 999) in `ppo_training.py`. Results should be fully reproducible on the same hardware.

---

## Key Results

| Model | Avg Profit | VaR (95%) | CVaR (95%) |
|---|---|---|---|
| Actuarial Baseline | — | baseline | baseline |
| Classical GLM | — | — | — |
| Random Forest | — | — | — |
| XGBoost | — | — | — |
| **RL (PPO) — Dynamic** | **highest** | **54.1% better** | **best** |

*Exact values are reported in Table 4.7 of the dissertation (Chapter 4, Section 4.4).*

---

## Macroeconomic Context

The study uses official Zimbabwean macroeconomic data for 2024, a period characterised by the introduction of the ZiG currency (April 2024), a major ZiG/USD devaluation shock in September 2024 (+79% single-month adjustment), and episodes of deflation under the ZiG peg (May–July 2024). These features are central to the argument that dynamic RL pricing outperforms static actuarial methods in volatile emerging market environments.

**Data sources:**
- Reserve Bank of Zimbabwe (2024a). *Weekly Economic Highlights, 5 April 2024.* RBZ, Harare.
- Reserve Bank of Zimbabwe (2024b). *Quarterly Economic Review Q4 2024.* RBZ, Harare.
- Zimbabwe National Statistics Agency (2024a–c). *Consumer Price Index Bulletins.* ZIMSTAT, Harare.

---

## Citation

If you use this code, please cite:

> Gumbo, T. J. (2026). *Optimizing Dynamic Reinsurance Pricing Using Reinforcement Learning with Explainable AI.* BSc Honours Dissertation, University of Zimbabwe.

---

## License

This repository is submitted in partial fulfilment of the requirements for the BSc Honours Degree in Data Science and Systems at the University of Zimbabwe. All rights reserved.
