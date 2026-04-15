# -*- coding: utf-8 -*-
"""
preprocessing.py
================
Takudzwa Jeffrey Gumbo (R227544R) — University of Zimbabwe
Dissertation: Optimizing Dynamic Reinsurance Pricing Using RL with XAI

Module 1: Data loading, cleaning, feature engineering, and
          macroeconomic feature construction.

Usage (Colab):
    from preprocessing import (
        df_model, FEATURE_COLS, TARGET_COL,
        X_train, X_test, y_train, y_test,
        df_train, df_test,
        base_premium_test, net_claim_test,
        OUTPUT_DIR, save_fig, calc_tail_risk, styled_display
    )
"""

# ── Colab install (run once per session) ─────────────────────────────────
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                'stable-baselines3[extra]', 'gymnasium', 'shap',
                'lime', 'openpyxl', 'xgboost', 'statsmodels'],
               check=False)

# ── Standard imports ──────────────────────────────────────────────────────
import os, math, random, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from sklearn.model_selection import train_test_split
from IPython.display import display, HTML

warnings.filterwarnings('ignore')

# ── Reproducibility ───────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Output directory ──────────────────────────────────────────────────────
OUTPUT_DIR = '/content/chapter4_outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Matplotlib style ──────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.dpi': 150, 'savefig.dpi': 300, 'figure.figsize': (9, 5.5),
    'axes.titlesize': 13, 'axes.labelsize': 11,
    'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'legend.fontsize': 10, 'font.family': 'DejaVu Sans',
    'axes.grid': True, 'grid.alpha': 0.25, 'grid.linestyle': '--',
    'axes.spines.top': False, 'axes.spines.right': False,
})


def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, name), bbox_inches='tight')
    plt.show()


def calc_tail_risk(values, alpha=0.95):
    arr  = np.asarray(values, dtype=float)
    var  = np.percentile(arr, (1 - alpha) * 100)
    cvar = arr[arr <= var].mean() if np.any(arr <= var) else var
    return var, cvar


# ── Academic HTML table display ───────────────────────────────────────────
def styled_display(df, title=None, note=None, float_fmt='{:,.4f}'):
    def fmt_cell(v):
        if isinstance(v, float):
            return float_fmt.format(v)
        return str(v)

    styled = df.style.format(
        lambda v: fmt_cell(v) if isinstance(v, (int, float)) else str(v)
    )
    table_styles = [
        {'selector': 'table',
         'props': [('border-collapse', 'collapse'),
                   ('font-family', 'Times New Roman, serif'),
                   ('font-size', '12px'), ('width', '100%'),
                   ('margin', '8px 0 4px 0')]},
        {'selector': 'thead th',
         'props': [('background-color', '#1a3a5c'), ('color', '#ffffff'),
                   ('font-weight', 'bold'), ('text-align', 'center'),
                   ('padding', '7px 10px'), ('border', '1px solid #ccc')]},
        {'selector': 'th.row_heading',
         'props': [('background-color', '#f0f4f8'), ('color', '#1a3a5c'),
                   ('font-weight', 'bold'), ('text-align', 'left'),
                   ('padding', '6px 10px'), ('border', '1px solid #ccc')]},
        {'selector': 'td',
         'props': [('text-align', 'right'), ('padding', '5px 10px'),
                   ('border', '1px solid #ddd'), ('background-color', '#ffffff'),
                   ('color', '#000000')]},
        {'selector': 'tr:nth-child(even) td',
         'props': [('background-color', '#f7f9fc')]},
        {'selector': 'caption',
         'props': [('caption-side', 'top'),
                   ('font-family', 'Times New Roman, serif'),
                   ('font-size', '13px'), ('font-weight', 'bold'),
                   ('color', '#1a3a5c'), ('text-align', 'left'),
                   ('padding', '4px 0 6px 0')]},
    ]
    styled = styled.set_table_styles(table_styles)
    if title:
        styled = styled.set_caption(title)
    html_out = styled.to_html()
    if note:
        html_out += (
            f'<p style="font-family:Times New Roman,serif;font-size:11px;'
            f'color:#555;margin:2px 0 10px 0;font-style:italic;">'
            f'<em>Note:</em> {note}</p>'
        )
    display(HTML(html_out))


# ─────────────────────────────────────────────────────────────────────────
# SECTION 1 — Load raw data from Google Drive
# ─────────────────────────────────────────────────────────────────────────
from google.colab import drive
drive.mount('/content/drive')

FILE_PATH = '/content/drive/MyDrive/Dissertation/Dataset/Cumulative.xlsx'

premium_df = pd.read_excel(FILE_PATH, sheet_name='Cumulative')
claims_df  = pd.read_excel(FILE_PATH, sheet_name='Cumulative Claims')

premium_df.columns = premium_df.columns.str.strip()
claims_df.columns  = claims_df.columns.str.strip()
claims_df = claims_df.loc[:, ~claims_df.columns.str.contains('^Unnamed')]

print('Premium sheet shape :', premium_df.shape)
print('Claims  sheet shape :', claims_df.shape)


# ─────────────────────────────────────────────────────────────────────────
# SECTION 2 — Clean, aggregate, and merge
# ─────────────────────────────────────────────────────────────────────────

# Parse dates
for col in ['Date', 'cover_start_date', 'expiry_date']:
    premium_df[col] = pd.to_datetime(premium_df[col], errors='coerce')
for col in ['TransDate', 'FromDate', 'ToDate']:
    if col in claims_df.columns:
        claims_df[col] = pd.to_datetime(claims_df[col], errors='coerce')

# Standardise IDs
premium_df['Policy_No'] = premium_df['Policy No'].astype(str).str.strip().str.upper()
claims_df['Policy_No']  = claims_df['PolNum'].astype(str).str.strip().str.upper()

# Numeric conversions
for col in ['Premium', 'RI Premium', 'Comm', 'Payment', 'Sum_Insured']:
    premium_df[col] = pd.to_numeric(premium_df[col], errors='coerce')
for col in ['Amount', 'BC Recovery']:
    claims_df[col] = pd.to_numeric(claims_df[col], errors='coerce')

# Aggregate to policy level — premiums
premium_agg = (
    premium_df
    .groupby('Policy_No', dropna=True)
    .agg(
        First_Date         = ('Date', 'min'),
        Base_Premium       = ('Premium', 'sum'),
        RI_Premium         = ('RI Premium', 'sum'),
        Sum_Insured        = ('Sum_Insured', 'max'),
        Txn_Count          = ('Document Ref', 'count'),
        Start              = ('cover_start_date', 'min'),
        End                = ('expiry_date', 'max'),
        Client             = ('Client', 'first'),
        Document_Type_Mode = ('Document Type',
                              lambda s: s.mode().iloc[0]
                              if not s.mode().empty else np.nan)
    )
    .reset_index()
)

# Aggregate to policy level — claims
claims_agg = (
    claims_df
    .groupby('Policy_No', dropna=True)
    .agg(
        Actual_Claim_Cost = ('Amount', 'sum'),
        Claim_Count       = ('Amount', 'count'),
        Max_Claim         = ('Amount', 'max'),
        Mean_Claim        = ('Amount', 'mean'),
        BC_Recovery       = ('BC Recovery', 'sum')
    )
    .reset_index()
)

# Merge and fill missing claims with zero
df = premium_agg.merge(claims_agg, on='Policy_No', how='left')
for col in ['Actual_Claim_Cost', 'Claim_Count', 'Max_Claim',
            'Mean_Claim', 'BC_Recovery']:
    df[col] = df[col].fillna(0)


# ─────────────────────────────────────────────────────────────────────────
# SECTION 3 — Derived features
# ─────────────────────────────────────────────────────────────────────────

df['Policy_Tenure_Days'] = (df['End'] - df['Start']).dt.days
df['Month']              = df['First_Date'].dt.month
df['Net_Claim_Cost']     = np.maximum(df['Actual_Claim_Cost'] - df['BC_Recovery'], 0)
df['Month']              = df['Month'].fillna(df['Month'].median())
df['Policy_Tenure_Days'] = df['Policy_Tenure_Days'].fillna(
    df['Policy_Tenure_Days'].median()).clip(lower=1)
df['Base_Premium']       = pd.to_numeric(df['Base_Premium'], errors='coerce').fillna(0)
df['Sum_Insured']        = pd.to_numeric(df['Sum_Insured'],  errors='coerce').fillna(0)
df = df[(df['Base_Premium'] > 0) & (df['Sum_Insured'] > 0)].copy()
df['Loss_Ratio']         = (
    df['Net_Claim_Cost'] / df['Base_Premium'].replace(0, np.nan)
).fillna(0).clip(upper=10)
df['Has_Claim']          = (df['Net_Claim_Cost'] > 0).astype(int)

# Branch and product indicators
df['Is_Renewal'] = df['Document_Type_Mode'].str.contains(
    'Renewal', case=False, na=False).astype(int)
df['Is_Fleet']   = df['Policy_No'].str.contains(
    'TFL|FLEET', case=False, na=False).astype(int)
df['Branch']     = df['Policy_No'].str[:3].map(
    {'BYO': 0, 'HRE': 1}).fillna(0).astype(int)

# Log transforms
df['Log_Sum_Insured']  = np.log1p(df['Sum_Insured'])
df['Log_Base_Premium'] = np.log1p(df['Base_Premium'])


# ─────────────────────────────────────────────────────────────────────────
# SECTION 4 — Macroeconomic features (Chapter 3 Sections 3.2, 3.4, 3.5)
#
# Monthly_Inflation : official ZIMSTAT month-on-month CPI change
#                     (ZiG-weighted series from April 2024 onwards)
# Exchange_Rate_Idx : RBZ end-period rate, normalised to Jan 2024 = 1.000
# ZiG_Introduced    : binary; ZiG launched 5 April 2024
#
# Sources:
#   RBZ (2024a) Weekly Economic Highlights 5 April 2024
#   RBZ (2024b) Quarterly Economic Review Q4 2024
#   ZIMSTAT (2024a) CPI Bulletin January 2024
#   ZIMSTAT (2024b) CPI Bulletin February 2024
#   ZIMSTAT (2024c) Weighted CPI December 2024
#   March 2024 CPI interpolated: (0.054 + 0.000) / 2 = 0.027
# ─────────────────────────────────────────────────────────────────────────

macro = pd.DataFrame({
    'Month': range(1, 13),
    'Monthly_Inflation': [
        0.066,   # Jan 2024 — ZIMSTAT CPI_01_2024
        0.054,   # Feb 2024 — ZIMSTAT CPI Feb-2024
        0.027,   # Mar 2024 — interpolated
        0.000,   # Apr 2024 — ZiG base month
       -0.006,   # May 2024 — ZiG deflation
       -0.002,   # Jun 2024 — ZiG deflation
       -0.001,   # Jul 2024 — ZiG deflation
        0.004,   # Aug 2024
        0.019,   # Sep 2024
        0.073,   # Oct 2024 — devaluation spike
        0.022,   # Nov 2024
        0.011,   # Dec 2024 — ZIMSTAT Weighted CPI 12-2024
    ],
    'Exchange_Rate_Idx': [
        1.0000,  # Jan 2024 — base period
        1.4689,  # Feb 2024
        2.1724,  # Mar 2024
        3.3054,  # Apr 2024 — ZiG rebase
        3.2783,  # May 2024
        3.3719,  # Jun 2024
        3.3940,  # Jul 2024
        3.4088,  # Aug 2024
        6.1235,  # Sep 2024 — devaluation shock
        7.0588,  # Oct 2024 — peak
        6.2638,  # Nov 2024
        6.3499,  # Dec 2024
    ],
    'ZiG_Introduced': [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
})

df['Month'] = df['Month'].astype(int)
df = df.merge(macro, on='Month', how='left')

print(f'Dataset after macro merge: {df.shape}')


# ─────────────────────────────────────────────────────────────────────────
# SECTION 5 — Table 4.1: Macroeconomic features table
# ─────────────────────────────────────────────────────────────────────────

month_names  = ['January','February','March','April','May','June',
                'July','August','September','October','November','December']
period_notes = [
    'Pre-ZiG: ZWL depreciation (ZIMSTAT CPI_01_2024)',
    'Pre-ZiG: ZWL depreciation (ZIMSTAT CPI Feb-2024)',
    'Pre-ZiG: ZWL rapid depreciation (*interpolated)',
    'ZiG introduced 5 April 2024 (RBZ, 2024a) — peg stabilisation',
    'ZiG deflation period',
    'ZiG deflation period',
    'ZiG deflation period',
    'ZiG stable: peg holding',
    'ZiG devaluation shock: +79% single-month adjustment',
    'Peak devaluation (RBZ Q4 2024 Review)',
    'Partial recovery',
    'ZiG recovery (ZIMSTAT CPI_Weighted_12_2024)',
]
table_41_macro = pd.DataFrame({
    'Month':                 month_names,
    'Inflation':             macro['Monthly_Inflation'].values,
    'FX Index':              macro['Exchange_Rate_Idx'].values,
    'ZiG':                   macro['ZiG_Introduced'].values,
    'Economic Period / Notes': period_notes,
}).set_index('Month')

styled_display(
    table_41_macro,
    title='Table 4.1: Macroeconomic Features — Official RBZ/ZIMSTAT Data '
          '(January–December 2024)',
    note='* March 2024 value interpolated between February (0.054) and '
         'April (0.000). Sources: RBZ (2024a; 2024b); ZIMSTAT (2024a; 2024b; 2024c).'
)
table_41_macro.to_csv(
    os.path.join(OUTPUT_DIR, 'Table_4_1_Macroeconomic_Features.csv'))


# ─────────────────────────────────────────────────────────────────────────
# SECTION 6 — Final feature set, imputation, outlier removal
# ─────────────────────────────────────────────────────────────────────────

FEATURE_COLS = [
    'Log_Sum_Insured', 'Log_Base_Premium', 'Policy_Tenure_Days',
    'Txn_Count', 'Is_Renewal', 'Is_Fleet', 'Branch', 'Month',
    'Monthly_Inflation', 'Exchange_Rate_Idx', 'ZiG_Introduced',
]
TARGET_COL = 'Net_Claim_Cost'
KEEP_COLS  = FEATURE_COLS + [TARGET_COL, 'Policy_No', 'Base_Premium',
                              'Has_Claim', 'Loss_Ratio', 'Sum_Insured']

df_model = df[KEEP_COLS].query('Net_Claim_Cost >= 0').copy()

# Median imputation
for col in FEATURE_COLS:
    n_miss = df_model[col].isna().sum()
    if n_miss > 0:
        df_model[col] = df_model[col].fillna(df_model[col].median())
        print(f'  Imputed {n_miss} NaNs in {col}')

# Top-1% outlier removal (standard actuarial practice)
p99       = df_model[TARGET_COL].quantile(0.99)
df_model  = df_model[df_model[TARGET_COL] <= p99].reset_index(drop=True)

print(f'\nFinal modelling dataset : {len(df_model):,} observations')
print(f'  With claims    : {df_model["Has_Claim"].sum():,}')
print(f'  Without claims : {(1 - df_model["Has_Claim"]).sum():,}')
print(f'  Claim rate     : {df_model["Has_Claim"].mean()*100:.1f}%')


# ─────────────────────────────────────────────────────────────────────────
# SECTION 7 — Table 4.2: Descriptive statistics
# ─────────────────────────────────────────────────────────────────────────

table_42_desc = (
    df_model[['Base_Premium', 'Net_Claim_Cost', 'Sum_Insured',
              'Loss_Ratio', 'Policy_Tenure_Days', 'Txn_Count',
              'Monthly_Inflation', 'Exchange_Rate_Idx']]
    .describe().T
    [['mean', 'std', 'min', '50%', 'max']]
    .rename(columns={'mean': 'Mean', 'std': 'Std Dev',
                     'min': 'Min', '50%': 'Median', 'max': 'Max'})
    .round(4)
)
styled_display(
    table_42_desc,
    title='Table 4.2: Descriptive Statistics — Key Portfolio and '
          'Macroeconomic Variables (n = 6,439)'
)
table_42_desc.to_csv(
    os.path.join(OUTPUT_DIR, 'Table_4_2_Descriptive_Statistics.csv'))


# ─────────────────────────────────────────────────────────────────────────
# SECTION 8 — Figures 4.1 and 4.2: EDA plots
# ─────────────────────────────────────────────────────────────────────────

# Figure 4.1 — Net claim cost distribution (log scale)
claims_only = df_model.loc[df_model['Net_Claim_Cost'] > 0, 'Net_Claim_Cost']
p95  = np.percentile(claims_only, 95)
bins = np.logspace(np.log10(claims_only.min()), np.log10(claims_only.max()), 35)

plt.figure(figsize=(9, 5.5))
plt.hist(claims_only, bins=bins, edgecolor='white', linewidth=0.6,
         color='#2196F3', alpha=0.8)
plt.axvline(p95, linestyle='--', linewidth=2, color='red',
            label=f'95th percentile = {p95:,.0f}')
plt.axvline(claims_only.mean(), linestyle=':', linewidth=1.5, color='orange',
            label=f'Mean = {claims_only.mean():,.0f}')
plt.xscale('log')
plt.xlabel('Net Claim Cost (log scale)')
plt.ylabel('Number of Policies')
plt.title('Distribution of Net Claim Costs (Policies with Claims Only)')
plt.legend(frameon=True)
save_fig('Figure_4_1a_Net_Claim_Distribution.png')

# Figure 4.2 — Correlation heatmap
corr_cols = ['Base_Premium', 'Net_Claim_Cost', 'Sum_Insured', 'Loss_Ratio',
             'Policy_Tenure_Days', 'Txn_Count',
             'Monthly_Inflation', 'Exchange_Rate_Idx']
corr = df_model[corr_cols].corr()

fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(corr, vmin=-1, vmax=1, aspect='auto', cmap=plt.cm.RdBu_r)
plt.colorbar(im, ax=ax).ax.set_ylabel('Correlation', rotation=90)
ax.set_xticks(range(len(corr_cols)))
ax.set_yticks(range(len(corr_cols)))
ax.set_xticklabels(corr_cols, rotation=40, ha='right', fontsize=9)
ax.set_yticklabels(corr_cols, fontsize=9)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        val = corr.iloc[i, j]
        ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=8,
                color='white' if abs(val) > 0.5 else 'black')
ax.set_title('Correlation Heatmap of Key Portfolio and Macroeconomic Variables')
ax.grid(False)
save_fig('Figure_4_1b_Correlation_Heatmap.png')


# ─────────────────────────────────────────────────────────────────────────
# SECTION 9 — Train / test split (80/20, stratified)
# ─────────────────────────────────────────────────────────────────────────

X = df_model[FEATURE_COLS].copy()
y = df_model[TARGET_COL].copy()

X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
    X, y, df_model, test_size=0.20, random_state=SEED,
    stratify=df_model['Has_Claim']
)

base_premium_test = df_test['Base_Premium'].reset_index(drop=True).values
net_claim_test    = df_test['Net_Claim_Cost'].reset_index(drop=True).values

print(f'Train: {X_train.shape}  |  Test: {X_test.shape}')
print(f'Claim rate — train: {(y_train > 0).mean()*100:.1f}%  '
      f'test: {(y_test > 0).mean()*100:.1f}%')

print('\npreprocessing.py loaded successfully.')
