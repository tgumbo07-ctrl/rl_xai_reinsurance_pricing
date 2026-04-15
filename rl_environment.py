# -*- coding: utf-8 -*-
"""
rl_environment.py
=================
Takudzwa Jeffrey Gumbo (R227544R) — University of Zimbabwe
Dissertation: Optimizing Dynamic Reinsurance Pricing Using RL with XAI

Module 3: Custom Gymnasium reinsurance pricing environment (PricingEnv),
          retention probability function, RL data preparation,
          and training callbacks.

MDP specification (Chapter 3 Section 3.2):
  S : 11 scaled features (8 cedant/treaty + 3 macro) +
      capital_ratio + rolling_loss_ratio  →  dim = 13
  A : discrete premium multiplier  {0.95, 1.00, 1.05, 1.10, 1.15, 1.20}
  R : w1·profit + w2·capital_adequacy − w3·penalty  (Eq. 2.14, Ch.2)
  γ : 0.99

Depends on: preprocessing.py (must be run first)
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.callbacks import BaseCallback
from sklearn.preprocessing import StandardScaler

from preprocessing import (
    X_train, X_test, df_train, df_test,
    FEATURE_COLS, SEED, OUTPUT_DIR
)


# ─────────────────────────────────────────────────────────────────────────
# SECTION 1 — Retention probability
# Models cedant price sensitivity (Chapter 3 Section 3.4)
# ─────────────────────────────────────────────────────────────────────────

PRICE_ACTIONS = np.array([0.95, 1.00, 1.05, 1.10, 1.15, 1.20], dtype=np.float32)

_RET_X = np.array([0.95, 1.00, 1.05, 1.10, 1.15, 1.20])
_RET_P = np.array([0.96, 0.90, 0.84, 0.74, 0.60, 0.45])


def retention_probability(multiplier: float) -> float:
    """
    Returns the probability that a cedant accepts the quoted premium.
    Higher multiplier → lower retention. Calibrated to Zimbabwean market.
    """
    multiplier = float(np.clip(multiplier, 0.95, 1.20))
    return float(np.interp(multiplier, _RET_X, _RET_P))


# ─────────────────────────────────────────────────────────────────────────
# SECTION 2 — RL data arrays
# Scaler fitted on all 11 features; dynamic state variables appended
# ─────────────────────────────────────────────────────────────────────────

scaler_rl  = StandardScaler()
X_train_rl = scaler_rl.fit_transform(X_train)
X_test_rl  = scaler_rl.transform(X_test)

# Stack: [scaled features | base_premium | net_claim_cost]
train_array = np.column_stack([
    X_train_rl,
    df_train['Base_Premium'].values,
    df_train['Net_Claim_Cost'].values
])
test_array = np.column_stack([
    X_test_rl,
    df_test['Base_Premium'].values,
    df_test['Net_Claim_Cost'].values
])

N_STATIC = X_train_rl.shape[1]   # 11 features
N_STATE  = N_STATIC + 2           # + capital_ratio + rolling_loss_ratio = 13

print(f'N_STATIC : {N_STATIC}  (8 cedant/treaty + 3 macro)')
print(f'N_STATE  : {N_STATE}   (N_STATIC + capital_ratio + rolling_LR)')
print(f'NaNs in train_array : {np.isnan(train_array).sum()}')
print(f'NaNs in test_array  : {np.isnan(test_array).sum()}')


# ─────────────────────────────────────────────────────────────────────────
# SECTION 3 — PricingEnv
# Custom Gymnasium environment for dynamic reinsurance premium control
# ─────────────────────────────────────────────────────────────────────────

class PricingEnv(gym.Env):
    """
    Custom Gymnasium environment for dynamic reinsurance premium control.

    Reward function (Eq. 2.14, Chapter 2):
      reward = 0.60 * tanh(profit / 650)
             + 0.30 * tanh(3.0 * (capital_ratio - 1.0))   [CHANGE 1]
             - 0.15 * tanh(rolling_loss_ratio)             [CHANGE 2]
             - 0.10 * penalty

    CHANGE 1: coefficient 3.0 steepens capital signal near ratio = 1.0,
              preventing gradient vanishing around the neutral capital state.
    CHANGE 2: tanh bounds rolling-LR penalty to (-0.15, +0.15),
              preventing reward outliers from destabilising gradient updates.
    """

    metadata = {'render_modes': []}

    def __init__(self, data_array, episode_length=256,
                 training_mode=True, seed=SEED):
        super().__init__()
        self.data_array     = data_array
        self.episode_length = episode_length
        self.training_mode  = training_mode
        self.rng            = np.random.default_rng(seed)

        self.action_space = spaces.Discrete(len(PRICE_ACTIONS))
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(N_STATE,), dtype=np.float32
        )

        self.initial_capital = 250_000.0
        self.current_step    = 0
        self.start_index     = 0
        self.current_index   = 0
        self.capital         = self.initial_capital
        self.rolling_premium = 1.0
        self.rolling_claim   = 0.0

    def _build_obs(self, idx):
        static_part        = self.data_array[idx, :N_STATIC].astype(np.float32)
        capital_ratio      = float(np.clip(self.capital / self.initial_capital,
                                           0.50, 2.50))
        rolling_loss_ratio = float(np.clip(
            self.rolling_claim / max(self.rolling_premium, 1e-6), 0.0, 3.5
        ))
        dynamic_part = np.array([capital_ratio, rolling_loss_ratio],
                                dtype=np.float32)
        return np.concatenate([static_part, dynamic_part]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        max_start = max(1, len(self.data_array) - self.episode_length - 1)
        self.start_index   = int(self.rng.integers(0, max_start))
        self.current_index = self.start_index
        self.current_step  = 0
        self.capital         = self.initial_capital
        self.rolling_premium = 1.0
        self.rolling_claim   = 0.0
        return self._build_obs(self.current_index), {}

    def step(self, action):
        multiplier   = float(PRICE_ACTIONS[int(action)])
        row          = self.data_array[self.current_index]
        base_premium = float(row[N_STATIC])
        net_claim    = float(row[N_STATIC + 1])

        # Macroeconomic shock simulation (training only)
        # Mimics Zimbabwe hyperinflation and FX volatility
        shock_mult = 1.0
        if self.training_mode:
            u = self.rng.random()
            if u < 0.02:                              # severe shock (2%)
                shock_mult = self.rng.uniform(1.4, 1.8)
            elif u < 0.10:                            # moderate shock (8%)
                shock_mult = self.rng.uniform(1.08, 1.25)

        shocked_claim  = net_claim * shock_mult
        quoted_premium = base_premium * multiplier
        retained       = self.rng.random() < retention_probability(multiplier)
        earned_premium = quoted_premium if retained else 0.0
        profit         = earned_premium - shocked_claim

        # Reward function (Chapter 2 Eq. 2.14)
        capital_ratio = np.clip(self.capital / self.initial_capital, 0.50, 2.50)
        rolling_lr    = np.clip(
            self.rolling_claim / max(self.rolling_premium, 1e-6), 0.0, 3.5
        )
        step_lr = shocked_claim / max(earned_premium, 1e-6) if retained else 1.5

        reward  = 0.60 * float(np.tanh(profit / 650.0))
        reward += 0.30 * float(np.tanh(3.0 * (capital_ratio - 1.0)))  # CHANGE 1
        reward -= 0.15 * float(np.tanh(rolling_lr))                    # CHANGE 2

        penalty = 0.0
        if step_lr > 0.90:                           # regulatory LR breach
            penalty += 2.0
        if multiplier > 1.15 and step_lr < 0.30:    # excessive loading
            penalty += 0.50
        reward -= 0.10 * penalty

        self.capital         += profit
        self.rolling_premium  = 0.90 * self.rolling_premium + earned_premium
        self.rolling_claim    = 0.90 * self.rolling_claim   + shocked_claim
        self.current_step    += 1
        self.current_index    = (
            (self.start_index + self.current_step) % len(self.data_array)
        )

        terminated = self.current_step >= self.episode_length
        info = {
            'multiplier': multiplier, 'profit': profit,
            'retained':   retained,   'shock_mult': shock_mult,
            'step_lr':    step_lr,
        }
        return self._build_obs(self.current_index), reward, terminated, False, info

    def render(self):
        pass


# ─────────────────────────────────────────────────────────────────────────
# SECTION 4 — PricingEnvWeighted (reward-weight sensitivity analysis)
# ─────────────────────────────────────────────────────────────────────────

class PricingEnvWeighted(PricingEnv):
    """
    PricingEnv subclass with configurable reward weights.
    Used in the reward-weight sensitivity analysis (Section 4.7).
    """

    def __init__(self, data_array, w1=0.60, w2=0.30, w3=0.10,
                 episode_length=256, training_mode=True, seed=SEED):
        super().__init__(data_array, episode_length, training_mode, seed)
        self.w1 = w1
        self.w2 = w2
        self.w3 = w3

    def step(self, action):
        multiplier   = float(PRICE_ACTIONS[int(action)])
        row          = self.data_array[self.current_index]
        base_premium = float(row[N_STATIC])
        net_claim    = float(row[N_STATIC + 1])

        shock_mult = 1.0
        if self.training_mode:
            u = self.rng.random()
            if u < 0.02:
                shock_mult = self.rng.uniform(1.4, 1.8)
            elif u < 0.10:
                shock_mult = self.rng.uniform(1.08, 1.25)

        shocked_claim  = net_claim * shock_mult
        quoted_premium = base_premium * multiplier
        retained       = self.rng.random() < retention_probability(multiplier)
        earned_premium = quoted_premium if retained else 0.0
        profit         = earned_premium - shocked_claim

        capital_ratio = np.clip(self.capital / self.initial_capital, 0.50, 2.50)
        rolling_lr    = np.clip(
            self.rolling_claim / max(self.rolling_premium, 1e-6), 0.0, 3.5
        )
        step_lr = shocked_claim / max(earned_premium, 1e-6) if retained else 1.5

        reward  = self.w1 * float(np.tanh(profit / 650.0))
        reward += self.w2 * float(np.tanh(3.0 * (capital_ratio - 1.0)))
        reward -= 0.15 * float(np.tanh(rolling_lr))
        penalty = 0.0
        if step_lr > 0.90:
            penalty += 2.0
        if multiplier > 1.15 and step_lr < 0.30:
            penalty += 0.50
        reward -= self.w3 * penalty

        self.capital         += profit
        self.rolling_premium  = 0.90 * self.rolling_premium + earned_premium
        self.rolling_claim    = 0.90 * self.rolling_claim   + shocked_claim
        self.current_step    += 1
        self.current_index    = (
            (self.start_index + self.current_step) % len(self.data_array)
        )

        terminated = self.current_step >= self.episode_length
        info = {'multiplier': multiplier, 'profit': profit,
                'retained': retained, 'shock_mult': shock_mult,
                'step_lr': step_lr}
        return self._build_obs(self.current_index), reward, terminated, False, info


# ─────────────────────────────────────────────────────────────────────────
# SECTION 5 — Training callbacks
# ─────────────────────────────────────────────────────────────────────────

class RewardLogger(BaseCallback):
    """Records cumulative episode rewards for learning-curve plots."""

    def __init__(self):
        super().__init__()
        self.episode_rewards = []
        self._current        = 0.0

    def _on_step(self) -> bool:
        self._current += float(self.locals['rewards'][0])
        if bool(self.locals['dones'][0]):
            self.episode_rewards.append(self._current)
            self._current = 0.0
        return True


class EntropyDecayCallback(BaseCallback):
    """
    Linearly decays ent_coef from start_ent to end_ent.
    Prevents single-bar action collapse while allowing convergence.
    Schedule: 0.020 (timestep 0) → 0.005 (timestep 220,000)
    """

    def __init__(self, start_ent=0.020, end_ent=0.005,
                 total_timesteps=220_000):
        super().__init__()
        self.start_ent       = start_ent
        self.end_ent         = end_ent
        self.total_timesteps = total_timesteps

    def _on_step(self) -> bool:
        progress = max(0.0, 1.0 - self.num_timesteps / self.total_timesteps)
        self.model.ent_coef = float(
            self.end_ent + (self.start_ent - self.end_ent) * progress
        )
        return True


# ─────────────────────────────────────────────────────────────────────────
# SECTION 6 — Sanity check
# ─────────────────────────────────────────────────────────────────────────

env_check = PricingEnv(train_array, episode_length=10,
                       training_mode=True, seed=SEED)
obs, _    = env_check.reset()
assert obs.shape == (N_STATE,), f'Obs shape mismatch: {obs.shape}'
assert not np.isnan(obs).any(), 'NaN in initial observation'

print('Environment sanity check passed.')
print(f'  Action space  : {len(PRICE_ACTIONS)} actions → {PRICE_ACTIONS}')
print(f'  Obs dimension : {N_STATE}  (11 features + capital_ratio + rolling_LR)')
print('\nrl_environment.py loaded successfully.')
