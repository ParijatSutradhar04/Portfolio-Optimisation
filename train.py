# sac_transformer_portfolio.py
"""
SAC + Transformer portfolio RL with:
 - rolling-window zscore + log-return features
 - masking and max_assets trick
 - SubprocVecEnv automatic tuning
 - EvalCallback subclass that computes validation Sharpe and other metrics and implements early stopping
 - checkpointing and tensorboard logging

Usage:
  - edit CONFIG block below
  - run: python sac_transformer_portfolio.py
"""

import os
import math
import time
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
from gymnasium.spaces import Box, Dict as GDict
from stable_baselines3 import SAC
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.policies import ActorCriticPolicy, BasePolicy
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed
import yfinance as yf
import matplotlib.pyplot as plt
from multiprocessing import cpu_count
from typing import List, Dict, Tuple

# ---------------------------
# CONFIG
# ---------------------------
CONFIG = {
    "tickers": [
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 
        'META', 'TSLA', 'JPM', 'V', 'MA', 
        'UNH', 'PG', 'HD', 'LLY', 'PEP', 
        'KO', 'PFE', 'INTC', 'CSCO', 'DIS'
    ],
    "start_date": "2015-01-01",
    "end_date": "2023-12-31",
    "window_size": 30,          # rolling window for features
    "episode_length": 128,
    "transaction_cost_pct": 0.0025,
    "market_feat": 5,
    "max_assets": 20,
    "embed_dim": 64,
    "temporal_layers": 1,
    "cross_layers": 1,
    "n_heads": 2,
    "dropout": 0.1,
    "total_timesteps": 50_000,
    "eval_freq": 10_000,
    "n_eval_episodes": 5,
    "early_stop_patience": 6,
    "checkpoint_dir": "./checkpoints_sac",
    "tensorboard_log": "./tb_sac",
    "max_logits_scale": 10.0,  # scale factor to turn actions in [-1,1] into logits before softmax
    "n_envs_auto_factor": 8,   # used to compute recommended n_envs: min(cpu-1, len(tickers)//factor +1)
    "seed": 42,
    "use_vec_normalize": False, # set True if you want globally normalized obs/rewards
}

os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)
os.makedirs(CONFIG["tensorboard_log"], exist_ok=True)

# ---------------------------
# Utilities: fetch data & ticker packing
# ---------------------------
def fetch_yfinance_data(tickers: List[str], start: str, end: str) -> pd.DataFrame:
    print(f"[data] fetching {len(tickers)} tickers {start} -> {end}")
    df = yf.download(tickers, start=start, end=end, progress=False)
    if df.empty:
        raise ValueError("No data fetched")
    df.columns = df.columns.swaplevel(0,1)
    df.sort_index(axis=1, level=0, inplace=True)
    df.ffill(inplace=True)
    df.dropna(inplace=True)
    return df

def pack_tickers(all_tickers: List[str], max_assets:int) -> List[str]:
    if len(all_tickers) <= max_assets:
        return all_tickers[:]
    return all_tickers[:max_assets]

# ---------------------------
# Rolling normalization & feature builder
# ---------------------------
class RollingFeatureBuilder:
    """
    For each asset slot we compute rolling log returns and z-score them using a rolling window.
    Market features are computed similarly (mean return, vol, correlation summary).
    The builder precomputes per-asset rolling means/std for the training frame to accelerate env runtime.
    """
    def __init__(self, df: pd.DataFrame, slot_tickers: List[str], window:int):
        # df: MultiIndex columns (ticker, field)
        self.df = df
        self.slot_tickers = slot_tickers
        self.window = window
        self.max_idx = len(df)
        self.asset_feat = 4  # Open, High, Low, Close (we'll convert to log-returns per-day of Close, and scaled OHLC ratios)
        # Precompute daily log returns for Close for each ticker
        self.close = df.xs('Close', axis=1, level=1)
        # compute daily log returns (t / t-1)
        self.log_ret = np.log(self.close / self.close.shift(1)).fillna(0.0)
        # Precompute rolling mean/std for zscore over log returns (per asset)
        self.rolling_mean = self.log_ret.rolling(window=self.window, min_periods=1).mean()
        self.rolling_std  = self.log_ret.rolling(window=self.window, min_periods=1).std().replace(0, 1e-6).fillna(1e-6)
        # we will at runtime build asset windows (window x features) per slot:
        # features per day per asset: [open/close_ratio, high/close_ratio, low/close_ratio, log_return]
    def build_asset_window(self, idx:int, ticker:str) -> np.ndarray:
        """
        idx: integer index into df (0..N-1). We build window of length self.window ending at idx inclusive.
        returns (window, asset_feat)
        """
        start = max(0, idx - self.window + 1)
        rows = self.df.iloc[start:idx+1]
        # extract series
        opens = rows.xs('Open', axis=1, level=1)[ticker].values
        highs = rows.xs('High', axis=1, level=1)[ticker].values
        lows  = rows.xs('Low', axis=1, level=1)[ticker].values
        closes= rows.xs('Close', axis=1, level=1)[ticker].values
        # compute ratios to close to avoid scale differences
        # avoid division by zero
        denom = (closes + 1e-9)
        r_open = opens / denom
        r_high = highs / denom
        r_low  = lows / denom
        # log returns aligned to same rows:
        lr = np.log(closes / np.concatenate(([closes[0]], closes[:-1])) + 1e-12)  # naive within-window log returns
        # if window shorter than self.window, we pad at top with zeros so final shape is (window, feat)
        arr = np.stack([r_open, r_high, r_low, lr], axis=1).astype(np.float32)
        if arr.shape[0] < self.window:
            pad = np.zeros((self.window - arr.shape[0], arr.shape[1]), dtype=np.float32)
            arr = np.vstack([pad, arr])
        # Now z-score the log-return column using rolling stats at idx for ticker
        t_label = self.log_ret.index[idx]
        mu = self.rolling_mean.loc[t_label, ticker] if ticker in self.rolling_mean.columns else 0.0
        sigma = self.rolling_std.loc[t_label, ticker] if ticker in self.rolling_std.columns else 1.0
        arr[:, 3] = (arr[:, 3] - mu) / (sigma + 1e-9)
        # For the ratio features we can also zscore across the window
        # compute mean/std across rows for each column
        mean_cols = arr.mean(axis=0)
        std_cols  = arr.std(axis=0) + 1e-6
        arr = (arr - mean_cols) / std_cols
        return arr

    def build_market_vector(self, idx:int, slot_tickers:List[str]) -> np.ndarray:
        """
        Market features: mean asset return over window, cross-asset vol, mean correlation among selected assets.
        Returns vector length 3 (or padded to config market_feat).
        """
        start = max(0, idx - self.window + 1)
        closes = self.df.xs('Close', axis=1, level=1).iloc[start:idx+1][slot_tickers].values  # (window, k)
        if closes.shape[0] < 2:
            rets = np.zeros(len(slot_tickers))
        else:
            rets = (closes[-1] / (closes[0] + 1e-9)) - 1.0
        mean_return = float(np.mean(rets)) if rets.size>0 else 0.0
        vol = float(np.std(rets)) if rets.size>0 else 0.0
        corr = 0.0
        if closes.shape[1] > 1:
            try:
                corr_matrix = np.corrcoef(closes.T)
                # take average off-diagonal correlation
                k = corr_matrix.shape[0]
                if k > 1:
                    corr = float((np.sum(corr_matrix) - k) / (k*(k-1)))
            except Exception:
                corr = 0.0
        feat = np.array([mean_return, vol, corr], dtype=np.float32)
        return feat

# ---------------------------
# Masked env using RollingFeatureBuilder
# ---------------------------
class MaskedTransformerEnv(gym.Env):
    """
    Obs dict:
      'assets': (max_assets, window, asset_feat)
      'market': (market_feat,) - padded as required
      'mask':   (max_assets,) {1 active, 0 inactive}
    Action space: Box(-1,1, shape=(max_assets+1,))  # SAC outputs in [-1,1]
    """
    metadata = {"render.modes": []}

    def __init__(self, df:pd.DataFrame, slot_tickers:List[str], builder:RollingFeatureBuilder, max_assets:int, window_size:int,
                 episode_length:int, transaction_cost_pct:float, market_feat:int, is_backtesting:bool=False):
        super().__init__()
        self.df = df
        self.slot_tickers = slot_tickers[:]  # use first k slots
        self.k = len(self.slot_tickers)
        self.max_assets = max_assets
        self.window_size = window_size
        self.episode_length = episode_length
        self.transaction_cost_pct = transaction_cost_pct
        self.is_backtesting = is_backtesting
        self.builder = builder
        self.asset_feat = 4
        self.market_feat = market_feat

        self.observation_space = GDict({
            "assets": Box(low=-np.inf, high=np.inf, shape=(self.max_assets, self.window_size, self.asset_feat), dtype=np.float32),
            "market": Box(low=-np.inf, high=np.inf, shape=(self.market_feat,), dtype=np.float32),
            "mask":   Box(low=0.0, high=1.0, shape=(self.max_assets,), dtype=np.float32)
        })
        self.action_space = Box(low=-1.0, high=1.0, shape=(self.max_assets + 1,), dtype=np.float32)

        # internals
        self.current_step = 0
        self.start_step = 0
        self.portfolio_value = 1.0
        self.weights = np.zeros(self.max_assets + 1, dtype=np.float32)
        self.weights[0] = 1.0
        self.log_returns = []

    def _get_asset_windows(self, idx:int) -> np.ndarray:
        # build (max_assets, window, feat)
        out = np.zeros((self.max_assets, self.window_size, self.asset_feat), dtype=np.float32)
        for i, t in enumerate(self.slot_tickers):
            arr = self.builder.build_asset_window(idx, t)  # (window, feat)
            out[i] = arr
        return out

    def _get_market(self, idx:int) -> np.ndarray:
        feat = self.builder.build_market_vector(idx, self.slot_tickers)  # (3,)
        if self.market_feat > 3:
            pad = np.zeros(self.market_feat - 3, dtype=np.float32)
            feat = np.concatenate([feat, pad])
        return feat.astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.is_backtesting:
            self.start_step = self.window_size - 1
        else:
            max_start = len(self.df) - self.episode_length - 1 - self.window_size
            self.start_step = int(np.random.randint(self.window_size, max(self.window_size+1, len(self.df) - self.episode_length - 1)))
        self.current_step = 0
        self.portfolio_value = 1.0
        self.weights = np.zeros(self.max_assets + 1, dtype=np.float32)
        self.weights[0] = 1.0
        self.log_returns = []
        idx = self.start_step + self.current_step
        obs = {
            "assets": self._get_asset_windows(idx),
            "market": self._get_market(idx),
            "mask": np.concatenate([np.ones(self.k, dtype=np.float32), np.zeros(self.max_assets - self.k, dtype=np.float32)])
        }
        return obs, {}

    def step(self, action: np.ndarray):
        # action in [-1,1] shape (max_assets+1,)
        action = np.asarray(action, dtype=np.float32)
        # scale to logits
        logits = action * CONFIG["max_logits_scale"]
        # mask inactive slots by setting logits to large negative before softmax
        mask = np.zeros(self.max_assets + 1, dtype=np.float32)
        mask[0] = 1.0
        mask[1:1+self.k] = 1.0
        large_neg = -1e9
        logits_masked = logits.copy()
        logits_masked[mask == 0] = large_neg
        weights = F.softmax(torch.tensor(logits_masked, dtype=torch.float32), dim=0).numpy()

        prev_weights = self.weights.copy()
        prev_val = self.portfolio_value
        idx = self.start_step + self.current_step
        if idx <= 0:
            idx = 1
        # get close prices for current slot tickers (only active slots)
        p_prev = self.df.xs('Close', axis=1, level=1).iloc[idx - 1][self.slot_tickers].values
        p_curr = self.df.xs('Close', axis=1, level=1).iloc[idx][self.slot_tickers].values
        y_assets = p_curr / (p_prev + 1e-12)
        
        # Ensure y_assets has correct shape for current number of active assets
        if len(y_assets) != self.k:
            # Pad or truncate to match self.k
            if len(y_assets) < self.k:
                y_assets = np.concatenate([y_assets, np.ones(self.k - len(y_assets))])
            else:
                y_assets = y_assets[:self.k]
        
        y_t = np.concatenate(([1.0], y_assets))  # shape will be (1 + self.k,)
        
        # Ensure prev_weights has matching shape
        if len(prev_weights) != len(y_t):
            # Adjust prev_weights to match y_t shape
            if len(prev_weights) > len(y_t):
                prev_weights = prev_weights[:len(y_t)]
            else:
                # Pad with zeros
                pad_size = len(y_t) - len(prev_weights)
                prev_weights = np.concatenate([prev_weights, np.zeros(pad_size)])
        
        weights_drifted = (y_t * prev_weights) / (np.dot(y_t, prev_weights) + 1e-12)
        turnover = np.sum(np.abs(weights_drifted[1:1+self.k] - weights[1:1+self.k]))
        tc = turnover * self.transaction_cost_pct
        pf_return_factor = np.dot(y_t, prev_weights)
        self.portfolio_value = prev_val * pf_return_factor * (1 - tc)
        daily_log_return = np.log((self.portfolio_value + 1e-12) / (prev_val + 1e-12))
        self.log_returns.append(daily_log_return)
        self.weights = weights

        self.current_step += 1
        done = self.current_step >= self.episode_length
        truncated = done

        next_idx = self.start_step + self.current_step
        if next_idx >= len(self.df):
            next_idx = len(self.df) - 1
        next_obs = {
            "assets": self._get_asset_windows(next_idx),
            "market": self._get_market(next_idx),
            "mask": np.concatenate([np.ones(self.k, dtype=np.float32), np.zeros(self.max_assets - self.k, dtype=np.float32)])
        }
        # reward: normalized Sharpe-like
        reward = 0.0
        if len(self.log_returns) > 1:
            arr = np.array(self.log_returns)
            mu = arr.mean()
            sigma = arr.std()
            if sigma > 1e-9:
                sharpe = mu / sigma
                reward = (np.sqrt(252) * sharpe) / self.episode_length
        info = {"portfolio_value": self.portfolio_value, "weights": self.weights, "turnover": turnover}
        return next_obs, float(reward), bool(done), bool(truncated), info

# ---------------------------
# Positional Encoding & Transformer Features (same as earlier)
# ---------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model:int, max_len:int=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]

class MaskedTransformerFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space: GDict, embed_dim:int=128, temporal_layers:int=2, cross_layers:int=2, n_heads:int=4, dropout:float=0.1):
        super().__init__(observation_space, features_dim=embed_dim)
        obs_spaces = observation_space.spaces
        max_assets, window, asset_feat = obs_spaces['assets'].shape
        market_feat = obs_spaces['market'].shape[0]
        self.max_assets = max_assets
        self.window = window
        self.asset_feat = asset_feat
        self.market_feat = market_feat
        self.embed_dim = embed_dim
        self.input_proj = nn.Linear(self.asset_feat, embed_dim)
        self.temporal_pos = PositionalEncoding(embed_dim, max_len=window)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=n_heads, dropout=dropout, batch_first=True)
        self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=temporal_layers)
        self.market_proj = nn.Linear(market_feat, embed_dim)
        cross_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=n_heads, dropout=dropout, batch_first=True)
        self.cross_transformer = nn.TransformerEncoder(cross_layer, num_layers=cross_layers)
        self.mlp = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.LayerNorm(embed_dim))
    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        assets = observations['assets']  # (B, max_assets, window, feat)
        market = observations['market']  # (B, market_feat)
        mask = observations['mask']      # (B, max_assets)
        if assets.dim() == 3:
            assets = assets.unsqueeze(0)
            market = market.unsqueeze(0)
            mask = mask.unsqueeze(0)
        B, A, W, F = assets.shape
        assets_flat = assets.view(B * A, W, F)
        x = self.input_proj(assets_flat)  # (B*A, W, E)
        x = self.temporal_pos(x)
        x = self.temporal_transformer(x)
        asset_embeds = x.mean(dim=1).view(B, A, self.embed_dim)  # (B, A, E)
        market_proj = self.market_proj(market).unsqueeze(1)      # (B, 1, E)
        seq = torch.cat([market_proj, asset_embeds], dim=1)      # (B, 1+A, E)
        padding_mask = torch.zeros(B, 1 + A, dtype=torch.bool, device=seq.device)
        padding_mask[:, 1:] = (mask == 0)
        seq_trans = self.cross_transformer(seq, src_key_padding_mask=padding_mask)
        global_token = seq_trans[:, 0, :]
        out = self.mlp(global_token)
        return out

# ---------------------------
# Custom EvalCallbackSharpe
# ---------------------------
class EvalCallbackSharpe(BaseCallback):
    """
    Custom evaluation callback to compute validation Sharpe and other metrics.
    Implements early stopping: if validation Sharpe doesn't improve for `patience` evals -> stop training.
    Saves best model to checkpoint_dir with suffix '_best_sharpe.zip'.
    Logs metrics to CSV and TensorBoard (if available).
    """
    def __init__(self, eval_env_fn, eval_freq:int, n_eval_episodes:int, checkpoint_dir:str, patience:int=6, verbose=1, seed:int=0):
        super().__init__(verbose)
        self.eval_env_fn = eval_env_fn  # function returning a fresh env (not vectorized)
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.checkpoint_dir = checkpoint_dir
        self.patience = patience
        self.best_sharpe = -np.inf
        self.no_improve_count = 0
        self.eval_count = 0
        self.seed = seed
        # csv logging
        self.csv_path = os.path.join(checkpoint_dir, "eval_metrics.csv")
        with open(self.csv_path, "w") as f:
            f.write("eval_index,time,sharpe,annual_ret,vol,max_drawdown,turnover,sortino\n")
    def _on_training_start(self) -> None:
        if self.seed is not None:
            set_random_seed(self.seed)
    def _on_step(self) -> bool:
        # called at every call to `num_timesteps` inside SB3
        if (self.num_timesteps - 1) % self.eval_freq == 0:
            # run evaluation
            self.eval_count += 1
            metrics = self.evaluate_policy()
            sharpe = metrics["sharpe"]
            # logging
            t = time.time()
            with open(self.csv_path, "a") as f:
                f.write(f"{self.eval_count},{t},{sharpe:.6f},{metrics['annual_ret']:.6f},{metrics['vol']:.6f},{metrics['max_dd']:.6f},{metrics['turnover']:.6f},{metrics['sortino']:.6f}\n")
            if self.verbose:
                print(f"[Eval {self.eval_count}] Sharpe={sharpe:.4f}, AnnualRet={metrics['annual_ret']:.4f}, Vol={metrics['vol']:.4f}, MaxDD={metrics['max_dd']:.4f}, Turnover={metrics['turnover']:.4f}, Sortino={metrics['sortino']:.4f}")
            # check improvement
            if sharpe > self.best_sharpe + 1e-6:
                self.best_sharpe = sharpe
                self.no_improve_count = 0
                # save model
                model_path = os.path.join(self.checkpoint_dir, f"best_sharpe_{int(self.num_timesteps)}.zip")
                try:
                    self.model.save(model_path)
                    if self.verbose:
                        print(f"[Eval] New best Sharpe {sharpe:.6f} - model saved to {model_path}")
                except Exception as e:
                    print("[Eval] Save failed:", e)
            else:
                self.no_improve_count += 1
                if self.verbose:
                    print(f"[Eval] No improv count {self.no_improve_count}/{self.patience}")
            # early stop decision
            if self.no_improve_count >= self.patience:
                if self.verbose:
                    print("[Eval] Early stopping triggered - no improvement for patience evals.")
                return False  # this will stop training
        return True
    def evaluate_policy(self) -> Dict[str, float]:
        """
        Runs deterministic policy on eval_env for n_eval_episodes, returns metrics.
        """
        env = self.eval_env_fn()  # should return a fresh environment
        rets = []
        all_pf = []
        all_turnovers = []
        for ep in range(self.n_eval_episodes):
            obs, _ = env.reset()
            done = False
            pf_vals = [env.portfolio_value]
            while not done:
                # policy expects dict observation; use deterministic action from model.policy (actor)
                # model.predict works but can be slow; use self.model.predict
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done, truncated, info = env.step(action)
                pf_vals.append(info["portfolio_value"])
                if "turnover" in info:
                    all_turnovers.append(info["turnover"])
                done = done or truncated
            all_pf.append(np.array(pf_vals))
            rets.append(np.log(pf_vals[-1] / pf_vals[0] + 1e-12))
        env.close()
        # compute metrics across episodes concatenated by time (we can compute average daily returns from pf time series)
        # Build concatenated daily returns
        daily_returns = []
        for pf in all_pf:
            # convert series to daily simple returns
            r = pf[1:] / (pf[:-1] + 1e-12) - 1.0
            daily_returns.append(r)
        if len(daily_returns) == 0:
            return {"sharpe": -np.inf, "annual_ret": 0.0, "vol": 0.0, "max_dd": 0.0, "turnover": 0.0, "sortino": 0.0}
        dr_concat = np.concatenate(daily_returns)
        mu = dr_concat.mean()
        sigma = dr_concat.std()
        annual_ret = (np.prod(1 + dr_concat) ** (252.0 / len(dr_concat)) - 1.0) if len(dr_concat)>0 else 0.0
        vol = sigma * np.sqrt(252.0)
        sharpe = (mu / (sigma + 1e-9)) * np.sqrt(252.0) if sigma > 0 else -np.inf
        # max drawdown: compute across each pf and take worst
        max_dds = []
        for pf in all_pf:
            peak = np.maximum.accumulate(pf)
            dd = (peak - pf) / (peak + 1e-12)
            max_dds.append(np.max(dd))
        max_dd = float(np.max(max_dds))
        turnover = float(np.mean(all_turnovers)) if len(all_turnovers)>0 else 0.0
        # Sortino: use downside deviation (negative returns)
        neg_r = dr_concat[dr_concat < 0]
        downside = neg_r.std() * np.sqrt(252.0) if neg_r.size>0 else 0.0
        sortino = (annual_ret / (downside + 1e-9)) if downside>0 else -np.inf
        return {"sharpe": float(sharpe), "annual_ret": float(annual_ret), "vol": float(vol), "max_dd": float(max_dd), "turnover": float(turnover), "sortino": float(sortino)}

# ---------------------------
# Auto n_envs chooser
# ---------------------------
def choose_n_envs(num_tickers:int, factor:int=4) -> int:
    cpu = max(1, cpu_count())
    n = min(max(1, cpu - 1), max(1, num_tickers // factor + 1))
    return n

# ---------------------------
# Train pipeline
# ---------------------------
def train_pipeline(config:Dict):
    set_random_seed(config["seed"])
    tickers = config["tickers"]
    df = fetch_yfinance_data(tickers, config["start_date"], config["end_date"])
    slot_tickers = pack_tickers(tickers, config["max_assets"])
    # Rolling feature builder
    builder = RollingFeatureBuilder(df, slot_tickers, config["window_size"])
    # Build env factory
    def make_env(slot_tickers_local=slot_tickers, is_backtesting=False):
        def _init():
            env = MaskedTransformerEnv(df=df, slot_tickers=slot_tickers_local, builder=builder, max_assets=config["max_assets"],
                                       window_size=config["window_size"], episode_length=config["episode_length"],
                                       transaction_cost_pct=config["transaction_cost_pct"], market_feat=config["market_feat"],
                                       is_backtesting=is_backtesting)
            return env
        return _init
    # Choose n_envs
    n_envs = choose_n_envs(len(slot_tickers), config["n_envs_auto_factor"])
    print(f"[train] using n_envs = {n_envs}")
    env_fns = [make_env(slot_tickers) for _ in range(n_envs)]
    vec_env = SubprocVecEnv(env_fns)
    if config["use_vec_normalize"]:
        vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=False, clip_obs=10.)

    # eval env function for callback (single env factory for backtesting/validation)
    eval_env_fn = lambda : make_env(slot_tickers, is_backtesting=True)()

    # Build policy kwargs
    policy_kwargs = dict(
        features_extractor_class=MaskedTransformerFeatures,
        features_extractor_kwargs=dict(embed_dim=config["embed_dim"], temporal_layers=config["temporal_layers"],
                                       cross_layers=config["cross_layers"], n_heads=config["n_heads"], dropout=config["dropout"]),
        net_arch=dict(pi=[256,256], qf=[256,256])
    )

    # instantiate SAC
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[train] Using device: {device}")
    model = SAC("MultiInputPolicy", vec_env, verbose=1, tensorboard_log=config["tensorboard_log"],
                policy_kwargs=policy_kwargs, buffer_size=50_000, learning_starts=500, batch_size=128, device=device)

    # Eval callback
    eval_cb = EvalCallbackSharpe(eval_env_fn=eval_env_fn, eval_freq=config["eval_freq"], n_eval_episodes=config["n_eval_episodes"],
                                 checkpoint_dir=config["checkpoint_dir"], patience=config["early_stop_patience"], verbose=1, seed=config["seed"])

    # checkpointing regular interval as well
    # We'll save final model at the end of training
    try:
        model.learn(total_timesteps=config["total_timesteps"], callback=eval_cb)
    except Exception as e:
        print("[train] training stopped or error:", e)
    finally:
        final_path = os.path.join(config["checkpoint_dir"], "sac_transformer_final.zip")
        try:
            model.save(final_path)
            print("[train] final model saved to", final_path)
        except Exception as e:
            print("[train] save failed:", e)
    return model, builder, df, slot_tickers

# ---------------------------
# Backtest / evaluation helper
# ---------------------------
def run_backtest(model:SAC, df:pd.DataFrame, slot_tickers:List[str], builder:RollingFeatureBuilder, config:Dict):
    env = MaskedTransformerEnv(df=df, slot_tickers=slot_tickers, builder=builder, max_assets=config["max_assets"],
                               window_size=config["window_size"], episode_length=config["episode_length"],
                               transaction_cost_pct=config["transaction_cost_pct"], market_feat=config["market_feat"], is_backtesting=True)
    obs, _ = env.reset()
    pf = [env.portfolio_value]
    weights_hist = [env.weights.copy()]
    turnovers = []
    for step in range(env.episode_length):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        pf.append(info["portfolio_value"])
        weights_hist.append(info["weights"])
        turnovers.append(info.get("turnover", 0.0))
        if done:
            break
    pf = np.array(pf)
    dates = df.index[env.start_step: env.start_step + len(pf)]
    plt.figure(figsize=(12,5))
    plt.plot(dates, pf)
    plt.title("Backtest Portfolio Value")
    plt.xlabel("Date"); plt.ylabel("Portfolio Value")
    plt.show()
    # compute metrics
    dr = pf[1:]/(pf[:-1]+1e-12) - 1.0
    annual_ret = (np.prod(1+dr) ** (252.0/len(dr)) - 1.0) if len(dr)>0 else 0.0
    vol = np.std(dr) * np.sqrt(252.0)
    sharpe = (np.mean(dr)/ (np.std(dr) + 1e-9)) * np.sqrt(252.0) if np.std(dr)>0 else -np.inf
    peak = np.maximum.accumulate(pf)
    max_dd = float(np.max((peak - pf) / (peak + 1e-12)))
    avg_turnover = float(np.mean(turnovers)) if len(turnovers)>0 else 0.0
    print("Backtest metrics: AnnualRet {:.4f}, Vol {:.4f}, Sharpe {:.4f}, MaxDD {:.4f}, AvgTurnover {:.4f}".format(annual_ret, vol, sharpe, max_dd, avg_turnover))
    print("Final allocation (cash + active slots):")
    print(dict(zip(['CASH'] + slot_tickers + [f"SLOT_{i}" for i in range(len(slot_tickers), config["max_assets"])] , weights_hist[-1])))
    env.close()

# ---------------------------
# MAIN
# ---------------------------
if __name__ == "__main__":
    model, builder, df, slot_tickers = train_pipeline(CONFIG)
    run_backtest(model, df, slot_tickers, builder, CONFIG)
