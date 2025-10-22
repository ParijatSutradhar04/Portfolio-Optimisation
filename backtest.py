# backtest.py
"""
Comprehensive backtesting script for the SAC + Transformer portfolio RL model.
This script loads a trained model and evaluates it on different time periods.

Usage:
  python backtest.py --model_path ./checkpoints_sac/best_sharpe_50000.zip
  python backtest.py --model_path ./checkpoints_sac/sac_transformer_final.zip --start_date 2024-01-01
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from stable_baselines3 import SAC
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

# Import all necessary components from train.py
from train import (
    CONFIG, 
    fetch_yfinance_data, 
    pack_tickers, 
    RollingFeatureBuilder, 
    MaskedTransformerEnv,
    MaskedTransformerFeatures
)

def load_model_and_setup(model_path: str, config: Dict, 
                        start_date: str = None, end_date: str = None) -> Tuple:
    """
    Load trained model and set up environment for backtesting.
    
    Args:
        model_path: Path to the saved model (.zip file)
        config: Configuration dictionary
        start_date: Start date for backtesting data (optional)
        end_date: End date for backtesting data (optional)
    
    Returns:
        Tuple of (model, df, slot_tickers, builder)
    """
    print(f"[backtest] Loading model from: {model_path}")
    
    # Check if model file exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    # Use provided dates or fall back to config dates
    data_start = start_date if start_date else config["start_date"]
    data_end = end_date if end_date else config["end_date"]
    
    print(f"[backtest] Fetching data for period: {data_start} to {data_end}")
    
    # Fetch data
    tickers = config["tickers"]
    df = fetch_yfinance_data(tickers, data_start, data_end)
    slot_tickers = pack_tickers(tickers, config["max_assets"])
    
    # Build feature builder
    builder = RollingFeatureBuilder(df, slot_tickers, config["window_size"])
    
    # Load the trained model
    model = SAC.load(model_path)
    print(f"[backtest] Model loaded successfully")
    print(f"[backtest] Using device: {model.device}")
    
    return model, df, slot_tickers, builder

def comprehensive_backtest(model: SAC, df: pd.DataFrame, slot_tickers: List[str], 
                          builder: RollingFeatureBuilder, config: Dict,
                          save_results: bool = True) -> Dict:
    """
    Run comprehensive backtesting with detailed analysis.
    
    Args:
        model: Trained SAC model
        df: Price data DataFrame
        slot_tickers: List of ticker symbols
        builder: Feature builder
        config: Configuration dictionary
        save_results: Whether to save results to files
    
    Returns:
        Dictionary containing all backtest results and metrics
    """
    print(f"[backtest] Starting comprehensive backtest...")
    
    # Create environment for backtesting
    env = MaskedTransformerEnv(
        df=df, 
        slot_tickers=slot_tickers, 
        builder=builder, 
        max_assets=config["max_assets"],
        window_size=config["window_size"], 
        episode_length=len(df) - config["window_size"] - 1,  # Use full available data
        transaction_cost_pct=config["transaction_cost_pct"], 
        market_feat=config["market_feat"], 
        is_backtesting=True
    )
    
    # Initialize tracking variables
    obs, _ = env.reset()
    portfolio_values = [env.portfolio_value]
    weights_history = [env.weights.copy()]
    turnovers = []
    daily_returns = []
    cash_weights = []
    asset_weights = {ticker: [] for ticker in slot_tickers}
    
    print(f"[backtest] Running {env.episode_length} steps...")
    
    # Run backtest
    for step in range(env.episode_length):
        if step % 100 == 0:
            print(f"[backtest] Progress: {step}/{env.episode_length} ({step/env.episode_length*100:.1f}%)")
        
        # Get action from model
        action, _ = model.predict(obs, deterministic=True)
        
        # Take step
        obs, reward, done, truncated, info = env.step(action)
        
        # Record data
        portfolio_values.append(info["portfolio_value"])
        weights_history.append(info["weights"].copy())
        turnovers.append(info.get("turnover", 0.0))
        
        # Calculate daily return
        if len(portfolio_values) > 1:
            daily_ret = portfolio_values[-1] / portfolio_values[-2] - 1.0
            daily_returns.append(daily_ret)
        
        # Record weight allocations
        weights = info["weights"]
        cash_weights.append(weights[0])
        for i, ticker in enumerate(slot_tickers):
            asset_weights[ticker].append(weights[i + 1])
        
        if done:
            break
    
    env.close()
    
    # Convert to numpy arrays for analysis
    portfolio_values = np.array(portfolio_values)
    daily_returns = np.array(daily_returns)
    cash_weights = np.array(cash_weights)
    
    # Get corresponding dates
    start_idx = config["window_size"] - 1
    end_idx = start_idx + len(portfolio_values)
    dates = df.index[start_idx:end_idx]
    
    # Calculate comprehensive metrics
    metrics = calculate_comprehensive_metrics(
        portfolio_values, daily_returns, turnovers, dates
    )
    
    # Calculate benchmark metrics (buy and hold equal weight)
    benchmark_metrics = calculate_benchmark_metrics(df, slot_tickers, dates)
    
    # Prepare results
    results = {
        'portfolio_values': portfolio_values,
        'daily_returns': daily_returns,
        'dates': dates,
        'weights_history': np.array(weights_history),
        'cash_weights': cash_weights,
        'asset_weights': asset_weights,
        'turnovers': np.array(turnovers),
        'metrics': metrics,
        'benchmark_metrics': benchmark_metrics,
        'slot_tickers': slot_tickers,
        'config': config
    }
    
    # Print results summary
    print_results_summary(metrics, benchmark_metrics, results)
    
    # Generate and save plots
    if save_results:
        save_backtest_results(results)
    
    return results

def calculate_comprehensive_metrics(portfolio_values: np.ndarray, daily_returns: np.ndarray, 
                                  turnovers: np.ndarray, dates: pd.DatetimeIndex) -> Dict:
    """Calculate comprehensive performance metrics."""
    
    # Basic metrics
    total_return = portfolio_values[-1] / portfolio_values[0] - 1.0
    n_days = len(daily_returns)
    annualized_return = (1 + total_return) ** (252.0 / n_days) - 1.0
    
    # Risk metrics
    volatility = np.std(daily_returns) * np.sqrt(252)
    sharpe_ratio = (np.mean(daily_returns) / (np.std(daily_returns) + 1e-9)) * np.sqrt(252)
    
    # Drawdown analysis
    peak = np.maximum.accumulate(portfolio_values)
    drawdowns = (peak - portfolio_values) / peak
    max_drawdown = np.max(drawdowns)
    
    # Find max drawdown period
    max_dd_idx = np.argmax(drawdowns)
    max_dd_start = np.argmax(peak[:max_dd_idx+1] == peak[max_dd_idx])
    
    # Downside metrics
    negative_returns = daily_returns[daily_returns < 0]
    downside_deviation = np.std(negative_returns) * np.sqrt(252) if len(negative_returns) > 0 else 0.0
    sortino_ratio = annualized_return / (downside_deviation + 1e-9) if downside_deviation > 0 else np.inf
    
    # VaR and CVaR
    var_95 = np.percentile(daily_returns, 5)
    cvar_95 = np.mean(daily_returns[daily_returns <= var_95]) if np.any(daily_returns <= var_95) else 0.0
    
    # Win rate
    win_rate = np.sum(daily_returns > 0) / len(daily_returns) if len(daily_returns) > 0 else 0.0
    
    # Average turnover
    avg_turnover = np.mean(turnovers) if len(turnovers) > 0 else 0.0
    
    return {
        'total_return': total_return,
        'annualized_return': annualized_return,
        'volatility': volatility,
        'sharpe_ratio': sharpe_ratio,
        'sortino_ratio': sortino_ratio,
        'max_drawdown': max_drawdown,
        'max_dd_start_date': dates[max_dd_start],
        'max_dd_end_date': dates[max_dd_idx],
        'var_95': var_95,
        'cvar_95': cvar_95,
        'win_rate': win_rate,
        'avg_turnover': avg_turnover,
        'n_days': n_days
    }

def calculate_benchmark_metrics(df: pd.DataFrame, slot_tickers: List[str], 
                              dates: pd.DatetimeIndex) -> Dict:
    """Calculate equal-weight buy-and-hold benchmark metrics."""
    
    # Get close prices for the backtest period
    close_prices = df.xs('Close', axis=1, level=1)[slot_tickers]
    
    # Align with backtest dates
    benchmark_prices = close_prices.loc[dates]
    
    # Calculate equal weight portfolio returns
    daily_rets = benchmark_prices.pct_change().fillna(0.0)
    portfolio_rets = daily_rets.mean(axis=1)  # Equal weight
    
    # Calculate cumulative portfolio value
    cum_rets = (1 + portfolio_rets).cumprod()
    
    # Metrics
    total_return = cum_rets.iloc[-1] - 1.0
    annualized_return = (1 + total_return) ** (252.0 / len(portfolio_rets)) - 1.0
    volatility = portfolio_rets.std() * np.sqrt(252)
    sharpe_ratio = (portfolio_rets.mean() / (portfolio_rets.std() + 1e-9)) * np.sqrt(252)
    
    # Drawdown
    peak = cum_rets.expanding().max()
    drawdowns = (peak - cum_rets) / peak
    max_drawdown = drawdowns.max()
    
    return {
        'total_return': total_return,
        'annualized_return': annualized_return,
        'volatility': volatility,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'portfolio_values': cum_rets.values
    }

def print_results_summary(metrics: Dict, benchmark_metrics: Dict, results: Dict):
    """Print a comprehensive summary of backtest results."""
    
    print("\n" + "="*60)
    print("BACKTEST RESULTS SUMMARY")
    print("="*60)
    
    print(f"\n📊 PERFORMANCE METRICS:")
    print(f"   Total Return:        {metrics['total_return']:>8.2%}")
    print(f"   Annualized Return:   {metrics['annualized_return']:>8.2%}")
    print(f"   Volatility:          {metrics['volatility']:>8.2%}")
    print(f"   Sharpe Ratio:        {metrics['sharpe_ratio']:>8.3f}")
    print(f"   Sortino Ratio:       {metrics['sortino_ratio']:>8.3f}")
    
    print(f"\n📉 RISK METRICS:")
    print(f"   Max Drawdown:        {metrics['max_drawdown']:>8.2%}")
    print(f"   VaR (95%):          {metrics['var_95']:>8.2%}")
    print(f"   CVaR (95%):         {metrics['cvar_95']:>8.2%}")
    print(f"   Win Rate:           {metrics['win_rate']:>8.2%}")
    
    print(f"\n💼 TRADING METRICS:")
    print(f"   Avg Daily Turnover:  {metrics['avg_turnover']:>8.2%}")
    print(f"   Trading Days:        {metrics['n_days']:>8.0f}")
    
    print(f"\n🎯 BENCHMARK COMPARISON (Equal Weight Buy & Hold):")
    print(f"   Strategy Return:     {metrics['annualized_return']:>8.2%}")
    print(f"   Benchmark Return:    {benchmark_metrics['annualized_return']:>8.2%}")
    print(f"   Excess Return:       {metrics['annualized_return'] - benchmark_metrics['annualized_return']:>8.2%}")
    print(f"   Strategy Sharpe:     {metrics['sharpe_ratio']:>8.3f}")
    print(f"   Benchmark Sharpe:    {benchmark_metrics['sharpe_ratio']:>8.3f}")
    print(f"   Strategy Max DD:     {metrics['max_drawdown']:>8.2%}")
    print(f"   Benchmark Max DD:    {benchmark_metrics['max_drawdown']:>8.2%}")
    
    # Print final allocation (similar to train.py)
    print(f"\n💰 FINAL ALLOCATION:")
    final_weights = results['weights_history'][-1]
    slot_tickers = results['slot_tickers']
    config = results['config']
    
    # Create allocation dictionary as in train.py
    allocation_dict = dict(zip(
        ['CASH'] + slot_tickers + [f"SLOT_{i}" for i in range(len(slot_tickers), config["max_assets"])], 
        final_weights
    ))
    
    # Print cash allocation
    print(f"   Cash:               {allocation_dict['CASH']:>8.2%}")
    
    # Print asset allocations (only non-zero ones)
    print(f"   Asset Allocations:")
    for ticker in slot_tickers:
        weight = allocation_dict[ticker]
        if weight > 0.001:  # Only show allocations > 0.1%
            print(f"     {ticker:>6}:          {weight:>8.2%}")
    
    print("="*60)

def save_backtest_results(results: Dict):
    """Save backtest results to files."""
    
    # Create results directory
    results_dir = "backtest_results"
    os.makedirs(results_dir, exist_ok=True)
    
    # Set matplotlib to not show plots
    plt.ioff()
    
    # Plot 1: Portfolio value comparison
    plt.figure(figsize=(12, 8))
    plt.plot(results['dates'], results['portfolio_values'], label='RL Strategy', linewidth=2, color='blue')
    plt.plot(results['dates'], results['benchmark_metrics']['portfolio_values'], 
             label='Equal Weight Benchmark', linewidth=2, alpha=0.8, color='orange')
    plt.title('Portfolio Value Over Time', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Portfolio Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, '01_portfolio_value_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Daily returns distribution
    plt.figure(figsize=(10, 6))
    plt.hist(results['daily_returns'], bins=50, alpha=0.7, density=True, color='skyblue', edgecolor='black')
    plt.title('Daily Returns Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Daily Return')
    plt.ylabel('Density')
    plt.axvline(np.mean(results['daily_returns']), color='red', linestyle='--', label=f'Mean: {np.mean(results["daily_returns"]):.4f}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, '02_daily_returns_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 3: Drawdown analysis
    portfolio_values = results['portfolio_values']
    peak = np.maximum.accumulate(portfolio_values)
    drawdowns = (peak - portfolio_values) / peak
    
    plt.figure(figsize=(12, 6))
    plt.fill_between(results['dates'], drawdowns, alpha=0.3, color='red', label='Drawdown')
    plt.plot(results['dates'], drawdowns, color='red', linewidth=1)
    plt.title('Drawdown Over Time', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Drawdown')
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.1%}'))
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, '03_drawdown_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 4: Asset allocation over time
    plt.figure(figsize=(14, 8))
    # Ensure all weight arrays have the same length
    min_weight_len = min(len(results['cash_weights']), len(results['dates'][1:]))
    plt.plot(results['dates'][1:min_weight_len+1], results['cash_weights'][:min_weight_len], 
             label='Cash', linewidth=2)
    
    # Plot top 10 assets instead of 5 for better visibility
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, ticker in enumerate(results['slot_tickers'][:10]):  # Show top 10 assets
        weights = results['asset_weights'][ticker]
        if len(weights) > 0:
            weight_len = min(len(weights), min_weight_len)
            plt.plot(results['dates'][1:weight_len+1], weights[:weight_len], 
                    label=ticker, alpha=0.8, color=colors[i])
    
    plt.title('Asset Allocation Over Time', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Weight')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, '04_asset_allocation.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 5: Rolling Sharpe ratio
    plt.figure(figsize=(12, 6))
    window = 60  # 60-day rolling window
    if len(results['daily_returns']) > window:
        rolling_returns = pd.Series(results['daily_returns']).rolling(window)
        rolling_sharpe = (rolling_returns.mean() / rolling_returns.std()) * np.sqrt(252)
        # Ensure arrays have same length by using the valid rolling window data
        valid_sharpe = rolling_sharpe.iloc[window-1:]
        valid_dates = results['dates'][window:]
        min_len = min(len(valid_dates), len(valid_sharpe))
        plt.plot(valid_dates[:min_len], valid_sharpe[:min_len], color='green', linewidth=2)
        plt.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Sharpe = 1.0')
        plt.title(f'{window}-Day Rolling Sharpe Ratio', fontsize=14, fontweight='bold')
        plt.xlabel('Date')
        plt.ylabel('Sharpe Ratio')
        plt.legend()
        plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, '05_rolling_sharpe_ratio.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 6: Turnover over time
    plt.figure(figsize=(12, 6))
    if len(results['turnovers']) > 0:
        turnover_len = min(len(results['turnovers']), len(results['dates'][1:]))
        plt.plot(results['dates'][1:turnover_len+1], results['turnovers'][:turnover_len], 
                color='purple', linewidth=1, alpha=0.8)
        plt.axhline(y=np.mean(results['turnovers']), color='red', linestyle='--', 
                   label=f'Mean Turnover: {np.mean(results["turnovers"]):.2%}')
        plt.title('Daily Turnover', fontsize=14, fontweight='bold')
        plt.xlabel('Date')
        plt.ylabel('Turnover')
        plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.1%}'))
        plt.legend()
        plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, '06_daily_turnover.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Restore matplotlib interactive mode
    plt.ion()
    
    # Save detailed results to CSV
    results_df = pd.DataFrame({
        'date': results['dates'],
        'portfolio_value': results['portfolio_values'],
        'daily_return': [0] + list(results['daily_returns']),
        'cash_weight': [results['weights_history'][0][0]] + list(results['cash_weights']),
        'turnover': [0] + list(results['turnovers'])
    })
    
    # Add asset weights
    for i, ticker in enumerate(results['slot_tickers']):
        results_df[f'{ticker}_weight'] = [results['weights_history'][0][i+1]] + results['asset_weights'][ticker]
    
    results_df.to_csv(os.path.join(results_dir, 'backtest_detailed_results.csv'), index=False)
    
    # Save metrics
    metrics_df = pd.DataFrame([results['metrics']])
    metrics_df.to_csv(os.path.join(results_dir, 'backtest_metrics.csv'), index=False)
    
    print(f"\n[backtest] Results saved to '{results_dir}/' directory")
    print(f"[backtest] Generated 6 separate plot files:")
    print(f"   - 01_portfolio_value_comparison.png")
    print(f"   - 02_daily_returns_distribution.png") 
    print(f"   - 03_drawdown_analysis.png")
    print(f"   - 04_asset_allocation.png")
    print(f"   - 05_rolling_sharpe_ratio.png")
    print(f"   - 06_daily_turnover.png")

def main():
    """Main function to run backtesting."""
    parser = argparse.ArgumentParser(description='Backtest SAC Portfolio RL Model')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to the saved model (.zip file)')
    parser.add_argument('--start_date', type=str, default=None,
                       help='Start date for backtesting (YYYY-MM-DD)')
    parser.add_argument('--end_date', type=str, default=None,
                       help='End date for backtesting (YYYY-MM-DD)')
    parser.add_argument('--config_override', type=str, default=None,
                       help='JSON string to override config parameters')
    parser.add_argument('--no_save', action='store_true',
                       help='Do not save results to files')
    
    args = parser.parse_args()
    
    # Load configuration
    config = CONFIG.copy()
    
    # Override config if provided
    if args.config_override:
        import json
        override_config = json.loads(args.config_override)
        config.update(override_config)
        print(f"[backtest] Config overridden with: {override_config}")
    
    try:
        # Load model and setup
        model, df, slot_tickers, builder = load_model_and_setup(
            args.model_path, config, args.start_date, args.end_date
        )
        
        # Run comprehensive backtest
        results = comprehensive_backtest(
            model, df, slot_tickers, builder, config, 
            save_results=not args.no_save
        )
        
        print(f"\n[backtest] Backtesting completed successfully!")
        
        return results
        
    except Exception as e:
        print(f"[backtest] Error: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    main()
