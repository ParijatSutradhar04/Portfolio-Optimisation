# app.py
"""
Professional Streamlit Dashboard for Adaptive Portfolio Allocation
using SAC + Transformer Model

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import torch
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional
import warnings
import io
import base64

warnings.filterwarnings('ignore')

# Import components from train.py
try:
    from train import (
        CONFIG, 
        fetch_yfinance_data, 
        pack_tickers, 
        RollingFeatureBuilder, 
        MaskedTransformerEnv,
        MaskedTransformerFeatures
    )
    from stable_baselines3 import SAC
    MODEL_AVAILABLE = True
except ImportError as e:
    st.error(f"❌ Error importing required modules: {e}")
    st.error("Please ensure train.py and all dependencies are available.")
    MODEL_AVAILABLE = False

# Set page configuration
st.set_page_config(
    page_title="🚀 Adaptive Portfolio Allocation",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #333;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(45deg, #f0f2f6, #ffffff);
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1E88E5;
        margin: 0.5rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 0.75rem;
        border-radius: 0.25rem;
        margin: 0.5rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeeba;
        color: #856404;
        padding: 0.75rem;
        border-radius: 0.25rem;
        margin: 0.5rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
        padding: 0.75rem;
        border-radius: 0.25rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def setup_config() -> Dict:
    """Setup and customize configuration based on user inputs."""
    config = CONFIG.copy()
    
    # Streamlit-specific customizations
    config.update({
        "streamlit_mode": True,
        "default_tickers": ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'JPM', 'V', 'MA'],
        "market_cap_tickers": {
            "top_10": ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK-B', 'UNH', 'XOM'],
            "top_20": ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK-B', 'UNH', 'XOM',
                      'JPM', 'JNJ', 'V', 'PG', 'MA', 'HD', 'CVX', 'LLY', 'ABBV', 'PEP'],
            "sp500_tech": ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'CRM', 'NFLX', 'ADBE']
        }
    })
    
    return config

@st.cache_data(ttl=3600)  # Cache for 1 hour
def download_ticker_data(tickers: List[str], start_date: str, end_date: str) -> Tuple[pd.DataFrame, Dict[str, bool]]:
    """Download and validate ticker data with caching."""
    try:
        df = fetch_yfinance_data(tickers, start_date, end_date)
        
        # Validation check
        validation_status = {}
        min_required_days = CONFIG["window_size"] + 10  # Add buffer
        
        for ticker in tickers:
            try:
                ticker_data = df.xs('Close', axis=1, level=1)[ticker]
                valid_days = ticker_data.dropna().shape[0]
                validation_status[ticker] = valid_days >= min_required_days
            except (KeyError, IndexError):
                validation_status[ticker] = False
        
        return df, validation_status
    
    except Exception as e:
        st.error(f"❌ Error downloading data: {str(e)}")
        return pd.DataFrame(), {ticker: False for ticker in tickers}

@st.cache_resource
def load_model(model_path: str) -> Optional[SAC]:
    """Load the trained SAC model with caching."""
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = SAC.load(model_path, device=device)
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None

def validate_tickers(tickers: List[str], df: pd.DataFrame, validation_status: Dict[str, bool]) -> bool:
    """Display ticker validation results and return overall status."""
    st.markdown("### 🔍 Data Validation")
    
    if df.empty:
        st.error("❌ No data available for validation")
        return False
    
    valid_count = 0
    
    # Create validation table
    validation_data = []
    for ticker in tickers:
        is_valid = validation_status.get(ticker, False)
        if is_valid:
            status_icon = "✅"
            status_text = "Valid"
            valid_count += 1
        else:
            status_icon = "❌"
            status_text = "Insufficient Data"
        
        # Get data info if available
        try:
            ticker_data = df.xs('Close', axis=1, level=1)[ticker]
            data_points = ticker_data.dropna().shape[0]
            last_price = ticker_data.iloc[-1] if not ticker_data.empty else "N/A"
        except:
            data_points = 0
            last_price = "N/A"
        
        validation_data.append({
            "Ticker": ticker,
            "Status": f"{status_icon} {status_text}",
            "Data Points": data_points,
            "Last Price": f"${last_price:.2f}" if isinstance(last_price, (int, float)) else last_price
        })
    
    # Display validation table
    validation_df = pd.DataFrame(validation_data)
    st.dataframe(validation_df, width="stretch")
    
    # Summary
    if valid_count == len(tickers):
        st.markdown(f'<div class="success-box">✅ All {valid_count} tickers validated successfully!</div>', 
                   unsafe_allow_html=True)
        return True
    else:
        st.markdown(f'<div class="warning-box">⚠️ {valid_count}/{len(tickers)} tickers are valid. Please review invalid tickers.</div>', 
                   unsafe_allow_html=True)
        return False

def preprocess_data(df: pd.DataFrame, slot_tickers: List[str], config: Dict) -> RollingFeatureBuilder:
    """Preprocess data using the same pipeline as training."""
    builder = RollingFeatureBuilder(df, slot_tickers, config["window_size"])
    return builder

def run_inference(model: SAC, df: pd.DataFrame, slot_tickers: List[str], 
                 builder: RollingFeatureBuilder, config: Dict) -> Dict:
    """Run model inference to get portfolio allocations."""
    
    # Ensure slot_tickers length matches max_assets
    if len(slot_tickers) > config["max_assets"]:
        slot_tickers = slot_tickers[:config["max_assets"]]
    
    # Create environment for inference
    env = MaskedTransformerEnv(
        df=df, 
        slot_tickers=slot_tickers, 
        builder=builder, 
        max_assets=config["max_assets"],
        window_size=config["window_size"], 
        episode_length=1,  # Single step for current allocation
        transaction_cost_pct=config["transaction_cost_pct"], 
        market_feat=config["market_feat"], 
        is_backtesting=True
    )
    
    # Get current observation
    obs, _ = env.reset()
    
    # Get model prediction
    action, _ = model.predict(obs, deterministic=True)
    
    # Step to get allocation
    _, _, _, _, info = env.step(action)
    
    # Extract allocations
    weights = info["weights"]
    
    # Create allocation dictionary
    allocation_dict = {}
    allocation_dict["CASH"] = weights[0]
    
    for i, ticker in enumerate(slot_tickers):
        allocation_dict[ticker] = weights[i + 1]
    
    env.close()
    
    return allocation_dict

def calculate_portfolio_metrics(allocation_dict: Dict[str, float], df: pd.DataFrame) -> Dict:
    """Calculate portfolio risk metrics."""
    try:
        # Get returns for allocated assets
        returns_data = []
        weights = []
        
        for ticker, weight in allocation_dict.items():
            if ticker != "CASH" and weight > 0.001:  # Exclude cash and tiny allocations
                try:
                    prices = df.xs('Close', axis=1, level=1)[ticker]
                    returns = prices.pct_change().dropna()
                    returns_data.append(returns)
                    weights.append(weight)
                except:
                    continue
        
        if not returns_data:
            return {"error": "No valid asset data for metrics calculation"}
        
        # Align returns and calculate portfolio metrics
        returns_df = pd.concat(returns_data, axis=1)
        returns_df = returns_df.dropna()
        
        if returns_df.empty:
            return {"error": "Insufficient return data"}
        
        weights = np.array(weights)
        weights = weights / weights.sum()  # Renormalize
        
        # Portfolio returns
        portfolio_returns = (returns_df * weights).sum(axis=1)
        
        # Metrics
        annual_return = portfolio_returns.mean() * 252
        annual_vol = portfolio_returns.std() * np.sqrt(252)
        sharpe_ratio = annual_return / annual_vol if annual_vol > 0 else 0
        
        # VaR
        var_95 = np.percentile(portfolio_returns, 5)
        
        return {
            "annual_return": annual_return,
            "annual_volatility": annual_vol,
            "sharpe_ratio": sharpe_ratio,
            "var_95": var_95,
            "total_exposure": sum(w for k, w in allocation_dict.items() if k != "CASH")
        }
    
    except Exception as e:
        return {"error": f"Metrics calculation failed: {str(e)}"}

def create_allocation_chart(allocation_dict: Dict[str, float]) -> go.Figure:
    """Create interactive pie chart for portfolio allocation."""
    
    # Filter out zero allocations
    filtered_allocations = {k: v for k, v in allocation_dict.items() if v > 0.001}
    
    labels = list(filtered_allocations.keys())
    values = list(filtered_allocations.values())
    
    # Color scheme
    colors = px.colors.qualitative.Set3
    
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.3,
        textinfo='label+percent',
        textposition='outside',
        marker=dict(colors=colors[:len(labels)])
    )])
    
    fig.update_layout(
        title="Portfolio Allocation",
        font=dict(size=12),
        showlegend=True,
        height=500
    )
    
    return fig

def run_backtest(model: SAC, df: pd.DataFrame, slot_tickers: List[str], 
                builder: RollingFeatureBuilder, config: Dict, 
                progress_bar=None) -> Dict:
    """Run comprehensive backtest simulation."""
    
    # Create environment for backtesting
    env = MaskedTransformerEnv(
        df=df, 
        slot_tickers=slot_tickers, 
        builder=builder, 
        max_assets=config["max_assets"],
        window_size=config["window_size"], 
        episode_length=min(len(df) - config["window_size"] - 1, 252),  # Max 1 year or available data
        transaction_cost_pct=config["transaction_cost_pct"], 
        market_feat=config["market_feat"], 
        is_backtesting=True
    )
    
    # Initialize tracking
    obs, _ = env.reset()
    portfolio_values = [env.portfolio_value]
    weights_history = [env.weights.copy()]
    turnovers = []
    dates = []
    
    # Get dates
    start_idx = config["window_size"] - 1
    
    # Run backtest
    for step in range(env.episode_length):
        if progress_bar:
            progress_bar.progress((step + 1) / env.episode_length)
        
        # Get action from model
        action, _ = model.predict(obs, deterministic=True)
        
        # Take step
        obs, reward, done, truncated, info = env.step(action)
        
        # Record data
        portfolio_values.append(info["portfolio_value"])
        weights_history.append(info["weights"].copy())
        turnovers.append(info.get("turnover", 0.0))
        
        # Get corresponding date
        date_idx = start_idx + step + 1
        if date_idx < len(df):
            dates.append(df.index[date_idx])
        
        if done:
            break
    
    env.close()
    
    # Calculate metrics
    portfolio_values = np.array(portfolio_values)
    daily_returns = portfolio_values[1:] / portfolio_values[:-1] - 1.0
    
    # Ensure dates and values have same length
    min_len = min(len(dates), len(portfolio_values) - 1)
    dates = dates[:min_len]
    portfolio_values_aligned = portfolio_values[1:min_len+1]
    daily_returns_aligned = daily_returns[:min_len]
    
    # Metrics
    total_return = portfolio_values_aligned[-1] / portfolio_values[0] - 1.0 if len(portfolio_values_aligned) > 0 else 0.0
    annual_return = (1 + total_return) ** (252.0 / len(daily_returns_aligned)) - 1.0 if len(daily_returns_aligned) > 0 else 0.0
    volatility = np.std(daily_returns_aligned) * np.sqrt(252) if len(daily_returns_aligned) > 0 else 0.0
    sharpe_ratio = annual_return / volatility if volatility > 0 else 0.0
    
    # Max drawdown
    if len(portfolio_values_aligned) > 0:
        peak = np.maximum.accumulate(portfolio_values_aligned)
        drawdowns = (peak - portfolio_values_aligned) / peak
        max_drawdown = np.max(drawdowns)
    else:
        max_drawdown = 0.0
    
    return {
        "dates": dates,
        "portfolio_values": portfolio_values_aligned,
        "daily_returns": daily_returns_aligned,
        "weights_history": weights_history,
        "turnovers": turnovers,
        "metrics": {
            "total_return": total_return,
            "annual_return": annual_return,
            "volatility": volatility,
            "sharpe_ratio": sharpe_ratio,
            "max_drawdown": max_drawdown,
            "avg_turnover": np.mean(turnovers) if turnovers else 0.0
        },
        "slot_tickers": slot_tickers
    }

def create_backtest_charts(backtest_results: Dict) -> Tuple[go.Figure, go.Figure]:
    """Create backtest visualization charts."""
    
    dates = backtest_results["dates"]
    portfolio_values = backtest_results["portfolio_values"]
    weights_history = backtest_results["weights_history"]
    slot_tickers = backtest_results["slot_tickers"]
    
    # Portfolio value chart
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=dates,
        y=portfolio_values,
        mode='lines',
        name='Portfolio Value',
        line=dict(color='#1E88E5', width=2)
    ))
    
    fig1.update_layout(
        title="Portfolio Value Over Time",
        xaxis_title="Date",
        yaxis_title="Portfolio Value",
        height=400,
        showlegend=False
    )
    
    # Asset allocation over time (stacked area)
    fig2 = go.Figure()
    
    # Prepare data for stacked area chart
    if len(weights_history) > 1 and len(dates) > 0:
        weights_df = pd.DataFrame(weights_history[1:len(dates)+1])  # Align with dates
        
        # Add cash
        fig2.add_trace(go.Scatter(
            x=dates,
            y=weights_df.iloc[:, 0],  # Cash
            stackgroup='one',
            name='Cash',
            mode='none',
            fill='tonexty'
        ))
        
        # Add assets
        for i, ticker in enumerate(slot_tickers[:min(10, len(slot_tickers))]):  # Limit to top 10
            if i + 1 < weights_df.shape[1]:
                fig2.add_trace(go.Scatter(
                    x=dates,
                    y=weights_df.iloc[:, i + 1],
                    stackgroup='one',
                    name=ticker,
                    mode='none',
                    fill='tonexty'
                ))
    
    fig2.update_layout(
        title="Asset Allocation Over Time",
        xaxis_title="Date",
        yaxis_title="Allocation %",
        height=400,
        yaxis=dict(tickformat='.0%'),
        showlegend=True
    )
    
    return fig1, fig2

def create_download_csv(data: Dict, filename: str) -> str:
    """Create downloadable CSV data."""
    if filename == "allocations":
        df = pd.DataFrame([data])
        df = df.T
        df.columns = ["Allocation"]
        df.index.name = "Asset"
    elif filename == "backtest":
        # Ensure all arrays have the same length
        dates = data["dates"]
        portfolio_values = data["portfolio_values"]
        daily_returns = data["daily_returns"]
        
        # Make sure all have same length
        min_len = min(len(dates), len(portfolio_values), len(daily_returns))
        
        df = pd.DataFrame({
            "Date": dates[:min_len],
            "Portfolio_Value": portfolio_values[:min_len],
            "Daily_Return": daily_returns[:min_len]
        })
        
        # Add weight columns
        weights_history = data["weights_history"]
        if len(weights_history) > 0 and len(weights_history) >= min_len:
            # Cash weight
            cash_weights = [w[0] for w in weights_history[:min_len]]
            df["Cash_Weight"] = cash_weights
            
            # Asset weights
            for i, ticker in enumerate(data["slot_tickers"]):
                col_name = f"{ticker}_Weight"
                if i + 1 < len(weights_history[0]):
                    asset_weights = [w[i+1] for w in weights_history[:min_len]]
                    df[col_name] = asset_weights
    
    return df.to_csv(index=True)

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🚀 Adaptive Portfolio Allocation Dashboard</h1>', 
                unsafe_allow_html=True)
    st.markdown("**AI-Powered Portfolio Optimization using SAC + Transformer Model**")
    
    if not MODEL_AVAILABLE:
        st.stop()
    
    # Setup configuration
    config = setup_config()
    
    # Sidebar for inputs
    st.sidebar.markdown("## 📊 Portfolio Configuration")
    
    # Model path selection
    model_path = st.sidebar.selectbox(
        "Select Model",
        ["./checkpoints_sac/sac_transformer_final.zip", "./checkpoints_sac/best_sharpe_20001.zip"],
        help="Choose the trained model to use for allocation"
    )
    
    # Ticker selection method
    ticker_method = st.sidebar.radio(
        "Ticker Selection Method",
        ["Manual Entry", "Auto-select by Market Cap"],
        help="Choose how to select portfolio assets"
    )
    
    if ticker_method == "Manual Entry":
        ticker_input = st.sidebar.text_input(
            "Enter Tickers (comma-separated)",
            value="AAPL,MSFT,GOOGL,AMZN,NVDA",
            help="Enter ticker symbols separated by commas"
        )
        tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]
    else:
        market_cap_option = st.sidebar.selectbox(
            "Market Cap Selection",
            ["top_10", "top_20", "sp500_tech"],
            format_func=lambda x: {
                "top_10": "Top 10 by Market Cap",
                "top_20": "Top 20 by Market Cap", 
                "sp500_tech": "S&P 500 Tech Stocks"
            }[x]
        )
        tickers = config["market_cap_tickers"][market_cap_option]
    
    # Date range
    end_date = datetime.now()
    start_date = end_date - timedelta(days=730)  # 2 years default
    
    date_range = st.sidebar.date_input(
        "Data Period",
        value=(start_date.date(), end_date.date()),
        min_value=datetime(2015, 1, 1).date(),
        max_value=end_date.date(),
        help="Select the date range for historical data"
    )
    
    if len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = date_range[0], date_range[0]
    
    # Additional parameters
    st.sidebar.markdown("### ⚙️ Advanced Settings")
    
    cash_buffer = st.sidebar.slider(
        "Cash Buffer (%)",
        min_value=0.0,
        max_value=20.0,
        value=0.0,
        step=0.5,
        help="Minimum cash allocation percentage"
    )
    
    transaction_cost = st.sidebar.slider(
        "Transaction Cost (bps)",
        min_value=0,
        max_value=50,
        value=25,
        step=5,
        help="Transaction cost in basis points"
    )
    
    # Update config with user inputs
    config["transaction_cost_pct"] = transaction_cost / 10000  # Convert bps to decimal
    
    # Main content area
    if st.sidebar.button("🔄 Load Data & Validate", type="primary"):
        
        with st.spinner("📥 Downloading market data..."):
            df, validation_status = download_ticker_data(
                tickers, 
                start_date.strftime("%Y-%m-%d"), 
                end_date.strftime("%Y-%m-%d")
            )
        
        # Store in session state
        st.session_state.df = df
        st.session_state.validation_status = validation_status
        st.session_state.tickers = tickers
        st.session_state.config = config
    
    # Display validation results if data is loaded
    if 'df' in st.session_state and not st.session_state.df.empty:
        
        # Validation section
        is_valid = validate_tickers(st.session_state.tickers, st.session_state.df, st.session_state.validation_status)
        
        if is_valid:
            
            # Load model
            with st.spinner("🤖 Loading AI model..."):
                model = load_model(model_path)
            
            if model is not None:
                
                # Model inference section
                st.markdown('<div class="section-header">🎯 AI-Generated Portfolio Allocation</div>', 
                           unsafe_allow_html=True)
                
                if st.button("🚀 Generate Allocation", type="primary"):
                    
                    with st.spinner("🧠 Running AI inference..."):
                        # Preprocess data
                        slot_tickers = pack_tickers(st.session_state.tickers, config["max_assets"])
                        builder = preprocess_data(st.session_state.df, slot_tickers, config)
                        
                        # Run inference
                        allocation_dict = run_inference(model, st.session_state.df, slot_tickers, builder, config)
                        
                        # Apply cash buffer if specified
                        if cash_buffer > 0:
                            allocation_dict["CASH"] = max(allocation_dict["CASH"], cash_buffer / 100)
                            # Renormalize other allocations
                            non_cash_total = sum(v for k, v in allocation_dict.items() if k != "CASH")
                            if non_cash_total > 0:
                                scale_factor = (1 - allocation_dict["CASH"]) / non_cash_total
                                for k in allocation_dict:
                                    if k != "CASH":
                                        allocation_dict[k] *= scale_factor
                        
                        # Store results
                        st.session_state.allocation_dict = allocation_dict
                        st.session_state.slot_tickers = slot_tickers
                        st.session_state.builder = builder
                        st.session_state.model = model
                
                # Display allocation results
                if 'allocation_dict' in st.session_state:
                    
                    col1, col2 = st.columns([1, 1])
                    
                    with col1:
                        st.markdown("#### 📋 Portfolio Allocation")
                        
                        # Create allocation table
                        allocation_data = []
                        for asset, weight in st.session_state.allocation_dict.items():
                            if weight > 0.001:  # Only show meaningful allocations
                                allocation_data.append({
                                    "Asset": asset,
                                    "Allocation": f"{weight:.2%}",
                                    "Weight": weight
                                })
                        
                        allocation_df = pd.DataFrame(allocation_data)
                        st.dataframe(allocation_df[["Asset", "Allocation"]], width="stretch", hide_index=True)
                        
                        # Download allocation CSV
                        csv_data = create_download_csv(st.session_state.allocation_dict, "allocations")
                        st.download_button(
                            "📥 Download Allocations CSV",
                            csv_data,
                            "portfolio_allocations.csv",
                            "text/csv"
                        )
                    
                    with col2:
                        # Portfolio metrics
                        st.markdown("#### 📊 Portfolio Metrics")
                        
                        metrics = calculate_portfolio_metrics(st.session_state.allocation_dict, st.session_state.df)
                        
                        if "error" not in metrics:
                            st.metric("Expected Annual Return", f"{metrics['annual_return']:.2%}")
                            st.metric("Expected Volatility", f"{metrics['annual_volatility']:.2%}")
                            st.metric("Expected Sharpe Ratio", f"{metrics['sharpe_ratio']:.2f}")
                            st.metric("Total Equity Exposure", f"{metrics['total_exposure']:.2%}")
                            st.metric("95% VaR (Daily)", f"{metrics['var_95']:.2%}")
                        else:
                            st.warning(f"⚠️ {metrics['error']}")
                    
                    # Allocation chart
                    st.markdown("#### 🥧 Allocation Visualization")
                    fig = create_allocation_chart(st.session_state.allocation_dict)
                    st.plotly_chart(fig, width="stretch")
                    
                    # Backtest section
                    st.markdown('<div class="section-header">📈 Backtest Simulation</div>', 
                               unsafe_allow_html=True)
                    
                    col1, col2 = st.columns([1, 3])
                    
                    with col1:
                        if st.button("🎮 Run Backtest Simulation", type="secondary"):
                            
                            progress_bar = st.progress(0)
                            status_text = st.empty()
                            
                            with st.spinner("📊 Running backtest simulation..."):
                                status_text.text("Simulating portfolio performance...")
                                
                                backtest_results = run_backtest(
                                    st.session_state.model,
                                    st.session_state.df,
                                    st.session_state.slot_tickers,
                                    st.session_state.builder,
                                    st.session_state.config,
                                    progress_bar
                                )
                                
                                st.session_state.backtest_results = backtest_results
                                progress_bar.empty()
                                status_text.empty()
                    
                    # Display backtest results
                    if 'backtest_results' in st.session_state:
                        
                        results = st.session_state.backtest_results
                        
                        # Performance metrics
                        st.markdown("#### 📈 Backtest Performance")
                        
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            st.metric("Total Return", f"{results['metrics']['total_return']:.2%}")
                        with col2:
                            st.metric("Annual Return", f"{results['metrics']['annual_return']:.2%}")
                        with col3:
                            st.metric("Volatility", f"{results['metrics']['volatility']:.2%}")
                        with col4:
                            st.metric("Sharpe Ratio", f"{results['metrics']['sharpe_ratio']:.2f}")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Max Drawdown", f"{results['metrics']['max_drawdown']:.2%}")
                        with col2:
                            st.metric("Avg Turnover", f"{results['metrics']['avg_turnover']:.2%}")
                        
                        # Charts
                        if len(results["dates"]) > 0:
                            fig1, fig2 = create_backtest_charts(results)
                            
                            st.plotly_chart(fig1, width="stretch")
                            st.plotly_chart(fig2, width="stretch")
                            
                            # Download backtest CSV
                            csv_data = create_download_csv(results, "backtest")
                            st.download_button(
                                "📥 Download Backtest Results CSV",
                                csv_data,
                                "backtest_results.csv",
                                "text/csv"
                            )
                        else:
                            st.warning("⚠️ Insufficient data for backtest visualization")
            
            else:
                st.error("❌ Failed to load the AI model. Please check the model path.")
        
        else:
            st.warning("⚠️ Please resolve data validation issues before proceeding.")
    
    else:
        # Welcome message
        st.markdown("### 👋 Welcome to the Adaptive Portfolio Allocation Dashboard")
        st.info("📝 Configure your portfolio settings in the sidebar and click 'Load Data & Validate' to begin.")
        
        # Feature highlights
        st.markdown("#### ✨ Key Features")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **🤖 AI-Powered Allocation**
            - Advanced SAC + Transformer model
            - Real-time market data integration
            - Adaptive risk management
            """)
        
        with col2:
            st.markdown("""
            **📊 Comprehensive Analysis**
            - Portfolio risk metrics
            - Interactive visualizations
            - Backtest simulations
            """)
        
        with col3:
            st.markdown("""
            **💼 Professional Tools**
            - Data validation & quality checks
            - CSV export capabilities
            - Customizable parameters
            """)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "🚀 Powered by SAC + Transformer AI • Built with Streamlit"
        "</div>", 
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()