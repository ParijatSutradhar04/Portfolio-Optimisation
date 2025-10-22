# 🚀 Adaptive Portfolio Allocation Dashboard

A professional Streamlit dashboard for AI-powered portfolio optimization using a pre-trained SAC (Soft Actor-Critic) + Transformer model.

## 🎯 Features

### 🤖 AI-Powered Allocation
- **Advanced Deep RL Model**: SAC + Transformer architecture trained on historical market data
- **Real-time Market Data**: Integration with Yahoo Finance for live price feeds
- **Adaptive Risk Management**: Dynamic allocation based on market conditions
- **Masking Logic**: Handles variable number of assets intelligently

### 📊 Comprehensive Analysis
- **Portfolio Risk Metrics**: Expected return, volatility, Sharpe ratio, VaR
- **Interactive Visualizations**: Pie charts, time series, allocation plots
- **Backtest Simulations**: Historical performance analysis with detailed metrics
- **Data Validation**: Automatic quality checks for ticker data

### 💼 Professional Tools
- **Multiple Input Methods**: Manual ticker entry or auto-selection by market cap
- **Advanced Settings**: Customizable transaction costs and cash buffers
- **Export Capabilities**: Download allocations and backtest results as CSV
- **Real-time Processing**: No page reloads between operations

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (optional, falls back to CPU)
- Pre-trained model files in `./checkpoints_sac/`

### Installation

1. **Clone and Navigate**
   ```bash
   git clone <repository-url>
   cd DA_assignment
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Dashboard**
   ```bash
   streamlit run app.py
   ```

4. **Open in Browser**
   Navigate to `http://localhost:8501`

## 📖 User Guide

### 1️⃣ Configuration
- **Ticker Selection**: Choose between manual entry or market cap auto-selection
- **Date Range**: Select historical data period (default: last 2 years)
- **Advanced Settings**: Configure cash buffer and transaction costs

### 2️⃣ Data Validation
- Automatic download and validation of market data
- Quality checks for data coverage and history length
- Clear status indicators (✅/❌) for each ticker

### 3️⃣ AI Inference
- Load pre-trained SAC + Transformer model
- Generate optimal portfolio allocations
- Real-time processing with progress indicators

### 4️⃣ Results Analysis
- **Allocation Table**: Detailed breakdown of portfolio weights
- **Risk Metrics**: Comprehensive performance indicators
- **Visualization**: Interactive pie chart of allocations

### 5️⃣ Backtesting (Optional)
- **Historical Simulation**: Test strategy on past data
- **Performance Charts**: Portfolio value and allocation over time
- **Summary Statistics**: Return, volatility, Sharpe ratio, max drawdown

### 6️⃣ Export Options
- **CSV Downloads**: Allocations and backtest results
- **Professional Format**: Ready for external analysis

## 🏗️ Architecture

### Model Pipeline
```
Market Data → Feature Engineering → Transformer Encoder → SAC Agent → Portfolio Weights
```

### Key Components
- **RollingFeatureBuilder**: Handles feature extraction and normalization
- **MaskedTransformerEnv**: Custom gymnasium environment for portfolio management
- **MaskedTransformerFeatures**: Transformer-based feature extractor
- **SAC Model**: Pre-trained reinforcement learning agent

### Data Flow
1. **Input**: User selects tickers and parameters
2. **Validation**: Download and check data quality
3. **Preprocessing**: Apply same pipeline as training (z-score, rolling windows)
4. **Inference**: Model generates allocation weights
5. **Analysis**: Calculate metrics and create visualizations
6. **Export**: Provide downloadable results

## ⚙️ Configuration Options

### Model Selection
- `sac_transformer_final.zip`: Final trained model
- `best_sharpe_20001.zip`: Best performing checkpoint

### Ticker Selection Methods
- **Manual Entry**: Comma-separated ticker symbols
- **Auto Market Cap**: Top 10/20 by market cap, S&P 500 tech stocks

### Advanced Parameters
- **Cash Buffer**: Minimum cash allocation (0-20%)
- **Transaction Costs**: Trading costs in basis points (0-50 bps)
- **Date Range**: Historical data period for analysis

## 📊 Supported Metrics

### Portfolio Metrics
- Expected Annual Return
- Expected Volatility
- Expected Sharpe Ratio
- Total Equity Exposure
- 95% Value at Risk (VaR)

### Backtest Metrics
- Total Return
- Annualized Return
- Volatility
- Sharpe Ratio
- Maximum Drawdown
- Average Turnover

## 🔧 Technical Requirements

### System Requirements
- **RAM**: 8GB+ recommended
- **Storage**: 2GB for model and data
- **GPU**: CUDA-compatible (optional)
- **Network**: Internet connection for data download

### Dependencies
- **Core**: PyTorch, Stable-Baselines3, Gymnasium
- **Data**: Pandas, NumPy, yfinance
- **UI**: Streamlit, Plotly, Matplotlib
- **Utils**: scikit-learn, seaborn

## 🚨 Error Handling

### Common Issues
1. **Model Loading Failed**: Check model file path and permissions
2. **Data Download Timeout**: Verify internet connection and ticker symbols
3. **Insufficient Data**: Ensure date range provides enough historical data
4. **CUDA Errors**: Model automatically falls back to CPU if GPU unavailable

### Validation Checks
- ✅ Ticker symbol validity
- ✅ Data coverage requirements
- ✅ Model compatibility
- ✅ Feature dimension matching

## 🎨 Customization

### Styling
- Custom CSS for professional appearance
- Responsive design for different screen sizes
- Color-coded status indicators and metrics

### Model Integration
- Seamless integration with training pipeline
- Consistent preprocessing and feature extraction
- Support for different model checkpoints

## 📈 Performance

### Optimization Features
- **Caching**: `@st.cache_data` for downloaded market data
- **Efficient Processing**: Vectorized operations with NumPy/Pandas
- **GPU Acceleration**: Automatic CUDA utilization when available
- **Progress Tracking**: Real-time progress bars for long operations

### Scalability
- Handles 10-50 tickers efficiently
- Supports 1-5 years of historical data
- Responsive UI for real-time interaction

## 🔒 Security & Privacy

- **No Data Storage**: Market data is fetched in real-time
- **Local Processing**: All computations performed locally
- **No External APIs**: Except for market data (Yahoo Finance)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is part of an academic assignment and follows the repository's license terms.

## 🙏 Acknowledgments

- **Stable-Baselines3**: For the SAC implementation
- **Yahoo Finance**: For market data access
- **Streamlit**: For the web framework
- **PyTorch**: For the deep learning backend

---

🚀 **Ready to optimize your portfolio with AI?** Launch the dashboard and start exploring! 📈