#!/bin/bash
# run_dashboard.sh
# Simple script to start the Adaptive Portfolio Allocation Dashboard

echo "🚀 Starting Adaptive Portfolio Allocation Dashboard..."
echo "📋 Checking dependencies..."

# Activate virtual environment if it exists
if [ -d "../.venv" ]; then
    echo "✅ Activating virtual environment..."
    source ../.venv/bin/activate
elif [ -d ".venv" ]; then
    echo "✅ Activating virtual environment..."
    source .venv/bin/activate
else
    echo "⚠️  No virtual environment found. Using system Python..."
fi

# Check if required files exist
if [ ! -f "train.py" ]; then
    echo "❌ Error: train.py not found!"
    exit 1
fi

if [ ! -f "app.py" ]; then
    echo "❌ Error: app.py not found!"
    exit 1
fi

if [ ! -d "checkpoints_sac" ]; then
    echo "❌ Error: checkpoints_sac directory not found!"
    echo "   Please ensure you have trained models available."
    exit 1
fi

echo "✅ All dependencies checked successfully!"
echo "🌐 Starting Streamlit dashboard..."
echo "   Dashboard will be available at: http://localhost:8501"
echo "   Press Ctrl+C to stop the dashboard"
echo ""

# Start the dashboard
if [ -d "../.venv" ]; then
    ../.venv/bin/streamlit run app.py --server.port 8501 --server.address localhost
elif [ -d ".venv" ]; then
    .venv/bin/streamlit run app.py --server.port 8501 --server.address localhost
else
    streamlit run app.py --server.port 8501 --server.address localhost
fi