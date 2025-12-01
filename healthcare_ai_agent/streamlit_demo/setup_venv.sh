#!/bin/bash

# Setup script for Healthcare AI Streamlit App
echo "🏥 Setting up Healthcare AI Streamlit App Environment"

# Create virtual environment
echo "📦 Creating virtual environment..."
python3 -m venv healthcare_ai_env

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source healthcare_ai_env/bin/activate

# Upgrade pip
echo "⬆️ Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo "📚 Installing requirements..."
pip install -r requirements.txt

echo "✅ Setup complete!"
echo ""
echo "🚀 To run the app:"
echo "1. Set AWS profile (optional): export AWS_PROFILE=your-profile-name"
echo "2. Run: ./run_app.sh"
echo ""
echo "Or manually:"
echo "1. Activate environment: source healthcare_ai_env/bin/activate"
echo "2. Run Streamlit: streamlit run healthcare_app.py"
echo ""
echo "🔧 Make sure you have AWS credentials configured:"
echo "   aws configure --profile your-profile-name"
