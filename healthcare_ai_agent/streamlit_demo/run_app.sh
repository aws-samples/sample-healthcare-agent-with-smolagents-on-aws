#!/bin/bash

# Healthcare AI Streamlit App Runner
echo "🏥 Starting Healthcare AI Streamlit App..."

# Check if AWS_PROFILE is set, otherwise use default
if [ -z "$AWS_PROFILE" ]; then
    export AWS_PROFILE=default
    echo "🔑 Using AWS profile: default (set AWS_PROFILE environment variable to use a different profile)"
else
    echo "🔑 Using AWS profile: $AWS_PROFILE"
fi

# Verify AWS credentials are configured
echo "🔍 Verifying AWS credentials..."
aws sts get-caller-identity --profile "$AWS_PROFILE" > /dev/null 2>&1
if [ $? -ne 0 ]; then
    echo "⚠️ AWS credentials not found or invalid for profile: $AWS_PROFILE"
    echo "Please configure AWS credentials:"
    echo "  aws configure --profile $AWS_PROFILE"
    exit 1
fi

# Check if virtual environment exists
if [ ! -d "healthcare_ai_env" ]; then
    echo "📦 Virtual environment not found. Setting up..."
    ./setup_venv.sh
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source healthcare_ai_env/bin/activate

# Check if requirements are installed
echo "📚 Checking requirements..."
pip install -r requirements.txt --quiet

# Run Streamlit app with AWS profile explicitly set
echo "🚀 Launching Streamlit app with AWS profile: $AWS_PROFILE..."
AWS_PROFILE="$AWS_PROFILE" streamlit run healthcare_app.py
