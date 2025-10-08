#!/usr/bin/env python
# coding: utf-8

"""
PHASE 0: PACKAGE INSTALLATION
Install required packages for Healthcare AI Agent
"""

import subprocess
import sys

def install_packages():
    """Install required packages"""
    packages = [
        'ddgs',
        'smolagents', 
        'transformers',
        'torch',
        'boto3',
        'opensearch-py',
        'requests-aws4auth',
        'sagemaker',
        'numpy',
        'streamlit'
    ]
    
    print("🔧 Installing required packages...")
    
    for package in packages:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✅ {package} installed successfully")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install {package}: {e}")
    
    print("✅ Phase 0: Package Installation completed")

if __name__ == "__main__":
    install_packages()
