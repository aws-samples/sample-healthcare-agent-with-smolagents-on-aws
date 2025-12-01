###### PHASE 1: IMPORTS AND ENVIRONMENT CONFIGURATION

import boto3
import sagemaker
from sagemaker.huggingface import HuggingFaceModel
import json
import os
import time
import subprocess
import threading
from pathlib import Path
from transformers import pipeline
import numpy as np
from opensearchpy import OpenSearch, RequestsHttpConnection
from requests_aws4auth import AWS4Auth

# Environment Configuration with Defaults
AWS_REGION = os.getenv('AWS_REGION', 'us-west-2')
ECS_CLUSTER_NAME = os.getenv('ECS_CLUSTER_NAME', 'healthcare-agent-cluster')
HEALTHCARE_SERVICE_NAME = os.getenv('HEALTHCARE_SERVICE_NAME', 'healthcare-agent-service')
CONTAINERIZED_SERVICE_NAME = os.getenv('CONTAINERIZED_SERVICE_NAME', 'containerized-server-service')

# OpenSearch Configuration
OPENSEARCH_DOMAIN = os.getenv('OPENSEARCH_DOMAIN', 'healthcare-vector-store')
OPENSEARCH_INDEX = os.getenv('OPENSEARCH_INDEX', 'medical-knowledge')

# Model Configuration - UPDATED TO USE FINE-TUNED QA MODEL
SAGEMAKER_MODEL_ID = os.getenv('SAGEMAKER_MODEL_ID', 'sultan/BioM-ELECTRA-Large-SQuAD2')  # Fine-tuned QA model
BEDROCK_MODEL_ID = os.getenv('BEDROCK_MODEL_ID', 'anthropic.claude-3-5-sonnet-20241022-v2:0')
CONTAINERIZED_MODEL_ID = os.getenv('CONTAINERIZED_MODEL_ID', 'sultan/BioM-ELECTRA-Large-SQuAD2')  # Same fine-tuned QA model
SAGEMAKER_ENDPOINT_NAME = os.getenv('SAGEMAKER_ENDPOINT_NAME', 'healthcare-qa-endpoint-1')  # New QA endpoint

# Container Configuration
HEALTHCARE_AGENT_IMAGE = os.getenv('HEALTHCARE_AGENT_IMAGE', 'healthcare-agent:latest')
CONTAINERIZED_SERVER_IMAGE = os.getenv('CONTAINERIZED_SERVER_IMAGE', 'containerized-server:latest')
ECR_REPOSITORY_URI = os.getenv('ECR_REPOSITORY_URI', '123456789012.dkr.ecr.us-west-2.amazonaws.com')

# Set up AWS session
boto_session = boto3.Session(region_name=AWS_REGION)
sagemaker_session = sagemaker.Session(boto_session=boto_session)

# Get SageMaker execution role
try:
    role = sagemaker.get_execution_role()
except:
    role = os.getenv('SAGEMAKER_EXECUTION_ROLE', f"arn:aws:iam::{boto3.client('sts').get_caller_identity()['Account']}:role/SageMakerExecutionRole")

print("🚀 Phase 1: Environment Configuration loaded")
print(f"📍 Region: {AWS_REGION}")
print(f"🔑 IAM Role: {role}")
print(f"🐳 Cluster: {ECS_CLUSTER_NAME}")
print(f"🔍 OpenSearch Domain: {OPENSEARCH_DOMAIN}")
print(f"🏥 SageMaker Model: {SAGEMAKER_MODEL_ID}")
print(f"🧠 Bedrock Model: {BEDROCK_MODEL_ID}")
print(f"🔧 Containerized Model: {CONTAINERIZED_MODEL_ID}")

# Import SmoLAgents
from smolagents import CodeAgent, DuckDuckGoSearchTool, AmazonBedrockServerModel
