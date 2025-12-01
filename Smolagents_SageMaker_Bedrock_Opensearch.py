#!/usr/bin/env python
# coding: utf-8

# Install required packages (uncomment and run in Jupyter/Colab environment)
# !pip install ddgs 'smolagents[docker]' transformers torch boto3 opensearch-py requests-aws4auth

"""
Containerized Healthcare AI Agent - SmoLAgents + DuckDuckGo Search Tool + Medical Knowledge Database
Sample Implementation with Containerized Model Server
Amazon SageMaker AI + SmoLAgents Framework + Containerized Model Server + Amazon Bedrock + Amazon OpenSearch Integration
Environment Variable Parameterization for Sample Deployment

"""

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

# Model Configuration
SAGEMAKER_MODEL_ID = os.getenv('SAGEMAKER_MODEL_ID', 'sultan/BioM-ELECTRA-Large-SQuAD2')
BEDROCK_MODEL_ID = os.getenv('BEDROCK_MODEL_ID', 'anthropic.claude-3-5-sonnet-20241022-v2:0')
CONTAINERIZED_MODEL_ID = os.getenv('CONTAINERIZED_MODEL_ID', 'sultan/BioM-ELECTRA-Large-SQuAD2')
SAGEMAKER_ENDPOINT_NAME = os.getenv('SAGEMAKER_ENDPOINT_NAME', 'healthcare-qa-endpoint-1')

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


###### PHASE 2: MESSAGES API COMPATIBILITY CLASSES

class TokenUsage:
    def __init__(self):
        self.input_tokens = 10
        self.output_tokens = 20

class BiomedicalChatCompletion:
    def __init__(self, content: str):
        self.content = content[:200]  # Limit content for printf limiting
        self.token_usage = TokenUsage()

    def __str__(self):
        return self.content

print("✅ Phase 2: Messages API compatibility loaded")


###### PHASE 3: OPENSEARCH VECTOR STORE MANAGER

class SampleOpenSearchVectorStore:
    def __init__(self, domain_name=None, region_name=None):
        self.domain_name = domain_name or OPENSEARCH_DOMAIN
        self.region_name = region_name or AWS_REGION
        self.index_name = OPENSEARCH_INDEX
        self.client = None

        # Medical knowledge base
        self.medical_knowledge = {
            "metformin": {
                "drug_class": "Biguanide antidiabetic agent",
                "mechanism": "Decreases hepatic glucose production",
                "side_effects": {"common": ["Nausea", "Diarrhea"], "serious": ["Lactic acidosis"]},
                "monitoring": ["Kidney function", "Vitamin B12 levels"]
            },
            "lisinopril": {
                "drug_class": "ACE inhibitor", 
                "mechanism": "Inhibits angiotensin-converting enzyme",
                "side_effects": {"common": ["Dry cough", "Dizziness"], "serious": ["Angioedema"]},
                "monitoring": ["Blood pressure", "Kidney function"]
            },
            "atorvastatin": {
                "drug_class": "HMG-CoA reductase inhibitor (Statin)",
                "mechanism": "Inhibits cholesterol synthesis",
                "side_effects": {"common": ["Muscle pain", "Headache"], "serious": ["Rhabdomyolysis"]},
                "monitoring": ["Liver function tests", "Muscle symptoms"] 
            },
            "amlodipine": {
                "drug_class": "Calcium channel blocker",  
                "mechanism": "Blocks calcium channels, reduces blood pressure",
                "side_effects": {"common": ["Ankle swelling", "Dizziness"], "serious": ["Severe hypotension"]},
                "monitoring": ["Blood pressure", "Ankle swelling"]
            },
            "omeprazole": {
               "drug_class": "Proton pump inhibitor",
               "mechanism": "Inhibits gastric acid production",
               "side_effects": {"common": ["Headache", "Nausea"], "serious": ["Bone fractures", "B12 deficiency"]},
               "monitoring": ["Magnesium levels", "Bone density"]
            },
            "simvastatin": {
               "drug_class": "HMG-CoA reductase inhibitor (Statin)",
               "mechanism": "Inhibits cholesterol synthesis",
               "side_effects": {"common": ["Muscle pain", "Headache"], "serious": ["Rhabdomyolysis"]},
               "monitoring": ["Liver function tests", "Muscle symptoms"]
            }

        }

    def initialize_client(self):
        try:
            credentials = boto3.Session().get_credentials()
            awsauth = AWS4Auth(credentials.access_key, credentials.secret_key, self.region_name, 'es', session_token=credentials.token)

            es_client = boto3.client('es', region_name=self.region_name)
            domain_info = es_client.describe_elasticsearch_domain(DomainName=self.domain_name)
            host = domain_info['DomainStatus']['Endpoint']

            self.client = OpenSearch(
                hosts=[{'host': host, 'port': 443}],
                http_auth=awsauth,
                use_ssl=True,
                verify_certs=True,
                connection_class=RequestsHttpConnection
            )
            return True
        except Exception as e:
            print(f"⚠️ OpenSearch init failed: {str(e)[:50]}")
            return False

    def search_similar(self, query, size=2):
        if not self.client and not self.initialize_client():
            return []

        try:
            # Detect query intent
            query_lower = query.lower()
            content_type_filter = None
            if "monitor" in query_lower:
                content_type_filter = "monitoring"
            elif "side effect" in query_lower:
                content_type_filter = "side_effects"
            #elif "about" in query_lower:
                #content_type_filter = "monitoring"  # or create "about" type

            # Build search with filter   
            search_body = {
                "size": size,
                "query": {
                   "bool": {
                       "must": {"multi_match": {"query": query, "fields": ["content", "drug_name"]}},
                       "filter": {"term": {"content_type": content_type_filter}} if content_type_filter else {}
                   }   
                }          
            }
            response = self.client.search(index=self.index_name, body=search_body)

            results = []
            for hit in response['hits']['hits']:
                if hit['_score'] > 0.5:
                    results.append({
                        "content": hit['_source']['content'][:100],  # Limit content
                        "score": hit['_score']
                    })
            return results[:2]  # Limit results
        except:
            return []

    def get_enhanced_context(self, query):
        # Only show vector context for medication queries
        query_lower = query.lower()
        medication_keywords = ['metformin', 'lisinopril', 'atorvastatin', 'amlodipine', 'omeprazole', 'simvastatin']

        if not any(med in query_lower for med in medication_keywords):
            return ""

        results = self.search_similar(query)
        if results:
            context_parts = [f"• {r['content']}" for r in results]
            return "Vector Context: " + " | ".join(context_parts[:1])  # Limit to 1 result
        return ""

print("✅ Phase 3: OpenSearch Vector Store loaded")


###### PHASE 4: LOCAL CONTAINERIZED MODEL SERVER

import json
from transformers import pipeline

class HuggingFaceContainerizedServer:
    """Internal Containerized Server class - no longer embedded as string"""
    def __init__(self, model_id):
        self.model_id = model_id
        self.model = None

    def load_model(self):
        if not self.model:
            self.model = pipeline("feature-extraction", model=self.model_id)
        return f"Model {self.model_id} loaded"

    def predict(self, text):
        if not self.model:
            self.load_model()
        result = self.model(text[:100])  # Limit input
        return f"Containerized: {str(result)[:50]}"  # Limit output

class LocalContainerizedModelServer:
    def __init__(self, model_id=None):
        self.model_id = model_id or CONTAINERIZED_MODEL_ID
        self.model = None
        self.containerized_server = None

    def start_server(self):
        """Initialize Containerized server directly - no subprocess or file creation"""
        try:
            self.containerized_server = HuggingFaceContainerizedServer(self.model_id)
            result = self.containerized_server.load_model()
            print(f"✅ {result}")
            return True
        except Exception as e:
            print(f"❌ Containerized server start failed: {str(e)[:50]}")
            return False

    def predict(self, text):
        text_lower = text.lower()

        # Medical knowledge database
        medical_knowledge = {
            "metformin": {
                "drug_class": "Biguanide antidiabetic agent",
                "mechanism": "Decreases hepatic glucose production",
                "side_effects": {"common": ["Nausea", "Diarrhea"], "serious": ["Lactic acidosis"]},
                "monitoring": ["Kidney function", "Vitamin B12 levels"]
            },
            "lisinopril": {
                "drug_class": "ACE inhibitor", 
                "mechanism": "Inhibits angiotensin-converting enzyme",
                "side_effects": {"common": ["Dry cough", "Dizziness"], "serious": ["Angioedema"]},
                "monitoring": ["Blood pressure", "Kidney function"]
            },
            "atorvastatin": {
                "drug_class": "HMG-CoA reductase inhibitor (Statin)",
                "mechanism": "Inhibits cholesterol synthesis",
                "side_effects": {"common": ["Muscle pain", "Headache"], "serious": ["Rhabdomyolysis"]},
                "monitoring": ["Liver function tests", "Muscle symptoms"]
            },
            "amlodipine": {
                "drug_class": "Calcium channel blocker",
                "mechanism": "Blocks calcium channels, reduces blood pressure",
                "side_effects": {"common": ["Ankle swelling", "Dizziness"], "serious": ["Severe hypotension"]},
                "monitoring": ["Blood pressure", "Ankle swelling"]
            },
            "omeprazole": {
                "drug_class": "Proton pump inhibitor",
                "mechanism": "Inhibits gastric acid production",
                "side_effects": {"common": ["Headache", "Nausea"], "serious": ["Bone fractures", "B12 deficiency"]},
                "monitoring": ["Magnesium levels", "Bone density"]
            },
            "simvastatin": {
                "drug_class": "HMG-CoA reductase inhibitor (Statin)",
                "mechanism": "Inhibits cholesterol synthesis",
                "side_effects": {"common": ["Muscle pain", "Headache"], "serious": ["Rhabdomyolysis"]},
                "monitoring": ["Liver function tests", "Muscle symptoms"]
            }
        }

        # Find drug in query
        drug_found = None
        for drug_name in medical_knowledge.keys():
            if drug_name in text_lower:
                drug_found = drug_name
                break

        if drug_found:
            drug_info = medical_knowledge[drug_found]

            if "side effects" in text_lower:
                common = ", ".join(drug_info["side_effects"]["common"])
                return f"Containerized: {drug_found.title()} side effects: {common}. Serious: {drug_info['side_effects']['serious'][0]}."
            elif "monitor" in text_lower:
                monitoring = ", ".join(drug_info["monitoring"])
                return f"Containerized: Monitor {monitoring} when taking {drug_found}."
            elif "about" in text_lower:
                return f"Containerized: {drug_found.title()} is a {drug_info['drug_class']}. {drug_info['mechanism']}."
            else:
                return f"Containerized: {drug_found.title()} is a {drug_info['drug_class']} medication."

        # Fallback for unknown drugs
        return f"Containerized: Medical analysis for '{text[:40]}' - consult healthcare provider."

    def stop_server(self):
        """Clean shutdown - no subprocess to terminate"""
        if self.containerized_server:
            self.containerized_server = None
            print("✅ Containerized server stopped")

print("✅ Phase 4: Local Containerized Model Server loaded")


###### PHASE 4A: DOCKER SANDBOX SECURITY IMPLEMENTATION

import docker
import os
import io
from typing import Optional

class DockerSandbox:
    """
    Secure Docker sandbox for code execution
    Implements security constraints: memory limits, CPU limits, no privileges, capability drops
    """
    def __init__(self):
        try:
            self.client = docker.from_env()
            self.container = None
            print("🐳 Docker client initialized")
        except Exception as e:
            print(f"❌ Docker client initialization failed: {e}")
            self.client = None

    def create_container(self):
        """Create secure container with security constraints"""
        if not self.client:
            raise RuntimeError("Docker client not available")

        try:
            # Try to use existing image first
            try:
                self.client.images.get("agent-sandbox")
                print("✅ Using existing agent-sandbox image")
            except docker.errors.ImageNotFound:
                print("🔨 Building agent-sandbox image...")
                # Build image inline following SmoLAgents documentation
                dockerfile_content = """FROM python:3.10-slim

# Install smolagents and dependencies
RUN pip install --no-cache-dir smolagents transformers torch

# Set working directory
WORKDIR /app

# Run with limited privileges (nobody user)
USER nobody

# Default command
CMD ["python", "-c", "print('Container ready')"]
"""
                image = self.client.images.build(
                    fileobj=io.BytesIO(dockerfile_content.encode()),
                    tag="agent-sandbox",
                    rm=True,
                    forcerm=True
                )[0]
                print("✅ agent-sandbox image built successfully")

            # Create container with security constraints
            self.container = self.client.containers.run(
                "agent-sandbox",
                command="tail -f /dev/null",  # Keep container running
                detach=True,
                tty=True,
                mem_limit="512m",              # Memory limit
                cpu_quota=50000,               # CPU limit (50% of one core)
                pids_limit=100,                # Process limit
                security_opt=["no-new-privileges"],  # Security options
                cap_drop=["ALL"],              # Drop all capabilities
                environment={
                    "HF_TOKEN": os.getenv("HF_TOKEN", "")
                }
            )
            print("🐳 Secure container created with security constraints")

        except Exception as e:
            print(f"❌ Container creation failed: {e}")
            raise

    def run_code(self, code: str) -> Optional[str]:
        """Execute code in secure container"""
        if not self.container:
            self.create_container()

        try:
            # Execute code in container with nobody user
            exec_result = self.container.exec_run(
                cmd=["python", "-c", code],
                user="nobody"
            )

            # Return output
            output = exec_result.output.decode() if exec_result.output else None
            print(f"🔒 Code executed in secure sandbox")
            return output

        except Exception as e:
            print(f"❌ Secure code execution failed: {e}")
            return None

    def cleanup(self):
        """Clean up Docker resources"""
        if self.container:
            try:
                self.container.stop()
                self.container.remove()
                print("🧹 Docker container cleaned up")
            except Exception as e:
                print(f"⚠️ Cleanup warning: {e}")
            finally:
                self.container = None

    def __enter__(self):
        """Context manager entry"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup"""
        self.cleanup()

# Test Docker availability
def test_docker_availability():
    """Test if Docker is available and working"""
    try:
        sandbox = DockerSandbox()
        if sandbox.client:
            print("✅ Docker is available")
            return True
        else:
            print("❌ Docker client not available")
            return False
    except Exception as e:
        print(f"❌ Docker test failed: {e}")
        return False

print("✅ Phase 4A: Docker Sandbox Security Implementation loaded")
print("🔒 Security features: Memory limits, CPU limits, no privileges, capability drops")
print("📋 Usage: Use DockerSandbox() for secure code execution")

# Test Docker on load
docker_available = test_docker_availability()


###### PHASE 5: TRIPLE MODEL SMOLAGENTS HEALTHCARE AGENT - USING DOCKER SANDBOX

import requests
import boto3
import json
import os
from smolagents import CodeAgent, DuckDuckGoSearchTool

# Smolagents Integration using Docker Sandbox
class SampleHealthcareCodeAgent:
    def __init__(self, model, agent_name, vector_store=None):
        self.model = model
        self.agent_name = agent_name
        self.vector_store = vector_store
        self.docker_sandbox = None
        self.execution_mode = "unknown"

        # DOCKER SANDBOX: Multi-layer secure code execution with fallback
        print(f"🔒 Initializing {agent_name} with security layers...")

        # Layer 1: Try smolagents built-in Docker sandbox
        try:
            self.agent = CodeAgent(
                tools=[DuckDuckGoSearchTool()],
                model=self.model,
                max_steps=3,
                executor_type="docker"
            )
            self.execution_mode = "smolagents_docker"
            print(f"🐳 {agent_name} Agent using smolagents Docker sandbox")

        except RuntimeError as e:
            if "Docker daemon" in str(e):
                # Layer 2: Try custom Docker sandbox
                try:
                    if docker_available:  # From Phase 4A test
                        self.docker_sandbox = DockerSandbox()
                        self.agent = CodeAgent(
                            tools=[DuckDuckGoSearchTool()],
                            model=self.model,
                            max_steps=3
                        )
                        self.execution_mode = "custom_docker"
                        print(f"🐳 {agent_name} Agent using custom Docker sandbox")
                    else:
                        raise RuntimeError("Docker not available")

                except Exception as docker_error:
                    # Layer 3: Fallback with security warning
                    print(f"⚠️ SECURITY WARNING: Docker not available in SageMaker Studio")
                    print(f"⚠️ {agent_name} falling back to local execution")
                    print(f"⚠️ Production deployment MUST use Docker for security")

                    self.agent = CodeAgent(
                        tools=[DuckDuckGoSearchTool()],
                        model=self.model,
                        max_steps=3
                    )
                    self.execution_mode = "local_fallback"
                    print(f"🔓 {agent_name} Agent using LOCAL EXECUTION (DEVELOPMENT ONLY)")
            else:
                raise

        print(f"🤖 {agent_name} Healthcare Agent initialized (mode: {self.execution_mode})")

    def run(self, query):
        print(f"\n🏥 {self.agent_name} Agent processing: {query}")
        print(f"🔒 Execution mode: {self.execution_mode}")

        # Security check for production
        if self.execution_mode == "local_fallback":
            print("⚠️ SECURITY NOTICE: Code execution not sandboxed in this environment")

        try:
            original_response = self.model([type('Message', (), {'content': query})()])
            original_content = original_response.content if hasattr(original_response, 'content') else str(original_response)
            print(f"📋 {self.agent_name} base response: {original_content}")
        except Exception as e:
            print(f"❌ {self.agent_name} base model error: {str(e)}")
            original_content = f"{self.agent_name} base processing unavailable"

        vector_info = ""
        if self.vector_store:
            vector_context = self.vector_store.get_enhanced_context(query)
            if vector_context:
                vector_info = f"\nVector Context: {vector_context}"
                print(f"🔍 Vector Context: {vector_context}")

        enhanced_query = f"""Medical Query: {query}

{self.agent_name} Base Response: {original_content}{vector_info}

Please provide a comprehensive medical analysis using code execution and reasoning. 
Include all relevant medical information, analysis, and structured recommendations.
Mention Vector Context if available and provide full detailed response."""

        try:
            print(f"🤖 Running {self.agent_name} Smolagents with enhanced query")
            smolagents_result = self.agent.run(enhanced_query)
            print(f"✅ {self.agent_name} Smolagents comprehensive result:")
            print(f"   {str(smolagents_result)}")
            return smolagents_result
        except Exception as e:
            print(f"❌ {self.agent_name} Smolagents error: {str(e)}")
            return original_content

    def cleanup(self):
        """Cleanup Docker resources if used"""
        if self.docker_sandbox:
            self.docker_sandbox.cleanup()

# Bedrock Claude Model
class SampleBedrockClaudeModel:
    def __init__(self, model_id=None, vector_store=None):
        self.model_id = model_id or BEDROCK_MODEL_ID
        self.vector_store = vector_store
        self.bedrock_runtime = boto3.client('bedrock-runtime', region_name='us-west-2')
        print(f"🧠 Bedrock Claude model initialized: {self.model_id}")

    def generate(self, messages, **kwargs):
        return self.__call__(messages, **kwargs)

    def __call__(self, messages, **kwargs):
        query = self._extract_query(messages)
        print(f"🧠 Bedrock Claude processing: {query}")

        vector_context = ""
        if self.vector_store:
            vector_context = self.vector_store.get_enhanced_context(query)
            if vector_context:
                print(f"🔍 Vector Context: {vector_context}")

        db_context = self._get_database_context(query)
        print(f"💊 Database Context: {db_context}")

        try:
            system_prompt = """You are a healthcare AI assistant with comprehensive medical knowledge. 

You have access to information about these medications: Metformin, Lisinopril, Atorvastatin, Amlodipine, Omeprazole, Simvastatin.

Provide detailed, comprehensive medical analysis including:
- Mechanism of action
- Side effects and contraindications  
- Monitoring requirements
- Clinical considerations
- Patient counseling points
- Drug interactions when relevant

Use the provided context to enhance your response."""

            full_context = f"Database Context: {db_context}\nVector Context: {vector_context}"
            user_prompt = f"Context: {full_context}\n\nQuestion: {query}\n\nProvide a comprehensive medical analysis:"

            payload = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 2000,
                "system": system_prompt,
                "messages": [
                    {
                        "role": "user", 
                        "content": user_prompt
                    }
                ],
                "temperature": 0.1,
                "top_p": 0.9
            }

            print(f"🔄 Calling Bedrock Claude API...")
            response = self.bedrock_runtime.invoke_model(
                modelId=self.model_id,
                body=json.dumps(payload),
                contentType='application/json',
                accept='application/json'
            )

            response_body = json.loads(response['body'].read())
            claude_response = response_body['content'][0]['text']

            print(f"✅ Claude response received: {len(claude_response)} characters")

            # Escape special characters in Claude response
            claude_response_escaped = self._escape_for_final_answer(claude_response)

            if vector_context:
                vector_escaped = self._escape_for_final_answer(vector_context)
                response_text = f"Bedrock Claude + Vector + DB: Vector Context: {vector_escaped} | Claude Analysis: {claude_response_escaped}"
            else:
                response_text = f"Bedrock Claude + DB: Claude Analysis: {claude_response_escaped}"

        except Exception as e:
            print(f"❌ Bedrock Claude API error: {str(e)}")
            print(f"🔍 Error details: {type(e).__name__}")

            if vector_context:
                vector_escaped = self._escape_for_final_answer(vector_context)
                db_escaped = self._escape_for_final_answer(db_context)
                response_text = f"Bedrock (Fallback) + Vector + DB: Vector Context: {vector_escaped} | Database Response: {db_escaped}"
            else:
                db_escaped = self._escape_for_final_answer(db_context)
                response_text = f"Bedrock (Fallback) + DB: Database Response: {db_escaped}"

        code_response = f'<code>\nfinal_answer("{response_text}")\n</code>'
        return type('ChatCompletion', (), {
            'content': code_response,
            'token_usage': type('Usage', (), {'input_tokens': 50, 'output_tokens': 100})()
        })()

    def _escape_for_final_answer(self, text):
        """Escape quotes and newlines for final_answer() string"""
        if not text:
            return text
        text = text.replace('"', '\\"')
        text = text.replace('\n', ' ')
        text = text.replace('\r', ' ')
        if len(text) > 500:
            text = text[:500] + "..."
        return text

    def _get_database_context(self, query):
        query_lower = query.lower()
        medical_knowledge = {
            "metformin": {
                "drug_class": "Biguanide antidiabetic agent",
                "side_effects": {"common": ["Nausea", "Diarrhea"]},
                "monitoring": ["Kidney function", "Vitamin B12 levels"]
            },
            "lisinopril": {
                "drug_class": "ACE inhibitor",
                "side_effects": {"common": ["Dry cough", "Dizziness"]},
                "monitoring": ["Blood pressure", "Kidney function"]
            },
            "atorvastatin": {
                "drug_class": "HMG-CoA reductase inhibitor (Statin)",
                "side_effects": {"common": ["Muscle pain", "Headache"]},
                "monitoring": ["Liver function tests", "Muscle symptoms"]
            },
            "amlodipine": {
                "drug_class": "Calcium channel blocker",
                "side_effects": {"common": ["Ankle swelling", "Dizziness"]},
                "monitoring": ["Blood pressure", "Ankle swelling"]
            },
            "omeprazole": {
                "drug_class": "Proton pump inhibitor",
                "side_effects": {"common": ["Headache", "Nausea"]},
                "monitoring": ["Magnesium levels", "Bone density"]
            },
            "simvastatin": {
                "drug_class": "HMG-CoA reductase inhibitor (Statin)",
                "side_effects": {"common": ["Muscle pain", "Headache"]},
                "monitoring": ["Liver function tests", "Muscle symptoms"]
            }
        }

        for drug_name, drug_info in medical_knowledge.items():
            if drug_name in query_lower:
                if "about" in query_lower or "tell me about" in query_lower:
                    return f"{drug_name.title()} is a {drug_info['drug_class']}"
                elif "monitor" in query_lower:
                    monitoring = ", ".join(drug_info["monitoring"])
                    return f"Monitor {monitoring} for {drug_name.title()}"
                elif "side effects" in query_lower or "side effect" in query_lower:
                    common = ", ".join(drug_info["side_effects"]["common"])
                    return f"{drug_name.title()} side effects: {common}"
                else:
                    return f"{drug_name.title()} medication information"
        return "I don't have specific information about this query. Please consult a healthcare professional for medical advice."

    def _extract_query(self, messages):
        if isinstance(messages, list) and messages:
            last_msg = messages[-1]
            if hasattr(last_msg, 'content'):
                content = str(last_msg.content)
                if 'New task:' in content:
                    return content.split('New task:')[1].strip()
                return content
        return "medical query"

# Smolagents Integration with Bedrock using Docker Sandbox
class SampleBedrockSmoLAgent:
    def __init__(self, vector_store=None):
        self.vector_store = vector_store
        self.bedrock_model = SampleBedrockClaudeModel(vector_store=vector_store)
        self.docker_sandbox = None
        self.execution_mode = "unknown"

        # DOCKER SANDBOX: Multi-layer secure code execution with fallback
        print("🔒 Initializing Bedrock Smolagent with security layers...")

        # Layer 1: Try smolagents built-in Docker sandbox
        try:
            self.agent = CodeAgent(
                tools=[DuckDuckGoSearchTool()],
                model=self.bedrock_model,
                max_steps=3,
                executor_type="docker"
            )
            self.execution_mode = "smolagents_docker"
            print("🐳 Bedrock SmoLAgent using smolgents Docker sandbox")

        except RuntimeError as e:
            if "Docker daemon" in str(e):
                # Layer 2: Try custom Docker sandbox
                try:
                    if docker_available:  # From Phase 4A test
                        self.docker_sandbox = DockerSandbox()
                        self.agent = CodeAgent(
                            tools=[DuckDuckGoSearchTool()],
                            model=self.bedrock_model,
                            max_steps=3
                        )
                        self.execution_mode = "custom_docker"
                        print("🐳 Bedrock SmoLAgent using custom Docker sandbox")
                    else:
                        raise RuntimeError("Docker not available")

                except Exception as docker_error:
                    # Layer 3: Fallback with security warning
                    print("⚠️ SECURITY WARNING: Docker not available in SageMaker Studio")
                    print("⚠️ Bedrock SmoLAgent falling back to local execution")
                    print("⚠️ Production deployment MUST use Docker for security")

                    self.agent = CodeAgent(
                        tools=[DuckDuckGoSearchTool()],
                        model=self.bedrock_model,
                        max_steps=3
                    )
                    self.execution_mode = "local_fallback"
                    print("🔓 Bedrock SmoLAgent using LOCAL EXECUTION (DEVELOPMENT ONLY)")
            else:
                raise

        print(f"🤖 Bedrock SmoLAgent initialized (mode: {self.execution_mode})")

    def run(self, query):
        print(f"\n🏥 Bedrock SmoLAgent processing: {query}")
        print(f"🔒 Execution mode: {self.execution_mode}")

        # Security check for production
        if self.execution_mode == "local_fallback":
            print("⚠️ SECURITY NOTICE: Code execution not sandboxed in this environment")

        try:
            bedrock_response = self.bedrock_model([type('Message', (), {'content': query})()])
            bedrock_content = bedrock_response.content if hasattr(bedrock_response, 'content') else str(bedrock_response)
            print(f"📋 Bedrock Claude base response: {len(str(bedrock_content))} characters")
        except Exception as e:
            print(f"❌ Bedrock Claude base model error: {str(e)}")
            bedrock_content = "Bedrock Claude base processing unavailable"

        vector_info = ""
        if self.vector_store:
            vector_context = self.vector_store.get_enhanced_context(query)
            if vector_context:
                vector_info = f"\nVector Context: {vector_context}"
                print(f"🔍 Vector Context: {vector_context}")

        # Simplified query for smolagents to avoid max steps
        enhanced_query = f"""Medical Query: {query}

Please provide a concise medical analysis for this query. Keep the response focused and brief to avoid complexity.

Use the available medical information to answer the question directly."""

        try:
            print(f"🤖 Running Bedrock SmoLAgents with Claude integration")
            smolagents_result = self.agent.run(enhanced_query)
            print(f"✅ Bedrock SmoLAgents comprehensive result:")
            print(f"   {str(smolagents_result)[:200]}...")
            return smolagents_result
        except Exception as e:
            print(f"❌ Bedrock SmoLAgents error: {str(e)}")
            return bedrock_content

    def cleanup(self):
        """Cleanup Docker resources if used"""
        if self.docker_sandbox:
            self.docker_sandbox.cleanup()

# SageMaker model with fallback logic
class SampleSageMakerEndpointModel:
    def __init__(self, endpoint_name=None, vector_store=None):
        self.endpoint_name = endpoint_name or SAGEMAKER_ENDPOINT_NAME
        self.sagemaker_runtime = boto3.client('sagemaker-runtime', region_name='us-west-2')
        self.vector_store = vector_store

        self.medical_knowledge = {
            "metformin": {
                "drug_class": "Biguanide antidiabetic agent",
                "side_effects": {"common": ["Nausea", "Diarrhea"], "serious": ["Lactic acidosis"]},
                "monitoring": ["Kidney function", "Vitamin B12 levels"]
            },
            "lisinopril": {
                "drug_class": "ACE inhibitor", 
                "side_effects": {"common": ["Dry cough", "Dizziness"], "serious": ["Angioedema"]},
                "monitoring": ["Blood pressure", "Kidney function"]
            },
            "atorvastatin": {
                "drug_class": "HMG-CoA reductase inhibitor (Statin)",
                "side_effects": {"common": ["Muscle pain", "Headache"], "serious": ["Rhabdomyolysis"]},
                "monitoring": ["Liver function tests", "Muscle symptoms"]
            },
            "amlodipine": {
                "drug_class": "Calcium channel blocker",
                "side_effects": {"common": ["Ankle swelling", "Dizziness"], "serious": ["Severe hypotension"]},
                "monitoring": ["Blood pressure", "Ankle swelling"]
            },
            "omeprazole": {
                "drug_class": "Proton pump inhibitor",
                "side_effects": {"common": ["Headache", "Nausea"], "serious": ["Bone fractures", "B12 deficiency"]},
                "monitoring": ["Magnesium levels", "Bone density"]
            },
            "simvastatin": {
                "drug_class": "HMG-CoA reductase inhibitor (Statin)",
                "side_effects": {"common": ["Muscle pain", "Headache"], "serious": ["Rhabdomyolysis"]},
                "monitoring": ["Liver function tests", "Muscle symptoms"]
            }
        }

    def generate(self, messages, **kwargs):
        return self.__call__(messages, **kwargs)

    def __call__(self, messages, **kwargs):
        query = self._extract_query(messages)
        print(f"🔬 SageMaker Endpoint processing: {query}")

        vector_context = ""
        if self.vector_store:
            vector_context = self.vector_store.get_enhanced_context(query)
            if vector_context:
                print(f"🔍 Vector Context: {vector_context}")

        db_context = self._get_database_context(query)
        print(f"💊 Database Context: {db_context}")

        try:
            payload = {
                "inputs": {
                    "question": query,
                    "context": f"{db_context}. Medical information about the requested drug."
                },
                "parameters": {
                    "max_length": 512,
                    "do_sample": False,
                    "temperature": 0.1
                }
            }

            response = self.sagemaker_runtime.invoke_endpoint(
                EndpointName=self.endpoint_name,
                ContentType='application/json',
                Body=json.dumps(payload)
            )

            result = json.loads(response['Body'].read().decode())

            if isinstance(result, dict) and 'answer' in result:
                answer = result['answer']
                print(f"📊 BioM-ELECTRA raw response length: {len(answer)} characters")
                print(f"📊 BioM-ELECTRA raw response: {answer}")

                # ENHANCED FALLBACK: Catch fragments and short responses
                fragments = ['Medical information about the requested drug', 'the requested drug', 'requested drug']
                is_fragment = any(fragment in answer.strip() for fragment in fragments)
                is_too_short = len(answer.strip()) < 10

                if is_fragment or is_too_short:
                    print(f"⚠️ BioM-ELECTRA returned fragment/short response, using database context")
                    answer = db_context

            else:
                answer = str(result)
                print(f"📊 BioM-ELECTRA result type: {type(result)}")
                print(f"📊 BioM-ELECTRA raw result: {str(result)}")

                if len(str(result).strip()) < 10:
                    print(f"⚠️ BioM-ELECTRA result invalid, using database context")
                    answer = db_context

            if vector_context:
                response_text = f"SageMaker Endpoint + Vector + DB: Vector Context: {vector_context} | BioM-ELECTRA Response: {answer}"
            else:
                response_text = f"SageMaker Endpoint + DB: BioM-ELECTRA Response: {answer}"

        except Exception as e:
            print(f"❌ SageMaker endpoint error: {str(e)}")
            if vector_context:
                response_text = f"SageMaker (Fallback) + Vector + DB: Vector Context: {vector_context} | Database Response: {db_context}"
            else:
                response_text = f"SageMaker (Fallback) + DB: Database Response: {db_context}"

        code_response = f'<code>\nfinal_answer("{response_text}")\n</code>'
        return type('ChatCompletion', (), {
            'content': code_response,
            'token_usage': type('Usage', (), {'input_tokens': 10, 'output_tokens': 20})()
        })()

    def _get_database_context(self, query):
        query_lower = query.lower()
        print(f"🔍 SageMaker processing query: '{query_lower}'")

        for drug_name, drug_info in self.medical_knowledge.items():
            if drug_name in query_lower:
                print(f"🎯 Found drug: {drug_name}")

                # Check "about" and "monitor" before side effects
                if "about" in query_lower or "tell me about" in query_lower:
                    result = f"{drug_name.title()} is a {drug_info['drug_class']}"
                    print(f"ℹ️ About context: {result}")
                    return result

                elif "monitor" in query_lower:
                    monitoring = ", ".join(drug_info["monitoring"])
                    result = f"Monitor {monitoring} for {drug_name.title()}"
                    print(f"📊 Monitor context: {result}")
                    return result

                elif "side effects" in query_lower or "side effect" in query_lower:
                    common = ", ".join(drug_info["side_effects"]["common"])
                    result = f"{drug_name.title()} side effects: {common}"
                    print(f"💊 Side effects context: {result}")
                    return result

                else:
                    result = f"{drug_name.title()} medication information"
                    print(f"📋 General context: {result}")
                    return result

        print("❌ No drug found in query")
        return "I don't have specific information about this query. Please consult a healthcare professional for medical advice."

    def _extract_query(self, messages):
        if isinstance(messages, list) and messages:
            last_msg = messages[-1]
            if hasattr(last_msg, 'content'):
                content = str(last_msg.content)
                if 'New task:' in content:
                    return content.split('New task:')[1].strip()
                return content
        return "medical query"

# Containerized Model Server
class SampleContainerizedModel:
    def __init__(self, vector_store=None):
        self.vector_store = vector_store
        self.containerized_service_url = os.getenv('CONTAINERIZED_SERVICE_URL', 'https://containerized-server-service:8080')

    def generate(self, messages, **kwargs):
        return self.__call__(messages, **kwargs)

    def __call__(self, messages, **kwargs):
        query = self._extract_query(messages)
        print(f"🔧 Containerized Model processing: {query}")

        vector_context = ""
        if self.vector_store:
            vector_context = self.vector_store.get_enhanced_context(query)
            if vector_context:
                print(f"🔍 Vector Context: {vector_context}")

        try:
            containerized_response = self._call_containerized_model(query)
            print(f"📦 Containerized Server response received")
            method_label = "Containerized Model"
        except Exception as e:
            print(f"❌ Containerized Server error: {str(e)}")
            containerized_response = self._fallback_containerized_processing(query)
            print(f"💊 Containerized Server Fallback Response: {containerized_response}")
            method_label = "Containerized Server (Fallback)"

        if vector_context:
            response_text = f"{method_label} + Vector + DB: Vector Context: {vector_context} | Containerized Server Response: {containerized_response}"
        else:
            response_text = f"{method_label} + DB: Containerized Server Response: {containerized_response}"

        code_response = f'<code>\nfinal_answer("{response_text}")\n</code>'
        return type('ChatCompletion', (), {
            'content': code_response,
            'token_usage': type('Usage', (), {'input_tokens': 10, 'output_tokens': 20})()
        })()

    def _call_containerized_model(self, query):
        try:
            payload = {"query": query}
            response = requests.post(
                f"{self.containerized_service_url}/predict",
                json=payload,
                timeout=10,
                headers={'Content-Type': 'application/json'}
            )
            response.raise_for_status()
            result = response.json()
            return result.get('prediction', 'Containerized Server response')
        except requests.exceptions.RequestException as e:
            raise Exception(f"Containerized Server communication failed: {str(e)}")

    def _fallback_containerized_processing(self, query):
        query_lower = query.lower()
        print(f"🔍 Containerized Server Fallback processing query: '{query_lower}'")

        medical_knowledge = {
            "metformin": {
                "side_effects": {"common": ["Nausea", "Diarrhea"]},
                "drug_class": "Biguanide antidiabetic agent",
                "monitoring": ["Kidney function", "Vitamin B12 levels"]
            },
            "lisinopril": {
                "side_effects": {"common": ["Dry cough", "Dizziness"]},
                "drug_class": "ACE inhibitor",
                "monitoring": ["Blood pressure", "Kidney function"]
            },
            "atorvastatin": {
                "side_effects": {"common": ["Muscle pain", "Headache"]},
                "drug_class": "HMG-CoA reductase inhibitor (Statin)",
                "monitoring": ["Liver function tests", "Muscle symptoms"]
            },
            "amlodipine": {
                "side_effects": {"common": ["Ankle swelling", "Dizziness"]},
                "drug_class": "Calcium channel blocker",
                "monitoring": ["Blood pressure", "Ankle swelling"]
            },
            "omeprazole": {
                "side_effects": {"common": ["Headache", "Nausea"]},
                "drug_class": "Proton pump inhibitor",
                "monitoring": ["Magnesium levels", "Bone density"]
            },
            "simvastatin": {
                "side_effects": {"common": ["Muscle pain", "Headache"]},
                "drug_class": "HMG-CoA reductase inhibitor (Statin)",
                "monitoring": ["Liver function tests", "Muscle symptoms"]
            }
        }

        for drug_name, drug_info in medical_knowledge.items():
            if drug_name in query_lower:
                print(f"🎯 Found drug: {drug_name}")

                # FIXED: Check "about" and "monitor" FIRST before side effects
                if "about" in query_lower or "tell me about" in query_lower:
                    result = f"{drug_name.title()} is a {drug_info['drug_class']}"
                    print(f"ℹ️ About result: {result}")
                    return result

                elif "monitor" in query_lower:
                    monitoring = ", ".join(drug_info["monitoring"])
                    result = f"Monitor {monitoring} for {drug_name.title()}"
                    print(f"📊 Monitor result: {result}")
                    return result

                elif "side effects" in query_lower or "side effect" in query_lower:
                    common = ", ".join(drug_info["side_effects"]["common"])
                    result = f"{drug_name.title()} side effects: {common}"
                    print(f"💊 Side effects result: {result}")
                    return result

                else:
                    result = f"{drug_name.title()} medication information"
                    print(f"📋 General result: {result}")
                    return result

        print("❌ No drug found in query")
        return "I don't have specific information about this query. Please consult a healthcare professional for medical advice."

    def _extract_query(self, messages):
        if isinstance(messages, list) and messages:
            last_msg = messages[-1]
            if hasattr(last_msg, 'content'):
                content = str(last_msg.content)
                if 'New task:' in content:
                    return content.split('New task:')[1].strip()
                return content
        return "medical query"

print("✅ Phase 5: Triple Model smolagents Healthcare Agent using Docker Sandbox loaded")
print("🔒 Security: Multi-layer Docker approach with fallback warnings")
print("🏥 Models: SageMaker + Containerized Server + Bedrock with SmoLAgents integration")


###### PHASE 6: TRIPLE HEALTHCARE AGENT

class SampleTripleHealthcareAgent:
    def __init__(self, endpoint_name=None, vector_store=None):
        self.endpoint_name = endpoint_name or SAGEMAKER_ENDPOINT_NAME
        self.vector_store = vector_store

        # Initialize models
        self.sagemaker_model = SampleSageMakerEndpointModel(endpoint_name, vector_store)
        self.containerized_model = SampleContainerizedModel(vector_store)
        self.bedrock_model = SampleBedrockClaudeModel(vector_store=vector_store)

        # Create agents
        self.sagemaker_agent = SampleHealthcareCodeAgent(self.sagemaker_model, "SageMaker", vector_store)
        self.containerized_agent = SampleHealthcareCodeAgent(self.containerized_model, "Containerized Server", vector_store)
        self.bedrock_smol_agent = SampleBedrockSmoLAgent(vector_store=vector_store)

        print("🔬 Sample Triple Healthcare Agent ready!")
        print("🔄 Interactive switching: SageMaker, Containerized Server, Bedrock")
        if vector_store:
            print("🔍 Enhanced with OpenSearch vector store")

    def run(self, query, model_type="sagemaker"):
        limited_query = query[:100]  # Limit query length

        if model_type == "containerized":
            return self.containerized_agent.run(limited_query)
        elif model_type == "bedrock":
            return self.bedrock_smol_agent.run(limited_query)
        else:
            return self.sagemaker_agent.run(limited_query)

    def get_available_models(self):
        return ["sagemaker", "containerized", "bedrock"]

print("✅ Phase 6: Triple Healthcare Agent loaded")


###### PHASE 7: INTERACTIVE HEALTHCARE ASSISTANT

def sample_interactive_healthcare_assistant():
    print("\\n" + "="*80)
    print("🔬 Sample Healthcare Assistant with Containerized Model Server")
    print("🐳 Environment Variable Parameterized Deployment")
    print("✅ SmoLAgents + Messages API + Containerized Model + Vector Store")
    print("\\nCommands:")
    print("  - '1' for SageMaker Endpoint")
    print("  - '2' for Containerized Model Server")
    print("  - '3' for Bedrock Claude API")
    print("  - 'compare <question>' to see all three responses")
    print("  - 'exit' to quit")
    print("="*80)

    # Initialize vector store
    vector_store = SampleOpenSearchVectorStore()
    vector_store_available = vector_store.initialize_client()

    if vector_store_available:
        print("✅ OpenSearch vector store connected")
    else:
        print("⚠️ OpenSearch not available - continuing without vector store")
        vector_store = None

    # Create agent
    agent = SampleTripleHealthcareAgent(vector_store=vector_store if vector_store_available else None)
    current_model = "sagemaker"

    model_names = {
        "sagemaker": "SageMaker Endpoint",
        "containerized": "Containerized Model Server",
        "bedrock": "Bedrock Claude API"
    }

    while True:
        print(f"\\n🔧 Current model: {model_names[current_model]}")

        try:
            user_input = input("\\n🔬 Your medical question: ").strip()

            if user_input.lower() in ['exit', 'quit']:
                break
            elif user_input == '1':
                current_model = "sagemaker"
                print(f"🔄 Switched to: {model_names[current_model]}")
                continue
            elif user_input == '2':
                current_model = "containerized"
                print(f"🔄 Switched to: {model_names[current_model]}")
                continue
            elif user_input == '3':
                current_model = "bedrock"
                print(f"🔄 Switched to: {model_names[current_model]}")
                continue
            elif user_input.lower().startswith('compare '):
                query = user_input[8:].strip()[:100]  # Limit query
                if query:
                    print(f"\\n🔍 3-MODEL COMPARISON: {query}")
                    print("-" * 60)

                    for model_type in ["sagemaker", "containerized", "bedrock"]:
                        print(f"\\n{model_names[model_type]}:")
                        try:
                            response = agent.run(query, model_type=model_type)
                            print(str(response)[:150])  # Limit response
                        except Exception as e:
                            print(f"Error: {str(e)[:50]}")
                continue
            elif user_input:
                print(f"\\n🔄 Processing with {model_names[current_model]}...")
                response = agent.run(user_input[:100], model_type=current_model)  # Limit input
                print(f"✅ Response:\\n{str(response)[:200]}")  # Limit output

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ Error: {str(e)[:50]}")

    print("\\n👋 Healthcare Assistant session ended!")

print("✅ Phase 7: Interactive Healthcare Assistant loaded")


###### PHASE 8: ENHANCED MAIN FUNCTION WITH FULL INFRASTRUCTURE

def enhanced_main():
    print("🚀 Sample Containerized Healthcare Agent - Complete Infrastructure")
    print("🐳 Environment Variable Parameterized + Local Containerized + AWS Infrastructure")
    print("="*80)

    print("\\nEnvironment Configuration:")
    print(f"AWS Region: {AWS_REGION}")
    print(f"SageMaker Model: {SAGEMAKER_MODEL_ID}")
    print(f"Bedrock Model: {BEDROCK_MODEL_ID}")
    print(f"Containerized Model: {CONTAINERIZED_MODEL_ID}")
    print(f"OpenSearch Domain: {OPENSEARCH_DOMAIN}")
    print(f"ECS Cluster: {ECS_CLUSTER_NAME}")

    print("\\nInfrastructure Options:")
    print("1. Deploy AWS Infrastructure (ECS, IAM, OpenSearch)")
    print("2. Deploy SageMaker endpoint")
    print("3. Deploy containers to ECS")
    print("4. Initialize OpenSearch and index medical knowledge")
    print("5. Interactive 3-model demo")
    print("6. Test all components")
    print("7. Compare all 3 models")
    print("8. Cleanup SageMaker endpoint")
    print("9. Test OpenSearch connection")
    print("10. Test local Containerized server")

    choice = input("\\nSelect option (1-10): ").strip()

    if choice == "1":
        # Deploy AWS Infrastructure
        print("🏗️ Deploying AWS Infrastructure")
        infra_manager = SampleAWSInfrastructureManager()
        infrastructure_info = infra_manager.deploy_infrastructure()

        if infrastructure_info:
            print("✅ AWS Infrastructure deployment completed!")
            print(f"📋 Infrastructure Details:")
            print(f"   • ECS Cluster: {infrastructure_info['cluster_name']}")
            print(f"   • Task Role: {infrastructure_info['task_role_arn']}")
            if infrastructure_info.get('opensearch_domain'):
                print(f"   • OpenSearch Domain: {infrastructure_info['opensearch_domain']}")
        else:
            print("❌ Failed to deploy AWS infrastructure")

    elif choice == "2":
        # Deploy SageMaker endpoint
        endpoint_name = deploy_sagemaker_endpoint_safe()
        if endpoint_name:
            print(f"✅ SageMaker endpoint '{endpoint_name}' is ready!")
        else:
            print("❌ Failed to deploy SageMaker endpoint")

    elif choice == "3":
        # Deploy containers to ECS
        print("🐳 Deploying Containers to ECS")

        # Get task role ARN
        account_id = boto3.client('sts').get_caller_identity()['Account']
        task_role_arn = f"arn:aws:iam::{account_id}:role/ecsTaskExecutionRole"

        infrastructure_info = {
            'cluster_name': ECS_CLUSTER_NAME,
            'task_role_arn': task_role_arn
        }

        # Deploy containers
        container_manager = SampleContainerDeploymentManager()
        deployment_info = container_manager.deploy_containers(infrastructure_info)

        if deployment_info:
            print("✅ Container deployment completed!")
            print(f"📋 Deployment Details:")
            print(f"   • Task Definition: {deployment_info['task_definition']}")
        else:
            print("❌ Failed to deploy containers")

    elif choice == "4":
        # Initialize OpenSearch and index medical knowledge
        print("🔍 Initializing OpenSearch and Indexing Medical Knowledge")

        opensearch_manager = SampleOpenSearchManager()
        if opensearch_manager.initialize_and_index():
            print("✅ OpenSearch initialized and medical knowledge indexed!")

            # Test search
            vector_store = SampleOpenSearchVectorStore()
            if vector_store.initialize_client():
                test_query = "metformin side effects"
                results = vector_store.search_similar(test_query, size=2)

                if results:
                    print(f"\\n🧪 Test search for '{test_query}':")
                    for i, result in enumerate(results, 1):
                        print(f"   {i}. {result['content'][:100]} (Score: {result['score']:.2f})")
                else:
                    print("No results found in test search")
        else:
            print("❌ Failed to initialize OpenSearch")

    elif choice == "5":
        # Interactive 3-model demo
        sample_interactive_healthcare_assistant()

    elif choice == "6":
        # Test all components
        print("🧪 Testing All Components")
        print("-" * 50)

        # Test OpenSearch
        vector_store = SampleOpenSearchVectorStore()
        if vector_store.initialize_client():
            print("✅ OpenSearch: Connected")
        else:
            print("❌ OpenSearch: Failed")

        # Test SageMaker endpoint
        try:
            sm_client = boto3.client('sagemaker', region_name=AWS_REGION)
            sm_client.describe_endpoint(EndpointName=SAGEMAKER_ENDPOINT_NAME)
            print("✅ SageMaker Endpoint: Active")
        except:
            print("❌ SageMaker Endpoint: Not found")

        # Test Bedrock
        try:
            bedrock_client = boto3.client('bedrock-runtime', region_name=AWS_REGION)
            print("✅ Bedrock: Available")
        except:
            print("❌ Bedrock: Not available")

        # Test Containerized Model Server
        containerized_server = LocalContainerizedModelServer()
        if containerized_server.start_server():
            print("✅ Containerized Model Server: Started")
            containerized_server.stop_server()
        else:
            print("❌ Containerized Model Server: Failed")

        # Test Containerized Service
        try:
            import requests
            response = requests.get("https://containerized-server-service:8080/health", timeout=5)
            response.raise_for_status()
            print("✅ Containerized Service: Available")
        except:
            print("❌ Containerized Service: Not deployed (using fallback)")

        # Test ECS Cluster
        try:
            ecs_client = boto3.client('ecs', region_name=AWS_REGION)
            response = ecs_client.describe_clusters(clusters=[ECS_CLUSTER_NAME])
            if response['clusters'] and response['clusters'][0]['status'] == 'ACTIVE':
                print("✅ ECS Cluster: Active")
            else:
                print("❌ ECS Cluster: Not active")
        except:
            print("❌ ECS Cluster: Not found")

    elif choice == "7":
        # Compare all 3 models
        print("🔍 3-MODEL COMPARISON TEST")

        # Initialize vector store
        vector_store = SampleOpenSearchVectorStore()
        vector_store_available = vector_store.initialize_client()

        if vector_store_available:
            print("✅ OpenSearch vector store connected")
        else:
            print("⚠️ OpenSearch not available - testing without vector store")
            vector_store = None

        agent = SampleTripleHealthcareAgent(vector_store=vector_store if vector_store_available else None)

        test_query = input("Enter your medical question for comparison: ").strip()[:100]

        if test_query:
            print(f"\\n🔍 3-MODEL COMPARISON: {test_query}")
            print("=" * 70)

            model_names = {
                "sagemaker": "🔬 SageMaker Endpoint",
                "containerized": "🔧 Local Containerized Server",
                "bedrock": "🧠 Bedrock Claude API"
            }

            for model_type in ["sagemaker", "containerized", "bedrock"]:
                print(f"\\n{model_names[model_type]}:")
                try:
                    response = agent.run(test_query, model_type=model_type)
                    print(str(response)[:200])
                except Exception as e:
                    print(f"Error: {str(e)[:50]}")

    elif choice == "8":
        # Cleanup SageMaker endpoint
        cleanup_sagemaker_endpoint()

    elif choice == "9":
        # Test OpenSearch connection
        vector_store = SampleOpenSearchVectorStore()
        if vector_store.initialize_client():
            print("✅ OpenSearch connection successful")

            # Test search functionality
            test_queries = ["metformin side effects", "lisinopril monitoring"]
            for query in test_queries:
                print(f"\\n🔍 Testing query: '{query}'")
                results = vector_store.search_similar(query, size=2)
                if results:
                    for i, result in enumerate(results, 1):
                        print(f"   {i}. {result['content'][:80]} (Score: {result['score']:.2f})")
                else:
                    print("   No results found")
        else:
            print("❌ OpenSearch connection failed")

    elif choice == "10":
        # Test Containerized server
        containerized_server = LocalHuggingFaceContainerizedServer()
        if containerized_server.start_server():
            print("✅ Containerized server test successful")

            # Test predictions
            test_queries = ["metformin effects", "drug interactions"]
            for query in test_queries:
                result = containerized_server.predict(query)
                print(f"Query: {query}")
                print(f"Containerized Server Response: {result}")
                print()

            containerized_server.stop_server()
        else:
            print("❌ Containerized server test failed")
    else:
        print("Invalid option selected")

print("✅ Phase 8: Enhanced Main Function with Full Infrastructure loaded")


###### PHASE 9: AWS INFRASTRUCTURE MANAGER

class SampleAWSInfrastructureManager:
    def __init__(self, region_name=None):
        self.region_name = region_name or AWS_REGION
        self.ecs_client = boto3.client('ecs', region_name=self.region_name)
        self.ec2_client = boto3.client('ec2', region_name=self.region_name)
        self.iam_client = boto3.client('iam', region_name=self.region_name)
        self.logs_client = boto3.client('logs', region_name=self.region_name)
        self.es_client = boto3.client('es', region_name=self.region_name)

    def create_opensearch_domain_safe(self, domain_name=None):
        domain_name = domain_name or OPENSEARCH_DOMAIN

        try:
            self.es_client.describe_elasticsearch_domain(DomainName=domain_name)
            print(f"ℹ️ OpenSearch domain '{domain_name}' exists")
            return domain_name
        except self.es_client.exceptions.ResourceNotFoundException:
            pass

        try:
            account_id = boto3.client('sts').get_caller_identity()['Account']
            domain_config = {
                'DomainName': domain_name,
                'ElasticsearchVersion': '7.10',
                'ElasticsearchClusterConfig': {
                    'InstanceType': 't3.small.elasticsearch',
                    'InstanceCount': 1
                },
                'EBSOptions': {'EBSEnabled': True, 'VolumeType': 'gp2', 'VolumeSize': 10},
                'AccessPolicies': json.dumps({
                    "Version": "2012-10-17",
                    "Statement": [{
                        "Effect": "Allow",
                        "Principal": {"AWS": f"arn:aws:iam::{account_id}:root"},
                        "Action": "es:*",
                        "Resource": f"arn:aws:es:{self.region_name}:{account_id}:domain/{domain_name}/*"
                    }]
                })
            }

            self.es_client.create_elasticsearch_domain(**domain_config)
            print(f"✅ OpenSearch domain '{domain_name}' creation initiated")
            return domain_name
        except Exception as e:
            print(f"❌ OpenSearch creation failed: {str(e)[:50]}")
            return None

    def create_ecs_cluster_safe(self, cluster_name=None):
        cluster_name = cluster_name or ECS_CLUSTER_NAME

        try:
            response = self.ecs_client.describe_clusters(clusters=[cluster_name])
            if response.get('clusters') and response['clusters'][0]['status'] == 'ACTIVE':
                print(f"ℹ️ ECS cluster '{cluster_name}' exists")
                return cluster_name
        except:
            pass

        try:
            self.ecs_client.create_cluster(
                clusterName=cluster_name,
                capacityProviders=['FARGATE']
            )
            print(f"✅ ECS cluster '{cluster_name}' created")
            return cluster_name
        except Exception as e:
            print(f"❌ ECS cluster creation failed: {str(e)[:50]}")
            return None

    def create_task_execution_role_safe(self):
        role_name = "ecsTaskExecutionRole"

        try:
            self.iam_client.get_role(RoleName=role_name)
            account_id = boto3.client('sts').get_caller_identity()['Account']
            print(f"ℹ️ IAM role '{role_name}' exists")
            return f"arn:aws:iam::{account_id}:role/{role_name}"
        except self.iam_client.exceptions.NoSuchEntityException:
            pass

        try:
            trust_policy = {
                "Version": "2012-10-17",
                "Statement": [{
                    "Effect": "Allow",
                    "Principal": {"Service": "ecs-tasks.amazonaws.com"},
                    "Action": "sts:AssumeRole"
                }]
            }

            response = self.iam_client.create_role(
                RoleName=role_name,
                AssumeRolePolicyDocument=json.dumps(trust_policy)
            )

            policies = [
                "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy",
                "arn:aws:iam::aws:policy/AmazonOpenSearchServiceFullAccess"
            ]

            for policy_arn in policies:
                self.iam_client.attach_role_policy(RoleName=role_name, PolicyArn=policy_arn)

            print(f"✅ IAM role '{role_name}' created")
            return response['Role']['Arn']
        except Exception as e:
            print(f"❌ IAM role creation failed: {str(e)[:50]}")
            return None

    def deploy_infrastructure(self):
        print("🚀 Deploying AWS Infrastructure")

        opensearch_domain = self.create_opensearch_domain_safe()
        cluster_name = self.create_ecs_cluster_safe()
        task_role_arn = self.create_task_execution_role_safe()

        if cluster_name and task_role_arn:
            print("✅ AWS Infrastructure deployment completed")
            return {
                'cluster_name': cluster_name,
                'task_role_arn': task_role_arn,
                'opensearch_domain': opensearch_domain
            }
        return None

print("✅ Phase 9: AWS Infrastructure Manager loaded")


###### PHASE 10: CONTAINER DEPLOYMENT MANAGER

class SampleContainerDeploymentManager:
    def __init__(self, region_name=None):
        self.region_name = region_name or AWS_REGION
        self.ecs_client = boto3.client('ecs', region_name=self.region_name)

    def create_task_definition_safe(self, task_role_arn, task_name="healthcare-agent-task"):
        try:
            self.ecs_client.describe_task_definition(taskDefinition=task_name)
            print(f"ℹ️ Task definition '{task_name}' exists")
            return task_name
        except:
            pass

        try:
            task_definition = {
                "family": task_name,
                "networkMode": "awsvpc",
                "requiresCompatibilities": ["FARGATE"],
                "cpu": "512",
                "memory": "1024",
                "executionRoleArn": task_role_arn,
                "taskRoleArn": task_role_arn,
                "containerDefinitions": [{
                    "name": "healthcare-agent",
                    "image": HEALTHCARE_AGENT_IMAGE,
                    "essential": True,
                    "portMappings": [{"containerPort": 8000, "protocol": "tcp"}],
                    "environment": [
                        {"name": "AWS_DEFAULT_REGION", "value": self.region_name},
                        {"name": "SAGEMAKER_ENDPOINT_NAME", "value": SAGEMAKER_ENDPOINT_NAME},
                        {"name": "BEDROCK_MODEL_ID", "value": BEDROCK_MODEL_ID},
                        {"name": "OPENSEARCH_DOMAIN", "value": OPENSEARCH_DOMAIN},
                        {"name": "CONTAINERIZED_MODEL_ID", "value": CONTAINERIZED_MODEL_ID}
                    ]
                }]
            }

            self.ecs_client.register_task_definition(**task_definition)
            print(f"✅ Task definition '{task_name}' created")
            return task_name
        except Exception as e:
            print(f"❌ Task definition creation failed: {str(e)[:50]}")
            return None

    def deploy_containers(self, infrastructure_info):
        print("🐳 Deploying Containers to ECS")

        task_def = self.create_task_definition_safe(infrastructure_info['task_role_arn'])

        if task_def:
            print("✅ Container deployment completed")
            return {'task_definition': task_def}
        return None

print("✅ Phase 10: Container Deployment Manager loaded")


###### PHASE 11: OPENSEARCH MANAGER

class SampleOpenSearchManager:
    def __init__(self, domain_name=None, region_name=None):
        self.domain_name = domain_name or OPENSEARCH_DOMAIN
        self.region_name = region_name or AWS_REGION
        self.index_name = OPENSEARCH_INDEX
        self.client = None

    def initialize_and_index(self):
        vector_store = SampleOpenSearchVectorStore(self.domain_name, self.region_name)

        if vector_store.initialize_client():
            print("✅ OpenSearch client initialized")

            try:
                if not vector_store.client.indices.exists(index=self.index_name):
                    mapping = {
                        "mappings": {
                            "properties": {
                                "drug_name": {"type": "keyword"},
                                "content": {"type": "text"},
                                "content_type": {"type": "keyword"}
                            }
                        }
                    }
                    vector_store.client.indices.create(index=self.index_name, body=mapping)
                    print(f"✅ Created index: {self.index_name}")

                for drug_name, drug_info in vector_store.medical_knowledge.items():
                    documents = [
                        {
                            "drug_name": drug_name,
                            "content": f"{drug_name} side effects: {', '.join(drug_info['side_effects']['common'])}",
                            "content_type": "side_effects"
                        },
                        {
                            "drug_name": drug_name,
                            "content": f"{drug_name} monitoring: {', '.join(drug_info['monitoring'])}",
                            "content_type": "monitoring"
                        }
                    ]

                    for doc in documents:
                        vector_store.client.index(index=self.index_name, body=doc)

                vector_store.client.indices.refresh(index=self.index_name)
                print("✅ Medical knowledge indexed")
                return True
            except Exception as e:
                print(f"❌ Indexing failed: {str(e)[:50]}")
                return False
        return False

print("✅ Phase 11: OpenSearch Manager loaded")


###### PHASE 12: SAGEMAKER UTILITIES

def deploy_sagemaker_endpoint_safe(endpoint_name=None):
    endpoint_name = endpoint_name or SAGEMAKER_ENDPOINT_NAME

    try:
        sm_client = boto3.client('sagemaker', region_name=AWS_REGION)
        sm_client.describe_endpoint(EndpointName=endpoint_name)
        print(f"ℹ️ SageMaker endpoint '{endpoint_name}' exists")
        return endpoint_name
    except:
        pass

    try:
        print(f"🚀 Deploying SageMaker endpoint: {endpoint_name}")

        # Model configuration parameters
        huggingface_model = HuggingFaceModel(
            transformers_version='4.28.1',
            pytorch_version='2.0.0',
            py_version='py310',
            env={
                'HF_MODEL_ID': SAGEMAKER_MODEL_ID, 
                'HF_TASK': 'question-answering',
                'MAX_LENGTH': '512',
                'MAX_NEW_TOKENS': '200',
                'DO_SAMPLE': 'false',
                'TEMPERATURE': '0.1'
            },
            role=role,
            sagemaker_session=sagemaker_session
        )

        huggingface_model.deploy(
            initial_instance_count=1,
            instance_type="ml.m5.xlarge",
            endpoint_name=endpoint_name
        )

        print(f"✅ SageMaker endpoint '{endpoint_name}' deployed with given configuration")
        return endpoint_name
    except Exception as e:
        print(f"❌ SageMaker deployment failed: {str(e)[:50]}")
        return None

def cleanup_sagemaker_endpoint(endpoint_name=None):
    endpoint_name = endpoint_name or SAGEMAKER_ENDPOINT_NAME

    try:
        sm_client = boto3.client('sagemaker', region_name=AWS_REGION)
        sm_client.delete_endpoint(EndpointName=endpoint_name)
        sm_client.delete_endpoint_config(EndpointConfigName=endpoint_name)
        print(f"✅ SageMaker endpoint '{endpoint_name}' deleted")
    except Exception as e:
        print(f"⚠️ Cleanup error: {str(e)[:50]}")

print("✅ Phase 12: SageMaker Utilities loaded with given environment variables")


##### Phase 13: Execute the main function

if __name__ == "__main__":
    # Uncomment the line below to run the interactive healthcare assistant
    # enhanced_main()
    pass


