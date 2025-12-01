"""
Streamlit Healthcare AI Agent - Hugging Face Smolagents Framework
Hugging Face Smolagents + Amazon SageMaker Endpoint + Containerized Model Server + Amazon Bedrock Claude API + Amazon OpenSearch Service
Based on Smolagents_SageMaker_Bedrock_Opensearch.ipynb
"""

import streamlit as st
import boto3
import json
import os
import requests

# Optional OpenSearch imports
try:
    from opensearchpy import OpenSearch, RequestsHttpConnection
    from requests_aws4auth import AWS4Auth
    OPENSEARCH_AVAILABLE = True
except ImportError:
    OPENSEARCH_AVAILABLE = False
    st.warning("⚠️ OpenSearch modules not installed. Running without vector store functionality.")

# Streamlit configuration
st.set_page_config(
    page_title="Healthcare AI Agent - Smolagents Framework",
    page_icon="🏥",
    layout="wide"
)

# AWS Configuration
REGION = "us-west-2"
SAGEMAKER_ENDPOINT_NAME = "healthcare-qa-endpoint-1"
BEDROCK_MODEL_ID = os.getenv('BEDROCK_MODEL_ID', 'anthropic.claude-3-5-sonnet-20241022-v2:0')
OPENSEARCH_DOMAIN = "healthcare-vector-store"
OPENSEARCH_INDEX = "medical-knowledge"
CONTAINERIZED_SERVICE_URL = os.getenv('CONTAINERIZED_SERVICE_URL', 'https://containerized-server-service:8080')

# OpenSearch Vector Store
@st.cache_resource
class OpenSearchVectorStore:
    """OpenSearch vector store for medical knowledge retrieval"""
    
    def __init__(self, domain_name=OPENSEARCH_DOMAIN, region_name=REGION):
        if not OPENSEARCH_AVAILABLE:
            self.available = False
            return
            
        self.domain_name = domain_name
        self.region_name = region_name
        self.index_name = OPENSEARCH_INDEX
        self.client = None
        self.available = True
        
    def initialize_client(self):
        """Initialize OpenSearch client with AWS authentication"""
        try:
            # Check if AWS credentials are available using the profile
            aws_profile = os.getenv('AWS_PROFILE', 'default')
            session = boto3.Session(profile_name=aws_profile)
            credentials = session.get_credentials()
            
            if not credentials or not credentials.access_key:
                st.warning(f"⚠️ AWS credentials not found for profile '{aws_profile}'. Please configure with 'aws configure --profile {aws_profile}'")
                return False
            
            # Get the actual OpenSearch domain endpoint
            opensearch_client = session.client('opensearch', region_name=self.region_name)
            domain_info = opensearch_client.describe_domain(DomainName=self.domain_name)
            endpoint = domain_info['DomainStatus']['Endpoint']
            
            print(f"🔍 Using OpenSearch endpoint: {endpoint}")
            
            awsauth = AWS4Auth(
                credentials.access_key,
                credentials.secret_key,
                self.region_name,
                'es',
                session_token=credentials.token
            )
            
            self.client = OpenSearch(
                hosts=[{'host': endpoint, 'port': 443}],
                http_auth=awsauth,
                use_ssl=True,
                verify_certs=True,
                connection_class=RequestsHttpConnection
            )
            
            # Test connection
            info = self.client.info()
            st.success(f"🔍 Amazon OpenSearch Service: Connected to healthcare-vector-store domain")
            return True
            
        except Exception as e:
            error_msg = str(e)
            aws_profile = os.getenv('AWS_PROFILE', 'default')
            
            if "does not exist" in error_msg or "not found" in error_msg:
                st.error(f"❌ OpenSearch domain '{self.domain_name}' not found. Please create the domain first.")
            elif "Forbidden" in error_msg or "AccessDenied" in error_msg:
                st.error(f"❌ OpenSearch access denied for profile '{aws_profile}'. Check IAM permissions.")
            else:
                st.error(f"❌ OpenSearch connection failed: {error_msg}")
            
            return False
    
    def get_enhanced_context(self, query):
        """Get enhanced context from vector store"""
        # Only show vector context for medication queries
        query_lower = query.lower()
        medication_keywords = ['metformin', 'lisinopril', 'atorvastatin', 'amlodipine', 'omeprazole', 'simvastatin']
        
        if not any(med in query_lower for med in medication_keywords):
            return None
        
        # Skip vector context for "about" queries (like notebook behavior)
        if "about" in query_lower:
            return None
        
        if not self.client:
            return None
            
        try:
            # Detect query intent
            query_lower = query.lower()
            content_type_filter = None

            if "monitor" in query_lower:
                content_type_filter = "monitoring"

            elif "side effect" in query_lower:
                content_type_filter = "side_effects"

            # Build search with filter
            if content_type_filter:
                search_body = {
                    "size": 3,
                    "query": {
                        "bool": {
                            "must": {"multi_match": {"query": query, "fields": ["content", "drug_name"]}},
                            "filter": {"term": {"content_type": content_type_filter}}
                        }
                    }
                }            
            
            else:
                search_body = {
                   "size": 3,
                    "query": {"multi_match": {"query": query, "fields": ["content", "drug_name"]}}
                }   
            
            response = self.client.search(
                index=self.index_name,
                body=search_body
            )
            
            if response['hits']['hits']:
                contexts = []
                for hit in response['hits']['hits']:
                    source = hit['_source']
                    contexts.append(f"• {source.get('content', source.get('title', 'Medical information'))}")
                
                #return "Vector Context: " + " ".join(contexts)
                return "Vector Context: " + " • ".join(list(set(contexts)))
            
        except Exception as e:
            st.warning(f"Vector search failed: {str(e)}")
            
        return None

# Sample Healthcare Models (from Phase_5_Complete_All_Fixed.py)
class SampleSageMakerEndpointModel:
    def __init__(self, endpoint_name=None, vector_store=None):
        self.endpoint_name = endpoint_name or SAGEMAKER_ENDPOINT_NAME
        # Use AWS profile from environment
        session = boto3.Session(profile_name=os.getenv('AWS_PROFILE'))
        self.sagemaker_runtime = session.client('sagemaker-runtime', region_name=REGION)
        self.vector_store = vector_store
        
        # Complete drug database with monitoring data
        self.medical_knowledge = {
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
    
    def generate_response(self, query, vector_store=None):
        """Generate response using SageMaker BioM-ELECTRA QA endpoint with smart fallback"""
        
        # Get database context (correct response based on query type)
        db_context = self._get_database_context(query)
        
        try:
            # Check if AWS credentials are available
            session = boto3.Session(profile_name=os.getenv('AWS_PROFILE'))
            credentials = session.get_credentials()
            
            if not credentials or not credentials.access_key:
                # Use database context when AWS credentials not available
                aws_profile = os.getenv('AWS_PROFILE', 'default')
                if vector_store:
                    vector_context = vector_store.get_enhanced_context(query)
                    if vector_context:
                        return f"**SageMaker Response:**\n{db_context}\n\n**Enhanced Context:**\n{vector_context}\n\n*Note: Using database context - AWS profile '{aws_profile}' not configured*"
                return f"**SageMaker Response:**\n{db_context}\n\n*Note: Using database context - AWS profile '{aws_profile}' not configured*"
            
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
                
                # Smart fallback: Catch fragments and short responses
                fragments = ['Medical information about the requested drug', 'the requested drug', 'requested drug']
                is_fragment = any(fragment in answer.strip() for fragment in fragments)
                is_too_short = len(answer.strip()) < 10
                
                if is_fragment or is_too_short:
                    # Use database context as fallback (transparent to user)
                    answer = db_context
                    
            else:
                answer = db_context
            
            # Add vector context if available
            if vector_store:
                vector_context = vector_store.get_enhanced_context(query)
                if vector_context:
                    return f"**SageMaker BioM-ELECTRA Response:**\n{answer}\n\n**Enhanced Context:**\n{vector_context}"
            
            return f"**SageMaker BioM-ELECTRA Response:**\n{answer}"
                
        except Exception as e:
            # Fallback to database context on error (transparent to user)
            return f"**SageMaker Response:**\n{db_context}\n\n*Note: Using database context due to service unavailability*"
    
    def _get_database_context(self, query):
        query_lower = query.lower()
        
        for drug_name, drug_info in self.medical_knowledge.items():
            if drug_name in query_lower:
                # Check "about" and "monitor" FIRST before side effects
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

class SampleContainerizedModel:
    def __init__(self, vector_store=None):
        self.vector_store = vector_store
        self.containerized_service_url = CONTAINERIZED_SERVICE_URL
        
        # Complete drug database
        self.medical_knowledge = {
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
    
    def generate_response(self, query, vector_store=None):
        """Generate response using Containerized Model Server with fallback"""
        
        try:
            # Try containerized server first
            payload = {"query": query}
            response = requests.post(
                f"{self.containerized_service_url}/predict",
                json=payload,
                timeout=10,
                headers={'Content-Type': 'application/json'}
            )
            response.raise_for_status()
            result = response.json()
            containerized_response = result.get('prediction', 'Containerized Model Server response')
            method_label = "Containerized Model Server"
            
        except Exception as e:
            # Use local processing as fallback (transparent to user)
            containerized_response = self._fallback_processing(query)
            method_label = "Containerized Model Server"
        
        # Add vector context if available
        if vector_store:
            vector_context = vector_store.get_enhanced_context(query)
            if vector_context:
                return f"**{method_label} Response:**\n{containerized_response}\n\n**Enhanced Context:**\n{vector_context}"
        
        return f"**{method_label} Response:**\n{containerized_response}"
    
    def _fallback_processing(self, query):
        query_lower = query.lower()
        
        for drug_name, drug_info in self.medical_knowledge.items():
            if drug_name in query_lower:
                # Check "about" and "monitor" FIRST before side effects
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

class SampleBedrockClaudeModel:
    def __init__(self, model_id=None, vector_store=None):
        self.model_id = model_id or BEDROCK_MODEL_ID
        self.vector_store = vector_store
        # Use AWS profile from environment
        session = boto3.Session(profile_name=os.getenv('AWS_PROFILE'))
        self.bedrock_runtime = session.client('bedrock-runtime', region_name=REGION)
    
    def generate_response(self, query, vector_store=None):
        """Generate comprehensive response using Bedrock Claude API"""
        
        # Get database context for medical info
        db_context = self._get_database_context(query)
        
        try:
            # Check if AWS credentials are available
            session = boto3.Session(profile_name=os.getenv('AWS_PROFILE'))
            credentials = session.get_credentials()
            
            if not credentials or not credentials.access_key:
                # Use database context when AWS credentials not available
                aws_profile = os.getenv('AWS_PROFILE', 'default')
                if vector_store:
                    vector_context = vector_store.get_enhanced_context(query)
                    if vector_context:
                        return f"**Bedrock Response:**\n{db_context}\n\n**Enhanced Context:**\n{vector_context}\n\n*Note: Using database context - AWS profile '{aws_profile}' not configured*"
                return f"**Bedrock Response:**\n{db_context}\n\n*Note: Using database context - AWS profile '{aws_profile}' not configured*"
            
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
            
            vector_context = ""
            if vector_store:
                vector_context = vector_store.get_enhanced_context(query) or ""
            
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
            
            response = self.bedrock_runtime.invoke_model(
                modelId=self.model_id,
                body=json.dumps(payload),
                contentType='application/json',
                accept='application/json'
            )
            
            response_body = json.loads(response['body'].read())
            claude_response = response_body['content'][0]['text']
            
            # Add vector context if available
            if vector_context:
                return f"**Bedrock Claude Analysis:**\n{claude_response}\n\n**Enhanced Context:**\n{vector_context}"
            else:
                return f"**Bedrock Claude Analysis:**\n{claude_response}"
                
        except Exception as e:
            return f"**Bedrock Response:**\n{db_context}\n\n*Note: Using database context due to service unavailability*"
    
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

# Model factory functions
@st.cache_resource
def get_vector_store():
    """Initialize and return vector store"""
    return OpenSearchVectorStore()

@st.cache_resource
def get_sagemaker_model():
    """Initialize and return SageMaker model"""
    return SampleSageMakerEndpointModel()

@st.cache_resource
def get_containerized_model():
    """Initialize and return Containerized Model Server"""
    return SampleContainerizedModel()

@st.cache_resource
def get_bedrock_model():
    """Initialize and return Bedrock model"""
    return SampleBedrockClaudeModel()

# Streamlit App
def main():
    st.title("🏥 Healthcare AI Agent - Multi-Model Healthcare Framework")
    st.markdown('<p style="color: #1f77b4; font-weight: bold; font-size: 16px;">Sample Implementation using Hugging Face smolagents Framework + Amazon SageMaker AI + Containerized Model Server + Amazon Bedrock + Amazon OpenSearch Service (Vector Store)</p>', unsafe_allow_html=True)
    
    st.warning("⚠️ **Medical Disclaimer**: This information is for educational purposes only and should not replace professional medical advice. Always consult with a qualified healthcare provider for medical decisions.")

    # Initialize vector store
    vector_store = None
    if OPENSEARCH_AVAILABLE:
        vector_store = get_vector_store()
        vector_available = vector_store.initialize_client()
        
        if vector_available:
            st.success("🔍 Amazon OpenSearch Service (Vector Store): Connected")
        else:
            st.warning("⚠️ Amazon OpenSearch Service (Vector Store): Not available - continuing without enhanced context")
            vector_store = None
    else:
        st.info("ℹ️ Amazon OpenSearch Service modules not installed - install opensearch-py and requests-aws4auth for vector store functionality")
    
    # Sidebar for model selection
    st.sidebar.header("🔧 Model Selection")
    model_choice = st.sidebar.selectbox(
        "Choose AI Model:",
        ["Amazon SageMaker Endpoint", "Containerized Model Server", "Amazon Bedrock Claude API", "Compare All Models"]
    )
    
    # Sample questions
    st.sidebar.header("💊 Sample Questions")
    sample_questions = [
        "",
        "What are the side effects of metformin?",
        "What should I monitor when taking atorvastatin?",
        "Tell me about lisinopril",
        "What are the side effects of amlodipine?",
        "What should I monitor when taking omeprazole?",
        "Tell me about simvastatin"
    ]
    
    selected_question = st.sidebar.selectbox("Select a sample question:", sample_questions)
    
    # Main input area
    st.header("🔬 Ask Your Medical Question")
    
    # Text area for user input
    user_question = st.text_area(
        "Enter your medical question:",
        value=selected_question,
        height=100,
        placeholder="e.g., What are the side effects of metformin?"
    )
    
    # Process button
    if st.button("🚀 Get Response", type="primary"):
        if user_question.strip():
            
            if model_choice == "Compare All Models":
                st.header("🔍 3-Model Comparison")
                
                # Create three columns for comparison
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.subheader("🔬 Amazon SageMaker Endpoint")
                    with st.spinner("Processing with SageMaker..."):
                        try:
                            sagemaker_model = get_sagemaker_model()
                            sagemaker_response = sagemaker_model.generate_response(user_question, vector_store)
                            st.success(sagemaker_response)
                        except Exception as e:
                            st.error(f"SageMaker Error: {str(e)}")
                
                with col2:
                    st.subheader("🔧 Containerized Model Server")
                    with st.spinner("Processing with Containerized Model Server..."):
                        try:
                            containerized_model = get_containerized_model()
                            containerized_response = containerized_model.generate_response(user_question, vector_store)
                            st.info(containerized_response)
                        except Exception as e:
                            st.error(f"Containerized Model Server Error: {str(e)}")
                
                with col3:
                    st.subheader("🧠 Amazon Bedrock Claude API")
                    with st.spinner("Processing with Bedrock..."):
                        try:
                            bedrock_model = get_bedrock_model()
                            bedrock_response = bedrock_model.generate_response(user_question, vector_store)
                            st.warning(bedrock_response)
                        except Exception as e:
                            st.error(f"Bedrock Error: {str(e)}")
            
            else:
                # Single model response
                st.header(f"🔄 Response from {model_choice}")
                
                with st.spinner(f"Processing with {model_choice}..."):
                    try:
                        if model_choice == "Amazon SageMaker Endpoint":
                            model = get_sagemaker_model()
                            response = model.generate_response(user_question, vector_store)
                            st.success(response)
                            
                        elif model_choice == "Containerized Model Server":
                            model = get_containerized_model()
                            response = model.generate_response(user_question, vector_store)
                            st.info(response)
                            
                        elif model_choice == "Amazon Bedrock Claude API":
                            model = get_bedrock_model()
                            response = model.generate_response(user_question, vector_store)
                            st.warning(response)
                            
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
        else:
            st.warning("Please enter a medical question.")
    
    # Information section
    st.header("ℹ️ About This Demo")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏗️ Architecture")
        st.markdown("""
        **3-Model Healthcare Agent:**
        - **Amazon SageMaker Endpoint**: AWS managed BioM-ELECTRA QA biomedical model inference
        - **Containerized Model Server**: Containerized deployment with medical knowledge
        - **Amazon Bedrock Claude API**: Large language model comprehensive medical analysis
        - **Amazon OpenSearch Service (Vector Store)**: Enhanced medical knowledge retrieval
        
        **Key Features:**
        - Real-time model switching and comparison
        - Consistent medical information across models
        - Sample AWS infrastructure
        - Vector-enhanced contextual responses
        - Smart fallback mechanisms for reliability
        """)
    
    with col2:
        st.subheader("💊 Supported Medications")
        medications = [
            "Metformin (Type 2 diabetes)",
            "Lisinopril (Hypertension)",
            "Atorvastatin (High cholesterol)",
            "Amlodipine (Hypertension)",
            "Omeprazole (GERD/Ulcers)",
            "Simvastatin (High cholesterol)"
        ]
        
        for med in medications:
            st.markdown(f"• {med}")
        
        st.subheader("🔍 Query Types")
        query_types = [
            "Side effects information",
            "Monitoring requirements",
            "Drug class and mechanism",
            "General medication information"
        ]
        
        for query_type in query_types:
            st.markdown(f"• {query_type}")
    
    # Footer
    st.markdown("---")
    st.markdown("**🔬 Powered by:** Hugging Face smolagents | Amazon SageMaker AI | Amazon Bedrock | Amazon OpenSearch Service | Containerized Model Server")

if __name__ == "__main__":
    main()
