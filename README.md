# Sample Healthcare AI Agent with Smolagents Framework on AWS

A sample Healthcare AI Agent leveraging multiple AI models through Hugging Face Smolagents framework with AWS cloud services integration for educational and demonstration purposes.

## 🏗️ Architecture Overview

![Healthcare AI Agent Architecture](https://img.shields.io/badge/Architecture-Multi--Model-blue)

```
             
              ┌───────────────┐
              │   Streamlit   │
              │      UI       │
              └───────┬───────┘
                      ↕
              ┌───────┴───────┐          ┌───────────────┐
              │ Healthcare AI │ ←──────→ │  OpenSearch   │
              │     Agent     │          │ Vector Store  │
              └───────┬───────┘          └───────────────┘
                      ↕
              ┌───────┴───────┐
              │  Smolagents   │
              │     Agent     │
              └───────┬───────┘
                      ↕
              ┌───────┴───────┐
              │  SmoLAgents   │
              │   Framework   │
              └───────┬───────┘
                              ↕
        ┌─────────────────────┼─────────────────────┐
        ↕                     ↕                     ↕
   ┌────┴──────────┐   ┌──────┴──────┐   ┌────────┴────────────┐
   │  SageMaker    │   │   Bedrock   │   │  Containerized      │
   │ BioM-ELECTRA  │   │   Claude    │   │  Model Server       │
   │               │   │             │   │  BioM-ELECTRA       │
   └───────────────┘   └─────────────┘   └─────────────────────┘
```

**Flow:**
1. **User** interacts with Streamlit UI
2. **Healthcare Agent** processes the request
3. **Smolagents Framework** orchestrates multiple models
4. **OpenSearch** provides vector context to AI Models
5. **AI Models** (SageMaker, Bedrock, Containerized) generate contextual responses
6. **Responses** flow back through Smolagents Framework
7. **Healthcare Agent** delivers final response to User
8. **User** receives enhanced medical information via Streamlit UI 

**Components:**
- **📱 Streamlit Interface**: Interactive web application (Entry Point)
- **🏥 Healthcare AI Agent**: Main orchestrator
- **🤖 Smolagents Framework**: Agentic AI with code execution capabilities
  > **✅ Tools**: DuckDuckGoSearchTool available for supplemental information when needed
- **🔬 SageMaker Endpoint**: BioM-ELECTRA fine-tuned QA model for biomedical question answering
  > **✅ Implementation**: Using sultan/BioM-ELECTRA-Large-SQuAD2 fine-tuned for medical Q&A with enhanced fallback logic
- **🧠 Amazon Bedrock**: Claude API for advanced medical analysis
- **🔧 Containerized Model Server**: Containerized deployment with BioM-ELECTRA model
- **🔍 Amazon OpenSearch Service**: Vector similarity search for medical knowledge

## Prerequisites

Please complete the following steps in your AWS account before deployment.

### 1. Request Amazon Bedrock model access

Amazon Bedrock foundation models are now automatically enabled for your AWS account. No manual access request is required.

**For Anthropic Claude models (first-time users):**
- You may need to submit use case details before accessing Claude models
- Navigate to the [Bedrock Model Catalog](https://console.aws.amazon.com/bedrock/home#/modelCatalog)
- Select **Anthropic Claude 3.5 Sonnet** or **Claude 3.5 Sonnet v2**
- Open the model in the playground to complete any required setup

**Models used in this implementation:**
- Anthropic Claude 3.5 Sonnet v2 (`anthropic.claude-3-5-sonnet-20241022-v2:0`)

**Access Control:**
Use IAM policies to manage model access permissions as needed for your organization.

For complete model availability, review the [Bedrock documentation](https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html).

### 2. AWS Services Setup

Ensure you have appropriate permissions and access to:
- **Amazon SageMaker AI**: For BioM-ELECTRA QA endpoint deployment
- **Amazon Bedrock**: For Claude API access
- **Amazon OpenSearch Service**: For vector similarity search
- **Amazon ECS**: For containerized deployment (optional)
- **IAM Roles**: Appropriate permissions for service access

## Deployment

### Local Development Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd sample-healthcare-agent-with-smolagents-on-aws
   ```

2. **Install dependencies**
   ```bash
   pip install -r healthcare_ai_agent/phase_00_installation/requirements.txt
   ```

3. **Configure AWS credentials**
   ```bash
   aws configure
   ```

4. **Set environment variables**
   ```bash
   export AWS_REGION=us-west-2
   export SAGEMAKER_ENDPOINT_NAME=healthcare-qa-endpoint-1
   export OPENSEARCH_DOMAIN=healthcare-vector-store
   export OPENSEARCH_INDEX=medical-knowledge
   export BEDROCK_MODEL_ID=anthropic.claude-3-5-sonnet-20241022-v2:0
   export SAGEMAKER_MODEL_ID=sultan/BioM-ELECTRA-Large-SQuAD2
   export CONTAINERIZED_MODEL_ID=sultan/BioM-ELECTRA-Large-SQuAD2
   ```

### Run the Application

**Streamlit Web Interface:**
```bash
cd healthcare_ai_agent/streamlit_demo
streamlit run healthcare_app.py
```

**Jupyter Notebook:**
```bash
jupyter lab Smolagents_SageMaker_Bedrock_Opensearch.ipynb
```

**Python Script:**
```bash
python Smolagents_SageMaker_Bedrock_Opensearch.py
```

## 📁 Project Structure

```
sample-healthcare-agent-with-smolagents-on-aws/
├── README.md                                          # Project documentation
├── Smolagents_SageMaker_Bedrock_Opensearch.py        # Complete implementation
├── Smolagents_SageMaker_Bedrock_Opensearch.ipynb     # Interactive notebook
├── healthcare_ai_agent/                              # Organized development structure
│   ├── 📦 phase_00_installation/      # Package dependencies & setup
│   ├── ⚙️  phase_01_config/           # AWS & environment configuration
│   ├── 🔗 phase_02_compatibility/     # Messages API compatibility
│   ├── 🔍 phase_03_vector_store/      # OpenSearch vector store
│   ├── 🔧 phase_04_containerized_server/  # Containerized server implementation
│   ├── 🔒 phase_04a_docker_sandbox/   # Docker security sandbox
│   ├── 🤖 phase_05_models/            # Core AI models (SageMaker, Containerized, Bedrock)
│   ├── 🏥 phase_06_agent/             # Healthcare agent orchestrator
│   ├── 💬 phase_07_interactive/       # Interactive assistant interface
│   ├── 🚀 phase_08_enhanced_main/     # Enhanced main execution
│   ├── ☁️  phase_09_aws_infrastructure/ # AWS infrastructure management
│   ├── 🐳 phase_10_container_deployment/ # Container deployment utilities
│   ├── 📊 phase_11_opensearch_manager/ # OpenSearch management
│   ├── 🔬 phase_12_sagemaker_utilities/ # SageMaker utilities
│   ├── ▶️  phase_13_execution/         # Main entry point
│   └── 📱 streamlit_demo/             # Web interface
```

## 🏥 Sample Medical Queries

The system provides educational information about common medications for demonstration purposes:

- **Sample Medications**: Metformin, Lisinopril, Atorvastatin, Amlodipine, Omeprazole, Simvastatin
- **Query Types**: General information, side effects, monitoring requirements
- **Educational Analysis**: Responses via multiple AI models for comparison

### Example Educational Queries

```
"What are the side effects of metformin?"
"Tell me about lisinopril"
"What should I monitor when taking atorvastatin?"
```

> **Note**: All responses are for educational purposes only and should not be used for medical decision-making.

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `AWS_REGION` | AWS region | `us-west-2` |
| `SAGEMAKER_ENDPOINT_NAME` | SageMaker endpoint | `healthcare-qa-endpoint-1` |
| `BEDROCK_MODEL_ID` | Bedrock model ID | `anthropic.claude-3-5-sonnet-20241022-v2:0` |
| `OPENSEARCH_DOMAIN` | OpenSearch domain | `healthcare-vector-store` |
| `CONTAINERIZED_SERVICE_URL` | Containerized server URL | `http://containerized-server-service:8080` |
| `ECS_CLUSTER_NAME` | ECS cluster name | `healthcare-agent-cluster` |
| `OPENSEARCH_INDEX` | OpenSearch index name | `medical-knowledge` |
| `SAGEMAKER_MODEL_ID` | SageMaker model identifier | `sultan/BioM-ELECTRA-Large-SQuAD2` |
| `CONTAINERIZED_MODEL_ID` | Containerized model identifier | `sultan/BioM-ELECTRA-Large-SQuAD2` |


### AWS Services Required

- **Amazon SageMaker AI**: For BioM-ELECTRA QA endpoint (optional)
- **Amazon Bedrock**: For Claude API access
- **Amazon OpenSearch Service**: For vector similarity search (optional)
- **Amazon ECS**: For containerized deployment (optional)
- **IAM Roles**: Appropriate permissions for service access

## 🌟 Key Features

- ✅ **Multi-Model Responses**: Compare outputs from SageMaker, Containerized, and Bedrock for educational purposes
- ✅ **Smart Fallbacks**: Containerized uses built-in medical knowledge base, SageMaker/Bedrock fallback to curated knowledge when unavailable
- ✅ **Vector Context**: Relevant medical information retrieval for demonstration
- ✅ **Educational Disclaimers**: Clear guidance on educational vs. clinical use
- ✅ **Sample Configuration**: Environment variable configuration examples
- ✅ **Container Support**: Docker deployment capabilities for testing
- ✅ **Secure Code Execution**: Docker sandbox for safe code isolation
- ✅ **Interactive UI**: User-friendly Streamlit interface for demonstrations

## 📋 Current Deployment Status

- ✅ **SageMaker Endpoint**: Sample deployment with BioM-ELECTRA QA model
- ✅ **Bedrock Claude**: Available via API for demonstrations
- ✅ **OpenSearch Vector Store**: Configured for educational examples
- ⚠️ **Containerized Model**: Not deployed - uses local fallback logic for demonstrations
  > **Note**: Containerized functionality works via built-in medical knowledge base. Container deployment available in `phase_10_container_deployment/` for testing purposes.

## 🔒 Security & Compliance

- **Educational Purpose**: For demonstration and learning only
- **No Patient Data**: No storage or processing of actual patient information
- **AWS Security**: Leverages AWS IAM and service security best practices
- **Input/Output Processing**: Input validation, query length limits, and response formatting implemented
- **Docker Sandbox Execution**: Secure code isolation for development environments
- **Graceful Fallback**: Falls back to local execution with security warnings when Docker unavailable

## 🚀 Deployment Options

### Local Development
```bash
# Option 1: Using the convenience script (recommended)
cd healthcare_ai_agent/streamlit_demo
export AWS_PROFILE=your-profile-name  # Set your AWS profile
./run_app.sh

# Option 2: Direct streamlit run
streamlit run healthcare_ai_agent/streamlit_demo/healthcare_app.py
```

> **Note**: The `run_app.sh` script automatically sets up the virtual environment, installs dependencies, and configures AWS credentials.

### Docker Container (for testing)
```bash
# Container deployment via AWS ECS (scripts in phase_10)
# Requires Docker images: healthcare-agent:latest and containerized-server:latest
```

### AWS ECS Deployment (sample)
See `phase_10_container_deployment/` for sample ECS deployment scripts.

## Contributing Guidelines

### Setting Up Your Development Environment

1. Fork the repository to your GitHub account. Ensure the fork remains public during development and testing.

2. Clone your forked repository to your local machine.

3. Follow the project's coding standards and guidelines.

4. Ensure all changes maintain the educational and demonstration focus.

### Submitting a Pull Request

1. Create a new branch in your forked repository for your changes.

2. Implement your changes, following the project's coding standards and guidelines.

3. Commit your changes with clear, concise commit messages.

4. Push your branch to your forked repository on GitHub.

5. Open a pull request with a clear description of your changes.

6. Be prepared to address any feedback during the code review process.

## License

This project is licensed under the MIT-0 License. See the LICENSE file.

## Legal Notes

**<span style="color:RED">Important</span>**: This solution is for demonstrative purposes only. It is not for clinical use and is not a substitute for professional medical advice, diagnosis, or treatment. **The associated notebooks, including the trained model and sample data, are not intended for production.** It is each customers' responsibility to determine whether they are subject to HIPAA, and if so, how best to comply with HIPAA and its implementing regulations. Before using AWS in connection with protected health information, customers must enter an AWS Business Associate Addendum (BAA) and follow its configuration requirements.
