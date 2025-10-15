# Healthcare AI Agent - Multi-Model SmoLAgents Framework on AWS

A production-ready Healthcare AI Agent leveraging multiple AI models through Hugging Face SmoLAgents framework with AWS cloud services integration.

## 🏗️ Architecture Overview

![Healthcare AI Agent Architecture](https://img.shields.io/badge/Architecture-Multi--Model-blue)

```
              ┌───────────────┐
              │   Streamlit   │
              │      UI       │
              └───────┬───────┘
                      │
              ┌───────▼───────┐
              │ Healthcare AI │
              │     Agent     │
              └───────┬───────┘
                      │
              ┌───────▼───────┐
              │  SmoLAgents   │
              │   Framework   │
              └───────┬───────┘
                      │
        ┌─────────────┼─────────────┐
        │             │             │
   ┌────▼────┐   ┌────▼────┐   ┌────▼────┐
   │SageMaker│   │Bedrock  │   │   MCP   │
  |BioM-ELECTRA│  │ Claude  │    │  Server │
   └─────────┘   └─────────┘   └─────────┘
        │             │             │
        └─────────────┼─────────────┘
                      │
              ┌───────▼───────┐
              │  OpenSearch   │
              │ Vector Store  │
              └───────────────┘
```

**Flow:**
1. **User** interacts with Streamlit UI
2. **Healthcare Agent** processes the request
3. **SmoLAgents Framework** orchestrates multiple models
4. **AI Models** (SageMaker, Bedrock, MCP) generate responses
5. **OpenSearch** provides vector context when relevant

**Components:**
- **📱 Streamlit Interface**: Interactive web application (Entry Point)
- **🏥 Healthcare AI Agent**: Main orchestrator
- **🤖 SmoLAgents Framework**: Agentic AI with code execution capabilities
- **🔬 SageMaker Endpoint**: BioM-ELECTRA fine-tuned QA model for biomedical question answering
  > **✅ Implementation**: Using sultan/BioM-ELECTRA-Large-SQuAD2 fine-tuned for medical Q&A with enhanced fallback logic
- **🧠 Amazon Bedrock**: Claude API for advanced medical analysis
- **🔧 MCP Server**: Hugging Face Model Context Protocol integration
- **🔍 Amazon OpenSearch**: Vector similarity search for medical knowledge

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- AWS Account with configured credentials
- SageMaker endpoint deployed (optional)
- OpenSearch domain (optional)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd smolagents-healthcare-aws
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
   ```

### Run the Application

**Streamlit Web Interface:**
```bash
cd healthcare_ai_agent/streamlit_demo
streamlit run healthcare_app.py
```

**Jupyter Notebook:**
```bash
jupyter lab SmoLAgents_SageMaker_MCP_Bedrock_Opensearch.ipynb
```

**Python Script:**
```bash
python SmoLAgents_SageMaker_MCP_Bedrock_Opensearch.py
```

**Organized Development:**
```bash
cd healthcare_ai_agent/phase_13_execution
python main.py
```

## 📁 Project Structure

```
smolagents-healthcare-aws/
├── README.md                                          # Project documentation
├── SmoLAgents_SageMaker_MCP_Bedrock_Opensearch.py    # Complete implementation
├── SmoLAgents_SageMaker_MCP_Bedrock_Opensearch.ipynb # Interactive notebook
├── healthcare_ai_agent/                              # Organized development structure
│   ├── 📦 phase_00_installation/      # Package dependencies & setup
│   ├── ⚙️  phase_01_config/           # AWS & environment configuration
│   ├── 🔗 phase_02_compatibility/     # Messages API compatibility
│   ├── 🔍 phase_03_vector_store/      # OpenSearch vector store
│   ├── 🔧 phase_04_mcp_server/        # MCP server implementation
│   ├── 🤖 phase_05_models/            # Core AI models (SageMaker, MCP, Bedrock)
│   ├── 🏥 phase_06_agent/             # Healthcare agent orchestrator
│   ├── 💬 phase_07_interactive/       # Interactive assistant interface
│   ├── 🚀 phase_08_enhanced_main/     # Enhanced main execution
│   ├── ☁️  phase_09_aws_infrastructure/ # AWS infrastructure management
│   ├── 🐳 phase_10_container_deployment/ # Container deployment utilities
│   ├── 📊 phase_11_opensearch_manager/ # OpenSearch management
│   ├── 🔬 phase_12_sagemaker_utilities/ # SageMaker utilities
│   ├── ▶️  phase_13_execution/         # Main entry point
│   └── 📱 streamlit_demo/             # Web interface
└── generate_remaining_phases.py                      # Development utility
```

## 🏥 Supported Medical Queries

The system provides information about:

- **Medications**: Metformin, Lisinopril, Atorvastatin, Amlodipine, Omeprazole, Simvastatin
- **Drug Information**: About the drug, side effects, monitoring requirements
- **Medical Analysis**: Comprehensive responses via multiple AI models

### Example Queries (about/ side effects/ monitoring requirements) for the above medications

```
"What are the side effects of metformin?"
"Tell me about lisinopril"
"What should I monitor when taking atorvastatin?"
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `AWS_REGION` | AWS region | `us-west-2` |
| `SAGEMAKER_ENDPOINT_NAME` | SageMaker endpoint | `healthcare-qa-endpoint-1` |
| `BEDROCK_MODEL_ID` | Bedrock model ID | `anthropic.claude-3-sonnet-20240229-v1:0` |
| `OPENSEARCH_DOMAIN` | OpenSearch domain | `healthcare-vector-store` |
| `MCP_SERVICE_URL` | MCP server URL | `http://mcp-server-service:8080` |

### AWS Services Required

- **Amazon SageMaker**: For BioM-ELECTRA QA endpoint (optional)
- **Amazon Bedrock**: For Claude API access
- **Amazon OpenSearch**: For vector similarity search (optional)
- **IAM Roles**: Appropriate permissions for service access

## 🌟 Key Features

- ✅ **Multi-Model Responses**: Compare outputs from SageMaker, MCP, and Bedrock
- ✅ **Smart Fallbacks**: MCP uses built-in medical knowledge base, SageMaker/Bedrock fallback to curated knowledge when unavailable
- ✅ **Vector Context**: Relevant medical information retrieval
- ✅ **Medical Disclaimers**: Professional healthcare guidance
- ✅ **Production Ready**: Environment variable configuration
- ✅ **Container Support**: Docker deployment capabilities
- ✅ **Interactive UI**: User-friendly Streamlit interface

## 📋 Current Deployment Status

- ✅ **SageMaker Endpoint**: Deployed with BioM-ELECTRA QA model
- ✅ **Bedrock Claude**: Available via API
- ✅ **OpenSearch Vector Store**: Configured and operational
- ⚠️ **MCP Container**: Not deployed - uses local fallback logic
  > **Note**: MCP functionality works via built-in medical knowledge base. Container deployment available in `phase_10_container_deployment/` if needed.

## 🔒 Security & Compliance

- **Medical Disclaimer**: Educational purposes only
- **Data Privacy**: No patient data storage
- **AWS Security**: Leverages AWS IAM and service security
- **Input Validation**: Query sanitization and length limits

## 🚀 Deployment Options

### Local Development
```bash
streamlit run healthcare_ai_agent/streamlit_demo/healthcare_app.py
```

### Docker Container
```bash
# Build container (implementation in phase_10)
docker build -t healthcare-agent .
docker run -p 8501:8501 healthcare-agent
```

### AWS ECS Deployment
See `phase_10_container_deployment/` for ECS deployment scripts.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ⚠️ Medical Disclaimer

**IMPORTANT**: This application is for educational and demonstration purposes only. The information provided should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of qualified healthcare providers with any questions regarding medical conditions or treatments.

## 🆘 Support

For issues and questions:
- Create an issue in this repository
- Check the documentation in each phase folder
- Review the Jupyter notebook for detailed implementation

## 🏆 Acknowledgments

- **Hugging Face**: SmoLAgents framework, model hosting, and MCP server integration
- **Amazon Web Services**: Cloud infrastructure and AI services
- **Streamlit**: Web application framework
- **OpenSearch**: Vector search capabilities

## Security

See [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for more information.

## License

This library is licensed under the MIT-0 License. See the LICENSE file.

---

**Built with ❤️ for healthcare AI innovation**
