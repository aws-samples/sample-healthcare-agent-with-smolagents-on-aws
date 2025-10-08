###### PHASE 6: TRIPLE HEALTHCARE AGENT

from phase_05_models.triple_smolagents_models import (
    ProductionSageMakerEndpointModel, 
    ProductionMCPContainerModel, 
    ProductionBedrockClaudeModel,
    ProductionHealthcareCodeAgent,
    ProductionBedrockSmoLAgent
)
from phase_01_config.environment_setup import SAGEMAKER_ENDPOINT_NAME

class ProductionTripleHealthcareAgent:
    def __init__(self, endpoint_name=None, vector_store=None):
        self.endpoint_name = endpoint_name or SAGEMAKER_ENDPOINT_NAME
        self.vector_store = vector_store

        # Initialize models
        self.sagemaker_model = ProductionSageMakerEndpointModel(endpoint_name, vector_store)
        self.mcp_model = ProductionMCPContainerModel(vector_store)
        self.bedrock_model = ProductionBedrockClaudeModel(vector_store=vector_store)

        # Create agents
        self.sagemaker_agent = ProductionHealthcareCodeAgent(self.sagemaker_model, "SageMaker", vector_store)
        self.mcp_agent = ProductionHealthcareCodeAgent(self.mcp_model, "MCP", vector_store)
        self.bedrock_smol_agent = ProductionBedrockSmoLAgent(vector_store=vector_store)

        print("🔬 Production Triple Healthcare Agent ready!")
        print("🔄 Interactive switching: SageMaker, MCP, Bedrock")
        if vector_store:
            print("🔍 Enhanced with OpenSearch vector store")

    def run(self, query, model_type="sagemaker"):
        limited_query = query[:100]  # Limit query length

        if model_type == "mcp":
            return self.mcp_agent.run(limited_query)
        elif model_type == "bedrock":
            return self.bedrock_smol_agent.run(limited_query)
        else:
            return self.sagemaker_agent.run(limited_query)

    def get_available_models(self):
        return ["sagemaker", "mcp", "bedrock"]

print("✅ Phase 6: Triple Healthcare Agent loaded")
