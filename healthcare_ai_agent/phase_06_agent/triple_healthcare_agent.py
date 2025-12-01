###### PHASE 6: TRIPLE HEALTHCARE AGENT

from phase_05_models.triple_smolagents_models import (
    SampleSageMakerEndpointModel, 
    SampleContainerizedModel, 
    SampleBedrockClaudeModel,
    SampleHealthcareCodeAgent,
    SampleBedrockSmoLAgent
)
from phase_01_config.environment_setup import SAGEMAKER_ENDPOINT_NAME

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
        self.containerized_agent = SampleHealthcareCodeAgent(self.containerized_model, "Containerized", vector_store)
        self.bedrock_smol_agent = SampleBedrockSmoLAgent(vector_store=vector_store)

        print("🔬 Sample Triple Healthcare Agent ready!")
        print("🔄 Interactive switching: SageMaker, Containerized, Bedrock")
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
