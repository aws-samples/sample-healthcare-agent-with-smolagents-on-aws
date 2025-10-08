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