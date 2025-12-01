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
    print("10. Test containerized model server")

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

        # Test Containerized Model Service
        try:
            import requests
            response = requests.get("https://containerized-server-service:8080/health", timeout=5)
            response.raise_for_status()
            print("✅ Containerized Model Service: Available")
        except:
            print("❌ Containerized Model Service: Not deployed (using fallback)")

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
        containerized_server = LocalContainerizedModelServer()
        if containerized_server.start_server():
            print("✅ Containerized server test successful")

            # Test predictions
            test_queries = ["metformin effects", "drug interactions"]
            for query in test_queries:
                result = containerized_server.predict(query)
                print(f"Query: {query}")
                print(f"Containerized Response: {result}")
                print()

            containerized_server.stop_server()
        else:
            print("❌ Containerized server test failed")
    else:
        print("Invalid option selected")

print("✅ Phase 8: Enhanced Main Function with Full Infrastructure loaded")