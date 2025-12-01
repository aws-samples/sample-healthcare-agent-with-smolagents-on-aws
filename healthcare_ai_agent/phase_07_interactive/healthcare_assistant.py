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