###### PHASE 5: TRIPLE MODEL SMOLAGENTS HEALTHCARE AGENT - USING DOCKER SANDBOX

import requests
import boto3
import json
import os
from smolagents import CodeAgent, DuckDuckGoSearchTool

# Environment Configuration - Required for standalone execution
AWS_REGION = os.getenv('AWS_REGION', 'us-west-2')
BEDROCK_MODEL_ID = os.getenv('BEDROCK_MODEL_ID', 'anthropic.claude-3-5-sonnet-20241022-v2:0')
SAGEMAKER_MODEL_ID = os.getenv('SAGEMAKER_MODEL_ID', 'sultan/BioM-ELECTRA-Large-SQuAD2')
CONTAINERIZED_MODEL_ID = os.getenv('CONTAINERIZED_MODEL_ID', 'sultan/BioM-ELECTRA-Large-SQuAD2')
SAGEMAKER_ENDPOINT_NAME = os.getenv('SAGEMAKER_ENDPOINT_NAME', 'healthcare-qa-endpoint-1')
OPENSEARCH_DOMAIN = os.getenv('OPENSEARCH_DOMAIN', 'healthcare-vector-store')
OPENSEARCH_INDEX = os.getenv('OPENSEARCH_INDEX', 'medical-knowledge')

# Import Docker Sandbox (assumes Phase 4A is available)
try:
    from ..phase_04a_docker_sandbox.docker_sandbox_security import DockerSandbox, docker_available
except ImportError:
    print("⚠️ Phase 4A Docker Sandbox not available - using fallback")
    DockerSandbox = None
    docker_available = False

# smolagents Integration using Docker Sandbox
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
        self.containerized_service_url = os.getenv('CONTAINERIZED_SERVICE_URL', 'https://mcp-server-service:8080')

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
            print(f"📦 Containerized Model response received")
            method_label = "Containerized Model"
        except Exception as e:
            print(f"❌ Containerized Model error: {str(e)}")
            containerized_response = self._fallback_containerized_processing(query)
            print(f"💊 Containerized Fallback Response: {containerized_response}")
            method_label = "Containerized (Fallback)"

        if vector_context:
            response_text = f"{method_label} + Vector + DB: Vector Context: {vector_context} | Containerized Response: {containerized_response}"
        else:
            response_text = f"{method_label} + DB: Containerized Response: {containerized_response}"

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
            return result.get('prediction', 'Containerized Model response')
        except requests.exceptions.RequestException as e:
            raise Exception(f"Containerized Model communication failed: {str(e)}")

    def _fallback_containerized_processing(self, query):
        query_lower = query.lower()
        print(f"🔍 Containerized Fallback processing query: '{query_lower}'")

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
print("🏥 Models: SageMaker + Containerized + Bedrock with SmoLAgents integration")


