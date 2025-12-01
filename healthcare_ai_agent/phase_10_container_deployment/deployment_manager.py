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