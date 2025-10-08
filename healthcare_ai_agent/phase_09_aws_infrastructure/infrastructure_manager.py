###### PHASE 9: AWS INFRASTRUCTURE MANAGER

class ProductionAWSInfrastructureManager:
    def __init__(self, region_name=None):
        self.region_name = region_name or AWS_REGION
        self.ecs_client = boto3.client('ecs', region_name=self.region_name)
        self.ec2_client = boto3.client('ec2', region_name=self.region_name)
        self.iam_client = boto3.client('iam', region_name=self.region_name)
        self.logs_client = boto3.client('logs', region_name=self.region_name)
        self.es_client = boto3.client('es', region_name=self.region_name)

    def create_opensearch_domain_safe(self, domain_name=None):
        domain_name = domain_name or OPENSEARCH_DOMAIN

        try:
            self.es_client.describe_elasticsearch_domain(DomainName=domain_name)
            print(f"ℹ️ OpenSearch domain '{domain_name}' exists")
            return domain_name
        except self.es_client.exceptions.ResourceNotFoundException:
            pass

        try:
            account_id = boto3.client('sts').get_caller_identity()['Account']
            domain_config = {
                'DomainName': domain_name,
                'ElasticsearchVersion': '7.10',
                'ElasticsearchClusterConfig': {
                    'InstanceType': 't3.small.elasticsearch',
                    'InstanceCount': 1
                },
                'EBSOptions': {'EBSEnabled': True, 'VolumeType': 'gp2', 'VolumeSize': 10},
                'AccessPolicies': json.dumps({
                    "Version": "2012-10-17",
                    "Statement": [{
                        "Effect": "Allow",
                        "Principal": {"AWS": f"arn:aws:iam::{account_id}:root"},
                        "Action": "es:*",
                        "Resource": f"arn:aws:es:{self.region_name}:{account_id}:domain/{domain_name}/*"
                    }]
                })
            }

            self.es_client.create_elasticsearch_domain(**domain_config)
            print(f"✅ OpenSearch domain '{domain_name}' creation initiated")
            return domain_name
        except Exception as e:
            print(f"❌ OpenSearch creation failed: {str(e)[:50]}")
            return None

    def create_ecs_cluster_safe(self, cluster_name=None):
        cluster_name = cluster_name or ECS_CLUSTER_NAME

        try:
            response = self.ecs_client.describe_clusters(clusters=[cluster_name])
            if response.get('clusters') and response['clusters'][0]['status'] == 'ACTIVE':
                print(f"ℹ️ ECS cluster '{cluster_name}' exists")
                return cluster_name
        except:
            pass

        try:
            self.ecs_client.create_cluster(
                clusterName=cluster_name,
                capacityProviders=['FARGATE']
            )
            print(f"✅ ECS cluster '{cluster_name}' created")
            return cluster_name
        except Exception as e:
            print(f"❌ ECS cluster creation failed: {str(e)[:50]}")
            return None

    def create_task_execution_role_safe(self):
        role_name = "ecsTaskExecutionRole"

        try:
            self.iam_client.get_role(RoleName=role_name)
            account_id = boto3.client('sts').get_caller_identity()['Account']
            print(f"ℹ️ IAM role '{role_name}' exists")
            return f"arn:aws:iam::{account_id}:role/{role_name}"
        except self.iam_client.exceptions.NoSuchEntityException:
            pass

        try:
            trust_policy = {
                "Version": "2012-10-17",
                "Statement": [{
                    "Effect": "Allow",
                    "Principal": {"Service": "ecs-tasks.amazonaws.com"},
                    "Action": "sts:AssumeRole"
                }]
            }

            response = self.iam_client.create_role(
                RoleName=role_name,
                AssumeRolePolicyDocument=json.dumps(trust_policy)
            )

            policies = [
                "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy",
                "arn:aws:iam::aws:policy/AmazonOpenSearchServiceFullAccess"
            ]

            for policy_arn in policies:
                self.iam_client.attach_role_policy(RoleName=role_name, PolicyArn=policy_arn)

            print(f"✅ IAM role '{role_name}' created")
            return response['Role']['Arn']
        except Exception as e:
            print(f"❌ IAM role creation failed: {str(e)[:50]}")
            return None

    def deploy_infrastructure(self):
        print("🚀 Deploying AWS Infrastructure")

        opensearch_domain = self.create_opensearch_domain_safe()
        cluster_name = self.create_ecs_cluster_safe()
        task_role_arn = self.create_task_execution_role_safe()

        if cluster_name and task_role_arn:
            print("✅ AWS Infrastructure deployment completed")
            return {
                'cluster_name': cluster_name,
                'task_role_arn': task_role_arn,
                'opensearch_domain': opensearch_domain
            }
        return None

print("✅ Phase 9: AWS Infrastructure Manager loaded")