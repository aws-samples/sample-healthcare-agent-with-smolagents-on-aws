###### PHASE 3: OPENSEARCH VECTOR STORE MANAGER

from opensearchpy import OpenSearch, RequestsHttpConnection
from requests_aws4auth import AWS4Auth
import boto3

class ProductionOpenSearchVectorStore:
    def __init__(self, domain_name=None, region_name=None):
        from phase_01_config.environment_setup import OPENSEARCH_DOMAIN, AWS_REGION, OPENSEARCH_INDEX
        
        self.domain_name = domain_name or OPENSEARCH_DOMAIN
        self.region_name = region_name or AWS_REGION
        self.index_name = OPENSEARCH_INDEX
        self.client = None

        # Medical knowledge base
        self.medical_knowledge = {
            "metformin": {
                "drug_class": "Biguanide antidiabetic agent",
                "mechanism": "Decreases hepatic glucose production",
                "side_effects": {"common": ["Nausea", "Diarrhea"], "serious": ["Lactic acidosis"]},
                "monitoring": ["Kidney function", "Vitamin B12 levels"]
            },
            "lisinopril": {
                "drug_class": "ACE inhibitor", 
                "mechanism": "Inhibits angiotensin-converting enzyme",
                "side_effects": {"common": ["Dry cough", "Dizziness"], "serious": ["Angioedema"]},
                "monitoring": ["Blood pressure", "Kidney function"]
            },
            "atorvastatin": {
                "drug_class": "HMG-CoA reductase inhibitor (Statin)",
                "mechanism": "Inhibits cholesterol synthesis",
                "side_effects": {"common": ["Muscle pain", "Headache"], "serious": ["Rhabdomyolysis"]},
                "monitoring": ["Liver function tests", "Muscle symptoms"] 
            },
            "amlodipine": {
                "drug_class": "Calcium channel blocker",  
                "mechanism": "Blocks calcium channels, reduces blood pressure",
                "side_effects": {"common": ["Ankle swelling", "Dizziness"], "serious": ["Severe hypotension"]},
                "monitoring": ["Blood pressure", "Ankle swelling"]
            },
            "omeprazole": {
               "drug_class": "Proton pump inhibitor",
               "mechanism": "Inhibits gastric acid production",
               "side_effects": {"common": ["Headache", "Nausea"], "serious": ["Bone fractures", "B12 deficiency"]},
               "monitoring": ["Magnesium levels", "Bone density"]
            },
            "simvastatin": {
               "drug_class": "HMG-CoA reductase inhibitor (Statin)",
               "mechanism": "Inhibits cholesterol synthesis",
               "side_effects": {"common": ["Muscle pain", "Headache"], "serious": ["Rhabdomyolysis"]},
               "monitoring": ["Liver function tests", "Muscle symptoms"]
            }

        }

    def initialize_client(self):
        try:
            credentials = boto3.Session().get_credentials()
            awsauth = AWS4Auth(credentials.access_key, credentials.secret_key, self.region_name, 'es', session_token=credentials.token)

            es_client = boto3.client('es', region_name=self.region_name)
            domain_info = es_client.describe_elasticsearch_domain(DomainName=self.domain_name)
            host = domain_info['DomainStatus']['Endpoint']

            self.client = OpenSearch(
                hosts=[{'host': host, 'port': 443}],
                http_auth=awsauth,
                use_ssl=True,
                verify_certs=True,
                connection_class=RequestsHttpConnection
            )
            return True
        except Exception as e:
            print(f"⚠️ OpenSearch init failed: {str(e)[:50]}")
            return False

    def search_similar(self, query, size=2):
        if not self.client and not self.initialize_client():
            return []

        try:
            # Detect query intent 
            query_lower = query.lower()
            content_type_filter = None
            if "monitor" in query_lower:
                content_type_filter = "monitoring"
            elif "side effect" in query_lower:
                content_type_filter = "side_effects"
            # Note: "about" queries search all documents (no filter)

            # Build search with filter   
            search_body = {
                "size": size,
                "query": {
                   "bool": {
                       "must": {"multi_match": {"query": query, "fields": ["content", "drug_name"]}},
                       "filter": {"term": {"content_type": content_type_filter}} if content_type_filter else {}
                   }   
                }          
            }
            response = self.client.search(index=self.index_name, body=search_body)

            results = []
            for hit in response['hits']['hits']:
                if hit['_score'] > 0.5:
                    results.append({
                        "content": hit['_source']['content'][:100],  # Limit content
                        "score": hit['_score']
                    })
            return results[:2]  # Limit results
        except:
            return []

    def get_enhanced_context(self, query):
        # Only show vector context for medication queries
        query_lower = query.lower()
        medication_keywords = ['metformin', 'lisinopril', 'atorvastatin', 'amlodipine', 'omeprazole', 'simvastatin']

        if not any(med in query_lower for med in medication_keywords):
            return ""
        
        # Skip vector context for "about" queries
        if "about" in query_lower:
            return ""
        
        results = self.search_similar(query)
        if results:
            context_parts = [f"• {r['content']}" for r in results]
            return "Vector Context: " + " | ".join(context_parts[:1])  # Limit to 1 result
        return ""

print("✅ Phase 3: OpenSearch Vector Store loaded")
