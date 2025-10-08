###### PHASE 11: OPENSEARCH MANAGER

class ProductionOpenSearchManager:
    def __init__(self, domain_name=None, region_name=None):
        self.domain_name = domain_name or OPENSEARCH_DOMAIN
        self.region_name = region_name or AWS_REGION
        self.index_name = OPENSEARCH_INDEX
        self.client = None

    def initialize_and_index(self):
        vector_store = ProductionOpenSearchVectorStore(self.domain_name, self.region_name)

        if vector_store.initialize_client():
            print("✅ OpenSearch client initialized")

            try:
                if not vector_store.client.indices.exists(index=self.index_name):
                    mapping = {
                        "mappings": {
                            "properties": {
                                "drug_name": {"type": "keyword"},
                                "content": {"type": "text"},
                                "content_type": {"type": "keyword"}
                            }
                        }
                    }
                    vector_store.client.indices.create(index=self.index_name, body=mapping)
                    print(f"✅ Created index: {self.index_name}")

                for drug_name, drug_info in vector_store.medical_knowledge.items():
                    documents = [
                        {
                            "drug_name": drug_name,
                            "content": f"{drug_name} side effects: {', '.join(drug_info['side_effects']['common'])}",
                            "content_type": "side_effects"
                        },
                        {
                            "drug_name": drug_name,
                            "content": f"{drug_name} monitoring: {', '.join(drug_info['monitoring'])}",
                            "content_type": "monitoring"
                        }
                    ]

                    for doc in documents:
                        vector_store.client.index(index=self.index_name, body=doc)

                vector_store.client.indices.refresh(index=self.index_name)
                print("✅ Medical knowledge indexed")
                return True
            except Exception as e:
                print(f"❌ Indexing failed: {str(e)[:50]}")
                return False
        return False

print("✅ Phase 11: OpenSearch Manager loaded")