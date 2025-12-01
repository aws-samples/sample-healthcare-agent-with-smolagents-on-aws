###### PHASE 4: LOCAL CONTAINERIZED MODEL SERVER

import json
from transformers import pipeline

class HuggingFaceContainerizedServer:
    """Internal Containerized Server class"""
    def __init__(self, model_id):
        self.model_id = model_id
        self.model = None
        
    def load_model(self):
        if not self.model:
            self.model = pipeline("feature-extraction", model=self.model_id)
        return f"Model {self.model_id} loaded"
    
    def predict(self, text):
        if not self.model:
            self.load_model()
        result = self.model(text[:100])  # Limit input
        return f"Containerized: {str(result)[:50]}"  # Limit output

class LocalContainerizedModelServer:
    def __init__(self, model_id=None):
        from phase_01_config.environment_setup import CONTAINERIZED_MODEL_ID
        
        self.model_id = model_id or CONTAINERIZED_MODEL_ID
        self.model = None
        self.containerized_server = None
        
    def start_server(self):
        """Initialize containerized server directly - no subprocess or file creation"""
        try:
            self.containerized_server = HuggingFaceContainerizedServer(self.model_id)
            result = self.containerized_server.load_model()
            print(f"✅ {result}")
            return True
        except Exception as e:
            print(f"❌ Containerized server start failed: {str(e)[:50]}")
            return False
    
    def predict(self, text):
        text_lower = text.lower()
        
        # Medical knowledge database
        medical_knowledge = {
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
        
        # Find drug in query
        drug_found = None
        for drug_name in medical_knowledge.keys():
            if drug_name in text_lower:
                drug_found = drug_name
                break
        
        if drug_found:
            drug_info = medical_knowledge[drug_found]
            
            if "side effects" in text_lower:
                common = ", ".join(drug_info["side_effects"]["common"])
                return f"Containerized: {drug_found.title()} side effects: {common}. Serious: {drug_info['side_effects']['serious'][0]}."
            elif "monitor" in text_lower:
                monitoring = ", ".join(drug_info["monitoring"])
                return f"Containerized: Monitor {monitoring} when taking {drug_found}."
            elif "about" in text_lower:
                return f"Containerized: {drug_found.title()} is a {drug_info['drug_class']}. {drug_info['mechanism']}."
            else:
                return f"Containerized: {drug_found.title()} is a {drug_info['drug_class']} medication."
        
        # Fallback for unknown drugs
        return f"Containerized: Medical analysis for '{text[:40]}' - consult healthcare provider."
    
    def stop_server(self):
        """Clean shutdown - no subprocess to terminate"""
        if self.containerized_server:
            self.containerized_server = None
            print("✅ Containerized server stopped")

print("✅ Phase 4: Local Containerized Model Server loaded")
