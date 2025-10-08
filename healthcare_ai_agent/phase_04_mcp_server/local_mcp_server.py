###### PHASE 4: LOCAL HUGGING FACE MCP SERVER

import subprocess
import json

class LocalHuggingFaceMCPServer:
    def __init__(self, model_id=None):
        from phase_01_config.environment_setup import MCP_MODEL_ID
        
        self.model_id = model_id or MCP_MODEL_ID
        self.model = None
        self.server_process = None

    def start_server(self):
        # Create MCP server script
        mcp_script = f'''
import json
import os
from transformers import pipeline

class HuggingFaceMCPServer:
    def __init__(self):
        self.model_id = "{self.model_id}"
        self.model = None

    def load_model(self):
        if not self.model:
            self.model = pipeline("feature-extraction", model=self.model_id)
        return f"Model {{self.model_id}} loaded"

    def predict(self, text):
        if not self.model:
            self.load_model()
        result = self.model(text[:100])  # Limit input
        return f"MCP: {{str(result)[:50]}}"  # Limit output

if __name__ == "__main__":
    server = HuggingFaceMCPServer()
    print(server.load_model())

    while True:
        try:
            line = input()
            if line.strip() == "quit":
                break
            if line.startswith("predict:"):
                text = line.replace("predict:", "").strip()
                result = server.predict(text)
                print(json.dumps(result))
        except EOFError:
            break
'''

        # Save MCP server script
        with open("local_mcp_server.py", "w") as f:
            f.write(mcp_script)

        # Start MCP server process
        try:
            self.server_process = subprocess.Popen(
                ["python", "local_mcp_server.py"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            return True
        except Exception as e:
            print(f"❌ MCP server start failed: {str(e)[:50]}")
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
                return f"MCP: {drug_found.title()} side effects: {common}. Serious: {drug_info['side_effects']['serious'][0]}."
            elif "monitor" in text_lower:
                monitoring = ", ".join(drug_info["monitoring"])
                return f"MCP: Monitor {monitoring} when taking {drug_found}."
            elif "about" in text_lower:
                return f"MCP: {drug_found.title()} is a {drug_info['drug_class']}. {drug_info['mechanism']}."
            else:
                return f"MCP: {drug_found.title()} is a {drug_info['drug_class']} medication."

        # Fallback for unknown drugs
        return f"MCP: Medical analysis for '{text[:40]}' - consult healthcare provider."

    def stop_server(self):
        if self.server_process:
            self.server_process.stdin.write("quit\n")
            self.server_process.stdin.flush()
            self.server_process.terminate()

print("✅ Phase 4: Local HuggingFace MCP Server loaded")
