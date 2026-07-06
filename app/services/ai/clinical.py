class AIClinicalAssistant:
    def analyze_patient(self, patient_id):
        return {
            "patient_id": patient_id,
            "summary": "AI clinical assistant placeholder. No medical advice is generated yet.",
            "recommendations": [],
        }


class AIDiagnosisSupport:
    def suggest_diagnoses(self, patient_id):
        return {"patient_id": patient_id, "differentials": []}


class AIPrescriptionChecker:
    def check_interactions(self, prescription_id):
        return {"prescription_id": prescription_id, "interactions": []}

