import json
import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


class ClinicalParserError(Exception):
    """Raised when the AI clinical parser fails."""


SOAP_JSON_SCHEMA = {
    "name": "clinical_soap_parser",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "subjective": {
                "type": "string",
                "description": "Patient symptoms, complaints, history, and subjective statements.",
            },
            "objective": {
                "type": "string",
                "description": "Measurable findings, examination findings, vital signs, investigations, and observations.",
            },
            "assessment": {
                "type": "string",
                "description": "Clinical impression, differential diagnosis, and assessment summary.",
            },
            "plan": {
                "type": "string",
                "description": "Treatment plan, investigations, referrals, follow-up, and patient instructions.",
            },
            "icd10_codes": {
                "type": "array",
                "description": "Suggested ICD-10 codes based only on the clinical note. Must be reviewed by a clinician.",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "ICD-10 code, for example G44.2.",
                        },
                        "description": {
                            "type": "string",
                            "description": "Short diagnosis label or description.",
                        },
                        "confidence": {
                            "type": "string",
                            "enum": ["low", "medium", "high"],
                            "description": "Confidence level for the suggested code.",
                        },
                    },
                    "required": ["code", "description", "confidence"],
                },
            },
            "safety_flags": {
                "type": "array",
                "description": "Important safety or documentation warnings.",
                "items": {
                    "type": "string",
                },
            },
        },
        "required": [
            "subjective",
            "objective",
            "assessment",
            "plan",
            "icd10_codes",
            "safety_flags",
        ],
    },
}


SYSTEM_PROMPT = """
You are an AI clinical documentation parser for an Integrated Health Information System.

Your task:
- Convert raw doctor notes into structured SOAP format.
- Suggest possible ICD-10 codes if the text supports them.
- Do not invent facts that are not present in the raw note.
- Do not make definitive diagnosis claims unless clearly stated.
- If information is missing, write "Not documented".
- Keep output concise and clinically professional.
- Return only valid JSON that matches the required schema.
- This is documentation support only. A licensed clinician must review all output.

SOAP rules:
Subjective:
- Symptoms, complaint, history, patient-reported information.

Objective:
- Examination findings, vital signs, test results, measurable findings.

Assessment:
- Clinical impression or likely diagnosis based on the note.
- If uncertain, say "Assessment requires clinician review."

Plan:
- Treatment, investigations, referral, follow-up.
- If not mentioned, write "Not documented."

ICD-10:
- Return an empty list if no reasonable code is supported.
- Include confidence: low, medium, or high.
"""


class AIClinicalParser:
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

        if not self.api_key:
            raise ClinicalParserError(
                "OPENAI_API_KEY is missing. Add it to your .env file."
            )

        self.client = OpenAI(api_key=self.api_key)

    def parse_to_soap(self, raw_text: str) -> Dict[str, Any]:
        raw_text = (raw_text or "").strip()

        if not raw_text:
            raise ClinicalParserError("Raw clinical note is empty.")

        if len(raw_text) > 8000:
            raise ClinicalParserError("Raw clinical note is too long.")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0.1,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": f"Parse this raw clinical note into SOAP JSON:\n\n{raw_text}",
                    },
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": SOAP_JSON_SCHEMA,
                },
            )

            content = response.choices[0].message.content
            parsed = json.loads(content)

            return self._normalize_response(parsed)

        except json.JSONDecodeError as exc:
            raise ClinicalParserError("AI returned invalid JSON.") from exc

        except Exception as exc:
            raise ClinicalParserError(f"AI parser failed: {str(exc)}") from exc

    def _normalize_response(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "subjective": self._clean_text(data.get("subjective")),
            "objective": self._clean_text(data.get("objective")),
            "assessment": self._clean_text(data.get("assessment")),
            "plan": self._clean_text(data.get("plan")),
            "icd10_codes": self._clean_icd10_codes(data.get("icd10_codes", [])),
            "safety_flags": self._clean_string_list(data.get("safety_flags", [])),
        }

    def _clean_text(self, value: Any) -> str:
        text = str(value or "").strip()
        return text if text else "Not documented"

    def _clean_string_list(self, values: Any) -> List[str]:
        if not isinstance(values, list):
            return []

        cleaned = []

        for value in values:
            text = str(value or "").strip()
            if text:
                cleaned.append(text)

        return cleaned

    def _clean_icd10_codes(self, codes: Any) -> List[Dict[str, str]]:
        if not isinstance(codes, list):
            return []

        cleaned_codes = []

        for item in codes:
            if not isinstance(item, dict):
                continue

            code = str(item.get("code") or "").strip()
            description = str(item.get("description") or "").strip()
            confidence = str(item.get("confidence") or "low").strip().lower()

            if confidence not in ["low", "medium", "high"]:
                confidence = "low"

            if code and description:
                cleaned_codes.append(
                    {
                        "code": code,
                        "description": description,
                        "confidence": confidence,
                    }
                )

        return cleaned_codes