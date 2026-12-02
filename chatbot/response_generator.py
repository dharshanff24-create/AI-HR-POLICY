"""Response Generator & Orchestrator for AI HR Policy Assistant."""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

from .intent_classifier import IntentClassifier
from .nlp_processor import NLPProcessor
from .policy_retriever import PolicyRetriever

CONVERSATIONAL_RESPONSES = {
    "greeting": {
        "en": (
            "Hello! I am the AI HR Policy Assistant (Sample Internship Policy Data). "
            "I can help you with Leave Policy, Working Hours, Code of Conduct, Benefits & Compensation, "
            "Grievance Redressal, and Performance Reviews. How can I assist you today?"
        ),
        "ta": (
            "வணக்கம்! நான் AI HR கொள்கை உதவியாளர் (மாதிரி பயிற்சி கொள்கை தரவு). "
            "விடுப்புக் கொள்கை, பணி நேரம், நடத்தை விதிகள், நன்மைகள் & இழப்பீடு, குறை தீர்ப்பு "
            "மற்றும் செயல்திறன் மதிப்பாய்வு குறித்து நான் உங்களுக்கு உதவ முடியும். இன்று உங்களுக்கு எவ்வாறு உதவலாம்?"
        ),
    },
    "thanks": {
        "en": (
            "You're welcome! Let me know if you have any other questions about HR policies."
        ),
        "ta": (
            "நன்றி! HR கொள்கைகள் குறித்து வேறு ஏதேனும் கேள்விகள் இருந்தால் கேளுங்கள்."
        ),
    },
    "help": {
        "en": (
            "Here are the HR policy areas I can help with (Sample Internship Policy Data):\n"
            "• Leave Policy (Casual: 12, Sick: 10, Earned: 15, Maternity: 180, Paternity: 15 days)\n"
            "• Working Hours (Mon–Fri 9 AM–6 PM, Lunch 1–2 PM, Flexible start 8–10 AM, WFH 2 days/week)\n"
            "• Code of Conduct (Ethics, Confidentiality, Anti-harassment, Dress code)\n"
            "• Benefits & Compensation (Health, Accident, Life Insurance, PF, Gratuity, NPS)\n"
            "• Grievance Redressal (Informal, Formal, Investigation, Appeal)\n"
            "• Performance Review (Mid-year, Annual, Ratings, Promotions, Salary Revision)"
        ),
        "ta": (
            "நான் உதவக்கூடிய HR கொள்கை பிரிவுகள் (மாதிரி பயிற்சி கொள்கை தரவு):\n"
            "• விடுப்புக் கொள்கை (சாதாரண: 12, மருத்துவ: 10, ஈட்டிய: 15, மகப்பேறு: 180, தந்தைவழி: 15 நாட்கள்)\n"
            "• பணி நேரம் (திங்கள்–வெள்ளி 9 AM–6 PM, மதிய உணவு 1–2 PM, நெகிழ்வான தொடக்கம் 8–10 AM, WFH வாரம் 2 நாட்கள்)\n"
            "• நடத்தை விதிகள் (நெறிமுறைகள், ரகசியத்தன்மை, துன்புறுத்தல் எதிர்ப்பு, ஆடை விதிமுறை)\n"
            "• நன்மைகள் & இழப்பீடு (மருத்துவ/விபத்து/ஆயுள் காப்பீடு, PF, பணிக்கொடை, NPS)\n"
            "• குறை தீர்ப்பு (முறைசாரா, முறைசார், விசாரணை, மேல்முறையீடு)\n"
            "• செயல்திறன் மதிப்பாய்வு (அரையாண்டு, வருடாந்திர, மதிப்பீடு, பதவி உயர்வு, சம்பள உயர்வு)"
        ),
    },
}

FALLBACK_RESPONSES = {
    "en": (
        "I couldn't find a strong match for that question in our HR policy knowledge base. "
        "Please try rephrasing your question or ask about Leave Policy, Working Hours, "
        "Code of Conduct, Benefits & Compensation, Grievance Redressal, or Performance Reviews."
    ),
    "ta": (
        "எங்கள் HR கொள்கை தரவுத்தளத்தில் உங்கள் கேள்விக்கான பொருத்தமான பதிலை என்னால் கண்டுபிடிக்க முடியவில்லை. "
        "தயவுசெய்து வேறு வகையில் கேளுங்கள் அல்லது விடுப்புக் கொள்கை, பணி நேரம், நடத்தை விதிகள், "
        "நன்மைகள், குறை தீர்ப்பு அல்லது செயல்திறன் மதிப்பாய்வு பற்றி கேளுங்கள்."
    ),
}


class HRChatbotEngine:
    """End-to-end NLP chatbot engine combining preprocessing, intent classification, and retrieval."""

    def __init__(
        self,
        policies_path: str,
        uploaded_docs_path: Optional[str] = None,
        similarity_threshold: float = 0.15,
    ) -> None:
        self.policies_path = policies_path
        self.uploaded_docs_path = uploaded_docs_path
        self.similarity_threshold = similarity_threshold

        self.nlp = NLPProcessor(auto_download=True)
        self.intent_classifier = IntentClassifier(self.nlp)
        self.retriever = PolicyRetriever(
            self.nlp, similarity_threshold=similarity_threshold
        )

        self.policies: List[Dict] = []
        self.uploaded_chunks: List[Dict] = []
        self.metadata: Dict = {}

        self.reload_knowledge_base()

    def reload_knowledge_base(self) -> None:
        """Load policies and uploaded document chunks from JSON and retrain models."""
        with open(self.policies_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.metadata = data.get("metadata", {})
        self.policies = data.get("policies", [])

        self.uploaded_chunks = []
        if self.uploaded_docs_path and os.path.exists(self.uploaded_docs_path):
            with open(self.uploaded_docs_path, "r", encoding="utf-8") as f:
                doc_data = json.load(f)
            for doc in doc_data.get("documents", []):
                for chunk in doc.get("chunks", []):
                    self.uploaded_chunks.append(chunk)

        self.intent_classifier.train(self.policies)
        self.retriever.fit(self.policies, self.uploaded_chunks)

    def generate_response(self, user_query: str, language: str = "en") -> Dict:
        """Process a user query through the full NLP pipeline and return structured response."""
        lang = language if language in ("en", "ta") else "en"

        if not isinstance(user_query, str) or not user_query.strip():
            return {
                "valid": False,
                "error": "Query cannot be empty.",
                "reply": (
                    "Please enter a valid question."
                    if lang == "en"
                    else "தயவுசெய்து சரியான கேள்வியை உள்ளிடவும்."
                ),
            }

        cleaned_input = user_query.strip()
        if len(cleaned_input) > 500:
            return {
                "valid": False,
                "error": "Query exceeds maximum length of 500 characters.",
                "reply": (
                    "Your question is too long. Please keep it under 500 characters."
                    if lang == "en"
                    else "உங்கள் கேள்வி மிக நீளமாக உள்ளது. 500 எழுத்துக்களுக்குள் சுருக்கவும்."
                ),
            }

        nlp_trace = self.nlp.preprocess(cleaned_input)
        intent, intent_conf, _ = self.intent_classifier.predict(cleaned_input)

        # Handle conversational intents when confident and query is primarily conversational
        if intent in CONVERSATIONAL_RESPONSES and intent_conf >= 0.45:
            # Check if a specific policy also scores very high (e.g. "help with leave policy")
            matches = self.retriever.retrieve(cleaned_input, top_k=3)
            top_score = matches[0]["similarity_score"] if matches else 0.0
            if intent in ("greeting", "thanks") or top_score < 0.35:
                return {
                    "valid": True,
                    "reply": CONVERSATIONAL_RESPONSES[intent][lang],
                    "intent": intent,
                    "intent_confidence": intent_conf,
                    "similarity_score": 1.0 if intent in ("greeting", "thanks") else top_score,
                    "matched_policy_id": f"conv_{intent}",
                    "matched_policy_title": intent.title(),
                    "category": "General FAQ",
                    "source": "conversational",
                    "is_fallback": False,
                    "disclaimer": self.metadata.get("disclaimer", ""),
                    "related_policies": [],
                    "nlp_trace": nlp_trace,
                }

        matches = self.retriever.retrieve(cleaned_input, top_k=3)
        if matches and matches[0]["meets_threshold"]:
            best = matches[0]["policy"]
            best_score = matches[0]["similarity_score"]

            if lang == "ta" and best.get("answer_ta"):
                reply_text = best["answer_ta"]
                title_text = best.get("title_ta") or best.get("title", "")
            else:
                reply_text = best.get("answer", "")
                title_text = best.get("title", "")

            if best.get("source") == "uploaded_document":
                note = (
                    f"\n\n[Source: Uploaded document '{best.get('filename', 'file')}' — unverified external content]"
                    if lang == "en"
                    else f"\n\n[ஆதாரம்: பதிவேற்றப்பட்ட ஆவணம் '{best.get('filename', 'file')}' — சரிபார்க்கப்படாத உள்ளடக்கம்]"
                )
                reply_text = f"{reply_text}{note}"

            related = [
                {
                    "id": m["policy"]["id"],
                    "title": m["policy"].get("title_ta") if lang == "ta" and m["policy"].get("title_ta") else m["policy"]["title"],
                    "category": m["policy"]["category"],
                    "similarity_score": m["similarity_score"],
                }
                for m in matches[1:]
                if m["similarity_score"] >= self.similarity_threshold * 0.7
            ]

            return {
                "valid": True,
                "reply": reply_text,
                "intent": best.get("intent", intent),
                "intent_confidence": intent_conf,
                "similarity_score": best_score,
                "matched_policy_id": best["id"],
                "matched_policy_title": title_text,
                "category": best["category"],
                "source": best.get("source", "sample_internship_policy"),
                "is_fallback": False,
                "disclaimer": self.metadata.get("disclaimer", ""),
                "related_policies": related,
                "nlp_trace": nlp_trace,
            }

        # Fallback when no policy meets similarity threshold
        return {
            "valid": True,
            "reply": FALLBACK_RESPONSES[lang],
            "intent": "unknown" if intent_conf < 0.3 else intent,
            "intent_confidence": intent_conf,
            "similarity_score": matches[0]["similarity_score"] if matches else 0.0,
            "matched_policy_id": None,
            "matched_policy_title": None,
            "category": "Fallback",
            "source": "fallback",
            "is_fallback": True,
            "disclaimer": self.metadata.get("disclaimer", ""),
            "related_policies": [],
            "nlp_trace": nlp_trace,
        }
