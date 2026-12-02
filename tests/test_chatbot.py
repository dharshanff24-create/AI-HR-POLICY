"""Automated Test Suite for AI HR Policy Assistant (Task ID: AI-RH-010)."""

from __future__ import annotations

import io
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app
from chatbot.nlp_processor import NLPProcessor
from chatbot.response_generator import HRChatbotEngine

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
POLICIES_PATH = os.path.join(BASE_DIR, "policies", "hr_policies.json")


@pytest.fixture(scope="module")
def engine() -> HRChatbotEngine:
    return HRChatbotEngine(policies_path=POLICIES_PATH, similarity_threshold=0.15)


@pytest.fixture()
def client(tmp_path):
    # Use isolated copies of policies & uploaded docs so tests don't mutate repo data
    with open(POLICIES_PATH, "r", encoding="utf-8") as f:
        policies_data = json.load(f)

    temp_policies = tmp_path / "hr_policies.json"
    temp_policies.write_text(json.dumps(policies_data), encoding="utf-8")

    temp_docs = tmp_path / "uploaded_docs.json"
    temp_docs.write_text(json.dumps({"documents": []}), encoding="utf-8")

    app = create_app(
        policies_path=str(temp_policies),
        uploaded_docs_path=str(temp_docs),
    )
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


# ----------------------------------------------------------------------
# 1. NLP Preprocessing Tests
# ----------------------------------------------------------------------
def test_nlp_preprocessing_pipeline():
    nlp = NLPProcessor(auto_download=False)
    trace = nlp.preprocess("How MANY Casual Leaves!! am I getting???")
    assert trace["lowercase"] == "how many casual leaves!! am i getting???"
    assert "!" not in trace["cleaned"]
    assert "?" not in trace["cleaned"]
    assert "casual" in trace["lemmatized_tokens"]
    assert "leave" in trace["lemmatized_tokens"] or "leaves" in trace["lemmatized_tokens"]
    assert "how" not in trace["filtered_tokens"]


# ----------------------------------------------------------------------
# 2. Greetings & Conversational Tests
# ----------------------------------------------------------------------
@pytest.mark.parametrize("greeting", ["Hi", "Hello", "Good morning", "Hey there"])
def test_greetings(engine: HRChatbotEngine, greeting: str):
    res = engine.generate_response(greeting)
    assert res["valid"] is True
    assert res["intent"] == "greeting"
    assert res["is_fallback"] is False
    assert "AI HR Policy Assistant" in res["reply"]


def test_thanks_and_help(engine: HRChatbotEngine):
    thanks_res = engine.generate_response("Thank you so much!")
    assert thanks_res["valid"] is True
    assert thanks_res["intent"] == "thanks"

    help_res = engine.generate_response("Help me, what can you do?")
    assert help_res["valid"] is True
    assert help_res["intent"] == "help"


# ----------------------------------------------------------------------
# 3. Core Policy Category Tests
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "query,expected_substring",
    [
        ("How many leaves do I get?", "12"),
        ("Tell me about annual leave.", "Earned Leave"),
        ("What is my sick leave allowance?", "10 days"),
        ("How many days is maternity leave?", "180 days"),
        ("How many days is paternity leave?", "15 days"),
        ("How do I apply for leave?", "HR self-service portal"),
        ("Can I encash my unused leaves?", "encashment"),
    ],
)
def test_leave_queries(engine: HRChatbotEngine, query: str, expected_substring: str):
    res = engine.generate_response(query)
    assert res["valid"] is True
    assert res["is_fallback"] is False
    assert res["category"] == "Leave Policy"
    assert expected_substring.lower() in res["reply"].lower()


@pytest.mark.parametrize(
    "query,expected_substring",
    [
        ("What are the office working hours?", "9:00 AM to 6:00 PM"),
        ("When is lunch break?", "1:00 PM to 2:00 PM"),
        ("What is the flexible starting time?", "8:00 AM and 10:00 AM"),
        ("How many WFH days are allowed per week?", "2 days per week"),
        ("What is the overtime and compensatory off policy?", "Compensatory Off"),
    ],
)
def test_working_hours_queries(engine: HRChatbotEngine, query: str, expected_substring: str):
    res = engine.generate_response(query)
    assert res["valid"] is True
    assert res["is_fallback"] is False
    assert res["category"] == "Working Hours"
    assert expected_substring.lower() in res["reply"].lower()


@pytest.mark.parametrize(
    "query,expected_substring",
    [
        ("Tell me about workplace ethics and professional behavior", "integrity"),
        ("What is the confidentiality policy?", "confidential"),
        ("What is the anti-harassment policy?", "zero-tolerance"),
        ("What is the dress code?", "attire"),
    ],
)
def test_code_of_conduct_queries(engine: HRChatbotEngine, query: str, expected_substring: str):
    res = engine.generate_response(query)
    assert res["valid"] is True
    assert res["is_fallback"] is False
    assert res["category"] == "Code of Conduct"
    assert expected_substring.lower() in res["reply"].lower()


@pytest.mark.parametrize(
    "query,expected_substring",
    [
        ("Tell me about health insurance and life insurance", "Health Insurance"),
        ("Does the company offer Provident Fund, Gratuity, and NPS?", "Provident Fund"),
        ("What other employee benefits are offered?", "wellness"),
    ],
)
def test_benefits_queries(engine: HRChatbotEngine, query: str, expected_substring: str):
    res = engine.generate_response(query)
    assert res["valid"] is True
    assert res["is_fallback"] is False
    assert res["category"] == "Benefits and Compensation"
    assert expected_substring.lower() in res["reply"].lower()


@pytest.mark.parametrize(
    "query,expected_substring",
    [
        ("How do I file a formal complaint or grievance?", "Informal Resolution"),
        ("How does HR investigate a complaint and handle appeals?", "Appeal"),
    ],
)
def test_grievance_queries(engine: HRChatbotEngine, query: str, expected_substring: str):
    res = engine.generate_response(query)
    assert res["valid"] is True
    assert res["is_fallback"] is False
    assert res["category"] == "Grievance Redressal"
    assert expected_substring.lower() in res["reply"].lower()


@pytest.mark.parametrize(
    "query,expected_substring",
    [
        ("When are mid-year and annual performance reviews conducted?", "Mid-Year Review"),
        ("What are the promotion criteria and salary revision rules?", "Promotion criteria"),
    ],
)
def test_performance_review_queries(engine: HRChatbotEngine, query: str, expected_substring: str):
    res = engine.generate_response(query)
    assert res["valid"] is True
    assert res["is_fallback"] is False
    assert res["category"] == "Performance Review"
    assert expected_substring.lower() in res["reply"].lower()


# ----------------------------------------------------------------------
# 4. Unknown Queries, Similarity Matching & Invalid Input
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "unknown_query",
    [
        "What is the weather on Mars today?",
        "Recipe for chocolate chip cookies",
        "zxqwkjhgfdsa",
    ],
)
def test_unknown_queries_fallback(engine: HRChatbotEngine, unknown_query: str):
    res = engine.generate_response(unknown_query)
    assert res["valid"] is True
    assert res["is_fallback"] is True
    assert res["similarity_score"] < engine.similarity_threshold


def test_similarity_matching_order(engine: HRChatbotEngine):
    matches = engine.retriever.retrieve("sick leave allowance", top_k=3)
    assert len(matches) >= 1
    assert matches[0]["policy"]["id"] == "leave_sick"
    assert matches[0]["similarity_score"] >= 0.15


@pytest.mark.parametrize("bad_input", ["", "   ", "a" * 505])
def test_invalid_input(engine: HRChatbotEngine, bad_input: str):
    res = engine.generate_response(bad_input)
    assert res["valid"] is False
    assert "error" in res


def test_tamil_language_response(engine: HRChatbotEngine):
    res = engine.generate_response("What is my sick leave allowance?", language="ta")
    assert res["valid"] is True
    assert "10 நாட்கள்" in res["reply"]


# ----------------------------------------------------------------------
# 5. Flask API Integration Tests
# ----------------------------------------------------------------------
def test_api_health_and_chat_flow(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"

    chat_res = client.post(
        "/api/chat",
        json={"message": "How many casual leaves do I get?", "language": "en"},
    )
    assert chat_res.status_code == 200
    data = chat_res.get_json()
    assert "12 days" in data["reply"]
    interaction_id = data["interaction_id"]
    conv_id = data["conversation_id"]

    # Feedback endpoint
    fb_res = client.post(
        "/api/feedback",
        json={"interaction_id": interaction_id, "rating": "helpful"},
    )
    assert fb_res.status_code == 200

    # History endpoint
    hist_res = client.get(f"/api/history/{conv_id}")
    assert hist_res.status_code == 200
    assert len(hist_res.get_json()["conversation"]["messages"]) == 2

    # Analytics endpoint
    analytics_res = client.get("/api/analytics")
    assert analytics_res.status_code == 200
    analytics = analytics_res.get_json()
    assert analytics["total_queries"] >= 1


def test_api_invalid_chat_request(client):
    res = client.post("/api/chat", json={"message": "   "})
    assert res.status_code == 400


def test_api_document_upload_and_retrieval(client):
    sample_txt = b"Sample Parking Policy: Employees receive free basement bike parking with an ID badge."
    upload_res = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(sample_txt), "parking_policy.txt")},
        content_type="multipart/form-data",
    )
    assert upload_res.status_code == 201

    chat_res = client.post(
        "/api/chat",
        json={"message": "Is basement bike parking free?"},
    )
    assert chat_res.status_code == 200
    data = chat_res.get_json()
    assert "basement bike parking" in data["reply"].lower()
    assert data["source"] == "uploaded_document"
