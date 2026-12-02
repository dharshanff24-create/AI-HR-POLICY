"""AI HR Policy Assistant - Flask Backend Application (Task ID: AI-RH-010)."""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List

from flask import Flask, jsonify, render_template, request
from pypdf import PdfReader
from werkzeug.utils import secure_filename

from chatbot.response_generator import HRChatbotEngine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POLICIES_PATH = os.path.join(BASE_DIR, "policies", "hr_policies.json")
DATA_DIR = os.path.join(BASE_DIR, "data")
CHAT_LOGS_PATH = os.path.join(DATA_DIR, "chat_logs.json")
FEEDBACK_PATH = os.path.join(DATA_DIR, "feedback.json")
UPLOADED_DOCS_PATH = os.path.join(DATA_DIR, "uploaded_docs.json")
UPLOADS_DIR = os.path.join(DATA_DIR, "uploads")

ALLOWED_EXTENSIONS = {"txt", "pdf"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB

file_lock = threading.Lock()


def _ensure_data_files() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    if not os.path.exists(CHAT_LOGS_PATH):
        _write_json(CHAT_LOGS_PATH, {"conversations": [], "interactions": []})
    if not os.path.exists(FEEDBACK_PATH):
        _write_json(FEEDBACK_PATH, {"feedback": []})
    if not os.path.exists(UPLOADED_DOCS_PATH):
        _write_json(UPLOADED_DOCS_PATH, {"documents": []})


def _read_json(path: str, default: Any) -> Any:
    with file_lock:
        if not os.path.exists(path):
            return default
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


def _write_json(path: str, payload: Any) -> None:
    with file_lock:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _extract_text_from_file(filepath: str, ext: str) -> str:
    if ext == "txt":
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    if ext == "pdf":
        reader = PdfReader(filepath)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)
    return ""


def _chunk_text(text: str, filename: str, max_chars: int = 500) -> List[Dict]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    chunks: List[Dict] = []
    buffer = ""

    for para in paragraphs:
        if len(buffer) + len(para) + 1 <= max_chars:
            buffer = f"{buffer}\n{para}".strip()
        else:
            if buffer:
                chunks.append(buffer)
            if len(para) <= max_chars:
                buffer = para
            else:
                # Split long paragraph into sentences or slices
                for i in range(0, len(para), max_chars):
                    chunks.append(para[i : i + max_chars].strip())
                buffer = ""
    if buffer:
        chunks.append(buffer)

    return [
        {
            "id": f"doc_{uuid.uuid4().hex[:8]}_{idx}",
            "title": f"{filename} (Section {idx + 1})",
            "filename": filename,
            "content": chunk,
        }
        for idx, chunk in enumerate(chunks)
        if len(chunk) > 20
    ]


def create_app(
    policies_path: str = POLICIES_PATH,
    uploaded_docs_path: str = UPLOADED_DOCS_PATH,
) -> Flask:
    _ensure_data_files()

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    app.config["POLICIES_PATH"] = policies_path
    app.config["UPLOADED_DOCS_PATH"] = uploaded_docs_path

    engine = HRChatbotEngine(
        policies_path=policies_path,
        uploaded_docs_path=uploaded_docs_path,
        similarity_threshold=0.15,
    )
    app.config["CHATBOT_ENGINE"] = engine

    # ------------------------------------------------------------------
    # Page Routes
    # ------------------------------------------------------------------
    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/dashboard")
    def dashboard():
        return render_template("dashboard.html")

    @app.route("/admin")
    def admin():
        return render_template("admin.html")

    # ------------------------------------------------------------------
    # Chatbot & History APIs
    # ------------------------------------------------------------------
    @app.route("/api/health", methods=["GET"])
    def health():
        docs_data = _read_json(app.config["UPLOADED_DOCS_PATH"], {"documents": []})
        return jsonify(
            {
                "status": "ok",
                "task_id": "AI-RH-010",
                "policies_count": len(engine.policies),
                "uploaded_docs_count": len(docs_data.get("documents", [])),
                "nltk_status": engine.nlp.nltk_status,
            }
        )

    @app.route("/api/chat", methods=["POST"])
    def chat():
        if not request.is_json:
            return jsonify({"error": "Request body must be JSON."}), 400

        payload = request.get_json(silent=True) or {}
        message = payload.get("message", "")
        language = payload.get("language", "en")
        conversation_id = payload.get("conversation_id") or f"conv_{uuid.uuid4().hex[:10]}"

        result = engine.generate_response(message, language=language)
        if not result.get("valid"):
            return jsonify(result), 400

        timestamp = _now_iso()
        interaction_id = f"int_{uuid.uuid4().hex[:10]}"

        # Persist to chat_logs.json
        logs = _read_json(CHAT_LOGS_PATH, {"conversations": [], "interactions": []})
        interaction_record = {
            "id": interaction_id,
            "conversation_id": conversation_id,
            "timestamp": timestamp,
            "language": language,
            "user_message": message.strip(),
            "bot_reply": result["reply"],
            "intent": result["intent"],
            "intent_confidence": result["intent_confidence"],
            "similarity_score": result["similarity_score"],
            "matched_policy_id": result["matched_policy_id"],
            "matched_policy_title": result["matched_policy_title"],
            "category": result["category"],
            "source": result["source"],
            "is_fallback": result["is_fallback"],
        }
        logs["interactions"].append(interaction_record)

        conv = next(
            (c for c in logs["conversations"] if c["id"] == conversation_id),
            None,
        )
        if conv is None:
            title_preview = message.strip()[:48] + ("..." if len(message.strip()) > 48 else "")
            conv = {
                "id": conversation_id,
                "title": title_preview,
                "created_at": timestamp,
                "updated_at": timestamp,
                "messages": [],
            }
            logs["conversations"].insert(0, conv)
        else:
            conv["updated_at"] = timestamp

        conv["messages"].append(
            {
                "id": f"msg_{uuid.uuid4().hex[:8]}",
                "interaction_id": interaction_id,
                "sender": "user",
                "text": message.strip(),
                "timestamp": timestamp,
            }
        )
        conv["messages"].append(
            {
                "id": f"msg_{uuid.uuid4().hex[:8]}",
                "interaction_id": interaction_id,
                "sender": "bot",
                "text": result["reply"],
                "intent": result["intent"],
                "similarity_score": result["similarity_score"],
                "category": result["category"],
                "matched_policy_title": result["matched_policy_title"],
                "source": result["source"],
                "is_fallback": result["is_fallback"],
                "related_policies": result["related_policies"],
                "timestamp": timestamp,
            }
        )

        _write_json(CHAT_LOGS_PATH, logs)

        return jsonify(
            {
                "interaction_id": interaction_id,
                "conversation_id": conversation_id,
                "timestamp": timestamp,
                **result,
            }
        )

    @app.route("/api/history", methods=["GET"])
    def get_history():
        logs = _read_json(CHAT_LOGS_PATH, {"conversations": [], "interactions": []})
        summaries = [
            {
                "id": c["id"],
                "title": c.get("title", "Conversation"),
                "created_at": c.get("created_at"),
                "updated_at": c.get("updated_at"),
                "message_count": len(c.get("messages", [])),
            }
            for c in logs.get("conversations", [])
        ]
        return jsonify({"conversations": summaries})

    @app.route("/api/history/<conversation_id>", methods=["GET"])
    def get_conversation(conversation_id: str):
        logs = _read_json(CHAT_LOGS_PATH, {"conversations": [], "interactions": []})
        conv = next(
            (c for c in logs.get("conversations", []) if c["id"] == conversation_id),
            None,
        )
        if conv is None:
            return jsonify({"error": "Conversation not found."}), 404
        return jsonify({"conversation": conv})

    @app.route("/api/history/<conversation_id>", methods=["DELETE"])
    def delete_conversation(conversation_id: str):
        logs = _read_json(CHAT_LOGS_PATH, {"conversations": [], "interactions": []})
        before = len(logs.get("conversations", []))
        logs["conversations"] = [
            c for c in logs.get("conversations", []) if c["id"] != conversation_id
        ]
        if len(logs["conversations"]) == before:
            return jsonify({"error": "Conversation not found."}), 404
        _write_json(CHAT_LOGS_PATH, logs)
        return jsonify({"status": "deleted", "conversation_id": conversation_id})

    # ------------------------------------------------------------------
    # Feedback API
    # ------------------------------------------------------------------
    @app.route("/api/feedback", methods=["POST"])
    def submit_feedback():
        if not request.is_json:
            return jsonify({"error": "Request body must be JSON."}), 400

        payload = request.get_json(silent=True) or {}
        interaction_id = (payload.get("interaction_id") or "").strip()
        rating = (payload.get("rating") or "").strip()
        comment = (payload.get("comment") or "").strip()

        if not interaction_id:
            return jsonify({"error": "interaction_id is required."}), 400
        if rating not in ("helpful", "not_helpful"):
            return jsonify({"error": "rating must be 'helpful' or 'not_helpful'."}), 400

        fb_data = _read_json(FEEDBACK_PATH, {"feedback": []})
        existing = next(
            (f for f in fb_data["feedback"] if f["interaction_id"] == interaction_id),
            None,
        )
        timestamp = _now_iso()
        if existing:
            existing["rating"] = rating
            existing["comment"] = comment
            existing["updated_at"] = timestamp
        else:
            fb_data["feedback"].append(
                {
                    "id": f"fb_{uuid.uuid4().hex[:8]}",
                    "interaction_id": interaction_id,
                    "rating": rating,
                    "comment": comment,
                    "created_at": timestamp,
                }
            )
        _write_json(FEEDBACK_PATH, fb_data)
        return jsonify({"status": "saved", "interaction_id": interaction_id, "rating": rating})

    # ------------------------------------------------------------------
    # Admin Analytics API
    # ------------------------------------------------------------------
    @app.route("/api/analytics", methods=["GET"])
    def get_analytics():
        logs = _read_json(CHAT_LOGS_PATH, {"conversations": [], "interactions": []})
        fb_data = _read_json(FEEDBACK_PATH, {"feedback": []})

        interactions = logs.get("interactions", [])
        conversations = logs.get("conversations", [])
        feedback_list = fb_data.get("feedback", [])

        total_queries = len(interactions)
        total_conversations = len(conversations)

        policy_counter = Counter(
            i["matched_policy_title"]
            for i in interactions
            if i.get("matched_policy_title") and not i.get("is_fallback")
        )
        top_policies = [
            {"title": title, "count": count}
            for title, count in policy_counter.most_common(6)
        ]

        intent_counter = Counter(i.get("intent", "unknown") for i in interactions)
        intent_stats = [
            {
                "intent": intent,
                "count": count,
                "percentage": round((count / total_queries) * 100, 1)
                if total_queries
                else 0.0,
            }
            for intent, count in intent_counter.most_common()
        ]

        helpful_count = sum(1 for f in feedback_list if f.get("rating") == "helpful")
        not_helpful_count = sum(
            1 for f in feedback_list if f.get("rating") == "not_helpful"
        )
        total_feedback = helpful_count + not_helpful_count
        satisfaction_rate = (
            round((helpful_count / total_feedback) * 100, 1)
            if total_feedback
            else 0.0
        )

        sim_scores = [
            float(i["similarity_score"])
            for i in interactions
            if i.get("similarity_score") is not None
        ]
        avg_similarity = (
            round(sum(sim_scores) / len(sim_scores), 3) if sim_scores else 0.0
        )

        fb_map = {f["interaction_id"]: f["rating"] for f in feedback_list}
        recent = []
        for item in reversed(interactions[-20:]):
            recent.append(
                {
                    **item,
                    "feedback": fb_map.get(item["id"]),
                }
            )

        return jsonify(
            {
                "total_queries": total_queries,
                "total_conversations": total_conversations,
                "average_similarity": avg_similarity,
                "top_policies": top_policies,
                "intent_stats": intent_stats,
                "feedback_stats": {
                    "helpful": helpful_count,
                    "not_helpful": not_helpful_count,
                    "total": total_feedback,
                    "satisfaction_rate": satisfaction_rate,
                },
                "recent_interactions": recent,
            }
        )

    # ------------------------------------------------------------------
    # Policy Management APIs
    # ------------------------------------------------------------------
    @app.route("/api/policies", methods=["GET"])
    def list_policies():
        data = _read_json(app.config["POLICIES_PATH"], {"metadata": {}, "policies": []})
        return jsonify(data)

    @app.route("/api/policies", methods=["POST"])
    def create_policy():
        if not request.is_json:
            return jsonify({"error": "Request body must be JSON."}), 400
        payload = request.get_json(silent=True) or {}

        title = (payload.get("title") or "").strip()
        category = (payload.get("category") or "").strip()
        answer = (payload.get("answer") or "").strip()
        if not title or not category or not answer:
            return jsonify({"error": "title, category, and answer are required."}), 400

        sample_questions = payload.get("sample_questions") or [title]
        if isinstance(sample_questions, str):
            sample_questions = [q.strip() for q in sample_questions.splitlines() if q.strip()]

        intent_slug = re.sub(r"[^a-z0-9]+", "_", category.lower()).strip("_") or "general_faq"
        new_policy = {
            "id": f"custom_{uuid.uuid4().hex[:8]}",
            "category": category,
            "intent": payload.get("intent") or intent_slug,
            "title": title,
            "title_ta": (payload.get("title_ta") or "").strip(),
            "sample_questions": sample_questions,
            "answer": answer,
            "answer_ta": (payload.get("answer_ta") or "").strip(),
            "source": "custom_admin_policy",
        }

        data = _read_json(app.config["POLICIES_PATH"], {"metadata": {}, "policies": []})
        data["policies"].append(new_policy)
        _write_json(app.config["POLICIES_PATH"], data)
        engine.reload_knowledge_base()
        return jsonify({"status": "created", "policy": new_policy}), 201

    @app.route("/api/policies/<policy_id>", methods=["PUT"])
    def update_policy(policy_id: str):
        if not request.is_json:
            return jsonify({"error": "Request body must be JSON."}), 400
        payload = request.get_json(silent=True) or {}

        data = _read_json(app.config["POLICIES_PATH"], {"metadata": {}, "policies": []})
        target = next((p for p in data["policies"] if p["id"] == policy_id), None)
        if target is None:
            return jsonify({"error": "Policy not found."}), 404

        for field in ("title", "title_ta", "category", "intent", "answer", "answer_ta"):
            if field in payload and isinstance(payload[field], str):
                target[field] = payload[field].strip()

        if "sample_questions" in payload:
            sq = payload["sample_questions"]
            if isinstance(sq, str):
                target["sample_questions"] = [
                    q.strip() for q in sq.splitlines() if q.strip()
                ]
            elif isinstance(sq, list):
                target["sample_questions"] = [str(q).strip() for q in sq if str(q).strip()]

        _write_json(app.config["POLICIES_PATH"], data)
        engine.reload_knowledge_base()
        return jsonify({"status": "updated", "policy": target})

    @app.route("/api/policies/<policy_id>", methods=["DELETE"])
    def delete_policy(policy_id: str):
        data = _read_json(app.config["POLICIES_PATH"], {"metadata": {}, "policies": []})
        before = len(data["policies"])
        data["policies"] = [p for p in data["policies"] if p["id"] != policy_id]
        if len(data["policies"]) == before:
            return jsonify({"error": "Policy not found."}), 404
        _write_json(app.config["POLICIES_PATH"], data)
        engine.reload_knowledge_base()
        return jsonify({"status": "deleted", "policy_id": policy_id})

    # ------------------------------------------------------------------
    # Document Upload APIs (TXT / PDF)
    # ------------------------------------------------------------------
    @app.route("/api/documents", methods=["GET"])
    def list_documents():
        doc_data = _read_json(app.config["UPLOADED_DOCS_PATH"], {"documents": []})
        summaries = [
            {
                "id": d["id"],
                "filename": d["filename"],
                "uploaded_at": d["uploaded_at"],
                "chunk_count": len(d.get("chunks", [])),
                "verified": False,
            }
            for d in doc_data.get("documents", [])
        ]
        return jsonify({"documents": summaries})

    @app.route("/api/documents/upload", methods=["POST"])
    def upload_document():
        if "file" not in request.files:
            return jsonify({"error": "No file part in request."}), 400
        file = request.files["file"]
        if not file or not file.filename:
            return jsonify({"error": "No file selected."}), 400

        filename = secure_filename(file.filename)
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if ext not in ALLOWED_EXTENSIONS:
            return jsonify({"error": "Only TXT and PDF files are supported."}), 400

        save_name = f"{uuid.uuid4().hex[:8]}_{filename}"
        save_path = os.path.join(UPLOADS_DIR, save_name)
        file.save(save_path)

        try:
            text = _extract_text_from_file(save_path, ext)
        except Exception as exc:
            return jsonify({"error": f"Failed to parse document: {exc}"}), 400

        if not text.strip():
            return jsonify({"error": "Uploaded document contains no extractable text."}), 400

        chunks = _chunk_text(text, filename)
        if not chunks:
            return jsonify({"error": "Document text was too short to index."}), 400

        doc_record = {
            "id": f"upload_{uuid.uuid4().hex[:8]}",
            "filename": filename,
            "stored_name": save_name,
            "uploaded_at": _now_iso(),
            "verified": False,
            "chunks": chunks,
        }
        doc_data = _read_json(app.config["UPLOADED_DOCS_PATH"], {"documents": []})
        doc_data["documents"].append(doc_record)
        _write_json(app.config["UPLOADED_DOCS_PATH"], doc_data)

        engine.reload_knowledge_base()
        return jsonify(
            {
                "status": "uploaded",
                "document": {
                    "id": doc_record["id"],
                    "filename": filename,
                    "chunk_count": len(chunks),
                    "verified": False,
                },
            }
        ), 201

    @app.route("/api/documents/<doc_id>", methods=["DELETE"])
    def delete_document(doc_id: str):
        doc_data = _read_json(app.config["UPLOADED_DOCS_PATH"], {"documents": []})
        before = len(doc_data.get("documents", []))
        doc_data["documents"] = [
            d for d in doc_data.get("documents", []) if d["id"] != doc_id
        ]
        if len(doc_data["documents"]) == before:
            return jsonify({"error": "Document not found."}), 404
        _write_json(app.config["UPLOADED_DOCS_PATH"], doc_data)
        engine.reload_knowledge_base()
        return jsonify({"status": "deleted", "doc_id": doc_id})

    @app.errorhandler(413)
    def too_large(_err):
        return jsonify({"error": "File exceeds 5 MB upload limit."}), 413

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="127.0.0.1", port=5000, debug=True)
