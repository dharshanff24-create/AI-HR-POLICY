# Internship Project Report: AI HR Policy Assistant

**Internship Task ID:** AI-RH-010  
**Organization:** Data Alcott Systems — AI & Data Science Internship  
**Project Title:** AI HR Policy Assistant  

---

## 1. Executive Summary

The **AI HR Policy Assistant** was developed to automate employee self-service for Human Resources policy inquiries using classical Natural Language Processing (NLP) and Information Retrieval techniques. Built with Python, Flask, NLTK, and Scikit-learn, the application provides an interactive, bilingual (English and Tamil) chatbot dashboard, a policy management and document-upload portal, and an admin analytics dashboard backed entirely by lightweight JSON storage.

*Note: All policy figures in the knowledge base represent sample internship policy data created for this project specification and are not verified real-world company policies.*

---

## 2. Problem Statement & Objectives

Employees frequently spend time searching through static HR manuals or emailing HR teams for routine questions regarding leave balances, working hours, benefits, and grievance procedures. Simple keyword-search tools fail when users phrase the same question differently (e.g., *"How many leaves do I get?"* vs. *"Tell me about annual leave"*).

**Key Objectives:**
1. Implement a structured 5-stage NLP preprocessing pipeline using NLTK.
2. Build an intent classifier and a TF-IDF + Cosine Similarity policy retrieval engine capable of handling varied natural-language phrasings.
3. Enforce a similarity threshold with meaningful fallback responses for out-of-scope queries.
4. Deliver a commercial-grade, responsive SaaS web interface with chat history, feedback collection, document upload (TXT/PDF), bilingual support, and admin analytics.

---

## 3. System Architecture & NLP Implementation

The codebase separates NLP logic (`chatbot/`), web APIs (`app.py`), data persistence (`policies/`, `data/`), and presentation (`templates/`, `static/`):

### 3.1 NLP Preprocessing (`chatbot/nlp_processor.py`)
Every incoming query passes through:
1. **Lowercasing** for case-insensitive normalization.
2. **Special Character Removal** via regex (`[^a-z0-9\s]`) to strip punctuation noise.
3. **Tokenization** using `nltk.word_tokenize`.
4. **Stopword Removal** using NLTK English stopwords (preserving domain-critical tokens such as `off` for *"comp off"* and *"time off"*).
5. **Lemmatization** using `WordNetLemmatizer` (verb and noun passes) to map inflections (e.g., *leaves* / *leaving* -> *leave*).

### 3.2 Intent Classification (`chatbot/intent_classifier.py`)
A `TfidfVectorizer` (unigrams and bigrams) paired with `LogisticRegression` classifies queries into conversational intents (`greeting`, `thanks`, `help`) and HR policy categories (`leave_policy`, `working_hours`, `code_of_conduct`, `benefits_compensation`, `grievance_redressal`, `performance_review`).

### 3.3 Policy Retrieval (`chatbot/policy_retriever.py`)
Each policy document's title, category, sample questions, and answer are preprocessed and indexed into a TF-IDF matrix. At query time, **Cosine Similarity** ranks all policies against the user query vector. A similarity threshold (`0.15`) filters out irrelevant matches so out-of-domain queries trigger a polite fallback response rather than a hallucinated answer.

### 3.4 Backend & Frontend Integration
- **Flask REST APIs:** `/api/chat`, `/api/history`, `/api/feedback`, `/api/analytics`, `/api/policies`, and `/api/documents/upload` handle JSON validation, thread-safe file logging, and dynamic model retraining when policies or documents are updated.
- **SaaS Dashboard:** Built with semantic HTML5, custom CSS3 (dark navy and clean white theme), and vanilla JavaScript featuring typing indicators, expandable NLP pipeline traces, and English/Tamil localization.

---

## 4. Testing & Verification

An automated `pytest` suite (`tests/test_chatbot.py`) was implemented to validate:
- NLP preprocessing stages (lowercasing, punctuation stripping, stopword removal, lemmatization).
- Conversational intents (greetings, thanks, help).
- All 6 HR policy categories with paraphrased queries.
- Unknown/out-of-scope query fallback behavior and invalid input handling (`400 Bad Request`).
- End-to-end Flask API flows including chat logging, feedback submission, analytics aggregation, and `.txt` document upload + retrieval.

---

## 5. Learning Outcomes

Through this internship project, I gained hands-on experience in:
- Designing modular, production-structured Python/Flask applications with clean separation of concerns.
- Applying NLTK preprocessing and Scikit-learn TF-IDF + Cosine Similarity for semantic information retrieval without heavy external LLM dependencies.
- Tuning similarity thresholds and combining intent classification with document retrieval to balance precision and fallback safety.
- Building responsive, accessible SaaS dashboards with real-time analytics, file parsing (`pypdf`), and automated `pytest` verification.
