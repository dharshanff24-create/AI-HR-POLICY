# AI HR Policy Assistant

**Internship Task ID:** `AI-RH-010`  
**Program:** Data Alcott Systems — AI & Data Science Internship  

> **Disclaimer:** All HR policies included in `policies/hr_policies.json` are **sample internship policy data** created for Task `AI-RH-010` and are not verified real-world company policies. Uploaded TXT/PDF documents are also tagged as unverified external content.

---

## Project Overview

The **AI HR Policy Assistant** is a full-stack, NLP-powered web application built with Python, Flask, NLTK, and Scikit-learn. It enables employees to ask natural-language questions about HR policies—such as leave allowances, working hours, code of conduct, benefits, grievance redressal, and performance reviews—and receive accurate, context-aware answers through a modern SaaS dashboard interface.

Instead of relying on brittle keyword matching or external LLM APIs, the system implements a complete, transparent local NLP pipeline combining text normalization, lemmatization, supervised intent classification, TF-IDF vectorization, and cosine similarity matching against a JSON knowledge base.

---

## Key Features

- **Full NLP Pipeline:** Lowercasing, special-character removal, NLTK tokenization, stopword removal, WordNet lemmatization, Logistic Regression intent classification, and TF-IDF + Cosine Similarity policy retrieval with a similarity threshold and meaningful fallback.
- **Comprehensive HR Policy Coverage (Sample Data):**
  - **Leave Policy:** Casual (12/yr), Sick (10/yr), Earned (15/yr), Maternity (180 days), Paternity (15 days), application process, and encashment.
  - **Working Hours:** Mon–Fri 9 AM–6 PM, Lunch 1–2 PM, 40 hrs/week, flexible start (8–10 AM), WFH (2 days/week with manager approval), overtime & comp-off.
  - **Code of Conduct:** Professional behavior, ethics, confidentiality, anti-discrimination, anti-harassment, dress code.
  - **Benefits & Compensation:** Health, personal accident, and life insurance; Provident Fund (PF), Gratuity, NPS, and wellness/learning perks.
  - **Grievance Redressal:** Informal resolution, formal complaint, HR investigation, resolution, appeal procedure, confidentiality.
  - **Performance Review:** Mid-year & annual reviews, ratings, promotion criteria, salary revision.
  - **General FAQ:** Greetings, help commands, thank-you responses, and unknown-query fallback.
- **Modern SaaS Dashboard UI:** Clean white and dark navy theme, responsive mobile/tablet/desktop layout, typing indicator, timestamps, suggested question chips, expandable NLP pipeline trace, and chat history management.
- **Bilingual Support (English & Tamil):** Toggle between `EN` and `தமிழ்` for both UI labels and policy responses.
- **Admin Analytics Dashboard (`/admin`):** Real-time JSON-backed metrics for total queries, total conversations, average cosine similarity, most requested policies, intent distribution, feedback satisfaction rate, and recent interactions.
- **Policy Hub & Document Upload (`/dashboard`):** Add/delete HR policies in JSON and upload `.txt` or `.pdf` HR documents for immediate TF-IDF indexing.
- **Feedback System:** Helpful / Not Helpful ratings on every assistant response.

---

## Technology Stack

- **Backend:** Python 3.12, Flask 3.1.0, Werkzeug
- **NLP & Machine Learning:** NLTK 3.9.1 (`punkt`, `stopwords`, `wordnet`), Scikit-learn 1.6.1 (`TfidfVectorizer`, `LogisticRegression`, `cosine_similarity`)
- **Document Parsing:** `pypdf` 5.3.1
- **Frontend:** HTML5, CSS3, Vanilla JavaScript
- **Storage:** JSON files (`policies/hr_policies.json`, `data/chat_logs.json`, `data/feedback.json`, `data/uploaded_docs.json`) — no database required
- **Testing:** `pytest` 8.3.5

---

## NLP Workflow

```text
User Query
   │
   ▼
1. Lowercasing & Special Character Removal
   │
   ▼
2. NLTK Tokenization & Stopword Removal
   │
   ▼
3. WordNet Lemmatization (Verb + Noun)
   │
   ├──► 4a. Intent Classification (TF-IDF + Logistic Regression)
   │         └─ Detects greeting / thanks / help / HR policy category
   │
   └──► 4b. Policy Retrieval (TF-IDF N-gram Vectorizer + Cosine Similarity)
             ├─ Score >= 0.15 Threshold ──► Return Best Matching Policy + Related Links
             └─ Score <  0.15 Threshold ──► Return Meaningful Fallback Response
```

---

## Project Folder Structure

```text
hr-policy-assistant/
├── app.py                      # Flask application & REST API endpoints
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── INTERNSHIP_REPORT.md        # 1-2 page internship project report
├── policies/
│   └── hr_policies.json        # Sample HR policy knowledge base (EN & TA)
├── chatbot/
│   ├── __init__.py
│   ├── nlp_processor.py        # 5-step NLTK preprocessing pipeline
│   ├── intent_classifier.py    # TF-IDF + Logistic Regression intent model
│   ├── policy_retriever.py     # TF-IDF + Cosine Similarity retrieval engine
│   └── response_generator.py   # End-to-end orchestrator & fallback handling
├── data/
│   ├── chat_logs.json          # Conversation & interaction logs
│   ├── feedback.json           # Helpful / Not Helpful feedback logs
│   └── uploaded_docs.json      # Indexed chunks from uploaded TXT/PDF files
├── templates/
│   ├── index.html              # AI HR Chatbot interface
│   ├── dashboard.html          # Policy Management & Document Upload UI
│   └── admin.html              # Admin Analytics Dashboard
├── static/
│   ├── css/
│   │   └── style.css           # SaaS dashboard styles
│   └── js/
│       └── script.js           # Frontend logic, API integration & i18n
└── tests/
    └── test_chatbot.py         # Automated pytest suite
```

---

## Installation Instructions

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
3. **Download required NLTK corpora:**
   ```powershell
   python -c "from chatbot.nlp_processor import ensure_nltk_data; ensure_nltk_data()"
   ```

---

## How to Run the Project

```powershell
.\venv\Scripts\python.exe app.py
```

Open your browser and navigate to:
- **HR Chatbot:** `http://127.0.0.1:5000/`
- **Policy Hub & Upload:** `http://127.0.0.1:5000/dashboard`
- **Admin Analytics:** `http://127.0.0.1:5000/admin`

Run automated tests:
```powershell
.\venv\Scripts\pytest.exe -v
```

---

## Example Chatbot Questions

- *"How many leaves do I get?"*
- *"Tell me about annual leave."*
- *"What is my sick leave allowance?"*
- *"What is the work from home policy?"*
- *"When is lunch break and what are the flexible start timings?"*
- *"Tell me about health insurance, Provident Fund, and NPS."*
- *"How do I file a formal grievance?"*
- *"When are mid-year and annual performance reviews conducted?"*

---

## Screenshots

- **Chatbot Interface (`/`):** Features dark-navy sidebar with chat history, bilingual `EN`/`தமிழ்` toggle, suggested question chips, typing indicator, NLP match score pills, and feedback buttons.
- **Policy Hub (`/dashboard`):** Features TXT/PDF document upload with unverified source tagging and a live policy CRUD manager.
- **Admin Analytics (`/admin`):** Displays KPI cards, top requested policies, intent classification breakdown, and recent interaction logs.

*(Run the application locally to capture live screenshots for your internship submission.)*

---

## GitHub Repository

- **Task ID:** `AI-RH-010`
- **Organization:** Data Alcott Systems (AI & Data Science Internship)
- Initialize and push to your GitHub repository:
  ```bash
  git init
  git add .
  git commit -m "Complete AI HR Policy Assistant (AI-RH-010)"
  ```
