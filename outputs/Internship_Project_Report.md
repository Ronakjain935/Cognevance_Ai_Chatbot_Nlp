# INTERNSHIP PROJECT REPORT

**Project Title:** AI Chatbot Using Natural Language Processing (NLP)  
**Organization:** Cognevance Technologies  
**Domain:** Natural Language Processing & Supervised Machine Learning  
**Program:** B.Tech (Computer Science & Engineering) Internship  
**Technology Stack:** Python, NLTK, Scikit-learn (TF-IDF + Logistic Regression), JSON, Streamlit, Pytest  

---

## Abstract

This project presents the design, implementation, testing, and deployment readiness of an **intent-based AI Chatbot** developed for **Cognevance Technologies** using classical **Natural Language Processing (NLP)** and **Machine Learning (ML)** techniques. Rather than relying on heavy generative Large Language Models (LLMs), the system uses a lightweight, deterministic, and explainable classification pipeline built with **Python**, **NLTK**, **Scikit-learn**, **JSON**, and **Streamlit**.

User queries are processed through a five-step NLP pipeline consisting of lowercasing, regular-expression cleaning, word tokenization, customized stopword removal, and Porter stemming. The cleaned text is transformed into numerical feature vectors using a **TF-IDF (Term Frequency–Inverse Document Frequency) Vectorizer** configured with unigrams and bigrams (`ngram_range=(1, 2)`). A multi-class **Logistic Regression** classifier predicts the user's intent across **18 distinct intent categories** defined in a structured dataset (`data/intents.json`, containing **252 training patterns**). A probability-based **confidence threshold** (`0.25`) filters out ambiguous, out-of-domain, or nonsensical inputs and routes them to polite fallback responses.

Evaluated on an 80/20 stratified train–test split (`201` training samples and `51` test samples), the model achieved **`86.27%` hold-out test accuracy** with a **macro-average F1-score of `0.87`**. All automated unit and integration tests (`5/5` in `pytest`) and Streamlit UI smoke checks (`AppTest`) passed successfully.

---

## Table of Contents

1. Introduction  
2. Problem Statement & Project Objectives  
3. Technologies & Tools Used  
4. System Architecture & Workflow  
5. Dataset Design (`intents.json`)  
6. NLP Preprocessing & Feature Engineering  
7. Machine Learning Model Training & Evaluation  
8. Chatbot Inference Engine & Streamlit Interface  
9. Testing & Verification Results  
10. Deployment & Version Control Strategy  
11. Limitations & Future Enhancements  
12. Conclusion  
13. References  

---

## 1. Introduction

Conversational agents (chatbots) are widely used by technology companies and educational platforms to automate first-level customer support, answer frequently asked questions, and guide users through services and onboarding processes. In many real-world business scenarios, organizations need responses that are **accurate, predictable, fast, and strictly grounded in approved company information**.

An **intent-based NLP chatbot** meets these requirements effectively. Instead of generating free-form text from scratch, it classifies a user's incoming sentence into a predefined **intent** (such as `greeting`, `internship_info`, `services`, or `contact_info`) and returns a curated response associated with that intent. This project implements such a system from scratch in a modular, beginner-friendly Python codebase suitable for academic and industry internship evaluation.

---

## 2. Problem Statement & Project Objectives

### 2.1 Problem Statement
Students, applicants, and visitors frequently ask repetitive questions about Cognevance Technologies—including company background, technical services, internship eligibility, duration, stipend/certificates, contact details, and how the NLP project works. Answering these queries manually consumes time and causes delayed responses.

### 2.2 Project Objectives
1. Build an automated conversational assistant capable of understanding basic natural-language queries.
2. Clean and normalize raw user text using classical **NLTK** preprocessing techniques.
3. Convert normalized text into numerical representations using **TF-IDF Vectorization**.
4. Train and evaluate a supervised **Logistic Regression** intent classifier using **Scikit-learn**.
5. Implement a **confidence threshold** and **fallback mechanism** to safely handle unknown, empty, or gibberish messages.
6. Provide an interactive, responsive chat web interface using **Streamlit**.
7. Deliver comprehensive automated tests, documentation, and cloud deployment readiness.

---

## 3. Technologies & Tools Used

| Component | Technology / Library | Purpose in Project |
|---|---|---|
| Programming Language | **Python (3.10+)** | Core application logic, training, and inference |
| NLP Preprocessing | **NLTK** (`word_tokenize`, `stopwords`, `PorterStemmer`) | Tokenization, stopword filtering, and word stemming |
| Feature Extraction | **Scikit-learn `TfidfVectorizer`** | Converts cleaned text into weighted unigram/bigram vectors |
| ML Classifier | **Scikit-learn `LogisticRegression`** | Predicts intent class and probability scores (`predict_proba`) |
| Model Persistence | **Joblib** | Saves and loads the trained classifier and TF-IDF vectorizer |
| Dataset Storage | **JSON** (`data/intents.json`) | Stores intent tags, example patterns, and responses |
| Web Frontend | **Streamlit** (`app.py`) | Renders chat bubbles, sidebar controls, and chat history |
| Testing | **Pytest** (`tests/test_chatbot.py`) | Automated verification of preprocessing, intents, and fallbacks |
| Development & VCS | **VS Code, Git, GitHub** | Code authoring, version control, and cloud deployment source |

---

## 4. System Architecture & Workflow

The project follows a clean modular architecture under the root directory `cognevance_ai_chatbot_nlp/`:

```text
cognevance_ai_chatbot_nlp/
├── app.py                     # Streamlit web application
├── requirements.txt           # Project dependencies
├── README.md                  # Documentation & setup instructions
├── .gitignore                 # Git ignore rules
├── data/
│   └── intents.json           # 18 intents (252 patterns) + fallback responses
├── src/
│   ├── __init__.py            # Package initialization
│   ├── preprocess.py          # NLP text cleaning & stemming pipeline
│   ├── train.py               # Model training, evaluation & serialization
│   └── chatbot.py             # Inference engine & CLI test runner
├── models/
│   ├── intent_classifier.joblib
│   └── tfidf_vectorizer.joblib
├── outputs/
│   └── training_metrics.txt   # Hold-out accuracy & classification report
├── screenshots/               # UI demo screenshots
└── tests/
    └── test_chatbot.py        # Automated test suite
```

### End-to-End Execution Flow

1. **Offline Training Phase (`src/train.py`):**
   - Reads patterns and tags from `data/intents.json`.
   - Runs `preprocess_text()` on every pattern.
   - Splits data into 80% training and 20% testing (`stratify=labels`) to measure generalization.
   - Refits `TfidfVectorizer` and `LogisticRegression` on 100% of patterns and saves `.joblib` files to `models/`.
   - Writes evaluation results to `outputs/training_metrics.txt`.

2. **Live Inference Phase (`src/chatbot.py` + `app.py`):**
   - Loads `intent_classifier.joblib`, `tfidf_vectorizer.joblib`, and `intents.json` (auto-training if `.joblib` artifacts are absent).
   - Accepts a user message from the Streamlit chat input box (`st.chat_input`) or sidebar quick prompts.
   - Preprocesses the message with the exact same `preprocess_text()` function used during training.
   - Checks for empty text or zero vocabulary overlap (`features.nnz == 0`).
   - Computes class probabilities with `model.predict_proba()` and compares the maximum probability against `confidence_threshold` (`0.25` by default).
   - Displays either a matched intent response or a polite fallback response inside `st.chat_message` bubbles.

---

## 5. Dataset Design (`data/intents.json`)

The dataset is stored in structured JSON format with two top-level keys: `"intents"` and `"fallback_responses"`. Each intent object contains:
- `"tag"`: Unique class label predicted by the classifier.
- `"patterns"`: 14 natural-language training variations per intent (`18 × 14 = 252` total patterns).
- `"responses"`: 2–3 curated replies randomly selected at runtime to keep conversations natural.

### Summary of the 18 Intent Categories

| # | Intent Tag | Topic Covered | Patterns |
|---|---|---|---|
| 1 | `greeting` | Hellos, good morning/afternoon/evening, greetings | 14 |
| 2 | `goodbye` | Farewells, exit, quit chat | 14 |
| 3 | `thanks` | Gratitude and appreciation messages | 14 |
| 4 | `about_bot` | Chatbot identity and role | 14 |
| 5 | `capabilities` | Supported topics and help menu | 14 |
| 6 | `about_company` | Overview and mission of Cognevance Technologies | 14 |
| 7 | `services` | Software, web, data analytics, and AI/ML services | 14 |
| 8 | `technologies` | Tech stack, Python, NLTK, Scikit-learn, Streamlit | 14 |
| 9 | `internship_info` | Cognevance internship program details | 14 |
| 10 | `internship_eligibility` | B.Tech/CS eligibility, prerequisites, fresher rules | 14 |
| 11 | `internship_duration_stipend` | Program weeks/months, stipend, completion certificate | 14 |
| 12 | `project_overview` | Intent-based architecture and 4-step workflow | 14 |
| 13 | `nlp_explanation` | Tokenization, stopwords, stemming, TF-IDF concepts | 14 |
| 14 | `ml_model_info` | Logistic Regression, `predict_proba`, evaluation metrics | 14 |
| 15 | `contact_info` | Email, support, and mentor communication channels | 14 |
| 16 | `office_location` | Remote/hybrid internship model and location info | 14 |
| 17 | `small_talk_how_are_you` | Conversational well-being small talk | 14 |
| 18 | `creator_info` | Project author and intern developer details | 14 |

---

## 6. NLP Preprocessing & Feature Engineering

### 6.1 Preprocessing Pipeline (`src/preprocess.py`)

Raw text contains uppercase letters, punctuation, filler words, and word inflections that introduce noise. `preprocess_text()` applies five deterministic transformations:

1. **Lowercasing (`text.lower()`):** Ensures `"Hello"` and `"hello"` map to the same token.
2. **Regex Cleaning (`re.sub(r"[^a-z\s]", " ", text)`):** Strips punctuation, numbers, and symbols, collapsing extra whitespace.
3. **Word Tokenization (`nltk.word_tokenize`):** Splits cleaned text into individual word tokens.
4. **Stopword Removal:** Filters common English stopwords while preserving `PRESERVED_WORDS` (`"what"`, `"who"`, `"where"`, `"when"`, `"why"`, `"how"`, `"which"`, `"can"`, `"do"`, `"are"`, `"you"`, `"your"`, `"not"`, `"no"`). Retaining these words prevents short conversational queries like `"Who are you?"` or `"How are you?"` from losing all discriminative tokens. If every token is a stopword, a fallback preserves the original tokens so the classifier does not receive an empty string.
5. **Stemming (`PorterStemmer`):** Normalizes related word forms to a common root (e.g., `"technologies"` → `"technolog"`, `"learning"` → `"learn"`).

**Example Transformation:**
- Input: `"Tell me about Cognevance Technologies!"`
- Cleaned: `"tell me about cognevance technologies"`
- Tokens: `["tell", "me", "about", "cognevance", "technologies"]`
- After Stopword Removal: `["tell", "cognevance", "technologies"]`
- After Stemming: `"tell cognev technolog"`

### 6.2 Feature Extraction (`TfidfVectorizer`)
The `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` converts preprocessed strings into numerical vectors:
- **Unigrams & Bigrams (`ngram_range=(1, 2)`):** Captures both single words (e.g., `"internship"`) and adjacent pairs (e.g., `"who are"`, `"are you"`), significantly improving disambiguation between intents like `about_bot` and `creator_info`.
- **Sublinear TF Scaling (`sublinear_tf=True`):** Applies $1 + \log(\text{tf})$ dampening so repeated words do not overly dominate feature weights.

---

## 7. Machine Learning Model Training & Evaluation

### 7.1 Algorithm Choice: Logistic Regression
`LogisticRegression(max_iter=1000, C=3.0, random_state=42)` was selected because:
- It performs strongly on sparse, high-dimensional TF-IDF text matrices.
- Training takes less than a second on CPU without requiring GPU hardware.
- It natively produces calibrated class probabilities via `predict_proba()`, enabling reliable confidence thresholding.

### 7.2 Evaluation Results (`outputs/training_metrics.txt`)

- **Dataset Split:** `201` training samples / `51` hold-out test samples (80/20 stratified split)
- **Hold-out Test Accuracy:** **`86.27%`** (`0.8627`)
- **Macro Average:** Precision `0.89`, Recall `0.87`, F1-Score `0.87`
- **Weighted Average:** Precision `0.89`, Recall `0.86`, F1-Score `0.86`

#### Per-Class Classification Report

| Intent Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| `about_bot` | 1.00 | 1.00 | 1.00 | 2 |
| `about_company` | 1.00 | 1.00 | 1.00 | 2 |
| `capabilities` | 1.00 | 0.67 | 0.80 | 3 |
| `contact_info` | 1.00 | 1.00 | 1.00 | 3 |
| `creator_info` | 1.00 | 0.67 | 0.80 | 3 |
| `goodbye` | 1.00 | 1.00 | 1.00 | 3 |
| `greeting` | 1.00 | 0.67 | 0.80 | 3 |
| `internship_duration_stipend` | 1.00 | 0.67 | 0.80 | 3 |
| `internship_eligibility` | 1.00 | 1.00 | 1.00 | 2 |
| `internship_info` | 0.67 | 0.67 | 0.67 | 3 |
| `ml_model_info` | 1.00 | 1.00 | 1.00 | 3 |
| `nlp_explanation` | 0.67 | 0.67 | 0.67 | 3 |
| `office_location` | 1.00 | 1.00 | 1.00 | 3 |
| `project_overview` | 0.60 | 1.00 | 0.75 | 3 |
| `services` | 0.75 | 1.00 | 0.86 | 3 |
| `small_talk_how_are_you` | 0.75 | 1.00 | 0.86 | 3 |
| `technologies` | 0.67 | 0.67 | 0.67 | 3 |
| `thanks` | 1.00 | 1.00 | 1.00 | 3 |

---

## 8. Chatbot Inference Engine & Streamlit Interface

### 8.1 Inference & Fallback Logic (`src/chatbot.py`)
`CognevanceChatbot` handles edge cases safely:
- **Empty or symbol-only input** (`""`, `"   "`, `"!!!???"`) → immediately returns `intent="fallback"`, `confidence=0.0`, `is_fallback=True`.
- **Zero vocabulary overlap (`features.nnz == 0`)** (e.g., `"asdfghjkl xyz"`, `"Order a pizza for me"`) → returns `intent="fallback"` with `0.0` confidence instead of guessing randomly.
- **Low-confidence predictions (`confidence < 0.25`)** → triggers a friendly fallback message asking the user to rephrase.

### 8.2 Streamlit Web UI (`app.py`)
The Streamlit frontend provides:
- A styled hero header identifying the project as a classical NLP & ML assistant.
- Standard `st.chat_message` bubbles for user and assistant messages, persisted in `st.session_state.messages`.
- Sidebar controls for adjusting the **Confidence Threshold** (`0.10` to `0.80`), toggling **intent & confidence** debug badges, **Clear Conversation**, and 5 one-click **Try Asking** sample prompts.
- `@st.cache_resource` caching so the trained model loads once across UI interactions.

---

## 9. Testing & Verification Results

### 9.1 Automated Pytest Suite (`tests/test_chatbot.py`)
Running `python -m pytest -v` verified **5 out of 5 tests passing in `3.50s`**:
1. `test_dataset_structure` — Verified ≥ 15 intents, valid patterns, responses, and fallback responses.
2. `test_preprocessing_pipeline` — Verified lowercasing, cleaning, tokenization, stemming, and empty-string handling.
3. `test_known_intent_predictions` — Verified accurate classification across 9 core user queries.
4. `test_noisy_and_misspelled_inputs` — Verified handling of slang/minor typos when domain keywords match, and safe fallback when core keywords are unrecognized (`"helooo xyzzy"`).
5. `test_unknown_and_empty_inputs_trigger_fallback` — Verified empty strings, punctuation, gibberish, and out-of-domain questions trigger fallback.

### 9.2 Sample Interactive Verification (`python tests/test_chatbot.py`)

| User Input | Preprocessed Output | Predicted Intent | Confidence | Fallback? |
|---|---|---|---|---|
| `"Hi there"` | `"hi"` | `greeting` | 63.03% | False |
| `"Who are you?"` | `"who are you"` | `about_bot` | 60.52% | False |
| `"Tell me about Cognevance internship"` | `"tell cognev internship"` | `internship_info` | 47.59% | False |
| `"What is TF-IDF Vectorizer?"` | `"what tf idf vector"` | `nlp_explanation` | 46.47% | False |
| `"helo cognevance contact"` | `"helo cognev contact"` | `contact_info` | 48.97% | False |
| `"asdfghjkl xyz"` | `"asdfghjkl xyz"` | `fallback` | 0.00% | True |
| `"Order a pizza for me"` | `"order pizza"` | `fallback` | 0.00% | True |

### 9.3 Streamlit UI Smoke Test
Using `streamlit.testing.v1.AppTest`, `app.py` initialized without exceptions, accepted `"Tell me about the internship"`, and rendered `3` chat messages cleanly.

---

## 10. Deployment & Version Control Strategy

1. **GitHub Repository (`cognevance_ai_chatbot_nlp`):**
   - All source files, `data/intents.json`, `models/*.joblib`, `outputs/training_metrics.txt`, `requirements.txt`, `README.md`, and `.gitignore` are structured for clean version control.
2. **Streamlit Community Cloud:**
   - Connects directly to the GitHub `main` branch with `app.py` as the entry point.
   - `requirements.txt` installs all dependencies, and `ensure_nltk_resources()` automatically fetches `punkt`, `punkt_tab`, and `stopwords` if not cached on the cloud container.

---

## 11. Limitations & Future Enhancements

### Current Limitations
- **Out-of-Vocabulary Typos:** Word-level TF-IDF drops misspelled rare keywords if no other matching domain word is present in the sentence.
- **Static Knowledge Base:** Responses are selected from predefined lists in `data/intents.json` rather than querying live databases.
- **Single-Turn Context:** Each message is classified independently without multi-turn slot filling.

### Future Enhancements
1. **Fuzzy Spell Correction:** Integrate `RapidFuzz` or `difflib` before tokenization to normalize typos.
2. **Lemmatization:** Evaluate `WordNetLemmatizer` for dictionary-accurate root words instead of stem truncation.
3. **Dataset Expansion & Feedback Loop:** Log fallback queries to continuously expand `intents.json`.
4. **Synonym & Entity Extraction:** Add rule-based entity extraction (names, dates, emails) alongside intent classification.

---

## 12. Conclusion

The **AI Chatbot Using NLP** project successfully achieves all objectives set for the **Cognevance Technologies** internship. It demonstrates a complete, end-to-end applied machine learning workflow—spanning structured JSON dataset design, NLTK text preprocessing, TF-IDF feature engineering, Logistic Regression classification, confidence-based fallback safety, automated `pytest` verification, and an interactive Streamlit web interface. The codebase is modular, reproducible, well-documented, and ready for GitHub hosting and Streamlit Community Cloud deployment.

---

## 13. References

1. NLTK (Natural Language Toolkit) Documentation — https://www.nltk.org/  
2. Scikit-learn Documentation (`TfidfVectorizer`, `LogisticRegression`, `classification_report`) — https://scikit-learn.org/stable/  
3. Streamlit Documentation (`st.chat_input`, `st.chat_message`, `AppTest`) — https://docs.streamlit.io/  
4. Pytest Testing Framework Documentation — https://docs.pytest.org/  
5. Jurafsky, D., & Martin, J. H. *Speech and Language Processing* (Text Classification & Vector Semantics).  
