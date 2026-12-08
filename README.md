# Cognevance AI Chatbot Using NLP

An intent-based **AI Chatbot** built with **Python**, **NLTK**, **Scikit-learn (TF-IDF + Logistic Regression)**, **JSON**, and **Streamlit** as a B.Tech Computer Science internship project for **Cognevance Technologies**.

> **Note:** This is a classical Natural Language Processing (NLP) & Machine Learning intent-classification chatbot—not a Generative AI or Large Language Model (LLM).

---

## Project Architecture & Workflow

```text
User Message
     │
     ▼
1. NLP Preprocessing (src/preprocess.py)
   - Lowercasing & Punctuation Removal
   - Word Tokenization (NLTK)
   - Stopword Removal (preserving question words)
   - Stemming (PorterStemmer)
     │
     ▼
2. Feature Extraction (TfidfVectorizer)
   - Converts cleaned text into TF-IDF numerical vectors (unigrams + bigrams)
     │
     ▼
3. Intent Classification (Logistic Regression)
   - Predicts intent tag + probability score (predict_proba)
     │
     ▼
4. Confidence Threshold Check (src/chatbot.py)
   - If confidence >= threshold -> return intent response from data/intents.json
   - If confidence < threshold  -> return polite fallback response
     │
     ▼
5. Streamlit Web UI (app.py)
```

---

## Folder Structure

```text
cognevance_ai_chatbot_nlp/
├── app.py                   # Streamlit web chat interface
├── requirements.txt         # Python dependencies
├── README.md                # Project documentation
├── .gitignore               # Ignored files (venv, cache, IDE configs)
├── data/
│   └── intents.json         # Intents, training patterns, and responses
├── src/
│   ├── __init__.py          # Package marker
│   ├── preprocess.py        # Text cleaning, tokenization, stopword removal, stemming
│   ├── train.py             # TF-IDF + Logistic Regression training & evaluation
│   └── chatbot.py           # Inference engine, confidence threshold, CLI mode
├── models/
│   ├── intent_classifier.joblib   # Trained Logistic Regression model
│   └── tfidf_vectorizer.joblib    # Fitted TF-IDF Vectorizer
├── outputs/
│   └── training_metrics.txt       # Accuracy and classification report
├── screenshots/
│   └── .gitkeep                   # Store Streamlit UI screenshots here
└── tests/
    └── test_chatbot.py      # Automated pytest test suite
```

---

## Quick Start (Windows PowerShell)

### 1. Create and Activate Virtual Environment

```powershell
cd cognevance_ai_chatbot_nlp
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 3. Train the Machine Learning Model

```powershell
python -m src.train
```

This generates:
- `models/intent_classifier.joblib`
- `models/tfidf_vectorizer.joblib`
- `outputs/training_metrics.txt`

### 4. Run Automated Tests

```powershell
pytest -v
```

Or run the sample verification script directly:

```powershell
python tests/test_chatbot.py
```

### 5. Launch the Streamlit Chatbot UI

```powershell
streamlit run app.py
```

---

## Model Performance

- **Dataset Size:** 252 patterns across 18 intents (`201` train / `51` test split, stratified 80/20)
- **Model:** `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` + `LogisticRegression(max_iter=1000, C=3.0)`
- **Hold-out Test Accuracy:** `86.27%` (macro avg F1: `0.87`, weighted avg F1: `0.86`)
- Full classification report is saved in `outputs/training_metrics.txt`.

---

## Screenshots

Save screenshots of your running Streamlit app inside the `screenshots/` folder (for example, `screenshots/chat_ui.png`) and embed them here:

```markdown
![Cognevance AI Chatbot UI](screenshots/chat_ui.png)
```

---

## Tech Stack

- **Language:** Python 3.10+
- **NLP:** NLTK (`word_tokenize`, `stopwords`, `PorterStemmer`)
- **Machine Learning:** Scikit-learn (`TfidfVectorizer`, `LogisticRegression`)
- **Serialization:** Joblib
- **Frontend:** Streamlit
- **Data Format:** JSON
- **Testing:** Pytest
