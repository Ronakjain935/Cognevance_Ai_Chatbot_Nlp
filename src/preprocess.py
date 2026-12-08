"""
NLP Text Preprocessing Module for the Cognevance AI Chatbot.

Implements the complete text-cleaning pipeline:
1. Lowercasing
2. Text cleaning (removing punctuation, numbers, and extra spaces)
3. Tokenization (NLTK word_tokenize)
4. Stopword removal (preserving key question words)
5. Stemming (NLTK PorterStemmer)
"""

import re
from typing import List

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

# Keep essential question words, pronouns, and negations so short conversational
# queries like "Who are you?" or "How are you?" retain discriminative meaning.
PRESERVED_WORDS = {
    "what",
    "who",
    "where",
    "when",
    "why",
    "how",
    "which",
    "can",
    "do",
    "are",
    "you",
    "your",
    "not",
    "no",
}

_STEMMER = PorterStemmer()
_STOP_WORDS_CACHE = None


def ensure_nltk_resources() -> None:
    """Ensure required NLTK tokenizer and stopword datasets are available."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
    ]
    for resource_path, package_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


def get_stopwords() -> set:
    """Load and cache the filtered English stopword set."""
    global _STOP_WORDS_CACHE
    if _STOP_WORDS_CACHE is None:
        ensure_nltk_resources()
        english_stops = set(stopwords.words("english"))
        _STOP_WORDS_CACHE = english_stops - PRESERVED_WORDS
    return _STOP_WORDS_CACHE


def clean_text(text: str) -> str:
    """
    Lowercase text and remove punctuation, special characters, and extra spaces.

    Example:
        "Hello!! How are YOU doing in 2026?" -> "hello how are you doing in"
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_text(text: str) -> List[str]:
    """
    Split cleaned text into individual word tokens using NLTK word_tokenize.

    Example:
        "tell me about internship" -> ["tell", "me", "about", "internship"]
    """
    if not text:
        return []
    ensure_nltk_resources()
    return word_tokenize(text)


def remove_stopwords(tokens: List[str]) -> List[str]:
    """
    Remove common English stopwords while keeping important question words.

    Example:
        ["tell", "me", "about", "the", "internship"] -> ["tell", "internship"]
    """
    stop_words = get_stopwords()
    filtered = [token for token in tokens if token not in stop_words]
    # Fallback: if every token was a stopword, keep original tokens rather than
    # returning an empty list so the classifier still receives signal.
    return filtered if filtered else tokens


def stem_tokens(tokens: List[str]) -> List[str]:
    """
    Reduce words to their root stem using NLTK PorterStemmer.

    Example:
        ["learning", "technologies", "internships"] -> ["learn", "technolog", "internship"]
    """
    return [_STEMMER.stem(token) for token in tokens]


def preprocess_text(text: str) -> str:
    """
    Run the full NLP preprocessing pipeline on an input message.

    Steps:
        1. Lowercasing and text cleaning
        2. Tokenization
        3. Stopword removal
        4. Stemming
        5. Joining stemmed tokens back into a single string for TF-IDF
    """
    cleaned = clean_text(text)
    if not cleaned:
        return ""
    tokens = tokenize_text(cleaned)
    filtered_tokens = remove_stopwords(tokens)
    stemmed_tokens = stem_tokens(filtered_tokens)
    return " ".join(stemmed_tokens)


if __name__ == "__main__":
    sample_inputs = [
        "Hello! Can you tell me about Cognevance Technologies?",
        "What technologies are used in this AI Chatbot project?",
        "Who are you and how can you help me?",
    ]
    for sample in sample_inputs:
        print(f"Original    : {sample}")
        print(f"Preprocessed: {preprocess_text(sample)}\n")
