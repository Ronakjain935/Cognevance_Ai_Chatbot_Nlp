"""
Automated Test Suite for the Cognevance AI Chatbot.

Tests:
- NLP preprocessing pipeline
- Dataset structure and minimum intent count
- Model training artifacts
- Known intent classification
- Slightly noisy / misspelled inputs
- Unknown, gibberish, and empty input fallback handling
"""

import json
import sys
from pathlib import Path

# Ensure project root is importable when running `python tests/test_chatbot.py` or `pytest`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chatbot import CognevanceChatbot
from src.preprocess import clean_text, preprocess_text, stem_tokens, tokenize_text
from src.train import DATA_PATH, MODEL_PATH, VECTORIZER_PATH


def test_dataset_structure() -> None:
    """Verify intents.json exists, has >= 15 intents, and valid fields."""
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    intents = data.get("intents", [])
    assert len(intents) >= 15, f"Expected at least 15 intents, found {len(intents)}"
    for intent in intents:
        assert "tag" in intent and intent["tag"]
        assert len(intent.get("patterns", [])) >= 5
        assert len(intent.get("responses", [])) >= 1
    assert len(data.get("fallback_responses", [])) >= 1


def test_preprocessing_pipeline() -> None:
    """Verify lowercasing, cleaning, tokenization, stemming, and empty input."""
    assert clean_text("Hello!! AI 2026?") == "hello ai"
    tokens = tokenize_text("hello internship")
    assert tokens == ["hello", "internship"]
    stemmed = stem_tokens(["technologies", "learning"])
    assert stemmed == ["technolog", "learn"]

    processed = preprocess_text("Tell me about Cognevance Technologies!")
    assert "cognev" in processed
    assert "technolog" in processed
    assert preprocess_text("") == ""
    assert preprocess_text("???!!!") == ""


def test_known_intent_predictions() -> None:
    """Verify accurate predictions for core intents."""
    bot = CognevanceChatbot()
    assert MODEL_PATH.exists()
    assert VECTORIZER_PATH.exists()

    test_cases = [
        ("Hello!", "greeting"),
        ("Bye, see you later", "goodbye"),
        ("Thank you so much", "thanks"),
        ("Who are you?", "about_bot"),
        ("Tell me about Cognevance Technologies", "about_company"),
        ("What services do you offer?", "services"),
        ("Tell me about the internship", "internship_info"),
        ("Who can apply for the internship?", "internship_eligibility"),
        ("How can I contact Cognevance?", "contact_info"),
    ]

    for message, expected_intent in test_cases:
        result = bot.get_response(message)
        assert result["intent"] == expected_intent, (
            f"Input '{message}' predicted '{result['intent']}' "
            f"(confidence={result['confidence']:.2f}) instead of '{expected_intent}'"
        )
        assert not result["is_fallback"]
        assert isinstance(result["response"], str) and len(result["response"]) > 0


def test_noisy_and_misspelled_inputs() -> None:
    """Verify the chatbot handles slang/minor typos when key tokens match, and falls back otherwise."""
    bot = CognevanceChatbot()
    noisy_cases = [
        ("tell me abt internship program plzz", "internship_info"),
        ("whaat services do u offer", "services"),
        ("how can i contact cognevance teamm", "contact_info"),
    ]
    for message, expected_intent in noisy_cases:
        result = bot.get_response(message)
        assert result["intent"] == expected_intent, (
            f"Noisy input '{message}' predicted '{result['intent']}' "
            f"(confidence={result['confidence']:.2f})"
        )

    # A query whose only meaningful keyword is heavily misspelled should fall back safely
    unmatched_typo = bot.get_response("helooo xyzzy")
    assert unmatched_typo["is_fallback"] is True
    assert unmatched_typo["intent"] == "fallback"


def test_unknown_and_empty_inputs_trigger_fallback() -> None:
    """Verify unrecognized, gibberish, and empty messages trigger fallback."""
    bot = CognevanceChatbot()

    unknown_messages = [
        "",
        "   ",
        "!!!???",
        "asdfghjkl qwerty zxcvbnm",
        "Book a flight ticket from Delhi to Mumbai",
        "What is the weather forecast on Mars tomorrow?",
    ]

    for message in unknown_messages:
        result = bot.get_response(message)
        assert result["is_fallback"] is True, (
            f"Expected fallback for '{message}', got intent='{result['intent']}' "
            f"with confidence={result['confidence']:.2f}"
        )
        assert result["intent"] == "fallback"
        assert isinstance(result["response"], str) and len(result["response"]) > 0


if __name__ == "__main__":
    # Allow running directly with `python tests/test_chatbot.py`
    bot_instance = CognevanceChatbot()
    sample_queries = [
        "Hi there",
        "Who are you?",
        "Tell me about Cognevance internship",
        "What is TF-IDF Vectorizer?",
        "helo cognevance contact",
        "asdfghjkl xyz",
        "Order a pizza for me",
    ]
    print("=== Interactive Sample Verification ===")
    for query in sample_queries:
        res = bot_instance.get_response(query)
        print(
            f"Input      : {query!r}\n"
            f"Cleaned    : {res['preprocessed_text']!r}\n"
            f"Intent     : {res['intent']} (confidence={res['confidence']:.2%}, "
            f"fallback={res['is_fallback']})\n"
            f"Response   : {res['response']}\n"
        )
