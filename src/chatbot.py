"""
Chatbot Inference Engine for the Cognevance AI Chatbot.

Loads the trained Logistic Regression model, TF-IDF vectorizer, and intents
dataset to classify user messages and return appropriate responses with a
confidence threshold, fallback mechanism, and optional Groq AI Assistant support.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional

import joblib

from src.llm_assistant import generate_groq_response
from src.preprocess import ensure_nltk_resources, preprocess_text
from src.train import DATA_PATH, MODEL_PATH, VECTORIZER_PATH, train_model


class CognevanceChatbot:
    """Intent-based NLP chatbot with optional Groq AI Assistant support."""

    def __init__(
        self,
        data_path: Path = DATA_PATH,
        model_path: Path = MODEL_PATH,
        vectorizer_path: Path = VECTORIZER_PATH,
        confidence_threshold: float = 0.25,
    ) -> None:
        self.data_path = Path(data_path)
        self.model_path = Path(model_path)
        self.vectorizer_path = Path(vectorizer_path)
        self.confidence_threshold = confidence_threshold

        ensure_nltk_resources()

        if not self.model_path.exists() or not self.vectorizer_path.exists():
            train_model(
                data_path=self.data_path,
                model_path=self.model_path,
                vectorizer_path=self.vectorizer_path,
            )

        self.model = joblib.load(self.model_path)
        self.vectorizer = joblib.load(self.vectorizer_path)
        self.responses_map, self.fallback_responses = self._load_responses()

    def _load_responses(self) -> tuple[Dict[str, List[str]], List[str]]:
        """Load intent response mappings and fallback responses from intents.json."""
        with open(self.data_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        responses_map: Dict[str, List[str]] = {}
        for intent in data.get("intents", []):
            responses_map[intent["tag"]] = intent.get("responses", [])

        fallback_responses = data.get(
            "fallback_responses",
            ["I'm sorry, I didn't understand that. Could you please rephrase?"],
        )
        return responses_map, fallback_responses

    def predict_intent(self, user_message: str) -> Dict[str, object]:
        """Preprocess user input and predict the most likely intent and confidence."""
        if not isinstance(user_message, str) or not user_message.strip():
            return {
                "intent": "fallback",
                "confidence": 0.0,
                "is_fallback": True,
                "preprocessed_text": "",
            }

        processed_text = preprocess_text(user_message)
        if not processed_text:
            return {
                "intent": "fallback",
                "confidence": 0.0,
                "is_fallback": True,
                "preprocessed_text": "",
            }

        features = self.vectorizer.transform([processed_text])

        # If none of the tokens exist in the TF-IDF vocabulary, return fallback
        if features.nnz == 0:
            return {
                "intent": "fallback",
                "confidence": 0.0,
                "is_fallback": True,
                "preprocessed_text": processed_text,
            }

        probabilities = self.model.predict_proba(features)[0]
        best_index = int(probabilities.argmax())
        confidence = float(probabilities[best_index])
        predicted_intent = str(self.model.classes_[best_index])

        is_fallback = confidence < self.confidence_threshold
        if is_fallback:
            predicted_intent = "fallback"

        return {
            "intent": predicted_intent,
            "confidence": confidence,
            "is_fallback": is_fallback,
            "preprocessed_text": processed_text,
        }

    def _select_nlp_response(self, intent: str, is_fallback: bool) -> str:
        """Pick a curated response from intents.json for the predicted intent."""
        if is_fallback or intent not in self.responses_map:
            return random.choice(self.fallback_responses)
        candidates = self.responses_map[intent]
        return (
            random.choice(candidates)
            if candidates
            else random.choice(self.fallback_responses)
        )

    def get_response(
        self,
        user_message: str,
        assistant_mode: str = "nlp_only",
        chat_history: Optional[List[Dict[str, str]]] = None,
        groq_api_key: Optional[str] = None,
        groq_model: Optional[str] = None,
    ) -> Dict[str, object]:
        """
        Generate a chatbot response along with prediction metadata.

        assistant_mode options:
            - "nlp_only": Classical TF-IDF + Logistic Regression only.
            - "hybrid": Uses classical NLP for known intents and Groq AI for fallback/open queries.
            - "groq_ai": Uses Groq AI Assistant directly (falls back to NLP if API fails).
        """
        prediction = self.predict_intent(user_message)
        intent = str(prediction["intent"])
        is_fallback = bool(prediction["is_fallback"])
        confidence = float(prediction["confidence"])

        has_non_empty_text = isinstance(user_message, str) and bool(user_message.strip())

        if assistant_mode == "groq_ai" and has_non_empty_text:
            groq_result = generate_groq_response(
                user_message=user_message,
                chat_history=chat_history,
                predicted_intent=intent,
                confidence=confidence,
                api_key=groq_api_key,
                model=groq_model,
            )
            if groq_result["text"]:
                return {
                    "response": groq_result["text"],
                    "intent": intent,
                    "confidence": confidence,
                    "is_fallback": False,
                    "preprocessed_text": prediction["preprocessed_text"],
                    "response_source": f"groq_ai ({groq_result['model']})",
                }

        if assistant_mode == "hybrid" and is_fallback and has_non_empty_text:
            groq_result = generate_groq_response(
                user_message=user_message,
                chat_history=chat_history,
                predicted_intent=intent,
                confidence=confidence,
                api_key=groq_api_key,
                model=groq_model,
            )
            if groq_result["text"]:
                return {
                    "response": groq_result["text"],
                    "intent": intent,
                    "confidence": confidence,
                    "is_fallback": False,
                    "preprocessed_text": prediction["preprocessed_text"],
                    "response_source": f"groq_ai ({groq_result['model']})",
                }

        response_text = self._select_nlp_response(intent, is_fallback)
        source = "nlp_fallback" if is_fallback else "nlp_intent"
        return {
            "response": response_text,
            "intent": intent,
            "confidence": confidence,
            "is_fallback": is_fallback,
            "preprocessed_text": prediction["preprocessed_text"],
            "response_source": source,
        }


def run_cli_chat() -> None:
    """Run an interactive terminal chat session for quick testing."""
    bot = CognevanceChatbot()
    print("Cognevance AI Chatbot (CLI Mode) - Type 'quit' to exit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            print("Bot: Goodbye! Have a great day!")
            break
        result = bot.get_response(user_input, assistant_mode="hybrid")
        print(
            f"Bot: {result['response']} "
            f"[intent={result['intent']}, confidence={result['confidence']:.2f}, "
            f"source={result['response_source']}]"
        )


if __name__ == "__main__":
    run_cli_chat()
