"""
Groq AI Assistant Helper Module for the Cognevance AI Chatbot.

Loads the Groq API key securely from environment variables (.env) or
Streamlit secrets (never hardcoded in source code) and generates helpful
conversational replies when Groq AI mode or AI fallback is enabled.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from groq import Groq

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "openai/gpt-oss-20b"

SYSTEM_PROMPT = (
    "You are the Cognevance Technologies AI Assistant, a friendly, beginner-friendly "
    "assistant built for a B.Tech Computer Science internship project. "
    "The project combines a classical NLP intent classifier (NLTK, TF-IDF Vectorizer, "
    "and Logistic Regression) with an optional Groq AI Assistant layer. "
    "Answer clearly and concisely in simple English. "
    "Do not invent unverified company policies, exact stipends, addresses, or phone "
    "numbers for Cognevance Technologies; if unsure about official company specifics, "
    "advise the user to check with their Cognevance mentor or use Hybrid/NLP mode."
)


def resolve_groq_api_key(explicit_key: Optional[str] = None) -> Optional[str]:
    """Resolve the Groq API key from an explicit value, .env, or Streamlit secrets."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()

    load_dotenv(BASE_DIR / ".env", override=True)
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key and env_key != "your_groq_api_key_here":
        return env_key

    # Only read st.secrets if a secrets.toml file actually exists; otherwise
    # Streamlit emits a noisy "No secrets found" warning in the UI/logs.
    secrets_candidates = [
        Path.home() / ".streamlit" / "secrets.toml",
        BASE_DIR / ".streamlit" / "secrets.toml",
        Path.cwd() / ".streamlit" / "secrets.toml",
    ]
    if any(path.exists() for path in secrets_candidates):
        try:
            import streamlit as st

            secret_key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
            if secret_key:
                return secret_key
        except Exception:
            pass

    return None


def resolve_groq_model(explicit_model: Optional[str] = None) -> str:
    """Resolve the Groq chat model name from explicit value or environment."""
    if explicit_model and explicit_model.strip():
        return explicit_model.strip()

    load_dotenv(BASE_DIR / ".env", override=True)
    return os.getenv("GROQ_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def is_groq_configured(explicit_key: Optional[str] = None) -> bool:
    """Return True if a Groq API key is available."""
    return resolve_groq_api_key(explicit_key) is not None


def generate_groq_response(
    user_message: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    predicted_intent: str = "",
    confidence: float = 0.0,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    max_history: int = 6,
) -> Dict[str, Optional[str]]:
    """
    Generate an AI assistant reply using the Groq Chat Completions API.

    Returns a dict with:
        - "text": response text (or None on failure)
        - "model": model name used
        - "error": error message if failed (or None on success)
    """
    resolved_key = resolve_groq_api_key(api_key)
    resolved_model = resolve_groq_model(model)

    if not resolved_key:
        return {
            "text": None,
            "model": resolved_model,
            "error": "GROQ_API_KEY is not configured.",
        }

    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    if predicted_intent:
        messages.append(
            {
                "role": "system",
                "content": (
                    f"NLP classifier hint: intent='{predicted_intent}', "
                    f"confidence={confidence:.2%}."
                ),
            }
        )

    if chat_history:
        for msg in chat_history[-max_history:]:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role in {"user", "assistant"} and isinstance(content, str) and content:
                messages.append({"role": role, "content": content})

    if not messages or messages[-1].get("content") != user_message:
        messages.append({"role": "user", "content": user_message})

    try:
        client = Groq(api_key=resolved_key)
        completion = client.chat.completions.create(
            model=resolved_model,
            messages=messages,
            temperature=0.5,
            max_tokens=512,
        )
        reply = completion.choices[0].message.content
        return {
            "text": reply.strip() if reply else None,
            "model": resolved_model,
            "error": None,
        }
    except Exception as exc:
        return {
            "text": None,
            "model": resolved_model,
            "error": str(exc),
        }
