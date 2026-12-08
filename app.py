"""
Streamlit Web Interface for the Cognevance Technologies AI Chatbot.

Features:
- Interactive chat input box and user/assistant chat bubbles
- Persistent conversation history in Streamlit session state
- Assistant mode selector:
  * Hybrid (NLP Intents + Groq AI Fallback)
  * Groq AI Assistant (Full AI Mode)
  * Classical NLP Only (TF-IDF + Logistic Regression)
- Clear conversation button and adjustable confidence threshold in sidebar
- Quick sample prompts for easy testing and live intent/confidence inspection
"""

import importlib
import inspect

import streamlit as st

import src.chatbot as chatbot_module
import src.llm_assistant as llm_module
from src.chatbot import CognevanceChatbot
from src.llm_assistant import is_groq_configured

st.set_page_config(
    page_title="Cognevance AI Chatbot | NLP + Groq Assistant",
    page_icon="🤖",
    layout="centered",
)

CUSTOM_CSS = """
<style>
.hero-card {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
    color: #ffffff;
    padding: 1.25rem 1.5rem;
    border-radius: 14px;
    margin-bottom: 1rem;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.15);
}
.hero-card h1 {
    margin: 0 0 0.35rem 0;
    font-size: 1.65rem;
}
.hero-card p {
    margin: 0;
    color: #dbeafe;
    font-size: 0.95rem;
}
.meta-badge {
    display: inline-block;
    font-size: 0.78rem;
    color: #475569;
    background-color: #f1f5f9;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    margin-top: 0.25rem;
}
</style>
"""

MODE_LABELS = {
    "Hybrid (NLP + Groq AI Fallback)": "hybrid",
    "Groq AI Assistant (Full AI)": "groq_ai",
    "Classical NLP Only (TF-IDF + LogReg)": "nlp_only",
}


@st.cache_resource
def load_chatbot(
    confidence_threshold: float, cache_version: str = "v2_groq"
) -> CognevanceChatbot:
    """Load and cache the trained chatbot engine across UI reruns."""
    return CognevanceChatbot(confidence_threshold=confidence_threshold)


def get_active_chatbot(confidence_threshold: float) -> CognevanceChatbot:
    """Return a chatbot instance, reloading cached modules if stale after hot edits."""
    chatbot = load_chatbot(confidence_threshold)
    if "assistant_mode" not in inspect.signature(chatbot.get_response).parameters:
        importlib.reload(llm_module)
        importlib.reload(chatbot_module)
        load_chatbot.clear()
        chatbot = chatbot_module.CognevanceChatbot(
            confidence_threshold=confidence_threshold
        )
    return chatbot


def initialize_session_state() -> None:
    """Initialize chat history with a friendly welcome message."""
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am the **Cognevance AI Chatbot**. "
                    "Ask me about Cognevance Technologies, our internship program, "
                    "NLP concepts, or any general AI/programming question!"
                ),
                "intent": "greeting",
                "confidence": 1.0,
                "response_source": "nlp_intent",
            }
        ]


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    initialize_session_state()

    st.markdown(
        """
        <div class="hero-card">
            <h1>🤖 Cognevance AI Chatbot</h1>
            <p>
                NLP Intent Classifier (NLTK + TF-IDF + Logistic Regression)
                with Groq AI Assistant integration.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("⚙️ Assistant Controls")

        mode_label = st.radio(
            "Response Mode",
            options=list(MODE_LABELS.keys()),
            index=0,
            help=(
                "Hybrid uses Classical NLP for known Cognevance intents and "
                "Groq AI for open-ended questions."
            ),
        )
        assistant_mode = MODE_LABELS[mode_label]

        groq_model = st.selectbox(
            "Groq AI Model",
            options=["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"],
            index=0,
        )

        custom_api_key = st.text_input(
            "Groq API Key Override (optional)",
            type="password",
            help="Leave empty to use GROQ_API_KEY from .env or Streamlit secrets.",
        )

        if is_groq_configured(custom_api_key or None):
            st.success("Groq AI Key: Connected", icon="✅")
        else:
            st.warning("Groq AI Key: Not found (NLP-only active)", icon="⚠️")

        confidence_threshold = st.slider(
            "NLP Confidence Threshold",
            min_value=0.10,
            max_value=0.80,
            value=0.25,
            step=0.05,
            help="Predictions below this score trigger fallback or Groq AI in Hybrid mode.",
        )
        show_debug = st.checkbox("Show intent, confidence & source", value=True)

        if st.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            initialize_session_state()
            st.rerun()

        st.divider()
        st.subheader("💡 Try Asking")
        sample_prompts = [
            "Tell me about Cognevance Technologies",
            "How is the Cognevance internship program?",
            "Explain tokenization and stemming",
            "Write a short Python function to reverse a string",
            "How can I contact Cognevance?",
        ]
        for idx, prompt in enumerate(sample_prompts):
            if st.button(prompt, key=f"sample_{idx}", use_container_width=True):
                st.session_state["pending_prompt"] = prompt

    chatbot = get_active_chatbot(confidence_threshold)

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if (
                show_debug
                and message["role"] == "assistant"
                and "intent" in message
                and "confidence" in message
            ):
                source = message.get("response_source", "nlp_intent")
                st.markdown(
                    f'<span class="meta-badge">Intent: {message["intent"]} | '
                    f'Confidence: {message["confidence"]:.2%} | '
                    f'Source: {source}</span>',
                    unsafe_allow_html=True,
                )

    typed_input = st.chat_input("Type your message here...")
    pending_input = st.session_state.pop("pending_prompt", None)
    user_message = typed_input or pending_input

    if user_message:
        history_snapshot = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]

        st.session_state.messages.append({"role": "user", "content": user_message})
        with st.chat_message("user"):
            st.markdown(user_message)

        with st.spinner("Thinking..."):
            result = chatbot.get_response(
                user_message=user_message,
                assistant_mode=assistant_mode,
                chat_history=history_snapshot,
                groq_api_key=custom_api_key or None,
                groq_model=groq_model,
            )

        assistant_msg = {
            "role": "assistant",
            "content": result["response"],
            "intent": result["intent"],
            "confidence": result["confidence"],
            "response_source": result["response_source"],
        }
        st.session_state.messages.append(assistant_msg)

        with st.chat_message("assistant"):
            st.markdown(result["response"])
            if show_debug:
                st.markdown(
                    f'<span class="meta-badge">Intent: {result["intent"]} | '
                    f'Confidence: {result["confidence"]:.2%} | '
                    f'Source: {result["response_source"]}</span>',
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
