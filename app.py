"""
TalentScout - Streamlit app entry point.
Hiring Assistant chatbot UI; runs locally with Ollama (tinylamma).
"""

import streamlit as st
from conversation_flow import get_initial_greeting, process_user_input
from sentiment import analyze_conversation
from utils import STAGE_GREETING, STAGE_CLOSING

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TalentScout | Hiring Assistant",
    page_icon="🎯",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": get_initial_greeting()},
    ]
if "stage" not in st.session_state:
    st.session_state.stage = STAGE_GREETING
if "candidate_data" not in st.session_state:
    st.session_state.candidate_data = {}
if "technical_questions" not in st.session_state:
    st.session_state.technical_questions = []
if "current_tech_q_index" not in st.session_state:
    st.session_state.current_tech_q_index = 0
if "emotion_shown" not in st.session_state:
    st.session_state.emotion_shown = False

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🎯 TalentScout")
st.caption("Your intelligent hiring assistant — powered by Ollama (tinyllama)")

# ---------------------------------------------------------------------------
# Chat display
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------------------------------------------------------------------
# Sentiment (bonus): show once when interview is closed
# ---------------------------------------------------------------------------
if st.session_state.stage == STAGE_CLOSING and not st.session_state.emotion_shown:
    with st.spinner("Analyzing conversation sentiment…"):
        try:
            result = analyze_conversation(st.session_state.messages)
            overall = result.get("overall_emotion", "neutral")
            st.session_state.emotion_shown = True
            st.success(f"**Overall detected emotion:** {overall}")
        except Exception as e:
            st.warning(f"Emotion analysis could not be run: {e}")

# ---------------------------------------------------------------------------
# Chat input and processing
# ---------------------------------------------------------------------------
if prompt := st.chat_input("Type your message here…"):
    # Build state dict for conversation_flow (messages without current user message yet)
    state = {
        "stage": st.session_state.stage,
        "candidate_data": dict(st.session_state.candidate_data),
        "messages": list(st.session_state.messages),
        "technical_questions": list(st.session_state.technical_questions),
        "current_tech_q_index": st.session_state.current_tech_q_index,
    }

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                reply, new_state = process_user_input(state, prompt)
            except Exception as e:
                # Surface the underlying error (helpful for local debugging). Keep concise.
                reply = (
                    "Sorry, I couldn't process that right now. "
                    f"(Error: {e}) Please check that Ollama is running with the tinyllama model and try again."
                )
                new_state = state

        st.markdown(reply)

    # Update session state: append user message, assistant reply, and sync flow state
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.session_state.stage = new_state.get("stage", st.session_state.stage)
    st.session_state.candidate_data = new_state.get("candidate_data", st.session_state.candidate_data)
    st.session_state.technical_questions = new_state.get("technical_questions", st.session_state.technical_questions)
    st.session_state.current_tech_q_index = new_state.get("current_tech_q_index", st.session_state.current_tech_q_index)

    st.rerun()
