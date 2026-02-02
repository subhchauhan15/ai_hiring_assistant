"""
TalentScout - Conversation flow module.
Interview logic, question sequencing, validation, and fallback handling.
"""

import random
from utils import (
    STAGE_GREETING,
    STAGE_NAME,
    STAGE_EMAIL,
    STAGE_PHONE,
    STAGE_YEARS_EXP,
    STAGE_ROLE,
    STAGE_LOCATION,
    STAGE_TECH_STACK,
    STAGE_TECHNICAL_QUESTIONS,
    STAGE_CLOSING,
    next_stage,
    parse_tech_stack,
    validate_email,
    validate_phone,
    validate_years_experience,
    normalize_role,
    normalize_location,
    TECH_STACK_OPTIONS,
    MIN_TECH_QUESTIONS,
    MAX_TECH_QUESTIONS,
)
from llm_client import get_response, generate_technical_questions
from utils import OLLAMA_MODEL

# ---------------------------------------------------------------------------
# Fallback messages for unclear or invalid input
# ---------------------------------------------------------------------------
FALLBACK_GENERIC = (
    "I didn't quite catch that. Could you please answer the question clearly? "
    "I'm here to collect your information for the hiring process."
)
FALLBACK_NAME = "Please share your full name so we can personalize the conversation."
FALLBACK_EMAIL = "Please provide a valid email address (e.g. name@example.com)."
FALLBACK_PHONE = "Please provide a valid phone number (at least 10 digits)."
FALLBACK_YEARS = "Please enter your years of experience as a number (e.g. 3)."
FALLBACK_ROLE = "Please tell me the role you're applying for or interested in."
FALLBACK_LOCATION = "Please share your current city or location."
FALLBACK_TECH = (
    f"Please choose from these CSE domains (comma or space separated): "
    f"{', '.join(TECH_STACK_OPTIONS)}."
)


def get_initial_greeting() -> str:
    """Return the opening greeting and purpose explanation."""
    return (
        "Hello! I'm **TalentScout**, your intelligent hiring assistant. "
        "I'm here to have a short conversation with you, collect your details, "
        "and ask a few technical questions tailored to your background. "
        "Let's get started — could you please tell me your **full name**?"
    )


def _make_llm_reply(messages: list[dict], system_instruction: str, user_content: str) -> str:
    """Helper: build messages and get one LLM reply with consistent system role."""
    msgs = [{"role": "system", "content": system_instruction}]
    msgs.extend(messages)
    msgs.append({"role": "user", "content": user_content})
    return get_response(msgs)


def process_user_input(state: dict, user_message: str) -> tuple[str, dict]:
    """
    Process the user's message in the current stage. Validate, store if valid,
    advance stage, and return (bot_reply, updated_state).
    state keys: stage, candidate_data, messages, technical_questions, current_tech_q_index
    """
    stage = state.get("stage", STAGE_GREETING)
    candidate_data = dict(state.get("candidate_data", {}))
    messages = list(state.get("messages", []))
    technical_questions = list(state.get("technical_questions", []))
    current_tech_q_index = state.get("current_tech_q_index", 0)

    # Append user message to history for context
    messages.append({"role": "user", "content": user_message})

    system_role = (
        "You are TalentScout, a professional and friendly hiring assistant chatbot. "
        "You only help collect candidate information and conduct a short technical interview. "
        "Keep responses concise, polite, and on-topic. Do not deviate from the hiring-assistant role."
    )

    # ---------------------------------------------------------------------------
    # GREETING: move to name and ask for name (first user message may be name)
    # ---------------------------------------------------------------------------
    if stage == STAGE_GREETING:
        # Treat first user message as name if it looks like a name (no @, reasonable length)
        raw = (user_message or "").strip()
        if raw and "@" not in raw and len(raw) < 100:
            candidate_data["full_name"] = raw
            next_s = next_stage(stage)
            reply = (
                f"Nice to meet you, {raw}! What is your **email address**?"
            )
            return reply, {
                "stage": next_s,
                "candidate_data": candidate_data,
                "messages": messages,
                "technical_questions": technical_questions,
                "current_tech_q_index": current_tech_q_index,
            }
        reply = FALLBACK_NAME
        return reply, {
            "stage": stage,
            "candidate_data": candidate_data,
            "messages": messages,
            "technical_questions": technical_questions,
            "current_tech_q_index": current_tech_q_index,
        }

    # ---------------------------------------------------------------------------
    # NAME
    # ---------------------------------------------------------------------------
    if stage == STAGE_NAME:
        raw = (user_message or "").strip()
        if raw and "@" not in raw and len(raw) < 100:
            candidate_data["full_name"] = raw
            reply = "Thanks! What is your **email address**?"
            return reply, {
                "stage": next_stage(stage),
                "candidate_data": candidate_data,
                "messages": messages,
                "technical_questions": technical_questions,
                "current_tech_q_index": current_tech_q_index,
            }
        return FALLBACK_NAME, {**state, "messages": messages}

    # ---------------------------------------------------------------------------
    # EMAIL
    # ---------------------------------------------------------------------------
    if stage == STAGE_EMAIL:
        raw = (user_message or "").strip()
        if validate_email(raw):
            candidate_data["email"] = raw
            reply = "Got it. What is your **phone number**?"
            return reply, {
                "stage": next_stage(stage),
                "candidate_data": candidate_data,
                "messages": messages,
                "technical_questions": technical_questions,
                "current_tech_q_index": current_tech_q_index,
            }
        return FALLBACK_EMAIL, {**state, "messages": messages}

    # ---------------------------------------------------------------------------
    # PHONE
    # ---------------------------------------------------------------------------
    if stage == STAGE_PHONE:
        raw = (user_message or "").strip()
        if validate_phone(raw):
            candidate_data["phone"] = raw
            reply = "Thank you. How many **years of experience** do you have?"
            return reply, {
                "stage": next_stage(stage),
                "candidate_data": candidate_data,
                "messages": messages,
                "technical_questions": technical_questions,
                "current_tech_q_index": current_tech_q_index,
            }
        return FALLBACK_PHONE, {**state, "messages": messages}

    # ---------------------------------------------------------------------------
    # YEARS OF EXPERIENCE
    # ---------------------------------------------------------------------------
    if stage == STAGE_YEARS_EXP:
        ok, val = validate_years_experience(user_message)
        if ok and val is not None:
            candidate_data["years_experience"] = val
            reply = "Thanks. What **role** are you applying for or interested in?"
            return reply, {
                "stage": next_stage(stage),
                "candidate_data": candidate_data,
                "messages": messages,
                "technical_questions": technical_questions,
                "current_tech_q_index": current_tech_q_index,
            }
        return FALLBACK_YEARS, {**state, "messages": messages}

    # ---------------------------------------------------------------------------
    # DESIRED ROLE
    # ---------------------------------------------------------------------------
    if stage == STAGE_ROLE:
        role = normalize_role(user_message)
        if role:
            candidate_data["desired_role"] = role
            reply = "Noted. What is your **current location** (city/country)?"
            return reply, {
                "stage": next_stage(stage),
                "candidate_data": candidate_data,
                "messages": messages,
                "technical_questions": technical_questions,
                "current_tech_q_index": current_tech_q_index,
            }
        return FALLBACK_ROLE, {**state, "messages": messages}

    # ---------------------------------------------------------------------------
    # LOCATION
    # ---------------------------------------------------------------------------
    if stage == STAGE_LOCATION:
        loc = normalize_location(user_message)
        if loc:
            candidate_data["location"] = loc
            reply = (
                f"Thanks. Please list your **tech stack / domains** from these CSE options "
                f"(comma or space separated): **{', '.join(TECH_STACK_OPTIONS)}**."
            )
            return reply, {
                "stage": next_stage(stage),
                "candidate_data": candidate_data,
                "messages": messages,
                "technical_questions": technical_questions,
                "current_tech_q_index": current_tech_q_index,
            }
        return FALLBACK_LOCATION, {**state, "messages": messages}

    # ---------------------------------------------------------------------------
    # TECH STACK → then generate technical questions and move to TECHNICAL_QUESTIONS
    # ---------------------------------------------------------------------------
    if stage == STAGE_TECH_STACK:
        parsed = parse_tech_stack(user_message or "")
        if parsed:
            candidate_data["tech_stack"] = parsed
            # Generate 5–6 questions
            num_q = random.randint(MIN_TECH_QUESTIONS, MAX_TECH_QUESTIONS)
            technical_questions = generate_technical_questions(parsed, count=num_q)
            first_q = technical_questions[0] if technical_questions else "Tell me about a recent technical challenge."
            reply = (
                f"Great. I'll ask you {len(technical_questions)} technical questions based on your background. "
                f"Here's the first one: **{first_q}**"
            )
            return reply, {
                "stage": next_stage(stage),
                "candidate_data": candidate_data,
                "messages": messages,
                "technical_questions": technical_questions,
                "current_tech_q_index": 1,  # next question index
            }
        return FALLBACK_TECH, {**state, "messages": messages}

    # ---------------------------------------------------------------------------
    # TECHNICAL_QUESTIONS: ask next question or move to closing
    # ---------------------------------------------------------------------------
    if stage == STAGE_TECHNICAL_QUESTIONS:
        # User has just answered the previous question; optionally use LLM to acknowledge
        idx = current_tech_q_index
        if idx >= len(technical_questions):
            # All questions done → closing
            reply = (
                "Thank you for your answers! That was the last technical question. "
                "We've completed the interview. Our team will review your profile and get back to you "
                "with next steps. Thank you for your time and interest — have a great day!"
            )
            return reply, {
                "stage": next_stage(stage),
                "candidate_data": candidate_data,
                "messages": messages,
                "technical_questions": technical_questions,
                "current_tech_q_index": idx,
            }
        next_q = technical_questions[idx]
        reply = f"Thanks for that. Next question: **{next_q}**"
        return reply, {
            "stage": stage,
            "candidate_data": candidate_data,
            "messages": messages,
            "technical_questions": technical_questions,
            "current_tech_q_index": idx + 1,
        }

    # ---------------------------------------------------------------------------
    # CLOSING: stay in closing, any reply can be a short acknowledgment
    # ---------------------------------------------------------------------------
    if stage == STAGE_CLOSING:
        reply = (
            "You're all set. If you have any follow-up questions, please reach out to the hiring team. "
            "Thank you again!"
        )
        return reply, {**state, "messages": messages}

    return FALLBACK_GENERIC, {**state, "messages": messages}
