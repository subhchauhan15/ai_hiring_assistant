"""
TalentScout - LLM client module.
Ollama integration using tinyllama exclusively for all conversational responses.
"""

import ollama
from utils import OLLAMA_MODEL


def get_response(messages: list[dict], model: str = OLLAMA_MODEL) -> str:
    """
    Send a list of chat messages to Ollama and return the assistant's reply.
    Uses phi3:mini by default. Raises on connection/model errors.
    """
    response = ollama.chat(model=model, messages=messages)
    return (response.message and response.message.content or "").strip()


def generate_technical_questions(tech_stack: list[str], count: int = 5) -> list[str]:
    """
    Ask the LLM to generate `count` technical interview questions tailored to
    the candidate's tech stack. Returns a list of question strings.
    """
    tech_str = ", ".join(tech_stack) if tech_stack else "general software engineering"
    system = (
        "You are an expert technical interviewer. Generate exactly "
        f"{count} clear, concise technical interview questions suitable for "
        f"a candidate with experience in: {tech_str}. "
        "Return ONLY the questions, one per line, numbered 1 to " + str(count) + ". "
        "No other text, no explanations."
    )
    user_msg = (
        f"Generate exactly {count} technical interview questions for a candidate "
        f"whose tech stack includes: {tech_str}."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_msg},
    ]
    raw = get_response(messages)
    questions = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        # Strip leading "1." etc.
        for i in range(1, count + 2):
            prefix = f"{i}."
            if line.startswith(prefix):
                line = line[len(prefix) :].strip()
                break
        if line:
            questions.append(line)
    # Ensure we have at least `count` items; pad with generic if needed
    while len(questions) < count and len(questions) < 6:
        questions.append(
            f"Describe your experience with {tech_str} in a recent project."
        )
    return questions[: count + 1]  # allow up to 6
